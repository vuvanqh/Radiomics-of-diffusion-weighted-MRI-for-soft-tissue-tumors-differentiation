"""Batched K-means and Gaussian mixture clustering in PyTorch, on GPU or CPU.

All functions take a padded batch ``features`` of shape (B, N, F) plus a boolean ``sample_mask`` of shape (B, N)
marking real (non-padding) rows. One call fits B independent models, e.g. one per tumor, which is what makes
the GPU worthwhile: hundreds of small per-tumor fits run as one tensor program.

Feature scaling:
* Gaussian mixture (diagonal covariance) is fitted on per-feature standardized data for float32 stability.
  Diagonal-covariance EM gives the same solution under per-feature scaling, so results are returned in the
  original units. ``reg_covar`` is therefore a fraction of each feature's variance.
* K-means is not invariant to per-feature scaling, so it only uses one global scale factor (which does not change
  its solution). Callers that combine features with different units decide their own weighting first.

Random initialization draws from a CPU ``torch.Generator`` so that CPU and CUDA runs start identically.

Progress (every restart, and every ``LOG_EVERY_N_ITERATIONS`` iterations inside it) is logged at DEBUG level on
the ``habitat_analysis.clustering`` logger; set ``logging.level: DEBUG`` in the config to see it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as functional

from habitat_analysis.data_models import GaussianMixtureFit, KMeansFit

logger = logging.getLogger("habitat_analysis.clustering")
LOG_EVERY_N_ITERATIONS = 10


def pad_batch(
    feature_arrays: Sequence[np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack variable-length (n_i, F) arrays into a zero-padded (B, N_max, F) tensor and a (B, N_max) mask."""
    n_max = max(len(a) for a in feature_arrays)
    n_features = feature_arrays[0].shape[1]
    features = torch.zeros((len(feature_arrays), n_max, n_features), dtype=torch.float32)
    sample_mask = torch.zeros((len(feature_arrays), n_max), dtype=torch.bool)
    for i, array in enumerate(feature_arrays):
        features[i, : len(array)] = torch.from_numpy(np.asarray(array, dtype=np.float32))
        sample_mask[i, : len(array)] = True
    return features.to(device), sample_mask.to(device)


def _masked_mean_std(features, sample_mask, per_feature: bool):
    weight = sample_mask.unsqueeze(-1).float()
    n = weight.sum(1, keepdim=True)
    mean = (features * weight).sum(1, keepdim=True) / n
    squared = ((features - mean) ** 2) * weight
    if per_feature:
        std = torch.sqrt(squared.sum(1, keepdim=True) / n)
    else:
        std = torch.sqrt(squared.sum((1, 2), keepdim=True) / (n * features.shape[-1]))
    return mean, torch.where(std > 0, std, torch.ones_like(std))


def _squared_distances(points: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    return ((points.unsqueeze(2) - centers.unsqueeze(1)) ** 2).sum(-1)  # (B, N, K)


def _generators(seeds: int | Sequence[int], batch_size: int) -> list[torch.Generator]:
    """One CPU generator per batch element, so a fit's random draws never depend on its batch neighbours."""
    seeds = [seeds] * batch_size if isinstance(seeds, int) else list(seeds)
    if len(seeds) != batch_size:
        raise ValueError(f"Expected {batch_size} seeds, got {len(seeds)}")
    return [torch.Generator().manual_seed(int(s)) for s in seeds]


def _sample_rows(weights: torch.Tensor, generators: list[torch.Generator]) -> torch.Tensor:
    """Draw one row index per batch element with probability proportional to ``weights`` (B, N)."""
    cdf = torch.cumsum(weights, dim=1)
    u = torch.cat([torch.rand(1, generator=g) for g in generators]).unsqueeze(1).to(weights.device)
    return torch.searchsorted(cdf, u * cdf[:, -1:], right=True).squeeze(1).clamp(max=weights.shape[1] - 1)


def _kmeans_plus_plus(points, sample_mask, n_clusters: int, generators) -> torch.Tensor:
    batch = torch.arange(points.shape[0], device=points.device)
    valid = sample_mask.float()
    first = points[batch, _sample_rows(valid, generators)]
    centers = [first]
    closest = ((points - first.unsqueeze(1)) ** 2).sum(-1)
    for _ in range(1, n_clusters):
        probabilities = closest * valid
        no_spread = probabilities.sum(1, keepdim=True) <= 0
        probabilities = torch.where(no_spread, valid, probabilities)
        center = points[batch, _sample_rows(probabilities, generators)]
        centers.append(center)
        closest = torch.minimum(closest, ((points - center.unsqueeze(1)) ** 2).sum(-1))
    return torch.stack(centers, dim=1)


def _lloyd(points, sample_mask, centers, max_iter: int, tol: float, label: str):
    weight = sample_mask.unsqueeze(-1).float()
    n_clusters = centers.shape[1]
    converged = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    n_iterations = torch.zeros(points.shape[0], dtype=torch.long, device=points.device)
    debug = logger.isEnabledFor(logging.DEBUG)  # avoids a GPU sync per iteration when not logging
    for iteration in range(1, max_iter + 1):
        n_iterations += (~converged).long()
        labels = _squared_distances(points, centers).argmin(-1)
        one_hot = functional.one_hot(labels, n_clusters).float() * weight
        counts = one_hot.sum(1)
        sums = one_hot.transpose(1, 2) @ points
        updated = torch.where(counts.unsqueeze(-1) > 0, sums / counts.clamp(min=1).unsqueeze(-1), centers)
        # Converged batch elements are frozen, so each fit is independent of the others in its batch.
        updated = torch.where(converged.view(-1, 1, 1), centers, updated)
        shift = ((updated - centers) ** 2).sum((1, 2))
        converged = converged | (shift <= tol)
        centers = updated
        if debug and (iteration == 1 or iteration % LOG_EVERY_N_ITERATIONS == 0):
            logger.debug("%s iteration %d: max center shift %.2e (standardized), converged %d/%d", label,
                         iteration, float(shift.max()), int(converged.sum()), len(converged))
        if bool(converged.all()):
            break
    distances = _squared_distances(points, centers)
    labels = distances.argmin(-1)
    inertia = (distances.min(-1).values * sample_mask).sum(1)
    sizes = (functional.one_hot(labels, n_clusters) * sample_mask.unsqueeze(-1)).sum(1)
    return centers, inertia, converged, sizes, n_iterations


def fit_kmeans(
    features: torch.Tensor,
    sample_mask: torch.Tensor,
    n_clusters: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int | Sequence[int] = 0,
    label: str = "k-means",
) -> KMeansFit:
    """Lloyd's K-means with k-means++ initialization; keeps the lowest-inertia of ``n_init`` restarts.

    ``seed`` is one seed for every batch element or one seed per element.
    """
    mean, scale = _masked_mean_std(features, sample_mask, per_feature=False)
    points = (features - mean) / scale
    generators = _generators(seed, features.shape[0])
    best = None
    for restart in range(1, n_init + 1):
        initial = _kmeans_plus_plus(points, sample_mask, n_clusters, generators)
        candidate = _lloyd(points, sample_mask, initial, max_iter, tol, f"{label} restart {restart}/{n_init}")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("%s restart %d/%d: %d iterations (slowest batch element), mean inertia %.4g "
                         "(standardized), converged %d/%d", label, restart, n_init, int(candidate[4].max()),
                         float(candidate[1].mean()), int(candidate[2].sum()), len(candidate[2]))
        if best is None:
            best = list(candidate)
            continue
        better = candidate[1] < best[1]
        best = [torch.where(better.view(-1, *([1] * (new.dim() - 1))), new, old) for new, old in zip(candidate, best)]
    centers, inertia, converged, sizes, n_iterations = best
    return KMeansFit(
        centers=centers * scale + mean,
        inertia=inertia * scale.view(-1) ** 2,
        converged=converged,
        cluster_sizes=sizes,
        n_iterations=n_iterations,
    )


def predict_kmeans(features: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Index of the nearest center for every row: (B, N). ``centers`` may have batch size 1 (shared model)."""
    return _squared_distances(features, centers.expand(features.shape[0], -1, -1)).argmin(-1)


def _gaussian_log_prob(points, weights, means, variances) -> torch.Tensor:
    """log(weight_k * N(x | mean_k, diag(variance_k))) for every row and component: (B, N, K)."""
    difference = points.unsqueeze(2) - means.unsqueeze(1)
    log_density = -0.5 * (
        (difference**2 / variances.unsqueeze(1)).sum(-1)
        + torch.log(2 * math.pi * variances).sum(-1).unsqueeze(1)
    )
    return log_density + torch.log(weights).unsqueeze(1)


def _m_step(points, responsibilities, n_samples, reg_covar):
    component_mass = responsibilities.sum(1) + 10 * torch.finfo(points.dtype).eps
    means = (responsibilities.transpose(1, 2) @ points) / component_mass.unsqueeze(-1)
    second_moment = (responsibilities.transpose(1, 2) @ points**2) / component_mass.unsqueeze(-1)
    variances = (second_moment - means**2).clamp(min=0) + reg_covar
    return component_mass / n_samples.unsqueeze(-1), means, variances


def fit_gaussian_mixture(
    features: torch.Tensor,
    sample_mask: torch.Tensor,
    n_components: int,
    n_init: int = 5,
    max_iter: int = 500,
    tol: float = 1e-4,
    reg_covar: float = 1e-3,
    seed: int | Sequence[int] = 0,
    label: str = "GMM",
) -> GaussianMixtureFit:
    """Diagonal-covariance Gaussian mixture by EM, initialized from K-means; best of ``n_init`` restarts.

    ``reg_covar`` (a fraction of each feature's variance) is added to every component variance. Without it a
    component can collapse onto one repeated value, e.g. the 4095 saturation ceiling or integer-valued ADC.
    """
    mean, std = _masked_mean_std(features, sample_mask, per_feature=True)
    points = (features - mean) / std
    weight = sample_mask.float()
    n_samples = weight.sum(1)
    seeds = [seed] * features.shape[0] if isinstance(seed, int) else list(seed)
    log_scale = torch.log(std.squeeze(1)).sum(-1)  # change of variables back to original units
    debug = logger.isEnabledFor(logging.DEBUG)  # avoids a GPU sync per iteration when not logging
    best = None
    for init in range(n_init):
        restart = f"{label} restart {init + 1}/{n_init}"
        initial = fit_kmeans(points, sample_mask, n_components, n_init=1, seed=[s + 7919 * init for s in seeds],
                             label=f"{restart} k-means initialization")
        hard = functional.one_hot(predict_kmeans(points, initial.centers), n_components).float()
        weights, means, variances = _m_step(points, hard * weight.unsqueeze(-1), n_samples, reg_covar)
        previous = torch.full_like(n_samples, -torch.inf)
        converged = torch.zeros_like(n_samples, dtype=torch.bool)
        n_iterations = torch.zeros_like(n_samples, dtype=torch.long)
        for iteration in range(1, max_iter + 1):
            log_prob = _gaussian_log_prob(points, weights, means, variances)
            log_norm = torch.logsumexp(log_prob, dim=-1)
            lower_bound = torch.where(converged, previous, (log_norm * weight).sum(1) / n_samples)
            converged = converged | ((lower_bound - previous).abs() < tol)
            if debug and (iteration == 1 or iteration % LOG_EVERY_N_ITERATIONS == 0):
                logger.debug("%s EM iteration %d: mean log-likelihood per voxel %.5f, converged %d/%d", restart,
                             iteration, float((lower_bound - log_scale).mean()), int(converged.sum()), len(converged))
            if bool(converged.all()):
                break
            n_iterations += (~converged).long()
            responsibilities = torch.exp(log_prob - log_norm.unsqueeze(-1)) * weight.unsqueeze(-1)
            updated = _m_step(points, responsibilities, n_samples, reg_covar)
            # Converged batch elements are frozen, so each fit is independent of the others in its batch.
            weights, means, variances = (
                torch.where(converged.view(-1, *([1] * (old.dim() - 1))), old, new)
                for old, new in zip((weights, means, variances), updated)
            )
            previous = lower_bound
        candidate = [weights, means, variances, lower_bound, converged, n_iterations]
        if debug:
            logger.debug("%s finished: %d EM iterations (slowest batch element), mean log-likelihood per voxel "
                         "%.5f, converged %d/%d", restart, int(n_iterations.max()),
                         float((lower_bound - log_scale).mean()), int(converged.sum()), len(converged))
        if best is None:
            best = candidate
            continue
        better = lower_bound > best[3]
        best = [
            torch.where(better.view(-1, *([1] * (new.dim() - 1))), new, old) for new, old in zip(candidate, best)
        ]
    weights, means, variances, lower_bound, converged, n_iterations = best
    return GaussianMixtureFit(
        means=means * std + mean,
        variances=variances * std**2,
        weights=weights,
        log_likelihood=lower_bound * n_samples - n_samples * log_scale,
        n_samples=n_samples,
        converged=converged,
        n_iterations=n_iterations,
    )


def predict_gaussian_mixture(features: torch.Tensor, fit: GaussianMixtureFit) -> torch.Tensor:
    """Component with the highest posterior probability for every row: (B, N). Batch size 1 broadcasts."""
    return _gaussian_log_prob(features, fit.weights, fit.means, fit.variances).argmax(-1)


def to_ordered_habitats(component_labels: torch.Tensor, component_values: torch.Tensor) -> torch.Tensor:
    """Map component indices to habitat labels 1..K ordered by increasing ``component_values``."""
    ranks = torch.argsort(torch.argsort(component_values, dim=-1), dim=-1)  # rank 0 = smallest value
    return torch.gather(ranks.expand(component_labels.shape[0], -1), 1, component_labels) + 1
