"""Unsupervised evaluation of habitat splits, usable with any splitter's output.

* Separation (Calinski-Harabasz, silhouette, Davies-Bouldin): do the habitats look like distinct groups in a
  chosen feature space? Computed per patient on a reproducible voxel sample.
* Stability (adjusted Rand index): does refitting give the same assignment for the same voxels?
* Availability: are the requested habitats actually present in each patient?
* Fragmentation: is each habitat one coherent region or scattered into many small pieces?

None of these say whether habitats help diagnosis; that is measured separately by the diagnostic benchmark.
See docs/evaluation_metrics.md for plain-language definitions.
"""

from __future__ import annotations

import itertools
import zlib
from collections.abc import Sequence

import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import adjusted_rand_score

from habitat_analysis.data_models import AssignmentSet, SplitResult


def _sample_rows(n_rows: int, max_samples: int | None, seed: int, sample_key: str) -> np.ndarray:
    if max_samples is None or n_rows <= max_samples:
        return np.arange(n_rows)
    rng = np.random.default_rng([seed, zlib.crc32(sample_key.encode())])
    return np.sort(rng.choice(n_rows, size=max_samples, replace=False))


def separation_metrics(
    labels: np.ndarray,
    features: np.ndarray,
    max_samples: int | None = 2000,
    seed: int = 0,
    sample_key: str = "",
    device: str | torch.device = "cpu",
    chunk_size: int = 4096,
) -> dict:
    """Calinski-Harabasz, silhouette and Davies-Bouldin on one seeded sample of (label, feature) rows.

    ``labels`` (n,) and ``features`` (n, F) describe the same voxels in the same order (labels 0 are not
    allowed: pass only voxels inside the analysed mask). ``max_samples=None`` uses every row; the pairwise
    silhouette work then grows with n^2 (chunking bounds memory, not work).
    """
    rows = _sample_rows(len(labels), max_samples, seed, sample_key)
    result = {"n_samples_used": int(rows.size), "n_labels_present": 0, "calinski_harabasz": np.nan,
              "silhouette": np.nan, "davies_bouldin": np.nan, "undefined_reason": ""}
    present, encoded = np.unique(labels[rows], return_inverse=True)
    n, n_labels = rows.size, present.size
    result["n_labels_present"] = int(n_labels)
    if n_labels < 2:
        result["undefined_reason"] = "fewer than 2 habitats present in the sample"
        return result
    if n_labels > n - 1:
        result["undefined_reason"] = "more habitats than samples - 1"
        return result

    device = torch.device(device)
    x = torch.from_numpy(np.asarray(features[rows], dtype=np.float32)).to(device)
    x = x - x.mean(0)  # centering keeps float32 distances precise at ADC magnitudes (~1000)
    label = torch.from_numpy(encoded).to(device)
    one_hot = torch.nn.functional.one_hot(label, n_labels).float()
    counts = one_hot.sum(0)
    centroids = (one_hot.T @ x) / counts.unsqueeze(1)

    between = (counts * ((centroids - x.mean(0)) ** 2).sum(1)).sum()
    within = ((x - centroids[label]) ** 2).sum()
    result["calinski_harabasz"] = 1.0 if within == 0 else float(between * (n - n_labels) / (within * (n_labels - 1)))

    scatter = (one_hot.T @ torch.linalg.norm(x - centroids[label], dim=1)) / counts
    centroid_distance = torch.cdist(centroids, centroids, compute_mode="donot_use_mm_for_euclid_dist")
    if torch.allclose(scatter, torch.zeros_like(scatter)) or torch.allclose(centroid_distance, torch.zeros_like(centroid_distance)):
        result["davies_bouldin"] = 0.0
    else:
        centroid_distance = centroid_distance.masked_fill(centroid_distance == 0, torch.inf)
        ratio = (scatter.unsqueeze(0) + scatter.unsqueeze(1)) / centroid_distance
        result["davies_bouldin"] = float(ratio.max(1).values.mean())

    distance_sums = torch.empty((n, n_labels), device=device)
    for start in range(0, n, chunk_size):
        block = torch.cdist(x[start:start + chunk_size], x, compute_mode="donot_use_mm_for_euclid_dist")
        distance_sums[start:start + chunk_size] = block @ one_hot
    own_size = counts[label]
    a = distance_sums.gather(1, label.unsqueeze(1)).squeeze(1) / (own_size - 1).clamp(min=1)
    mean_to_others = (distance_sums / counts).scatter(1, label.unsqueeze(1), torch.inf)
    b = mean_to_others.min(1).values
    silhouette = torch.nan_to_num((b - a) / torch.maximum(a, b))
    silhouette = torch.where(own_size > 1, silhouette, torch.zeros_like(silhouette))  # singleton convention
    result["silhouette"] = float(silhouette.mean())
    return result


def adjusted_rand_stability(assignment_sets: Sequence[AssignmentSet]) -> dict:
    """Pairwise adjusted Rand index between fits, after verifying they label the identical voxels.

    ARI is 1 for identical partitions (regardless of label names) and about 0 for chance-level agreement.
    """
    if not assignment_sets:
        return {"ari_mean": np.nan, "ari_min": np.nan, "n_valid_refit_pairs": 0}
    reference = assignment_sets[0]
    for other in assignment_sets[1:]:
        if other.patient_id != reference.patient_id:
            raise ValueError(f"Assignments from different patients: {reference.patient_id} vs {other.patient_id}")
        if not np.array_equal(other.voxel_indices, reference.voxel_indices):
            raise ValueError(f"{reference.patient_id}: assignments do not cover the identical reference voxels")
    for assignment in assignment_sets:
        if assignment.labels.shape != assignment.voxel_indices.shape:
            raise ValueError(f"{assignment.patient_id}: one label per reference voxel is required")
    scores = [adjusted_rand_score(p.labels, q.labels) for p, q in itertools.combinations(assignment_sets, 2)]
    if not scores:
        return {"ari_mean": np.nan, "ari_min": np.nan, "n_valid_refit_pairs": 0}
    return {"ari_mean": float(np.mean(scores)), "ari_min": float(np.min(scores)), "n_valid_refit_pairs": len(scores)}


def habitat_fragmentation(habitat_labels: np.ndarray, n_habitats: int) -> dict:
    """How scattered each habitat is in one patient, averaged over the habitats that are present.

    A piece is a 3D connected component of one habitat's voxels (voxels touching by a face). Returns:
    * mean_pieces_per_habitat: 1 = every habitat is one solid region; large = speckled, salt-and-pepper habitats.
    * largest_piece_share: share of each habitat's voxels lying in its largest piece (1 = one region, near 0 =
      many pieces of similar size).
    Voxels without usable ADC (label 0) separate pieces, so missing-data holes also count as gaps.
    """
    pieces, largest_shares = [], []
    for habitat in range(1, n_habitats + 1):
        components, n_components = ndimage.label(habitat_labels == habitat)
        if n_components == 0:
            continue  # empty habitat: counted by habitat_availability, not here
        sizes = np.bincount(components.ravel())[1:]
        pieces.append(n_components)
        largest_shares.append(sizes.max() / sizes.sum())
    if not pieces:
        return {"mean_pieces_per_habitat": np.nan, "largest_piece_share": np.nan}
    return {"mean_pieces_per_habitat": float(np.mean(pieces)), "largest_piece_share": float(np.mean(largest_shares))}


def habitat_availability(
    results: Sequence[SplitResult], n_habitats: int, tiny_fraction: float = 0.01, tiny_min_voxels: int = 10
) -> dict:
    """How often requested habitats are missing (empty) or nearly missing (tiny), over successful transforms.

    empty_habitat_rate = zero-count habitats / (successful transforms * K).
    A habitat is tiny when it is non-empty but below max(tiny_fraction * patient voxels, tiny_min_voxels).
    """
    successes = [r for r in results if r.succeeded]
    failures: dict[str, int] = {}
    for r in results:
        if not r.succeeded:
            failures[str(r.status)] = failures.get(str(r.status), 0) + 1
    n_empty = n_tiny = n_patients_with_empty = 0
    for r in successes:
        counts = np.array([r.habitat_voxel_counts[k] for k in range(1, n_habitats + 1)])
        tiny_limit = max(tiny_fraction * counts.sum(), tiny_min_voxels)
        n_empty += int((counts == 0).sum())
        n_tiny += int(((counts > 0) & (counts < tiny_limit)).sum())
        n_patients_with_empty += int((counts == 0).any())
    n_requested = len(successes) * n_habitats
    return {
        "n_transforms": len(results),
        "n_successful_transforms": len(successes),
        "n_failed_transforms": len(results) - len(successes),
        "failed_transforms_by_status": failures,
        "n_requested_habitats": n_requested,
        "n_empty_habitats": n_empty,
        "empty_habitat_rate": n_empty / n_requested if n_requested else np.nan,
        "pct_patients_with_empty_habitat": 100 * n_patients_with_empty / len(successes) if successes else np.nan,
        "n_tiny_habitats": n_tiny,
        "tiny_habitat_rate": n_tiny / n_requested if n_requested else np.nan,
    }
