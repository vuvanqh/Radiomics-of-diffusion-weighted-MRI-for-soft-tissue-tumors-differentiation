"""Parameters of fitted clustering and thresholding models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class KMeansFit:
    centers: torch.Tensor  # (B, K, F), original units
    inertia: torch.Tensor  # (B,), sum of squared distances in original units
    converged: torch.Tensor  # (B,) bool
    cluster_sizes: torch.Tensor  # (B, K) number of training samples per cluster
    n_iterations: torch.Tensor  # (B,) Lloyd iterations used by the kept restart


@dataclass
class GaussianMixtureFit:
    means: torch.Tensor  # (B, K, F), original units
    variances: torch.Tensor  # (B, K, F), original units (diagonal covariance)
    weights: torch.Tensor  # (B, K)
    log_likelihood: torch.Tensor  # (B,), total log-likelihood of the training samples, original units
    n_samples: torch.Tensor  # (B,)
    converged: torch.Tensor  # (B,) bool
    n_iterations: torch.Tensor  # (B,) EM iterations used by the kept restart

    @property
    def n_parameters(self) -> int:
        n_components, n_features = self.means.shape[1:]
        return 2 * n_components * n_features + n_components - 1

    def bic(self) -> torch.Tensor:
        """Bayesian information criterion: -2 log L + n_parameters * ln(n). Lower is better."""
        return -2 * self.log_likelihood + self.n_parameters * torch.log(self.n_samples)


@dataclass(frozen=True)
class MultiOtsuFit:
    thresholds: np.ndarray  # (K-1,), increasing, ADC units
    histogram_range: tuple[float, float]
    n_bins: int
    clipped_fraction: float  # share of training values clipped into the outer bins
