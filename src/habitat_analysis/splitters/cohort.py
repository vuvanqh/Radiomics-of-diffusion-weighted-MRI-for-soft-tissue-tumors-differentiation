"""Cohort splitters: one model learned from the training patients, then applied unchanged to every patient.

Because the model is shared, habitat k means the same absolute ADC range in every patient. That lets us ask how
much of each tumor falls into comparable ADC groups. It also means a held-out patient can legitimately have no
voxels in some habitat (e.g. a tumor with uniformly low ADC has no high-ADC habitat).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Self

import numpy as np
import torch

from habitat_analysis.data_models import PatientCase, SplitResult, SplitStatus
from habitat_analysis.splitters.base import (
    DegenerateFitError,
    HabitatSplitter,
    failed_split_result,
    labels_volume_from_valid_voxels,
    split_result_from_labels,
)
from habitat_analysis.clustering.thresholding import assign_by_thresholds, fit_multiotsu_thresholds
from habitat_analysis.clustering.torch_clustering import (
    fit_gaussian_mixture,
    fit_kmeans,
    predict_gaussian_mixture,
    predict_kmeans,
    to_ordered_habitats,
)
from habitat_analysis.voxels import adc_features, sample_cohort_voxels


class CohortSplitter(HabitatSplitter):
    def __init__(
        self,
        n_habitats: int,
        voxels_per_patient: int = 2000,
        seed: int = 42,
        min_valid_voxels: int = 50,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(n_habitats, min_valid_voxels)
        self.voxels_per_patient = voxels_per_patient
        self.seed = seed
        self.device = torch.device(device)
        self.fitted_parameters: dict | None = None
        self.fit_failure: tuple[SplitStatus, str] | None = None
        self.training_summary: dict = {}

    def fit(self, training_cases: Sequence[PatientCase]) -> Self:
        usable = [c for c in training_cases if c.n_valid_voxels >= self.min_valid_voxels]
        features, _ = sample_cohort_voxels(usable, self.voxels_per_patient, self.seed)
        self.training_summary = {
            "n_training_patients": len(training_cases),
            "n_training_patients_used": len(usable),
            "n_training_samples": int(len(features)),
        }
        self.fit_failure = None
        try:
            self.fitted_parameters = self._fit_model(features)
        except DegenerateFitError as error:
            self.fitted_parameters, self.fit_failure = None, (SplitStatus.FAILED_DEGENERATE, str(error))
        if self.fitted_parameters is not None and not self.fitted_parameters.get("converged", True):
            self.fit_failure = (SplitStatus.FAILED_NOT_CONVERGED, "cohort model did not converge")
        return self

    def transform(self, case: PatientCase) -> SplitResult:
        if self.fitted_parameters is None and self.fit_failure is None:
            raise RuntimeError("Call fit() before transform()")
        if self.fit_failure is not None:
            status, reason = self.fit_failure
            return failed_split_result(case, self.method_id, self.n_habitats, status, f"cohort fit: {reason}")
        if (failure := self._too_few_voxels(case)) is not None:
            return failure
        labels = self._assign(adc_features(case))
        return split_result_from_labels(
            case, self.method_id, self.n_habitats, labels_volume_from_valid_voxels(case, labels)
        )

    def get_params(self) -> dict:
        return super().get_params() | {"voxels_per_patient": self.voxels_per_patient, "seed": self.seed}

    @abstractmethod
    def _fit_model(self, features: np.ndarray) -> dict: ...

    @abstractmethod
    def _assign(self, features: np.ndarray) -> np.ndarray: ...

    def _require_distinct_values(self, features: np.ndarray) -> None:
        if np.unique(features[:, 0]).size < self.n_habitats:
            raise DegenerateFitError(f"fewer than {self.n_habitats} distinct ADC values in the training sample")

    def _tensor(self, features: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))[None].to(self.device)


class CohortGMMSplitter(CohortSplitter):
    """One Gaussian mixture over pooled training ADC; each voxel goes to its most probable component."""

    method_id = "cohort_gmm"

    def __init__(self, n_habitats: int, n_init: int = 5, max_iter: int = 500, tol: float = 1e-4,
                 reg_covar: float = 1e-3, **kwargs) -> None:
        super().__init__(n_habitats, **kwargs)
        self.n_init, self.max_iter, self.tol, self.reg_covar = n_init, max_iter, tol, reg_covar

    def _fit_model(self, features: np.ndarray) -> dict:
        self._require_distinct_values(features)
        x = self._tensor(features)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
        fit = fit_gaussian_mixture(x, mask, self.n_habitats, self.n_init, self.max_iter, self.tol,
                                   self.reg_covar, self.seed, label=f"{self.method_id} K={self.n_habitats}")
        if bool((fit.weights * fit.n_samples.unsqueeze(-1) < 1).any()):
            raise DegenerateFitError("a mixture component holds less than one sample")
        self._fit = fit
        order = torch.argsort(fit.means[0, :, 0]).cpu().numpy()
        return {
            "means": fit.means[0, order, 0].cpu().tolist(),
            "standard_deviations": fit.variances[0, order, 0].sqrt().cpu().tolist(),
            "weights": fit.weights[0, order].cpu().tolist(),
            "log_likelihood": float(fit.log_likelihood[0]),
            "bic": float(fit.bic()[0]),
            "n_samples": int(fit.n_samples[0]),
            "converged": bool(fit.converged[0]),
            "n_iterations": int(fit.n_iterations[0]),
        }

    def _assign(self, features: np.ndarray) -> np.ndarray:
        components = predict_gaussian_mixture(self._tensor(features), self._fit)
        return to_ordered_habitats(components, self._fit.means[..., 0])[0].cpu().numpy()

    def get_params(self) -> dict:
        return super().get_params() | {"n_init": self.n_init, "max_iter": self.max_iter, "tol": self.tol,
                                       "reg_covar": self.reg_covar, "covariance_type": "diag"}


class CohortKMeansSplitter(CohortSplitter):
    """K ADC centers learned from pooled training voxels; each voxel goes to its nearest center."""

    method_id = "cohort_kmeans"

    def __init__(self, n_habitats: int, n_init: int = 10, max_iter: int = 300, **kwargs) -> None:
        super().__init__(n_habitats, **kwargs)
        self.n_init, self.max_iter = n_init, max_iter

    def _fit_model(self, features: np.ndarray) -> dict:
        self._require_distinct_values(features)
        x = self._tensor(features)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
        fit = fit_kmeans(x, mask, self.n_habitats, self.n_init, self.max_iter, seed=self.seed,
                         label=f"{self.method_id} K={self.n_habitats}")
        if bool((fit.cluster_sizes == 0).any()):
            raise DegenerateFitError("a K-means cluster is empty")
        self._centers = fit.centers
        order = torch.argsort(fit.centers[0, :, 0]).cpu().numpy()
        return {
            "centers": fit.centers[0, order, 0].cpu().tolist(),
            "cluster_sizes": fit.cluster_sizes[0, order].cpu().tolist(),
            "inertia": float(fit.inertia[0]),
            "converged": bool(fit.converged[0]),
            "n_iterations": int(fit.n_iterations[0]),
        }

    def _assign(self, features: np.ndarray) -> np.ndarray:
        components = predict_kmeans(self._tensor(features), self._centers)
        return to_ordered_habitats(components, self._centers[..., 0])[0].cpu().numpy()

    def get_params(self) -> dict:
        return super().get_params() | {"n_init": self.n_init, "max_iter": self.max_iter}


class CohortMultiOtsuSplitter(CohortSplitter):
    """K-1 ADC thresholds from the training histogram; fixed intervals applied to every patient."""

    method_id = "cohort_multiotsu"

    def __init__(self, n_habitats: int, n_bins: int = 256, lower_percentile: float = 0.5,
                 upper_percentile: float = 99.5, **kwargs) -> None:
        super().__init__(n_habitats, **kwargs)
        self.n_bins, self.lower_percentile, self.upper_percentile = n_bins, lower_percentile, upper_percentile

    def _fit_model(self, features: np.ndarray) -> dict:
        try:
            fit = fit_multiotsu_thresholds(features[:, 0], self.n_habitats, self.n_bins,
                                           self.lower_percentile, self.upper_percentile)
        except ValueError as error:
            raise DegenerateFitError(str(error)) from error
        self._thresholds = fit.thresholds
        return {
            "thresholds": fit.thresholds.tolist(),
            "histogram_range": list(fit.histogram_range),
            "n_bins": fit.n_bins,
            "clipped_fraction": fit.clipped_fraction,
        }

    def _assign(self, features: np.ndarray) -> np.ndarray:
        return assign_by_thresholds(features[:, 0], self._thresholds)

    def get_params(self) -> dict:
        return super().get_params() | {"n_bins": self.n_bins, "lower_percentile": self.lower_percentile,
                                       "upper_percentile": self.upper_percentile}
