"""Per-tumor Gaussian mixture: a separate model fitted inside each tumor, using only that tumor's voxels.

Habitat 1 is then "the lowest-ADC part of this tumor", which is relative: patient A's habitat 1 can have a
higher absolute ADC than patient B's habitat 3. No diagnosis labels are used. Fits are batched on the GPU:
tumors of similar size are padded into one tensor and fitted together.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch

from habitat_analysis.data_models import PatientCase, SplitResult, SplitStatus
from habitat_analysis.splitters.base import (
    HabitatSplitter,
    failed_split_result,
    labels_volume_from_valid_voxels,
    split_result_from_labels,
)
from habitat_analysis.clustering.torch_clustering import (
    fit_gaussian_mixture,
    pad_batch,
    predict_gaussian_mixture,
    to_ordered_habitats,
)
from habitat_analysis.voxels import adc_features

logger = logging.getLogger("habitat_analysis.splitters")


class PerTumorGMMSplitter(HabitatSplitter):
    method_id = "per_tumor_gmm"

    def __init__(
        self,
        n_habitats: int,
        seed: int = 42,
        n_init: int = 5,
        max_iter: int = 500,
        tol: float = 1e-4,
        reg_covar: float = 1e-3,
        min_valid_voxels: int = 50,
        device: str | torch.device = "cpu",
        max_batch_elements: int = 50_000_000,
    ) -> None:
        super().__init__(n_habitats, min_valid_voxels)
        self.seed, self.n_init, self.max_iter, self.tol, self.reg_covar = seed, n_init, max_iter, tol, reg_covar
        self.device = torch.device(device)
        self.max_batch_elements = max_batch_elements  # bounds batch_size * max_voxels * K per GPU pass

    def transform(self, case: PatientCase) -> SplitResult:
        return self.transform_many([case])[0]

    def transform_many(self, cases: Sequence[PatientCase]) -> list[SplitResult]:
        results: dict[str, SplitResult] = {}
        eligible = []
        for case in cases:
            if (failure := self._too_few_voxels(case)) is not None:
                results[case.patient_id] = failure
            elif np.unique(case.adc[case.valid_adc_mask]).size < self.n_habitats:
                results[case.patient_id] = failed_split_result(
                    case, self.method_id, self.n_habitats, SplitStatus.FAILED_DEGENERATE,
                    f"fewer than {self.n_habitats} distinct ADC values in the tumor",
                )
            else:
                eligible.append(case)
        batches = self._size_sorted_batches(eligible)
        logger.debug("%s K=%d seed=%d: %d tumors to fit in %d GPU batch(es)", self.method_id, self.n_habitats,
                     self.seed, len(eligible), len(batches))
        for index, batch in enumerate(batches, start=1):
            results.update(self._fit_batch(batch, f"{self.method_id} K={self.n_habitats} seed={self.seed} "
                                                  f"batch {index}/{len(batches)} ({len(batch)} tumors)"))
        return [results[case.patient_id] for case in cases]

    def _size_sorted_batches(self, cases: list[PatientCase]) -> list[list[PatientCase]]:
        batches, current = [], []
        for case in sorted(cases, key=lambda c: c.n_valid_voxels):
            # Sorted ascending, so the newest case is the largest and sets the padded length.
            if current and (len(current) + 1) * case.n_valid_voxels * self.n_habitats > self.max_batch_elements:
                batches.append(current)
                current = []
            current.append(case)
        return batches + ([current] if current else [])

    def _fit_batch(self, cases: list[PatientCase], label: str) -> dict[str, SplitResult]:
        features, mask = pad_batch([adc_features(c) for c in cases], self.device)
        fit = fit_gaussian_mixture(features, mask, self.n_habitats, self.n_init, self.max_iter, self.tol,
                                   self.reg_covar, self.seed, label=label)
        habitats = to_ordered_habitats(predict_gaussian_mixture(features, fit), fit.means[..., 0]).cpu().numpy()
        order = torch.argsort(fit.means[..., 0], dim=-1)
        means = torch.gather(fit.means[..., 0], 1, order).cpu().numpy()
        stds = torch.gather(fit.variances[..., 0], 1, order).sqrt().cpu().numpy()
        weights = torch.gather(fit.weights, 1, order).cpu().numpy()
        soft_counts = (fit.weights * fit.n_samples.unsqueeze(-1)).cpu().numpy()
        bic, log_likelihood = fit.bic().cpu().numpy(), fit.log_likelihood.cpu().numpy()
        converged = fit.converged.cpu().numpy()
        n_iterations = fit.n_iterations.cpu().numpy()

        results = {}
        for i, case in enumerate(cases):
            metadata = {
                "means": means[i].tolist(),
                "standard_deviations": stds[i].tolist(),
                "weights": weights[i].tolist(),
                "bic": float(bic[i]),
                "log_likelihood": float(log_likelihood[i]),
                "n_fit_voxels": case.n_valid_voxels,
                "seed": self.seed,
                "converged": bool(converged[i]),
                "n_iterations": int(n_iterations[i]),
            }
            if (soft_counts[i] < 1).any():
                results[case.patient_id] = failed_split_result(
                    case, self.method_id, self.n_habitats, SplitStatus.FAILED_DEGENERATE,
                    "a mixture component holds less than one voxel", metadata,
                )
            elif not converged[i]:
                results[case.patient_id] = failed_split_result(
                    case, self.method_id, self.n_habitats, SplitStatus.FAILED_NOT_CONVERGED,
                    f"EM did not converge in {self.max_iter} iterations", metadata,
                )
            else:
                labels = habitats[i, : case.n_valid_voxels]
                results[case.patient_id] = split_result_from_labels(
                    case, self.method_id, self.n_habitats, labels_volume_from_valid_voxels(case, labels), metadata
                )
        return results

    def get_params(self) -> dict:
        return super().get_params() | {"seed": self.seed, "n_init": self.n_init, "max_iter": self.max_iter,
                                       "tol": self.tol, "reg_covar": self.reg_covar, "covariance_type": "diag"}
