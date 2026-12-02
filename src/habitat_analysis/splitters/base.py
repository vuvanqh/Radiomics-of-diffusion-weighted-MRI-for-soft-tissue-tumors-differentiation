"""The shared habitat-splitter interface.

A splitter turns one patient's tumor into K habitats. Every method, including ones added later, implements:

* ``fit(training_cases)``: learn shared parameters from training patients (a no-op for per-tumor and geometric
  methods, which need nothing from other patients).
* ``transform(case)``: return a ``SplitResult`` with a label volume on the patient's grid: 0 outside the
  valid-ADC mask, 1..K inside.

A *failed* transform (status other than SUCCESS) has no label volume. A *successful* transform in which a
requested habitat happens to contain no voxels is still a success; that habitat just has a zero count.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np

from habitat_analysis.data_models import PatientCase, SplitResult, SplitStatus


class DegenerateFitError(ValueError):
    """Raised by a model fit that cannot produce K distinct habitats from its input."""


def split_result_from_labels(
    case: PatientCase, method_id: str, n_habitats: int, habitat_labels: np.ndarray, metadata: dict | None = None
) -> SplitResult:
    """Wrap a finished label volume, enforcing the label contract and counting every requested habitat."""
    labels = habitat_labels.astype(np.int16)
    if labels.shape != case.adc.shape:
        raise ValueError(f"{case.patient_id}: label volume shape {labels.shape} != ADC shape {case.adc.shape}")
    if np.any(labels[~case.valid_adc_mask] != 0):
        raise ValueError(f"{case.patient_id}: labels must be 0 outside the valid-ADC mask")
    inside = labels[case.valid_adc_mask]
    if np.any((inside < 1) | (inside > n_habitats)):
        raise ValueError(f"{case.patient_id}: labels inside the valid-ADC mask must be 1..{n_habitats}")
    counts = np.bincount(inside, minlength=n_habitats + 1)
    return SplitResult(
        patient_id=case.patient_id,
        method_id=method_id,
        n_habitats=n_habitats,
        status=SplitStatus.SUCCESS,
        habitat_labels=labels,
        habitat_voxel_counts={k: int(counts[k]) for k in range(1, n_habitats + 1)},
        metadata=metadata or {},
    )


def labels_volume_from_valid_voxels(case: PatientCase, valid_voxel_labels: np.ndarray) -> np.ndarray:
    """Place labels given for valid voxels (in ascending flat-index order) back into a full volume."""
    volume = np.zeros(case.adc.size, dtype=np.int16)
    volume[case.valid_voxel_flat_indices()] = valid_voxel_labels
    return volume.reshape(case.adc.shape)


def failed_split_result(
    case: PatientCase, method_id: str, n_habitats: int, status: SplitStatus, reason: str, metadata: dict | None = None
) -> SplitResult:
    return SplitResult(
        patient_id=case.patient_id,
        method_id=method_id,
        n_habitats=n_habitats,
        status=status,
        habitat_labels=None,
        habitat_voxel_counts={k: 0 for k in range(1, n_habitats + 1)},
        metadata={"failure_reason": reason, **(metadata or {})},
    )


class HabitatSplitter(ABC):
    method_id: ClassVar[str]

    def __init__(self, n_habitats: int, min_valid_voxels: int = 50) -> None:
        if n_habitats < 2:
            raise ValueError("n_habitats must be at least 2")
        self.n_habitats = n_habitats
        self.min_valid_voxels = min_valid_voxels

    def fit(self, training_cases: Sequence[PatientCase]) -> Self:
        return self

    @abstractmethod
    def transform(self, case: PatientCase) -> SplitResult: ...

    def transform_many(self, cases: Sequence[PatientCase]) -> list[SplitResult]:
        return [self.transform(case) for case in cases]

    def get_params(self) -> dict:
        return {"method_id": self.method_id, "n_habitats": self.n_habitats, "min_valid_voxels": self.min_valid_voxels}

    def _too_few_voxels(self, case: PatientCase) -> SplitResult | None:
        if case.n_valid_voxels < self.min_valid_voxels:
            return failed_split_result(
                case, self.method_id, self.n_habitats, SplitStatus.FAILED_TOO_FEW_VOXELS,
                f"{case.n_valid_voxels} valid voxels < min_valid_voxels={self.min_valid_voxels}",
            )
        return None
