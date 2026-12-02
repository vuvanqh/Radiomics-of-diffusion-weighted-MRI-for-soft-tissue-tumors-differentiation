"""What every habitat splitter returns for one patient, and the fixed voxel set used to compare refits."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class SplitStatus(StrEnum):
    SUCCESS = "success"
    FAILED_TOO_FEW_VOXELS = "failed_too_few_voxels"
    FAILED_DEGENERATE = "failed_degenerate"
    FAILED_NOT_CONVERGED = "failed_not_converged"


@dataclass
class SplitResult:
    """A failed split has no label volume; a successful split may still have habitats with zero voxels."""

    patient_id: str
    method_id: str
    n_habitats: int
    status: SplitStatus
    habitat_labels: np.ndarray | None  # int16 (z, y, x); 0 outside valid_adc_mask, 1..K inside
    habitat_voxel_counts: dict[int, int]  # keys 1..K always present
    metadata: dict = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == SplitStatus.SUCCESS


@dataclass(frozen=True)
class AssignmentSet:
    """Habitat labels of one patient's reference voxels from one fit. ``voxel_indices`` are flat grid indices."""

    patient_id: str
    voxel_indices: np.ndarray
    labels: np.ndarray

    @classmethod
    def from_result(cls, result: SplitResult, voxel_indices: np.ndarray) -> AssignmentSet:
        return cls(result.patient_id, voxel_indices, result.habitat_labels.ravel()[voxel_indices])
