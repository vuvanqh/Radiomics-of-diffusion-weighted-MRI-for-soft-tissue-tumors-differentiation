"""The in-memory representation of one resampled patient that every habitat splitter consumes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk


@dataclass(frozen=True, eq=False)
class PatientCase:
    """One patient's resampled ADC volume and masks, all on the same voxel grid.

    Arrays use NumPy/SimpleITK array order (z, y, x). Spacing is stored in SimpleITK order (x, y, z);
    use ``spacing_zyx`` for any array operation such as a distance transform.
    """

    patient_id: str
    adc: np.ndarray  # float32, ADC in units of 1e-6 mm^2/s
    tumor_mask: np.ndarray  # bool, anatomical tumor (segmentation label 1)
    valid_adc_mask: np.ndarray  # bool, tumor voxels whose ADC value is usable
    spacing_xyz: tuple[float, float, float]
    reference_image: sitk.Image | None = None  # carries origin/direction for writing label maps

    def __post_init__(self) -> None:
        if self.adc.ndim != 3:
            raise ValueError(f"{self.patient_id}: ADC must be 3D (z, y, x), got shape {self.adc.shape}")
        if self.tumor_mask.shape != self.adc.shape or self.valid_adc_mask.shape != self.adc.shape:
            raise ValueError(f"{self.patient_id}: ADC and masks must share one grid")
        if np.any(self.valid_adc_mask & ~self.tumor_mask):
            raise ValueError(f"{self.patient_id}: valid_adc_mask must lie inside tumor_mask")

    @property
    def spacing_zyx(self) -> tuple[float, float, float]:
        return tuple(self.spacing_xyz[::-1])

    @property
    def is_single_slice(self) -> bool:
        return self.adc.shape[0] == 1

    @property
    def n_valid_voxels(self) -> int:
        return int(self.valid_adc_mask.sum())

    def valid_voxel_flat_indices(self) -> np.ndarray:
        """Flat (raveled) indices of all valid voxels, in ascending order."""
        return np.flatnonzero(self.valid_adc_mask)
