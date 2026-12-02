"""Which source ADC voxels are real measurements.

An ADC map is fitted voxel by voxel from several diffusion-weighted images. Where that fit fails, scanners and
post-processing write placeholder values (0, -1, or large negative numbers). These are missing measurements, not
tissue properties. Resampling (resampling.py) gives them zero weight, so they never enter an interpolated value.
"""

from __future__ import annotations

import numpy as np


def source_validity_mask(adc_zyx: np.ndarray, provided_valid_mask_zyx: np.ndarray | None = None) -> np.ndarray:
    """Default rule: a source ADC voxel is valid when it is finite and strictly positive.

    A validity mask supplied with the cleaned data is combined with this rule (both must hold).
    """
    valid = np.isfinite(adc_zyx) & (adc_zyx > 0)
    if provided_valid_mask_zyx is not None:
        valid &= provided_valid_mask_zyx.astype(bool)
    return valid
