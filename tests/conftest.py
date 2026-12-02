from __future__ import annotations

import numpy as np
import pytest
import torch

from habitat_analysis.data_models import PatientCase

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")


def make_case(
    patient_id: str,
    adc: np.ndarray,
    tumor_mask: np.ndarray | None = None,
    valid_adc_mask: np.ndarray | None = None,
    spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> PatientCase:
    tumor = np.ones(adc.shape, bool) if tumor_mask is None else tumor_mask.astype(bool)
    valid = tumor.copy() if valid_adc_mask is None else (valid_adc_mask.astype(bool) & tumor)
    return PatientCase(patient_id, adc.astype(np.float32), tumor, valid, spacing_xyz)


def bimodal_case(patient_id: str, low: float, high: float, seed: int, shape=(4, 20, 20), noise=40.0) -> PatientCase:
    """Half the tumor around ``low`` ADC, half around ``high``."""
    rng = np.random.default_rng(seed)
    adc = np.where(np.arange(shape[2]) < shape[2] // 2, low, high) * np.ones(shape)
    return make_case(patient_id, adc + rng.normal(0, noise, shape))
