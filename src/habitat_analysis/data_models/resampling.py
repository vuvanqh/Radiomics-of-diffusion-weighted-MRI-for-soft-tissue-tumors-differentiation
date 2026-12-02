"""Resampling settings and one resampled patient (before it is turned into a PatientCase)."""

from __future__ import annotations

from dataclasses import dataclass

import SimpleITK as sitk


@dataclass(frozen=True)
class ResamplingSettings:
    target_spacing_xyz_mm: tuple[float, float, float] = (1.5, 1.5, 6.0)
    crop_margin_mm: float = 10.0
    min_valid_interpolation_weight: float = 0.75  # share of interpolation weight from valid voxels; docs/resampling.md
    saturation_value: float = 4095.0
    low_usable_coverage_threshold: float = 0.5
    min_valid_voxels: int = 50


@dataclass
class ResampledPatient:
    adc: sitk.Image  # float32
    tumor_mask: sitk.Image  # uint8 0/1
    valid_adc_mask: sitk.Image  # uint8 0/1
    resampling_report: dict  # before/after geometry, coverage, quality_flags (one resampled_manifest.csv row)
