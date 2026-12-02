"""Resample one patient's ADC map and tumor mask onto a common physical voxel spacing.

ADC is a continuous measurement, so it is interpolated linearly, using only valid source voxels
(mask-normalized linear interpolation, see resample_patient). A weighted average of real measurements cannot
overshoot them, so no value below 0 or above the source range is invented. The tumor mask is a category
(inside / outside), so it is resampled with nearest neighbor, which never invents in-between values.
The output grid keeps the scan's own orientation (no rotation) and covers the tumor plus a margin.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from habitat_analysis.data_models import ResampledPatient, ResamplingSettings
from habitat_analysis.preprocessing.missing_adc import source_validity_mask


def output_grid_for_tumor(
    reference: sitk.Image,
    tumor_mask_zyx: np.ndarray,
    target_spacing_xyz_mm: tuple[float, float, float],
    crop_margin_mm: float,
) -> sitk.Image:
    """Empty image whose geometry covers the tumor bounding box plus a margin, at the target spacing.

    The box is computed in the scan's own axes (its direction matrix is kept), so oblique scans are not rotated.
    Single-slice scans keep their native slice: only the in-plane spacing changes.
    """
    if not tumor_mask_zyx.any():
        raise ValueError("Tumor mask is empty")
    index_xyz = np.argwhere(tumor_mask_zyx)[:, ::-1]
    spacing = np.array(reference.GetSpacing(), dtype=float)
    size = np.array(reference.GetSize(), dtype=float)
    target = np.array(target_spacing_xyz_mm, dtype=float)
    single_slice = reference.GetSize()[2] == 1

    # Offsets in mm along each scan axis, measured from the center of source voxel 0.
    lower_mm = np.maximum((index_xyz.min(0) - 0.5) * spacing - crop_margin_mm, -0.5 * spacing)
    upper_mm = np.minimum((index_xyz.max(0) + 0.5) * spacing + crop_margin_mm, (size - 0.5) * spacing)
    if single_slice:
        target[2] = spacing[2]
    extent_mm = upper_mm - lower_mm
    n_voxels = np.maximum(1, np.ceil(extent_mm / target - 1e-6)).astype(int)
    first_center_mm = lower_mm + (extent_mm - n_voxels * target) / 2 + target / 2
    if single_slice:
        n_voxels[2], first_center_mm[2] = 1, 0.0

    direction = np.array(reference.GetDirection()).reshape(3, 3)
    grid = sitk.Image([int(n) for n in n_voxels], sitk.sitkUInt8)
    grid.SetSpacing(tuple(target))
    grid.SetDirection(reference.GetDirection())
    grid.SetOrigin(tuple(np.array(reference.GetOrigin()) + direction @ first_center_mm))
    return grid


def _image_like(array_zyx: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(array_zyx)
    image.CopyInformation(reference)
    return image


def _replicate_single_slice(image: sitk.Image) -> sitk.Image:
    """Stack a one-slice image three times so 3D interpolation reduces to in-plane interpolation."""
    array = np.repeat(sitk.GetArrayFromImage(image), 3, axis=0)
    replicated = sitk.GetImageFromArray(array)
    replicated.SetSpacing(image.GetSpacing())
    replicated.SetDirection(image.GetDirection())
    direction = np.array(image.GetDirection()).reshape(3, 3)
    replicated.SetOrigin(tuple(np.array(image.GetOrigin()) - direction[:, 2] * image.GetSpacing()[2]))
    return replicated


def _resample(image: sitk.Image, grid: sitk.Image, interpolator: int, default: float, pixel_type: int) -> sitk.Image:
    return sitk.Resample(image, grid, sitk.Transform(), interpolator, default, pixel_type)


def resample_patient(
    adc_image: sitk.Image,
    tumor_mask_image: sitk.Image,
    settings: ResamplingSettings,
    provided_valid_mask_zyx: np.ndarray | None = None,
) -> ResampledPatient:
    """Resample ADC by mask-normalized linear interpolation and the tumor mask by nearest neighbor.

    Mask-normalized linear: interpolate (ADC x validity) and (validity) with the same linear weights and divide.
    The result is the weighted average of the valid source voxels around each output point; missing values
    (0, -1, negatives) get zero weight instead of being averaged in. The interpolated validity is the share of
    interpolation weight that came from real measurements. Output voxels below
    ``settings.min_valid_interpolation_weight`` are marked unusable because their value rests on too few
    neighbors. Points outside the source image get zero weight.
    """
    adc_zyx = sitk.GetArrayFromImage(adc_image).astype(np.float64)
    tumor_zyx = sitk.GetArrayFromImage(tumor_mask_image) > 0
    single_slice = adc_image.GetSize()[2] == 1

    source_valid = source_validity_mask(adc_zyx, provided_valid_mask_zyx)
    sources = {
        "weighted_adc": _image_like(np.where(source_valid, adc_zyx, 0.0).astype(np.float32), adc_image),
        "valid_weight": _image_like(source_valid.astype(np.float32), adc_image),
        "tumor": _image_like(tumor_zyx.astype(np.uint8), adc_image),
    }
    if single_slice:
        sources = {name: _replicate_single_slice(image) for name, image in sources.items()}

    grid = output_grid_for_tumor(adc_image, tumor_zyx, settings.target_spacing_xyz_mm, settings.crop_margin_mm)
    weighted_sum = sitk.GetArrayFromImage(_resample(sources["weighted_adc"], grid, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    valid_weight = sitk.GetArrayFromImage(_resample(sources["valid_weight"], grid, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    tumor_out = _resample(sources["tumor"], grid, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

    has_weight = valid_weight > 0
    adc_out_zyx = np.zeros_like(weighted_sum)
    adc_out_zyx[has_weight] = weighted_sum[has_weight] / valid_weight[has_weight]
    tumor_out_zyx = sitk.GetArrayFromImage(tumor_out).astype(bool)
    # 1e-6 absorbs float32 rounding so a threshold of 1.0 still accepts fully valid neighborhoods.
    valid_out_zyx = tumor_out_zyx & (valid_weight >= settings.min_valid_interpolation_weight - 1e-6)

    adc_out = _image_like(adc_out_zyx.astype(np.float32), grid)
    report = _resampling_report(
        adc_image, adc_zyx, tumor_zyx, source_valid, grid, adc_out_zyx, tumor_out_zyx, valid_out_zyx, settings,
    )
    return ResampledPatient(
        adc=adc_out,
        tumor_mask=tumor_out,
        valid_adc_mask=_image_like(valid_out_zyx.astype(np.uint8), adc_out),
        resampling_report=report,
    )


def _resampling_report(
    source_image, source_adc, source_tumor, source_valid, grid, adc_out, tumor_out, valid_out,
    settings: ResamplingSettings,
) -> dict:
    source_voxel_ml = float(np.prod(source_image.GetSpacing())) / 1000
    output_voxel_ml = float(np.prod(grid.GetSpacing())) / 1000
    tumor_source_values = source_adc[source_tumor]
    valid_tumor_source_values = source_adc[source_tumor & source_valid]
    output_values = adc_out[valid_out]
    n_tumor_out = int(tumor_out.sum())
    n_valid_out = int(valid_out.sum())
    usable_coverage = n_valid_out / n_tumor_out if n_tumor_out else 0.0
    source_range = (
        (float(valid_tumor_source_values.min()), float(valid_tumor_source_values.max()))
        if valid_tumor_source_values.size
        else (np.nan, np.nan)
    )
    n_saturated = int((tumor_source_values >= settings.saturation_value).sum())

    def percentile(values: np.ndarray, q: float) -> float:
        return float(np.percentile(values, q)) if values.size else np.nan

    flags = []
    if source_image.GetSize()[2] == 1:
        flags.append("single_slice_scan")
    if usable_coverage < settings.low_usable_coverage_threshold:
        flags.append("low_usable_coverage")
    if n_valid_out < settings.min_valid_voxels:
        flags.append("few_valid_voxels")
    if n_saturated:
        flags.append("saturated_adc")
    if source_tumor[[0, -1]].any() or source_tumor[:, [0, -1]].any() or source_tumor[:, :, [0, -1]].any():
        flags.append("tumor_touches_image_edge")
    n_components = int(ndimage.label(source_tumor)[1])
    if n_components > 1:
        flags.append("multi_component_tumor")

    return {
        "source_size_xyz": list(source_image.GetSize()),
        "source_spacing_xyz_mm": [round(s, 6) for s in source_image.GetSpacing()],
        "source_origin_xyz_mm": [round(o, 4) for o in source_image.GetOrigin()],
        "output_size_xyz": list(grid.GetSize()),
        "output_spacing_xyz_mm": [round(s, 6) for s in grid.GetSpacing()],
        "output_origin_xyz_mm": [round(o, 4) for o in grid.GetOrigin()],
        "direction": [round(d, 6) for d in source_image.GetDirection()],
        "n_tumor_components": n_components,
        "n_tumor_voxels_source": int(source_tumor.sum()),
        "n_tumor_voxels_output": n_tumor_out,
        "tumor_volume_ml_source": float(source_tumor.sum()) * source_voxel_ml,
        "tumor_volume_ml_output": n_tumor_out * output_voxel_ml,
        "n_missing_adc_in_tumor_source": int((source_tumor & ~source_valid).sum()),
        "missing_adc_fraction_in_tumor_source": float((source_tumor & ~source_valid).sum() / max(source_tumor.sum(), 1)),
        "n_tumor_voxels_excluded_output": n_tumor_out - n_valid_out,
        "n_valid_adc_voxels_output": n_valid_out,
        "usable_coverage": usable_coverage,
        "n_saturated_in_tumor_source": n_saturated,
        "source_valid_adc_min": source_range[0],
        "source_valid_adc_max": source_range[1],
        # 0.01 ADC units of slack: float32 division rounding, not overshoot.
        "n_output_values_outside_source_range": int(
            ((output_values < source_range[0] - 0.01) | (output_values > source_range[1] + 0.01)).sum()
        ) if output_values.size else 0,
        "adc_p01_output": percentile(output_values, 1),
        "adc_median_output": percentile(output_values, 50),
        "adc_p99_output": percentile(output_values, 99),
        "quality_flags": ";".join(flags),
    }
