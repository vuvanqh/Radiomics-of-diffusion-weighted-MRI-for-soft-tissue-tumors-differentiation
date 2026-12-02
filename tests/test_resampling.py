import numpy as np
import SimpleITK as sitk

from habitat_analysis.data_models import ResamplingSettings
from habitat_analysis.preprocessing.resampling import resample_patient


def image(array_zyx, spacing_xyz, direction=None, origin=(0.0, 0.0, 0.0)):
    result = sitk.GetImageFromArray(array_zyx)
    result.SetSpacing(spacing_xyz)
    result.SetOrigin(origin)
    if direction is not None:
        result.SetDirection(direction)
    return result


def physical_centroid(mask_image):
    indices = np.argwhere(sitk.GetArrayFromImage(mask_image) > 0)[:, ::-1]
    points = [mask_image.TransformContinuousIndexToPhysicalPoint(i.astype(float).tolist()) for i in indices]
    return np.mean(points, axis=0)


def settings(min_valid_weight=0.5):
    return ResamplingSettings(target_spacing_xyz_mm=(1.5, 1.5, 6.0), min_valid_interpolation_weight=min_valid_weight)


def test_oblique_grid_keeps_tumor_position_volume_and_binary_mask():
    angle = np.deg2rad(20)
    direction = (np.cos(angle), -np.sin(angle), 0, np.sin(angle), np.cos(angle), 0, 0, 0, 1)
    z, y, x = np.indices((20, 60, 60))
    tumor = ((x - 30) ** 2 + ((y - 28) * 1.2) ** 2 + ((z - 10) * 4.0) ** 2) < 18**2
    adc = np.full(tumor.shape, 1200.0, np.float32)
    source_mask = image(tumor.astype(np.uint8), (1.1, 1.1, 4.0), direction, (-30.0, 12.0, 5.0))
    out = resample_patient(image(adc, (1.1, 1.1, 4.0), direction, (-30.0, 12.0, 5.0)), source_mask, settings())

    assert out.tumor_mask.GetDirection() == source_mask.GetDirection()
    assert set(np.unique(sitk.GetArrayFromImage(out.tumor_mask))) <= {0, 1}
    shift = np.linalg.norm(physical_centroid(out.tumor_mask) - physical_centroid(source_mask))
    assert shift < 1.5, f"tumor moved by {shift:.2f} mm"
    assert abs(out.resampling_report["tumor_volume_ml_output"] / out.resampling_report["tumor_volume_ml_source"] - 1) < 0.1
    valid = sitk.GetArrayFromImage(out.valid_adc_mask).astype(bool)
    assert not np.any(valid & ~sitk.GetArrayFromImage(out.tumor_mask).astype(bool))
    for a, b in [(out.adc, out.tumor_mask), (out.adc, out.valid_adc_mask)]:
        assert a.GetSize() == b.GetSize() and a.GetOrigin() == b.GetOrigin() and a.GetSpacing() == b.GetSpacing()


def constant_with_missing_blocks():
    adc = np.full((16, 60, 60), 1000.0, np.float32)
    adc[6:9, 22:30, 22:30] = 0.0
    adc[6:9, 32:40, 32:40] = -1.0
    tumor = np.zeros(adc.shape, np.uint8)
    tumor[2:14, 10:50, 10:50] = 1
    return adc, tumor


def test_constant_image_keeps_exact_values_with_policy():
    adc, tumor = constant_with_missing_blocks()
    out = resample_patient(image(adc, (1.2, 1.2, 5.0)), image(tumor, (1.2, 1.2, 5.0)), settings())
    kept = sitk.GetArrayFromImage(out.adc)[sitk.GetArrayFromImage(out.valid_adc_mask).astype(bool)]
    assert np.allclose(kept, 1000.0, atol=1e-2)
    assert out.resampling_report["n_missing_adc_in_tumor_source"] == 2 * 3 * 8 * 8


def test_constant_image_shows_bias_without_policy():
    """Sensitivity check: plain linear plus a nearest-neighbor validity test lets placeholders bias kept voxels."""
    adc, tumor = constant_with_missing_blocks()
    out = resample_patient(image(adc, (1.2, 1.2, 5.0)), image(tumor, (1.2, 1.2, 5.0)), settings())
    raw = sitk.Resample(image(adc, (1.2, 1.2, 5.0)), out.adc, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    nn_valid = sitk.Resample(image((adc > 0).astype(np.uint8), (1.2, 1.2, 5.0)), out.adc, sitk.Transform(),
                             sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    raw_values = sitk.GetArrayFromImage(raw)
    keep = (sitk.GetArrayFromImage(out.tumor_mask) > 0) & (sitk.GetArrayFromImage(nn_valid) > 0) & (raw_values > 0)
    assert np.abs(raw_values[keep] - 1000).max() > 100


def gradient_boundary_image(spacing=(1.2, 1.2, 5.0), shape=(16, 60, 60)):
    z, y, x = np.indices(shape).astype(float)
    xm, ym = x * spacing[0], y * spacing[1]
    adc = 800 + 8 * xm + 500 * (ym > 36) + 150 * np.sin(xm / 6.0)  # gradient + tissue boundary + texture
    tumor = ((x - 30) ** 2 + (y - 30) ** 2 < 22**2) & (z >= 2) & (z <= 13)
    return adc.astype(np.float32), tumor.astype(np.uint8)


def test_nonconstant_image_error_against_complete_resampling():
    """Hide a block, apply the policy, compare kept voxels to resampling the complete image."""
    spacing = (1.2, 1.2, 5.0)
    adc, tumor = gradient_boundary_image(spacing)
    holed = adc.copy()
    holed[6:9, 22:34, 22:34] = 0.0
    errors, coverages = {}, {}
    thresholds = (0.01, 0.25, 0.5, 0.75, 1.0)
    for weight in thresholds:
        truth = resample_patient(image(adc, spacing), image(tumor, spacing), settings(weight))
        got = resample_patient(image(holed, spacing), image(tumor, spacing), settings(weight))
        kept = sitk.GetArrayFromImage(got.valid_adc_mask).astype(bool)
        errors[weight] = np.abs(sitk.GetArrayFromImage(got.adc) - sitk.GetArrayFromImage(truth.adc))[kept].max()
        coverages[weight] = got.resampling_report["usable_coverage"]
    # Voxels next to the hole are averaged from fewer neighbors, so they deviate slightly from the complete image;
    # the default threshold (0.5) keeps that under 0.2% of a typical ADC of ~1000, and stricter thresholds trade
    # coverage for accuracy.
    assert errors[0.5] < 2.0, errors
    assert all(errors[a] >= errors[b] for a, b in zip(thresholds, thresholds[1:])), errors
    assert all(coverages[a] >= coverages[b] for a, b in zip(thresholds, thresholds[1:])), coverages
    assert coverages[0.01] > coverages[1.0], coverages


def test_no_values_outside_the_measured_range_next_to_a_clipped_region():
    """Linear averaging cannot overshoot: no value below the lowest or above the highest measurement (e.g. 4095)."""
    adc = np.full((10, 40, 40), 500.0, np.float32)
    adc[:, :, 20:] = 4095.0  # clipped fluid next to dense tissue: a sharp edge where a cubic spline would ring
    adc[4:6, 10:14, 10:14] = -1.0
    tumor = np.zeros(adc.shape, np.uint8)
    tumor[1:9, 5:35, 5:35] = 1
    out = resample_patient(image(adc, (1.1, 1.1, 4.0)), image(tumor, (1.1, 1.1, 4.0)), settings())
    kept = sitk.GetArrayFromImage(out.adc)[sitk.GetArrayFromImage(out.valid_adc_mask).astype(bool)]
    assert kept.min() >= 500.0 - 1e-3 and kept.max() <= 4095.0 + 1e-3
    assert out.resampling_report["n_output_values_outside_source_range"] == 0


def test_single_slice_scan_is_resampled_in_plane_only():
    adc = np.full((1, 40, 40), 900.0, np.float32)
    tumor = np.zeros(adc.shape, np.uint8)
    tumor[0, 10:30, 12:28] = 1
    out = resample_patient(image(adc, (0.7, 0.7, 4.0)), image(tumor, (0.7, 0.7, 4.0)), settings())
    assert out.adc.GetSize()[2] == 1 and out.adc.GetSpacing()[2] == 4.0
    assert "single_slice_scan" in out.resampling_report["quality_flags"]
    kept = sitk.GetArrayFromImage(out.adc)[sitk.GetArrayFromImage(out.valid_adc_mask).astype(bool)]
    assert kept.size > 0 and np.allclose(kept, 900.0, atol=1e-2)
