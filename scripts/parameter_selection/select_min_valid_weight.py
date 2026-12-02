"""Choose the minimum valid interpolation weight by measuring its error/coverage trade-off on real scans.

In mask-normalized linear resampling, every output voxel's value is an average of nearby valid source voxels,
and its weight is the share of the interpolation that came from valid voxels (1 = all neighbors valid). Voxels
below the threshold are marked unusable. For scans without missing ADC in the tumor, hide a block of real voxels
(set them to 0), resample, and compare kept voxels against resampling the complete scan: this is the
ground-truth comparison on real texture. For the scans with the most missing ADC, report how much of the tumor
stays usable at each threshold.

Writes outputs/parameter_selection/min_valid_weight_error.csv and outputs/parameter_selection/min_valid_weight_coverage.csv.

Usage:  uv run python scripts/parameter_selection/select_min_valid_weight.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import SimpleITK as sitk

from habitat_analysis.configuration import load_config, project_path
from habitat_analysis.data_contract import TUMOR_SEGMENTATION_LABEL, load_manifest
from habitat_analysis.data_models import ResamplingSettings
from habitat_analysis.preprocessing.resampling import resample_patient

WEIGHT_THRESHOLDS = (0.01, 0.25, 0.5, 0.75, 1.0)
N_CLEAN_SCANS = 8
HIGH_MISSING_PATIENTS = ("P045", "P004", "P073", "P005", "P084", "P107")


def read_pair(row):
    adc = sitk.ReadImage(row.adc_path, sitk.sitkFloat32)
    segmentation = sitk.ReadImage(row.mask_path)
    tumor = sitk.Cast(segmentation == TUMOR_SEGMENTATION_LABEL, sitk.sitkUInt8)
    return adc, tumor


def hide_central_block(adc: sitk.Image, tumor: sitk.Image) -> sitk.Image:
    """Zero a box around the tumor's center covering roughly a third of its extent along each axis."""
    array = sitk.GetArrayFromImage(adc)
    inside = np.argwhere(sitk.GetArrayFromImage(tumor) > 0)
    center, extent = inside.mean(0).round().astype(int), inside.max(0) - inside.min(0) + 1
    half = np.maximum(extent // 6, [0, 2, 2])
    box = tuple(slice(c - h, c + h + 1) for c, h in zip(center, half))
    holed = array.copy()
    holed[box] = 0.0
    result = sitk.GetImageFromArray(holed)
    result.CopyInformation(adc)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    config = load_config(parser.parse_args().config)
    manifest = load_manifest(project_path(config["paths"]["manifest"]))
    manifest = manifest[manifest["include_in_analysis"] == 1]
    inspection = pd.read_csv(project_path(config["paths"]["data_inspection_dir"]) / "cohort_inspection.csv")
    clean = inspection[(inspection["include_in_analysis"] == 1) & (inspection["n_missing_adc_in_tumor"] == 0)
                       & (inspection["size_z"] > 1) & (inspection["n_tumor_voxels"] > 2000)]
    clean_ids = clean.sort_values("n_tumor_voxels")["patient_id"].iloc[
        np.linspace(0, len(clean) - 1, N_CLEAN_SCANS).astype(int)].tolist()
    base = {k: v for k, v in config["resampling"].items() if k != "min_valid_interpolation_weight"}
    base["target_spacing_xyz_mm"] = tuple(base["target_spacing_xyz_mm"])

    rows = []
    for row in manifest[manifest["patient_id"].isin(clean_ids)].itertuples():
        adc, tumor = read_pair(row)
        holed = hide_central_block(adc, tumor)
        for weight in WEIGHT_THRESHOLDS:
            settings = ResamplingSettings(**base, min_valid_interpolation_weight=weight)
            truth, got = resample_patient(adc, tumor, settings), resample_patient(holed, tumor, settings)
            kept = sitk.GetArrayFromImage(got.valid_adc_mask).astype(bool)
            error = np.abs(sitk.GetArrayFromImage(got.adc) - sitk.GetArrayFromImage(truth.adc))[kept]
            rows.append({
                "patient_id": row.patient_id, "min_valid_weight": weight,
                "hidden_fraction_of_tumor": got.resampling_report["missing_adc_fraction_in_tumor_source"],
                "usable_coverage": got.resampling_report["usable_coverage"],
                "max_abs_error": float(error.max()), "p99_abs_error": float(np.percentile(error, 99)),
                "mean_abs_error": float(error.mean()),
                "median_tumor_adc": float(np.median(sitk.GetArrayFromImage(truth.adc)[kept])),
            })
    error_table = pd.DataFrame(rows)
    out_dir = project_path(config["paths"]["parameter_selection_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    error_table.to_csv(out_dir / "min_valid_weight_error.csv", index=False)

    coverage_rows = []
    for row in manifest[manifest["patient_id"].isin(HIGH_MISSING_PATIENTS)].itertuples():
        adc, tumor = read_pair(row)
        for weight in WEIGHT_THRESHOLDS:
            settings = ResamplingSettings(**base, min_valid_interpolation_weight=weight)
            report = resample_patient(adc, tumor, settings).resampling_report
            coverage_rows.append({"patient_id": row.patient_id, "min_valid_weight": weight,
                                  "missing_fraction_source": report["missing_adc_fraction_in_tumor_source"],
                                  "usable_coverage": report["usable_coverage"],
                                  "n_valid_adc_voxels_output": report["n_valid_adc_voxels_output"]})
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(out_dir / "min_valid_weight_coverage.csv", index=False)

    summary = error_table.groupby("min_valid_weight").agg(
        max_abs_error=("max_abs_error", "max"), median_of_p99_error=("p99_abs_error", "median"),
        mean_abs_error=("mean_abs_error", "mean"), median_coverage=("usable_coverage", "median"),
    )
    print("Hidden-block error on clean scans:", clean_ids)
    print(summary.round(3).to_string())
    print("\nCoverage on scans with the most missing ADC:")
    print(coverage.pivot(index="patient_id", columns="min_valid_weight", values="usable_coverage").round(3).to_string())


if __name__ == "__main__":
    main()
