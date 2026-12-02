"""Stage 2: resample every included patient's ADC map and tumor mask to the common target spacing.

Writes, per patient, data/resampled/<patient_id>/{adc.nrrd, tumor_mask.nrrd, valid_adc_mask.nrrd}, plus
data/resampled/resampled_manifest.csv (before/after geometry, volumes, missing-ADC coverage, quality flags) and
overlay PNGs in outputs/data_inspection/resampled_overlays/.

Usage:  uv run python scripts/resample_cohort.py [--config configs/habitat_benchmark.yaml]
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
import SimpleITK as sitk

from inspect_cohort import save_overlay  # sibling script; Python puts scripts/ on the path
from habitat_analysis.configuration import load_config, project_path
from habitat_analysis.data_contract import TUMOR_SEGMENTATION_LABEL, included_patient_ids, load_manifest
from habitat_analysis.data_models import ResamplingSettings
from habitat_analysis.preprocessing.resampling import resample_patient
from habitat_analysis.volume_io import (
    ADC_FILENAME,
    RESAMPLED_MANIFEST_FILENAME,
    TUMOR_MASK_FILENAME,
    VALID_ADC_MASK_FILENAME,
    write_image,
)

OVERLAY_PATIENTS = ("P063", "P036", "P086", "P097", "P045", "P004", "P035", "P098", "P002", "P084")


def resampling_settings(config: dict) -> ResamplingSettings:
    section = dict(config["resampling"])
    section["target_spacing_xyz_mm"] = tuple(section["target_spacing_xyz_mm"])
    return ResamplingSettings(**section, min_valid_voxels=config["benchmark"]["min_valid_voxels"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = resampling_settings(config)
    manifest = load_manifest(project_path(config["paths"]["manifest"])).set_index("patient_id")
    out_dir = project_path(config["paths"]["resampled_dir"])
    overlay_dir = project_path(config["paths"]["data_inspection_dir"]) / "resampled_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for patient_id in included_patient_ids(manifest.reset_index()):
        row = manifest.loc[patient_id]
        adc = sitk.ReadImage(row["adc_path"], sitk.sitkFloat32)
        tumor = sitk.Cast(sitk.ReadImage(row["mask_path"]) == TUMOR_SEGMENTATION_LABEL, sitk.sitkUInt8)
        provided_valid = None
        if isinstance(row.get("valid_adc_mask_path"), str):
            provided_valid = sitk.GetArrayFromImage(sitk.ReadImage(row["valid_adc_mask_path"])).astype(bool)
        result = resample_patient(adc, tumor, settings, provided_valid)
        folder = out_dir / patient_id
        write_image(result.adc, folder / ADC_FILENAME)
        write_image(result.tumor_mask, folder / TUMOR_MASK_FILENAME)
        write_image(result.valid_adc_mask, folder / VALID_ADC_MASK_FILENAME)
        if patient_id in OVERLAY_PATIENTS:
            valid = sitk.GetArrayFromImage(result.valid_adc_mask).astype(bool)
            save_overlay(f"{patient_id} resampled ADC", sitk.GetArrayFromImage(result.adc),
                         sitk.GetArrayFromImage(result.tumor_mask).astype(bool), ~valid,
                         overlay_dir / f"{patient_id}.png", settings.target_spacing_xyz_mm[1] / settings.target_spacing_xyz_mm[0])
        record = {"patient_id": patient_id}
        for key, value in result.resampling_report.items():
            record[key] = json.dumps(value) if isinstance(value, list) else value
        records.append(record)
        print(f"{patient_id}: {result.resampling_report['n_valid_adc_voxels_output']} valid voxels, "
              f"coverage {result.resampling_report['usable_coverage']:.2f} {result.resampling_report['quality_flags']}")

    table = pd.DataFrame(records)
    table.insert(1, "target_spacing_xyz_mm", json.dumps(list(settings.target_spacing_xyz_mm)))
    table.insert(2, "min_valid_interpolation_weight", settings.min_valid_interpolation_weight)
    table.to_csv(out_dir / RESAMPLED_MANIFEST_FILENAME, index=False)
    print(f"\nResampled {len(table)} patients into {out_dir}")
    print("Usable coverage:", table["usable_coverage"].describe().round(3).to_dict())
    print("Flag counts:", table["quality_flags"].str.split(";").explode().value_counts().drop("", errors="ignore").to_dict())


if __name__ == "__main__":
    main()
