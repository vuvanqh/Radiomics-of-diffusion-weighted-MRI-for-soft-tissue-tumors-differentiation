"""Stage 1 inspection of the source scans: geometry, ADC/mask alignment, tumor size, ADC values, missing data.

Writes outputs/data_inspection/cohort_inspection.csv (one row per manifest patient) and overlay PNGs for representative
cases in outputs/data_inspection/source_overlays/. Read-only with respect to the data.

Usage:  uv run python scripts/inspect_cohort.py
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

from habitat_analysis.configuration import load_config, project_path
from habitat_analysis.data_contract import TUMOR_SEGMENTATION_LABEL, load_manifest
from habitat_analysis.splitters.depth_shells import tumor_depth_mm
from habitat_analysis.preprocessing.missing_adc import source_validity_mask

# Smallest, thinnest, single-slice, most missing ADC, largest, saturated, and an oblique scan.
OVERLAY_PATIENTS = ("P063", "P036", "P086", "P045", "P035", "P098", "P002")


def inspect_patient(row: pd.Series, saturation_value: float) -> dict:
    adc_image, mask_image = sitk.ReadImage(row.adc_path), sitk.ReadImage(row.mask_path)
    adc = sitk.GetArrayFromImage(adc_image).astype(np.float64)
    segmentation = sitk.GetArrayFromImage(mask_image)
    tumor = segmentation == TUMOR_SEGMENTATION_LABEL
    valid = source_validity_mask(adc)
    values = adc[tumor & valid]
    spacing = adc_image.GetSpacing()
    labels, counts = np.unique(segmentation, return_counts=True)
    direction = np.array(adc_image.GetDirection()).reshape(3, 3)
    return {
        "patient_id": row.patient_id,
        "size_x": adc_image.GetSize()[0], "size_y": adc_image.GetSize()[1], "size_z": adc_image.GetSize()[2],
        "spacing_x_mm": spacing[0], "spacing_y_mm": spacing[1], "spacing_z_mm": spacing[2],
        "oblique": not np.allclose(direction, np.eye(3), atol=1e-4),
        "max_axis_tilt_deg": float(np.degrees(np.arccos(np.clip(np.abs(np.diag(direction)).min(), -1, 1)))),
        "adc_mask_same_size": adc_image.GetSize() == mask_image.GetSize(),
        "adc_mask_same_spacing": np.allclose(adc_image.GetSpacing(), mask_image.GetSpacing()),
        "adc_mask_same_origin": np.allclose(adc_image.GetOrigin(), mask_image.GetOrigin()),
        "adc_mask_same_direction": np.allclose(adc_image.GetDirection(), mask_image.GetDirection()),
        "segmentation_labels": ";".join(f"{l}:{c}" for l, c in zip(labels, counts)),
        "n_tumor_voxels": int(tumor.sum()),
        "tumor_volume_ml": float(tumor.sum() * np.prod(spacing) / 1000),
        "n_tumor_slices": int(tumor.any(axis=(1, 2)).sum()),
        "n_tumor_components": int(ndimage.label(tumor)[1]),
        "max_tumor_depth_mm": float(tumor_depth_mm(tumor, spacing[::-1]).max()),
        "tumor_touches_image_edge": bool(tumor[[0, -1]].any() or tumor[:, [0, -1]].any() or tumor[:, :, [0, -1]].any()),
        "n_missing_adc_in_tumor": int((tumor & ~valid).sum()),
        "missing_adc_fraction_in_tumor": float((tumor & ~valid).sum() / tumor.sum()),
        "n_zero_in_tumor": int((tumor & (adc == 0)).sum()),
        "n_minus_one_in_tumor": int((tumor & (adc == -1)).sum()),
        "n_other_negative_in_tumor": int((tumor & (adc < 0) & (adc != -1)).sum()),
        "n_nonfinite_in_tumor": int((tumor & ~np.isfinite(adc)).sum()),
        "n_saturated_in_tumor": int((tumor & (adc >= saturation_value)).sum()),
        "integer_valued_adc": bool(np.allclose(values, np.round(values))) if values.size else None,
        "adc_valid_p01": float(np.percentile(values, 1)) if values.size else np.nan,
        "adc_valid_median": float(np.median(values)) if values.size else np.nan,
        "adc_valid_p99": float(np.percentile(values, 99)) if values.size else np.nan,
    }


def save_overlay(title: str, adc: np.ndarray, tumor: np.ndarray, unusable: np.ndarray, out_path,
                 pixel_aspect: float = 1.0) -> None:
    """Middle tumor slice: plain ADC next to ADC with the tumor outline (red) and unusable ADC voxels (cyan).

    Also used by resample_cohort.py for the resampled volumes. Arrays are (z, y, x).
    """
    slices = np.where(tumor.any(axis=(1, 2)))[0]
    z = int(slices[len(slices) // 2])
    ys, xs = np.where(tumor[z])
    pad = 25
    window = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    shown_unusable = (tumor[z] & unusable[z])[window]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, annotate in zip(axes, (False, True)):
        ax.imshow(adc[z][window], cmap="gray", vmin=0, vmax=3000, aspect=pixel_aspect)
        if annotate:
            ax.contour(tumor[z][window], levels=[0.5], colors="red", linewidths=1)
            ax.imshow(np.ma.masked_where(~shown_unusable, shown_unusable), cmap="cool", alpha=0.8, aspect=pixel_aspect)
        ax.set_axis_off()
    axes[0].set_title(f"{title}, slice {z} of {adc.shape[0]}")
    axes[1].set_title("tumor outline (red), unusable ADC (cyan)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    config = load_config(parser.parse_args().config)
    manifest = load_manifest(project_path(config["paths"]["manifest"]))
    inspection_dir = project_path(config["paths"]["data_inspection_dir"])
    (inspection_dir / "source_overlays").mkdir(parents=True, exist_ok=True)

    rows = [inspect_patient(row, config["resampling"]["saturation_value"]) for row in manifest.itertuples()]
    table = pd.DataFrame(rows).merge(manifest[["patient_id", "include_in_analysis"]], on="patient_id")
    table.to_csv(inspection_dir / "cohort_inspection.csv", index=False)
    for row in manifest[manifest["patient_id"].isin(OVERLAY_PATIENTS)].itertuples():
        adc = sitk.GetArrayFromImage(sitk.ReadImage(row.adc_path)).astype(float)
        tumor = sitk.GetArrayFromImage(sitk.ReadImage(row.mask_path)) == TUMOR_SEGMENTATION_LABEL
        save_overlay(f"{row.patient_id} source ADC", adc, tumor, ~source_validity_mask(adc),
                     inspection_dir / "source_overlays" / f"{row.patient_id}.png")

    included = table[table["include_in_analysis"] == 1]
    geometry_ok = included[["adc_mask_same_size", "adc_mask_same_spacing", "adc_mask_same_origin",
                            "adc_mask_same_direction"]].all(axis=1)
    print(f"Patients inspected: {len(table)} (included {len(included)})")
    print(f"ADC/mask geometry identical: {int(geometry_ok.sum())}/{len(included)}")
    print(f"Oblique scans: {int(included['oblique'].sum())}; max axis tilt {included['max_axis_tilt_deg'].max():.1f} deg")
    print("Spacing (mm):\n", included[["spacing_x_mm", "spacing_z_mm"]].describe().round(2).T)
    print("Tumor volume (ml):", included["tumor_volume_ml"].describe().round(1).to_dict())
    print("Patients with missing ADC in tumor:", int((included["n_missing_adc_in_tumor"] > 0).sum()))
    print("Top missing fractions:\n", included.nlargest(6, "missing_adc_fraction_in_tumor")[
        ["patient_id", "missing_adc_fraction_in_tumor", "n_zero_in_tumor", "n_minus_one_in_tumor", "n_other_negative_in_tumor"]
    ].to_string(index=False))
    print("Saturated:", included.loc[included["n_saturated_in_tumor"] > 0, ["patient_id", "n_saturated_in_tumor"]].to_string(index=False))
    print(f"Wrote {inspection_dir / 'cohort_inspection.csv'} and overlays")


if __name__ == "__main__":
    main()
