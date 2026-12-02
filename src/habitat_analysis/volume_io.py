"""Reading and writing NRRD volumes, and loading resampled patients as PatientCase objects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

from habitat_analysis.data_models import PatientCase

ADC_FILENAME = "adc.nrrd"
TUMOR_MASK_FILENAME = "tumor_mask.nrrd"
VALID_ADC_MASK_FILENAME = "valid_adc_mask.nrrd"
RESAMPLED_MANIFEST_FILENAME = "resampled_manifest.csv"


def read_image(path: str | Path) -> sitk.Image:
    return sitk.ReadImage(str(path))


def write_image(image: sitk.Image, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), useCompression=True)


def load_resampled_case(resampled_dir: str | Path, patient_id: str) -> PatientCase:
    folder = Path(resampled_dir) / patient_id
    adc_image = read_image(folder / ADC_FILENAME)
    return PatientCase(
        patient_id=patient_id,
        adc=sitk.GetArrayFromImage(adc_image).astype(np.float32),
        tumor_mask=sitk.GetArrayFromImage(read_image(folder / TUMOR_MASK_FILENAME)).astype(bool),
        valid_adc_mask=sitk.GetArrayFromImage(read_image(folder / VALID_ADC_MASK_FILENAME)).astype(bool),
        spacing_xyz=tuple(adc_image.GetSpacing()),
        reference_image=adc_image,
    )


def load_resampled_cases(resampled_dir: str | Path, patient_ids: list[str]) -> dict[str, PatientCase]:
    return {pid: load_resampled_case(resampled_dir, pid) for pid in patient_ids}


def habitat_labels_to_image(habitat_labels: np.ndarray, reference_image: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(habitat_labels.astype(np.uint8))
    image.CopyInformation(reference_image)
    return image
