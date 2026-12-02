"""Input contract for the cleaned-data deliverable: the scan manifest and the cross-validation splits.

Whoever produces the cleaned data must deliver files that pass ``load_manifest`` and ``load_cv_splits``.
See docs/input_contract.md for the human-readable version of these rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from habitat_analysis.data_models import CrossValidationSplits, Fold

PATIENT_ID_PATTERN = re.compile(r"^P\d{3}$")
MANIFEST_REQUIRED_COLUMNS = (
    "patient_id",
    "adc_path",
    "mask_path",
    "diagnosis_label",
    "include_in_analysis",
    "exclusion_reason",
)
MANIFEST_OPTIONAL_COLUMNS = ("valid_adc_mask_path",)
CV_SPLITS_SCHEMA_VERSION = 1
TUMOR_SEGMENTATION_LABEL = 1


class DataContractError(ValueError):
    """Raised when a manifest or split file breaks the input contract."""


def canonical_patient_id(raw_id: object) -> str:
    """Convert spreadsheet-style IDs such as 'P1' or 'p001' to the canonical 'P001' form."""
    match = re.fullmatch(r"[Pp]?0*(\d{1,3})", str(raw_id).strip())
    if match is None:
        raise DataContractError(f"Cannot interpret patient ID {raw_id!r}")
    return f"P{int(match.group(1)):03d}"


def validate_manifest(manifest: pd.DataFrame) -> None:
    missing = [c for c in MANIFEST_REQUIRED_COLUMNS if c not in manifest.columns]
    if missing:
        raise DataContractError(f"Manifest is missing required columns: {missing}")
    bad_ids = [pid for pid in manifest["patient_id"] if not PATIENT_ID_PATTERN.match(str(pid))]
    if bad_ids:
        raise DataContractError(f"Non-canonical patient IDs (expected P###): {bad_ids[:10]}")
    duplicated = manifest.loc[manifest["patient_id"].duplicated(), "patient_id"].tolist()
    if duplicated:
        raise DataContractError(f"Patient IDs appear more than once: {duplicated}")
    if not manifest["include_in_analysis"].isin([0, 1]).all():
        raise DataContractError("include_in_analysis must be 0 or 1")
    excluded = manifest[manifest["include_in_analysis"] == 0]
    without_reason = excluded[excluded["exclusion_reason"].fillna("").eq("")]
    if len(without_reason):
        raise DataContractError(f"Excluded patients need an exclusion_reason: {without_reason['patient_id'].tolist()}")


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load and validate the manifest. Relative file paths are resolved against the manifest's folder."""
    path = Path(path)
    manifest = pd.read_csv(path, dtype={"patient_id": str, "exclusion_reason": str})
    validate_manifest(manifest)
    for column in ("adc_path", "mask_path", *MANIFEST_OPTIONAL_COLUMNS):
        if column in manifest.columns:
            manifest[column] = manifest[column].map(
                lambda p: str((path.parent / p).resolve()) if isinstance(p, str) and p else None
            )
    return manifest


def included_patient_ids(manifest: pd.DataFrame) -> list[str]:
    return manifest.loc[manifest["include_in_analysis"] == 1, "patient_id"].tolist()


def validate_cv_splits(raw: dict, included_ids: list[str]) -> CrossValidationSplits:
    if raw.get("schema_version") != CV_SPLITS_SCHEMA_VERSION:
        raise DataContractError(f"cv_splits schema_version must be {CV_SPLITS_SCHEMA_VERSION}")
    if raw.get("id_column") != "patient_id":
        raise DataContractError("cv_splits id_column must be 'patient_id'")
    folds_raw = raw.get("folds", [])
    if len(folds_raw) != raw.get("n_folds"):
        raise DataContractError("n_folds does not match the number of folds listed")

    included = set(included_ids)
    folds: list[Fold] = []
    test_counts: dict[str, int] = {}
    for entry in folds_raw:
        train, test = list(entry["train"]), list(entry["test"])
        for pid in train + test:
            if not PATIENT_ID_PATTERN.match(pid):
                raise DataContractError(f"Fold {entry['fold']}: non-canonical patient ID {pid!r}")
            if pid not in included:
                raise DataContractError(f"Fold {entry['fold']}: {pid} is not an included manifest patient")
        overlap = set(train) & set(test)
        if overlap:
            raise DataContractError(f"Fold {entry['fold']}: patients in both train and test: {sorted(overlap)}")
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise DataContractError(f"Fold {entry['fold']}: duplicated patient IDs")
        for pid in test:
            test_counts[pid] = test_counts.get(pid, 0) + 1
        folds.append(Fold(int(entry["fold"]), tuple(train), tuple(test)))

    in_several = sorted(pid for pid, n in test_counts.items() if n > 1)
    if in_several:
        raise DataContractError(f"Patients in more than one test fold: {in_several}")
    never_tested = sorted(included - set(test_counts))
    if never_tested:
        raise DataContractError(f"Included patients that are never in a test fold: {never_tested}")
    return CrossValidationSplits(int(raw["n_folds"]), raw.get("seed"), tuple(folds))


def load_cv_splits(path: str | Path, manifest: pd.DataFrame) -> CrossValidationSplits:
    return validate_cv_splits(json.loads(Path(path).read_text()), included_patient_ids(manifest))
