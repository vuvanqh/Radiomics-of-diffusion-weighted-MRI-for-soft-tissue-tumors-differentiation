import pandas as pd
import pytest

from habitat_analysis.data_contract import (
    DataContractError,
    canonical_patient_id,
    validate_cv_splits,
    validate_manifest,
)


def splits(folds):
    return {"schema_version": 1, "id_column": "patient_id", "n_folds": len(folds), "seed": 0, "folds": folds}


def test_canonical_patient_id_pads_spreadsheet_ids():
    assert canonical_patient_id("P1") == "P001"
    assert canonical_patient_id("p086") == "P086"
    assert canonical_patient_id(110) == "P110"
    with pytest.raises(DataContractError):
        canonical_patient_id("patient one")


def test_valid_splits_are_accepted_and_test_fold_is_found():
    parsed = validate_cv_splits(
        splits([{"fold": 0, "train": ["P002"], "test": ["P001"]}, {"fold": 1, "train": ["P001"], "test": ["P002"]}]),
        ["P001", "P002"],
    )
    assert parsed.test_fold_of("P002") == 1


@pytest.mark.parametrize(
    "folds, message",
    [
        ([{"fold": 0, "train": ["P001", "P002"], "test": ["P002"]}, {"fold": 1, "train": ["P002"], "test": ["P001"]}],
         "both train and test"),
        ([{"fold": 0, "train": ["P001"], "test": ["P999"]}], "not an included"),
        ([{"fold": 0, "train": [], "test": ["P001", "P002"]}, {"fold": 1, "train": [], "test": ["P002"]}],
         "more than one test fold"),
        ([{"fold": 0, "train": ["P002"], "test": ["P001"]}], "never in a test fold"),
        ([{"fold": 0, "train": ["P002"], "test": ["P1"]}], "non-canonical"),
    ],
)
def test_invalid_splits_are_rejected(folds, message):
    with pytest.raises(DataContractError, match=message):
        validate_cv_splits(splits(folds), ["P001", "P002"])


def test_manifest_requires_exclusion_reason_for_excluded_patients():
    manifest = pd.DataFrame({
        "patient_id": ["P001"], "adc_path": ["a"], "mask_path": ["m"], "diagnosis_label": [1],
        "include_in_analysis": [0], "exclusion_reason": [None],
    })
    with pytest.raises(DataContractError, match="exclusion_reason"):
        validate_manifest(manifest)
