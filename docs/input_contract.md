# Input contract

The habitat pipeline reads exactly two files produced by the data-cleaning step. Their paths are set in
`configs/habitat_benchmark.yaml` (`paths.manifest`, `paths.cv_splits`). Both are checked by
`src/habitat_analysis/data_contract.py` before anything runs. A file that fails a check stops the run with a
message naming the problem.

`scripts/build_manifest_and_splits.py` builds both files from the raw data into `inputs/` (gitignored). If the
data-cleaning owner delivers different files, change the two config paths.
Nothing else changes.

## manifest.csv

One row per patient. Relative paths are resolved against the folder that contains the manifest.

| Column | Required | Meaning |
|---|---|---|
| `patient_id` | yes | Canonical ID `P` + 3 digits (`P001`). Unique. |
| `adc_path` | yes | ADC map (NRRD/NIfTI readable by SimpleITK), units 1e-6 mm²/s, **no intensity normalization**. |
| `mask_path` | yes | Segmentation on the same grid; the tumor is label `1`. |
| `diagnosis_label` | yes | 0 = benign, 1 = malignant. Not used by habitat methods; used only to stratify splits. |
| `include_in_analysis` | yes | 1 or 0. |
| `exclusion_reason` | yes | Required (non-empty) when `include_in_analysis` = 0. |
| `valid_adc_mask_path` | optional | A mask (same grid) marking voxels whose ADC is a real measurement. |

## ADC validity rule (needs confirmation)

A source ADC voxel counts as a real measurement when it is **finite and strictly positive**. This treats 0,
the −1 placeholder and all negative values as missing. If `valid_adc_mask_path` is given, a voxel must pass
both that mask and the rule.

Please confirm or replace this rule. In particular, decide whether zeros inside the body are fit failures (our
assumption) or something else, and how P045 should be handled ([data_overview.md](data_overview.md)).

**Saturated values (4095) are not missing.** They are kept as measured values and flagged. A separate
decision is needed on whether to cap, exclude, or model them.

## cv_splits.json

```json
{
  "schema_version": 1,
  "id_column": "patient_id",
  "n_folds": 5,
  "seed": 42,
  "folds": [
    {"fold": 0, "train": ["P002", "P003", "..."], "test": ["P001", "..."]}
  ]
}
```

Rules checked:
1. Every ID is canonical and belongs to an included manifest patient.
2. No patient is in both `train` and `test` of the same fold.
3. Every included patient is in exactly one `test` list.
4. `n_folds` equals the number of folds listed.

All records of one patient therefore stay on one side of every split. In this dataset each patient has one
scan and one lesion.
