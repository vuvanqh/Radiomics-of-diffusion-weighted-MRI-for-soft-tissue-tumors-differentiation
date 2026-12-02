# Data overview

Findings from inspecting the raw data (`scripts/inspect_cohort.py` → `outputs/data_inspection/cohort_inspection.csv`,
with overlay images in `outputs/data_inspection/source_overlays/`). All numbers below were measured on the files in `data/`.

## What is in `data/`

```
data/
├── A_Diagnosis_10042026_MattinP2.xlsx       clinical spreadsheet, one row per patient
└── adc_data/P###/
    ├── P###_ADC_x10minus6.nrrd              ADC map, float32, units 1e-6 mm^2/s
    └── P###_SEG_ADCspace.nrrd               segmentation on the same grid (uint16)
```

- 105 scan folders (`P001`–`P110` with gaps), one scan and one segmented lesion per patient. No patient has
  more than one scan, so splitting by patient and splitting by scan are the same thing.
- Spreadsheet columns: `patient_id` (written `P1`, not `P001`), `malignant_code` (0/1), `behavior_label`,
  `include_in_analysis` (all 1), `Outcome`, `sex`, `age`, `localisation_code`, `localisation_group_label`.

## Patient ID reconciliation

| Situation | Patients |
|---|---|
| Scan and spreadsheet row (included) | 101 |
| Scan folder but no spreadsheet row | P031, P085, P103, P104 |
| Spreadsheet row but no scan folder | P055, P079, P080, P105 |
| `malignant_code` disagrees with `behavior_label` | P086 (`malignant_code=1`, `behavior_label=benign`) |

`scripts/build_manifest_and_splits.py` excludes the 8 unmatched patients (with a written reason) and use `malignant_code` for
stratification. Both choices belong to the data-cleaning step and must be confirmed there.

## Segmentation labels

| Labels present | Patients |
|---|---|
| {0, 1} | 49 |
| {0, 1, 2, 3} | 51 |
| {0, 1, 2} | 5 |

Labels 2 and 3 never touch label 1 (checked by dilating label 1 by two voxels), so they are other structures,
not parts of the tumor. The analysis uses `mask == 1` only. Ten tumors consist of several disconnected parts.

## Geometry

- ADC and segmentation have identical size, spacing, origin and direction in all 101 included patients.
  Overlays confirm the outlines sit on the tumor (identical headers alone would not prove that).
- In-plane spacing 0.62–2.45 mm (median 1.37); slice thickness 3.0–9.2 mm (median 6.0).
- 79 of 101 scans are oblique. P084 and P101 have permuted axes (acquired coronally/sagittally rather than
  axially, 90° between scan and body axes); P009 is tilted 47°.
- **P086 and P097 are single-slice scans** (one 2D image). P036 and P083 tumors span only 2–3 slices.
- Six tumors touch the image edge (P004, P018, P086, P097, P100, P101), so their true extent is unknown.

## Tumor size

2.6–1076 ml (median 44 ml); 142 voxels (P063) to 130,599 voxels (P035). The deepest point below the surface
ranges from 3.8 mm to 32.6 mm (median 12.7 mm).

## ADC values

- Typical tumor ADC (valid voxels): median per patient 579–2982 (5th–95th percentile across patients).
- About 80% of scans store whole numbers; the rest store decimals, which suggests those were already resampled
  or processed differently upstream.
- **Missing measurements inside the tumor** (placeholders, not tissue) in 54 of 101 patients:

| Patient | Missing share of tumor | Kind |
|---|---|---|
| P045 | 68% | zeros |
| P004 | 22% | zeros |
| P073 | 16% | negative values |
| P005 | 9% | zeros |
| P084 | 7% | negative values |
| P028 | 5% | negative values |

  Some scans also use exactly −1 as a placeholder, and others have large negatives (down to −1745).
- **P045 needs review by the data-cleaning step:** the overlay shows the tumor outline lying almost entirely on
  a region with no ADC signal. This is not scattered fit failure; the mask and the ADC map disagree about
  where data exists. After resampling only 15 usable voxels remain, so every method reports
  `failed_too_few_voxels` for it.
- **Clipped measurements (a separate issue):** 7 patients have tumor voxels at 4095, the ceiling of the
  storage format. P098 has 7,766 such voxels. It is a large fluid-like lesion whose true ADC is above the
  ceiling. These are real but truncated measurements, so they are kept and flagged (`saturated_adc`). How to
  treat them is an open decision, separate from missing values.

## Why this matters for habitats

Habitat methods group voxels by their ADC distribution. Anything that changes that distribution without being
tissue (placeholders pulled into averages, unit mix-ups, misaligned masks, clipping) would make methods look
different for reasons unrelated to biology. Hence the explicit validity rule, the pre-interpolation
missing-data policy ([resampling.md](resampling.md)), and the quality flags carried into every result table.
