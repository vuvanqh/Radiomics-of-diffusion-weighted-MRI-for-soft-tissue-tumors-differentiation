# Resampling ADC maps and tumor masks

Code: `src/habitat_analysis/preprocessing/` (`resampling.py`, `missing_adc.py`).
Run: `scripts/resample_cohort.py`. Output: `data/resampled/`.

## Why resample

Scans in this cohort have voxels from 0.62 to 2.45 mm in-plane and 3 to 9.2 mm thick. Habitat methods and
their evaluation look at neighborhoods, distances and voxel counts. If one patient's voxel is 0.4 ml and
another's is 0.05 ml, "100 voxels" means very different amounts of tissue, and "2 voxels deep" means very
different distances. Putting every patient on the same physical voxel size removes that confound.

## Target spacing: 1.5 × 1.5 × 6.0 mm (x, y, z)

The target is close to the cohort median (1.37 mm in-plane, 6.0 mm slices), so most scans change little. It
is configurable (`resampling.target_spacing_xyz_mm`). Consequences:

- Scans with thin slices (3–4 mm) are **downsampled** along z, and scans with fine in-plane pixels are
  downsampled in-plane. Scans with 7–9 mm slices are **upsampled** along z: the added slices are interpolated
  estimates, not new information. Biological detail is always limited by the original acquisition.
- Small tumors scanned with thin slices change measured volume noticeably, because nearest-neighbor resampling
  of a thin structure keeps or drops whole slices. Examples: P108 −28%, P045 −29%, P032 +18%. Most tumors
  change by under 10%; per-patient before/after volumes are in `resampled_manifest.csv`.
- An isotropic grid (e.g. 1 mm in all directions) would make neighborhoods equal in every direction but
  would interpolate about 6× along z and inflate voxel counts with estimated values.

## Output grid

- **Orientation:** each scan keeps its own direction matrix, so oblique scans are not rotated. Rotating them
  to a standard orientation would require a second interpolation.
- **Extent:** the tumor's bounding box plus 10 mm of surrounding tissue (`crop_margin_mm`), measured along
  the scan's own axes and clipped to the original image. Cropping keeps the output small (about 20 MB for the
  cohort).
- The ADC map, the tumor mask and the valid-ADC mask share one identical grid (size, spacing, origin,
  direction).
- **Single-slice scans** (P086, P097) are resampled in-plane only and keep their single native slice.

## Two interpolators

- **ADC uses mask-normalized linear interpolation**, computed in float32 in the original units, with no intensity
  normalization. Each new voxel's value is a weighted average of the nearest source voxels that hold a real
  measurement (details below). This was chosen over cubic B-spline to match the team's shared plan, and because
  an average of measurements can never overshoot them. A cubic B-spline "rings" next to sharp edges: it can
  produce values below 0 or above the 4095 ceiling, which are not physical ADC values and would reach the
  entropy and superpixel methods downstream.
- **The tumor mask uses nearest neighbor.** A mask records membership, not a quantity, so each new voxel copies
  the membership of the closest original voxel. Averaging would create meaningless "half-tumor" values.

## Missing ADC: zero weight, not averaged in

**The problem.** Where the ADC fit failed, the source holds placeholder values (0, −1, negatives). Plain
interpolation would average them into nearby voxels and pull those values down, while the results would still
look plausible.

**Mask-normalized linear interpolation** (`preprocessing/resampling.py`):
1. **Classify** each source voxel as valid or missing (`missing_adc.py`, rule in [input_contract.md](input_contract.md)).
2. **Interpolate twice with the same linear weights:** once the ADC with missing voxels set to 0, once the
   validity mask (1 = valid, 0 = missing).
3. **Divide** the first by the second. The result is the average of the *valid* neighbors only; missing voxels
   contribute nothing. The second result, the **valid weight**, is the share of the interpolation that came
   from real measurements: 1 = all neighbors valid, 0.4 = only 40% of the weight came from valid voxels.
4. **Keep** a tumor voxel only if its valid weight is at least `resampling.min_valid_interpolation_weight`
   (default 0.75, chosen from real scans below), so no value rests on a minority of neighbors. Points outside the source image have
   weight 0 and are never kept.

Unlike the earlier B-spline approach, no hole-filling and no exclusion margin are needed: linear
interpolation only uses the immediate neighbors, so a missing voxel cannot influence values further away.

**Synthetic checks** (`tests/test_resampling.py`):
- a constant image with 0 and −1 blocks: kept voxels are exact, and plain linear interpolation without the
  mask normalization shows the bias (errors over 100 units)
- a gradient image with a sharp tissue boundary and a hidden block, compared with resampling the complete image:

  | Min valid weight | Usable tumor | Worst kept voxel error |
  |---|---|---|
  | 0.01 | 99.2% | 1.7 |
  | 0.25 | 98.3% | 1.7 |
  | 0.5 | 97.1% | 0.7 |
  | **0.75 (default)** | **96.9%** | **0.0** |
  | 1.0 | 96.9% | 0.0 |

  For comparison, the earlier B-spline approach (margin 1) kept 93.7% with a worst error of 10 on the same image.
- a sharp edge between dense tissue (500) and a clipped region (4095): every kept value stays within
  [500, 4095].

**How the threshold was chosen on real scans** (`scripts/parameter_selection/select_min_valid_weight.py`,
results in `outputs/parameter_selection/min_valid_weight_*.csv`). In 8 real scans with no missing tumor
voxels, a block of real voxels (about a third of the tumor extent per axis) was hidden, resampled, and compared
with resampling the complete scan. Error is in ADC units (typical tumor ADC is 500-3000):

| Min valid weight | Worst kept voxel | Median of per-scan 99th percentile | Median usable tumor |
|---|---|---|---|
| 0.01 | 473 | 83 | 93.6% |
| 0.25 | 329 | 61 | 92.3% |
| 0.5 | 284 | 21 | 90.1% |
| **0.75 (default)** | **103** | **0** | **89.5%** |
| 1.0 | 0 | 0 | 88.2% |

Usable tumor on the scans with the most missing ADC:

| Patient | 0.5 | **0.75** | 1.0 |
|---|---|---|---|
| P004 | 79% | **73%** | 63% |
| P005 | 92% | **87%** | 78% |
| P045 | 39% | **28%** | 17% |
| P073 | 89% | **75%** | 49% |
| P084 | 95% | **87%** | 77% |
| P107 | 99% | **92%** | 62% |

**Decision: 0.75.** Real tissue texture is much rougher than the synthetic image: a voxel averaged from only
half of its neighbors was off by about 20 units at the 99th percentile (about 1.5% of a typical ADC). At 0.75,
99% of kept voxels match the complete scan exactly, for 0.6 percentage points less coverage than 0.5. At 1.0
the error vanishes entirely, but gap-heavy patients lose much more tumor (P073 drops to 49%). The threshold is
a config value; changing it requires resampling and the benchmark to be rerun.

**Patients flagged `low_usable_coverage`** (< 50% usable) are listed in `data/resampled/resampled_manifest.csv`
after resampling. The flag **only triggers review**; it never excludes a patient. A patient is excluded
automatically only when fewer than `benchmark.min_valid_voxels` (50) usable voxels remain; then every method
reports `failed_too_few_voxels` for that patient (expected for P045, whose tumor lies on a region with no ADC
signal).

## Saturation (separate from missing data)

Voxels at the 4095 storage ceiling are real but clipped measurements (P098: 7,766 voxels). They are kept as
values and counted (`n_saturated_in_tumor_source`, flag `saturated_adc`). Linear interpolation cannot exceed
them, so no resampled value lies above the ceiling (`n_output_values_outside_source_range` stays 0). Whether to
cap, exclude or model clipped values is an open decision.

## Output files

```
data/resampled/
├── resampled_manifest.csv        one row per patient (columns below)
└── P###/
    ├── adc.nrrd                  float32 ADC on the target grid
    ├── tumor_mask.nrrd           uint8 anatomical tumor (0/1)
    └── valid_adc_mask.nrrd       uint8 tumor voxels with usable ADC (0/1)
```

`resampled_manifest.csv` records, per patient:
- source and output size, spacing, origin, and the direction matrix
- tumor voxel counts and volumes before and after resampling
- missing count and share in the source, tumor voxels below the valid-weight threshold, usable coverage
- ADC 1st percentile, median and 99th percentile after resampling
- saturation count, values outside the source range, number of tumor components
- `quality_flags`: `single_slice_scan`, `low_usable_coverage`, `few_valid_voxels`, `saturated_adc`,
  `tumor_touches_image_edge`, `multi_component_tumor`

It also records the target spacing and valid-weight threshold used.
