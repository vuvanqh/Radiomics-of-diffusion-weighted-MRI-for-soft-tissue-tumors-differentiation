# Habitat methods

Each method divides a tumor into K habitats and returns a label volume: `0` outside the usable tumor and
`1..K` inside. All methods share one interface (`src/habitat_analysis/splitters/base.py`):

- `fit(training_cases)` learns shared parameters. Per-tumor and geometric methods do nothing here.
- `transform(case)` returns a `SplitResult` with status, labels, per-habitat voxel counts (zeros included) and
  method details.

Methods 1–3 group voxels by **ADC value**. Method 4 groups them by **position**. Each result is a defined
region. None of them identifies a tissue type.

## Shared benchmark grid

The canonical list of habitat configurations that every work package exports and evaluates. Method IDs are
used verbatim in configs, file names and result columns.

| Owner | method_id | Required K | Notes |
|---|---|---|---|
| P2 | `cohort_gmm` | 2, 3, 4 | Method 1 |
| P2 | `cohort_multiotsu` | 2, 3, 4 | Method 2, variant A |
| P2 | `cohort_kmeans` | 2, 3, 4 | Method 2, variant B |
| P2 | `per_tumor_gmm` | 2, 3, 4 | Method 3 |
| P2 | `depth_shells` | 2, 3, 4 | Method 4 |
| P3 | three methods, IDs chosen by P3 | 2, 3, 4 | implement the same splitter interface |

- **5 + 3 = 8 configurations** at K = 2, 3, 4. Older wording that says "seven methods" should be updated to
  this grid so both teams export the same set.
- **K = 5** runs for the P2 methods as an *additional check* only. Its rows carry `is_additional_check = true`
  and charts shade it.
- **Per-tumor K-means** (mentioned in the method notes as a variant) is an optional follow-up. It is not
  implemented and not part of the grid.

The P2 part is set in `configs/habitat_benchmark.yaml` (`benchmark.methods`, `required_n_habitats`,
`additional_check_n_habitats`).

## Method 1: Cohort Gaussian mixture (`cohort_gmm`)

**What.** Pool ADC values from the training patients and fit one Gaussian mixture model (GMM) with K
components. Each component is a bell curve with its own center (mean ADC), width (spread) and share (weight).
Every voxel of every patient, training or held out, goes to the component that most probably produced its
value. Habitat 1 is the component with the lowest mean ADC.

**Why.** Different tissue environments can produce overlapping ADC ranges. A mixture lets each group have its
own spread instead of forcing sharp cut points. Because one model is shared, habitat 2 means the same ADC range
in every patient, so patients can be compared on how much of the tumor falls into each range.

**Details.**
- **Equal-per-patient sampling:** each training patient contributes up to 2000 randomly chosen voxels
  (`cohort_sampling.voxels_per_patient`). Pooling every voxel would let the largest tumor (about 80k voxels)
  outweigh the smallest (under 200) several hundred to one, and the model would describe a few big tumors
  rather than the cohort.
- Diagonal covariance (one variance per feature), 5 restarts initialized from K-means, best likelihood kept.
- `reg_covar = 1e-3` adds a small variance floor (0.1% of the data variance). Without it, a component can
  collapse onto one repeated value, such as the 4095 ceiling or a frequent whole-number ADC.
- The fit fails explicitly (`failed_degenerate`) if the sample has fewer than K distinct values or a
  component ends up with under one sample.

A held-out patient may have **no voxels** in some habitat, for example a uniformly dense tumor with no high-ADC
voxels. That counts as a success with a zero count, not as a failure.

## Method 2A: Cohort Multi-Otsu thresholds (`cohort_multiotsu`)

**What.** Build a histogram of the same training sample and choose K−1 ADC thresholds that make the K
resulting intervals as internally uniform as possible (Multi-Otsu maximizes the variance between intervals).
Apply the fixed thresholds to every patient.

**Why.** Tests whether simple shared ADC intervals describe the distribution as well as a fitted mixture.
Thresholds are easy to interpret ("habitat 1 = ADC below 1042").

**Details.**
- **Histogram:** 256 equal-width bins over the training sample's 0.5th–99.5th percentile. Values beyond those
  bounds are **clipped into the outer bins, not dropped**, so extreme voxels still count. The clipped share is
  recorded.
- **Assignment:** label = 1 + number of thresholds strictly below the value. A value equal to a threshold
  goes to the lower habitat. Held-out values outside the histogram range fall into habitat 1 or K; no special
  case is needed, because the thresholds always lie inside the range.
- **Runtime** (`scripts/parameter_selection/select_multiotsu_bin_count.py`, fold 0, about 133k training values): K=2–4 take ≤ 0.09 s at
  256 bins, while K=5 takes **5.1 s** at 256 bins (0.33 s at 128, 0.03 s at 64). The search over threshold
  combinations grows steeply with K. With fewer bins, thresholds move by at most 21 (128 bins) or 35 (64 bins)
  ADC units, about one bin width. 256 bins were kept because the full run needs only 30 K=5 fits (about 2.5
  minutes).

## Method 2B: Cohort K-means (`cohort_kmeans`)

**What.** Learn K ADC centers from the same training sample (Lloyd's algorithm, k-means++ start, 10 restarts)
and assign each voxel to its nearest center. Habitat 1 = lowest center.

**Why.** A second simple cohort baseline. Comparing it with the GMM and Multi-Otsu at the same K shows how the
grouping rule itself changes the habitats. K-means draws boundaries halfway between centers and ignores how
spread out each group is.

## Method 3: Per-tumor Gaussian mixture (`per_tumor_gmm`)

**What.** The same GMM code as Method 1, fitted separately inside each tumor on that tumor's usable voxels,
including held-out patients. No diagnosis labels are used. Habitats are ordered by mean ADC *within this
tumor*.

**Why.** A patch that is relatively dense within an otherwise watery tumor can stand out here even if it would
fall into a "high ADC" cohort habitat. Comparing this method with `cohort_gmm` at the same K isolates
**fitting scope** (one shared model vs one model per tumor).

**How to read it.** Habitat 1 means "the lowest-ADC part of *this* tumor". Patient A's habitat 1 can have a
higher absolute ADC than patient B's habitat 3. The fitted means are stored per patient in the results, so
statements can always refer to actual ADC values.

**GPU batching.** Tumors of similar size are padded into one tensor and fitted together. Each tumor has its
own random generator and stops updating once it converges, so its result does not depend on which other
tumors share the batch (tested in `tests/test_splitters.py`).

When K is larger than the number of natural groups in a tumor, the likelihood is nearly flat and different
starts can give different splits. The seed-stability metric measures exactly this.

## Method 4: Depth shells (`depth_shells`)

**What.** Compute each tumor voxel's distance to the tumor surface in millimeters. Divide by the deepest
distance in that patient to get *relative depth* in (0, 1], and cut into K equal bands:
`label = ceil(relative_depth × K)`. Label 1 is the outer rim and label K is the core. At K = 2 the split is
at half the maximum depth.

**Why.** Tissue composition can change with location. For example, some sarcomas have dead (necrotic) tissue
deep inside and living tissue near the edge. Shells test whether *location alone* carries information,
without looking at ADC.

**Details.**
- **Spacing-aware:** the distance transform receives the spacing in array order `(sz, sy, sx)`. With 1.5 mm
  pixels and 6 mm slices, swapping the axes would change depths fourfold. `tests/test_depth_shells.py` checks
  hand-computed depths on an anisotropic box.
- **Depth comes from the anatomical tumor mask**, never from the valid-ADC mask. Only after the bands are
  assigned are voxels without usable ADC set to 0. A pocket of missing ADC inside the tumor is therefore not
  treated as a surface; a test checks that adding such a hole leaves every other voxel's label unchanged.
- **Image edge:** the mask is padded with one outside voxel, so a tumor cut off by the image edge gets its rim
  there (we cannot see whether it continues). This affects 6 patients.
- **Single-slice scans** use in-plane distances only. Padding along z would put every voxel one slice from a
  surface.
- **Disconnected parts** share the patient's maximum depth, so a small satellite part stays in the outer bands.
- **Shallow tumors:** relative bands always span the whole tumor, but in a 2–3 slice tumor the core band is
  only a few voxels. Fixed-millimeter bands were rejected because max depth varies from 3.8 to 32.6 mm, and
  small tumors would have empty core bands.
- Shells are deterministic: same mask and settings, same labels.

These are **geometric regions**. An ADC map and a mask are not enough to say which shell is necrotic or
viable; that would need spatially matched tissue samples.
