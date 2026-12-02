# Evaluation metrics, step by step

Code: `src/habitat_analysis/evaluation.py`. Every function takes plain arrays or `SplitResult` objects, so it
works for any habitat method.

These metrics describe **the habitats themselves**: how distinct, how repeatable, how coherent (one region or
scattered pieces) and how often present they are. None of them says whether habitats help tell benign from malignant tumors; the diagnostic benchmark
measures that separately. A method can score well here and be useless for diagnosis, or the other way round.

Throughout, a running example: one tumor with 6 voxels, ADC values `[600, 650, 700, 1500, 1600, 1700]`,
split into 2 habitats as labels `[1, 1, 1, 2, 2, 2]`.

## Where separation is measured: the feature space

A "feature space" is the list of numbers describing each voxel when measuring distances. Here it is
**ADC only** (one number per voxel), and the evaluator accepts other features from callers.

This matters for fairness. ADC-based methods were built to make groups distinct *in ADC*, so they are
rewarded by construction. Depth shells were built from geometry; their habitats may overlap heavily in ADC and
still be meaningful. Low ADC separation for shells is expected and is not a failure.

**Sampling.** For each patient, up to 2000 usable voxels are drawn with a seed derived from the patient ID
(`evaluation.max_samples_per_patient`). The same voxels are used for every method, so methods are compared on
identical data. Metrics are computed per patient and summarized as median and interquartile range across
patients, so large tumors do not dominate.

## Silhouette (range −1 to 1, higher = more distinct)

For each voxel:
1. **a** = average distance to the other voxels in *its own* habitat (how tight its group is).
2. **b** = average distance to the voxels of the *nearest other* habitat.
3. silhouette = (b − a) / max(a, b).

Then average over voxels.

*Example*, voxel ADC 600: a = mean(|600−650|, |600−700|) = 75; b = mean(900, 1000, 1100) = 1000;
silhouette = (1000 − 75) / 1000 = 0.925. A value near 1 means the voxel sits deep inside a well-separated
group. Near 0 means it is on a boundary. Negative means it is closer to another group than its own.

*Not defined* when fewer than 2 habitats are present in the sample; it is then recorded as NaN with a reason.
A voxel alone in its habitat scores 0 by convention.

## Calinski–Harabasz (0 to ∞, higher = more distinct)

1. **Between-group spread:** for each habitat, (number of voxels) × (squared distance from the habitat mean to
   the overall mean), summed.
2. **Within-group spread:** squared distance of each voxel to its own habitat mean, summed.
3. CH = [between / (K − 1)] / [within / (n − K)].

*Example*: habitat means 650 and 1600, overall mean 1125. Between = 3·475² + 3·475² = 1,353,750.
Within = (50² + 0 + 50²) + (100² + 0 + 100²) = 25,000. CH = (1,353,750 / 1) / (25,000 / 4) ≈ 217.

CH grows with sample size and has no upper bound, so compare it between methods for the *same* patients. The
comparison chart uses a log scale.

## Davies–Bouldin (0 to ∞, lower = more distinct)

1. For each habitat, its **scatter** = average distance of its voxels to the habitat mean.
2. For each pair of habitats, (scatter₁ + scatter₂) / (distance between their means).
3. For each habitat take its worst (largest) pair value, then average over habitats.

*Example*: scatters 33.3 (habitat 1) and 66.7 (habitat 2), distance between means 950, so
(33.3 + 66.7) / 950 ≈ 0.105. Very distinct.

## BIC: Bayesian information criterion (Gaussian mixtures only)

BIC = −2 × log-likelihood + (number of parameters) × ln(number of samples). The first term rewards fitting the
data well; the second penalizes extra components. **Lower is better.**

BIC values are only comparable when computed **on the same observations**. That is why it is used only like
this:
- **Cohort GMM:** within one fold, every K is fitted on the identical training sample, so the K with the lowest
  BIC in that fold is "preferred". The summary reports the share of folds preferring each K.
- **Per-tumor GMM:** within one patient, every K uses the same voxels. The summary reports the share of
  patients preferring each K (among patients that succeeded at every required K).

Raw BIC numbers from different patients or samples are never ranked against each other. Multi-Otsu, K-means
and depth shells have no likelihood, so their BIC is marked `not_applicable`.

## Stability: adjusted Rand index (ARI)

ARI compares two labelings of **the same voxels**. It is 1 when they group the voxels identically, regardless
of label names (`[1,1,2,2]` and `[2,2,1,1]` score 1). It is about 0 for chance-level agreement, and it can be
slightly negative.

*Example*: refit labels `[1,1,2,2,2,2]` versus original `[1,1,1,2,2,2]`: one voxel moved, ARI ≈ 0.32. ARI drops
quickly, because it counts agreement over every pair of voxels.

**Voxel identities are enforced.** For each patient, a fixed set of up to 5000 usable voxels is chosen once
(the *reference voxels*, saved to `reference_voxels/<patient>.npy`) and every refit is read at exactly those
flat grid indices. `adjusted_rand_stability` raises an error if two assignments do not cover the identical
index list.

Three different sources of variation are reported **separately** (column `stability_type`):

| stability_type | Methods | Protocol | What it measures |
|---|---|---|---|
| `training_subset_stability` | cohort GMM, Multi-Otsu, K-means | Within each outer fold: 5 refits, each on a random 80% of that fold's training patients (same subsets for every method and K). Scored on the fold's held-out patients, who are never in any of these fits. 5 refits → up to 10 pairwise ARIs per patient. | Does the shared model change when the training cohort changes? |
| `seed_stability` | per-tumor GMM | 5 different random starts per tumor, same voxels. | Does the per-tumor fit depend on initialization? (High when K exceeds the tumor's natural groups.) |
| `deterministic_check` | depth shells | Run twice with the same settings. | Confirms the rule is deterministic: ARI must be 1. A check, not a stability score. |

The outer folds in `cv_splits.json` have disjoint test sets, so they cannot be compared on common voxels
directly. The subset-refit protocol creates comparable fits that share one held-out reference set.

`n_successful_refits` and `n_valid_refit_pairs` are reported. If a refit fails, fewer pairs exist, so a mean
based on one pair can be told apart from a mean over all ten.

## Fragmentation: one region or scattered pieces?

A habitat can be one coherent region of the tumor, or salt-and-pepper speckle spread everywhere. Two habitat
maps with identical voxel counts and identical ADC separation can look completely different in this respect.
Speckled habitats are harder to interpret (they do not mark a *place* in the tumor) and their per-habitat
features are noisier.

For each patient and each habitat that is present:
1. Find the **pieces**: groups of the habitat's voxels that touch each other by a face (3D connected components).
2. Count the pieces, and measure the share of the habitat's voxels that lie in its **largest piece**.

Then average over the patient's habitats:
- **mean_pieces_per_habitat**: 1 = every habitat is a single region; 20 = on average each habitat is broken into
  20 separate pieces.
- **largest_piece_share**: 1 = each habitat is one region; 0.1 = the biggest piece holds only 10% of the
  habitat, the rest is scattered.

*Example*: habitat 1 has two pieces of 4 and 12 voxels, habitat 2 is one piece of 10 voxels, habitat 3 is empty.
Pieces per habitat = (2 + 1) / 2 = 1.5; largest-piece share = (12/16 + 10/10) / 2 = 0.875. The empty habitat is
skipped here; it is counted by the empty-habitat rate.

How to read it:
- Voxel-wise ADC clustering (cohort and per-tumor methods) is expected to fragment, because neighboring voxels
  with noisy ADC can land in different habitats. Spatially regularized methods (HMRF smoothing, superpixels)
  exist to reduce this, and this metric is how that reduction is measured.
- Depth shells are fragment-free by construction (concentric bands), so they mark the lower bound.
- Voxels without usable ADC break pieces apart too, so tumors with many missing voxels look slightly more
  fragmented. Compare methods on the same patients rather than patients with each other.
- Like the other metrics, low fragmentation says nothing about diagnostic value on its own.

## Habitat availability: empty, tiny and failed

- **Empty-habitat rate** = (requested habitats with 0 voxels) / (successful transforms × K).
  *Example:* 2 patients split successfully at K = 3, one has an empty habitat: 1 / 6 = 0.17.
- **% patients with at least one empty habitat:** the same information per patient.
- **Tiny-habitat rate:** habitats that are non-empty but smaller than max(1% of the patient's usable voxels,
  10 voxels). Reported separately, because a 3-voxel habitat is barely more useful than an empty one.
- **Failed transforms**, by status:
  - `failed_too_few_voxels`: under 50 usable voxels
  - `failed_degenerate`: fewer than K distinct values, or a component or cluster collapsed
  - `failed_not_converged`: the iterative fit did not settle

  A failure means *no usable split*, which is different from a successful split where one habitat happens to
  be empty.

Why this matters: asking for more habitats can produce regions that are missing in many patients. A habitat
absent in half the cohort is a poor basis for a per-patient feature.
