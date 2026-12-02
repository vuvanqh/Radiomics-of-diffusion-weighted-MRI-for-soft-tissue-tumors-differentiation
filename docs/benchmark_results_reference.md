# Benchmark results reference

All tables are CSV in `outputs/runs/<run_id>/metrics/`. Join keys are `run_id`, `method_id`, `n_habitats`,
`fold` and `patient_id`.

## patient_metrics.csv: one row per (method, K, held-out patient)

Cohort methods produce each patient's row from the fold where that patient is held out. Per-tumor GMM and
depth shells do not depend on folds; they also have one row per patient, labelled with the patient's test
fold.

| Column | Meaning |
|---|---|
| `run_id` | Run folder name. |
| `method_id` | See the grid in [habitat_methods.md](habitat_methods.md). |
| `n_habitats` | K. |
| `is_additional_check` | True for K values outside the required grid (K = 5). |
| `fold` | Outer fold in which the patient is held out. |
| `patient_id` | `P###`. |
| `status` | `success`, `failed_too_few_voxels`, `failed_degenerate`, or `failed_not_converged`. |
| `failure_reason` | Text explanation when not successful. |
| `n_valid_voxels` | Usable ADC voxels in this patient after resampling. |
| `habitat_1_voxels` … `habitat_5_voxels` | Voxel count per habitat (1.5 × 1.5 × 6 mm = 0.0135 ml each). 0 = empty; blank = K smaller than that index. |
| `n_empty_habitats` | Requested habitats with 0 voxels (blank if failed). |
| `separation_feature_space` | `adc`. |
| `calinski_harabasz`, `silhouette`, `davies_bouldin` | Separation in ADC space (see [evaluation_metrics.md](evaluation_metrics.md)); NaN if undefined. |
| `separation_n_samples` | Voxels used (seeded sample, up to 2000). |
| `separation_n_habitats_present` | Habitats present in that sample. |
| `separation_undefined_reason` | Why a metric is NaN. |
| `mean_pieces_per_habitat` | Average number of separate pieces (3D connected components) per non-empty habitat; 1 = solid regions. |
| `largest_piece_share` | Average share of each habitat's voxels in its largest piece; 1 = one region, lower = scattered. |
| `bic` | Per-tumor GMM only: BIC of this patient's fit. |
| `bic_applicability` | `per_patient`, `per_fold_see_fold_metrics` (cohort GMM), or `not_applicable`. |

## fold_metrics.csv: one row per (cohort method, K, fold)

| Column | Meaning |
|---|---|
| `n_training_patients`, `n_training_patients_used` | Training patients in the fold, and how many had enough usable voxels. |
| `n_training_samples` | Pooled voxels (up to 2000 per patient). |
| `fit_status`, `fit_failure_reason` | Whether the cohort model could be fitted. |
| `bic`, `bic_applicability` | Cohort GMM: BIC on the training sample (same sample for every K in a fold). |
| `seed` | Base seed. |
| `fitted_parameters` | JSON. GMM: means, standard deviations, weights, log-likelihood. K-means: centers, sizes, inertia. Multi-Otsu: thresholds, histogram range, bins, clipped share. Ordered habitat 1 → K. |

Full parameters and the training patient list are also in `fitted_models/<method>/K<k>/fold<f>.json`.

## stability_metrics.csv: one row per (method, K, patient)

| Column | Meaning |
|---|---|
| `stability_type` | `training_subset_stability` (cohort methods), `seed_stability` (per-tumor GMM), `deterministic_check` (depth shells). **Do not pool different types.** |
| `fold` | The patient's test fold (the fold whose training patients were subsampled, for cohort methods). |
| `n_reference_voxels` | Number of fixed voxels compared (up to 5000; indices in `reference_voxels/`). |
| `n_successful_refits` | Refits that produced a usable split (of 5). |
| `n_valid_refit_pairs` | Pairwise comparisons available (10 when all 5 succeed). |
| `ari_mean`, `ari_min` | Mean and worst pairwise adjusted Rand index. |

## method_summary.csv: one row per (method, K)

- **Availability:** `n_transforms`, `n_successful_transforms`, `n_failed_transforms`,
  `failed_transforms_by_status` (JSON), `n_requested_habitats`, `n_empty_habitats`, `empty_habitat_rate`,
  `pct_patients_with_empty_habitat`, `n_tiny_habitats`, `tiny_habitat_rate`.
- **Separation and fragmentation:** `<metric>_median`, `_q1`, `_q3` and `_n_defined` for silhouette, Calinski-Harabasz, Davies-Bouldin, `mean_pieces_per_habitat` and `largest_piece_share`, over successful held-out patients.
- **BIC:** `bic_summary` (cohort: mean over folds; per-tumor: median over patients), `bic_preferred_share`
  (share of folds or patients where this K has the lowest BIC among the required K), and
  `bic_preference_basis`.
- **Stability:** `stability_type`, `ari_median`, `ari_q1`, `ari_q3`, `ari_n_patients`,
  `median_n_valid_refit_pairs`.

## Other outputs

- `habitat_maps/<method>/K<k>/<patient>.nrrd`: uint8 label maps on the resampled grid
  (`data/resampled/<patient>/adc.nrrd`), for feature extraction.
- `device_benchmark.csv` and `device_label_agreement.csv` (device-benchmark runs only): time, peak memory, and
  voxel-level CPU/GPU agreement.

## Reproducing

Every row has `run_id`. That run folder's `config.yaml` (resampling and benchmark settings, seeds) and
`environment.json` (git commit, package versions, device) are enough to rerun it.
