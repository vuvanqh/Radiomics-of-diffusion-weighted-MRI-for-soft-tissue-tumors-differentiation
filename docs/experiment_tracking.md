# Experiment tracking

Every benchmark run is logged twice:

1. **A run folder** (the source of truth, plain files):

   ```
   outputs/runs/<YYYYMMDD-HHMMSS>_<run_name>/
   ├── config.yaml              the exact configuration, plus which folds/methods/K were run
   ├── environment.json         git commit and uncommitted-changes flag, Python and package versions, GPU
   ├── run.log                  everything printed during the run, with timestamps
   ├── inputs/resampled_manifest.csv   resampling settings and quality flags the results depend on
   ├── metrics/                 result tables (see benchmark_results_reference.md)
   ├── fitted_models/<method>/K<k>/fold<f>.json   cohort model parameters + training patient list
   ├── reference_voxels/<patient>.npy             voxel indices used for stability
   └── habitat_maps/<method>/K<k>/<patient>.nrrd  label maps of held-out patients
   ```

2. **MLflow** (`outputs/mlflow.db`, a local SQLite file): the same parameters, headline metrics per method
   and K, and the metric tables as artifacts. It is for browsing and comparing runs side by side:

   ```
   uv run mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
   ```

   Then open http://127.0.0.1:5000. Select runs and click *Compare*. Nothing downstream needs MLflow; the run
   folder has everything.

## What `run.log` shows

`logging.level` in the config controls the detail:

- **INFO** (default), for every method and K:
  - for each fold: what the cohort model was fitted on (patients, voxels, seconds) and the fitted values (GMM
    means, spreads, weights, BIC, EM iterations; K-means centers; Multi-Otsu thresholds)
  - how many held-out patients succeeded, which failed and why, and how many habitats came out empty
  - the stability result per fold, or per seed for the per-tumor GMM
  - timings
- **DEBUG**: everything above, plus the inside of each GMM/K-means fit. That means every restart, and every
  10th iteration within it, showing the mean log-likelihood per voxel (GMM) or the center shift (K-means) and
  how many of the batched tumors have converged.

  DEBUG logs are large, because the full run performs thousands of fits. Use them with `--folds 0` or
  `--methods`.

The number of iterations each fit used is also stored in the results: `n_iterations` in
`fitted_models/*.json` and in the per-tumor fit metadata.

`run_id` (the run folder name) appears in every result row, so results can always be traced back to the
configuration and code version that produced them.

## Comparing methods

```
uv run python scripts/compare_methods.py                     # latest run
uv run python scripts/compare_methods.py --runs outputs/runs/<A> outputs/runs/<B> --name combined
```

This writes `outputs/reports/<name>/`:
- `method_comparison.md`: one table per metric, methods as rows and K as columns, median (IQR)
- `method_comparison.csv`: every summary column
- `metric_by_k.png`: one panel per metric, one line per method, K on the x axis, the additional-check K
  shaded

Each method keeps a fixed color and marker. Runs from another team's methods in the same format can be passed
together with `--runs`.

## Reproducing a run

Use the `config.yaml` from the run folder, check out the `git_commit` from `environment.json`, and run
`scripts/run_habitat_benchmark.py --config <that config>`. Seeds for sampling, initialization and stability
subsets are all derived from `benchmark.seed` and the patient ID, fold and refit index, so a rerun produces
the same numbers on the same device.

## Compute device (GPU)

Target machine: NVIDIA RTX 5090 Laptop GPU (24 GB, compute capability 12.0 "Blackwell"), Windows.

### What runs where

| Work | Backend | Why |
|---|---|---|
| GMM (EM) and K-means, batched across tumors | PyTorch (`clustering/torch_clustering.py`) | Per-tumor fits plus stability refits come to thousands of small fits; one tensor pass fits a whole batch of tumors. |
| Silhouette, Calinski–Harabasz, Davies–Bouldin | PyTorch (`evaluation.py`) | Pairwise distances are GPU-friendly. |
| Voxel sampling, label prediction | NumPy / PyTorch | Cheap either way. |
| Resampling | SimpleITK, multithreaded CPU | Linear interpolation in SimpleITK; fast and runs once. |
| Distance transform, Multi-Otsu, ARI | SciPy / scikit-image / scikit-learn (CPU) | Milliseconds per patient; a GPU version would add a dependency for no gain. |

RAPIDS cuML (GPU scikit-learn) has no native Windows build, so the GMM and K-means are implemented directly in
PyTorch. Tests check them against scikit-learn (same means, weights, BIC and partitions) and check CPU against
CUDA results.

`compute.device: auto` uses CUDA when available, otherwise the CPU with the same code. The device actually
used is written to `environment.json` and MLflow.

### Installation

`pyproject.toml` pulls PyTorch from the CUDA 12.8 wheel index, the first that supports Blackwell GPUs:

```
uv sync --system-certs        # --system-certs only if your network intercepts TLS
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Reproducibility across devices

Random initialization uses one CPU random generator per tumor, so CPU and GPU start from identical points, and
a tumor's fit does not depend on which other tumors share its batch. Results can still differ in the last
float32 digits. Where a fit is ill-posed (more components than natural groups), such tiny differences can
move the stopping point, which is the same effect seed stability measures.

### Measuring the speed-up

```
uv run python scripts/run_habitat_benchmark.py --device-benchmark --folds 0
```

This runs the identical workload (same fold, methods, K values, seeds and voxel samples) in a fresh process
per device. It writes `metrics/device_benchmark.csv` (elapsed time, peak process memory, peak GPU memory) and
`metrics/device_label_agreement.csv` (share of identical voxels and ARI between the CPU and GPU habitat maps).

Silhouette uses a 2000-voxel sample per patient by default. Setting `evaluation.max_samples_per_patient: null`
uses every voxel. That is a separate, much heavier experiment: the largest tumor alone means billions of
pairwise distances. Chunking bounds the memory but not the work.
