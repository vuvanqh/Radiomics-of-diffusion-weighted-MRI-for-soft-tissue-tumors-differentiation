# ADC habitat analysis of soft-tissue tumors

Divides each tumor on diffusion MRI (ADC maps) into sub-regions ("habitats") with five methods and evaluates
how distinct, stable and available those habitats are. Documentation for readers new to the imaging side:
[docs/README.md](docs/README.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, for GPU use, an NVIDIA driver supporting CUDA 12.8+.

```
uv sync --system-certs          # --system-certs only if your network intercepts TLS certificates
uv run pytest                   # synthetic tests, no patient data needed (~15 s)
```

Put the raw data in `data/` (gitignored); see [docs/data_overview.md](docs/data_overview.md). If it lives elsewhere,
set `paths.raw_scans_dir` and `paths.clinical_spreadsheet` in the config.

## Pipeline: commands in order

| Step | Command | Writes |
|---|---|---|
| 0. Manifest + 5 cross-validation folds | `uv run python scripts/build_manifest_and_splits.py` | `inputs/` |
| 1. Inspect the source scans | `uv run python scripts/inspect_cohort.py` | `outputs/data_inspection/` |
| 2. Check the missing-ADC weight threshold (optional) | `uv run python scripts/parameter_selection/select_min_valid_weight.py` | `outputs/parameter_selection/min_valid_weight_*.csv` |
| 3. Resample ADC + masks | `uv run python scripts/resample_cohort.py` | `data/resampled/` |
| 4. Choose the Multi-Otsu bin count (optional; already done) | `uv run python scripts/parameter_selection/select_multiotsu_bin_count.py` | `outputs/parameter_selection/multiotsu_bin_timing.csv` |
| 5a. Trial benchmark on one fold | `uv run python scripts/run_habitat_benchmark.py --folds 0` | `outputs/runs/<id>/` |
| 5b. Full benchmark | `uv run python scripts/run_habitat_benchmark.py` | `outputs/runs/<id>/` |
| 6. Compare methods | `uv run python scripts/compare_methods.py` | `outputs/reports/<id>/` |
| 6b. Habitat maps side by side | `uv run python scripts/plot_habitat_maps.py --k 3` | `outputs/reports/<id>/habitat_maps_K3.png` |
| 7. CPU vs GPU (optional) | `uv run python scripts/run_habitat_benchmark.py --device-benchmark --folds 0` | `outputs/runs/<id>_device_benchmark/` |
| Browse runs | `uv run mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db` | — |
| Example for new methods | `uv run python examples/split_and_evaluate_one_patient.py P001` | — |

All settings are in [configs/habitat_benchmark.yaml](configs/habitat_benchmark.yaml). When the cleaned
`manifest.csv` and `cv_splits.json` are delivered, point `paths.manifest` and `paths.cv_splits` at them and
rerun from step 1.

## Project structure

```
project/
├── README.md                     setup and the commands to run, in order
├── pyproject.toml, uv.lock       dependencies (uv, Python 3.12, CUDA PyTorch)
├── configs/
│   └── habitat_benchmark.yaml    every setting: paths, spacing, methods, K, seeds, sampling, device
├── src/habitat_analysis/         the library
│   ├── configuration.py          config loading, project-relative paths, GPU/CPU selection
│   ├── data_contract.py          validation of the manifest and cv_splits files
│   ├── volume_io.py              read/write NRRD, load resampled patients
│   ├── voxels.py                 reproducible voxel sampling, reference voxels for stability
│   ├── data_models/              plain dataclasses: PatientCase, Fold, SplitResult, fitted-model parameters
│   ├── preprocessing/            missing-ADC policy, resampling to the common grid
│   ├── clustering/               batched GMM / K-means (GPU or CPU), Multi-Otsu thresholds
│   ├── splitters/                the HabitatSplitter interface and the five methods
│   ├── evaluation.py             separation, ARI stability, habitat availability
│   ├── benchmark.py              runs methods over folds and builds result tables
│   └── tracking.py               run folders + MLflow
├── scripts/                      pipeline steps (run in the order above)
│   └── parameter_selection/      experiments that chose the missing-ADC weight threshold and Multi-Otsu bin count
├── examples/                     minimal usage example for new methods
├── tests/                        pytest, synthetic data only
├── docs/                         documentation for teammates and evaluators
├── data/                (gitignored) patient data
│   ├── adc_data/                 raw ADC scans + segmentations
│   ├── resampled/                scans on the common grid + resampled_manifest.csv (made by step 3)
│   └── A_Diagnosis_*.xlsx        clinical spreadsheet
├── inputs/              manifest + cross-validation splits (only cv_splits.json is committed)
└── outputs/             results (only the aggregate reports/ tables and charts are committed)
    ├── data_inspection/          per-patient inspection table, tumor-outline overlay images
    ├── parameter_selection/      evidence behind the missing-ADC weight threshold and Multi-Otsu bin count
    ├── runs/                     one folder per benchmark run
    ├── reports/                  method comparison tables and charts
    └── mlflow.db                 MLflow tracking database
```

Library code lives in `src/` and does not read the config file itself; scripts read the config and pass
settings in. Patient data and generated outputs are never committed.
