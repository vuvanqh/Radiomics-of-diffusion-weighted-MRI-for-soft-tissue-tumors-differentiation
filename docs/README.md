# Documentation

This folder explains the ADC habitat-splitting part of the project: what the data looks like, how scans are
prepared, how each tumor is divided into habitats, and how those divisions are evaluated. It is written for
teammates and evaluators who know programming and statistics but not necessarily medical imaging or biology.

## Reading order

| # | Document | What it answers |
|---|---|---|
| 1 | [glossary.md](glossary.md) | What do ADC, voxel, mask, spacing, habitat... mean? Start here if any term is unfamiliar. |
| 2 | [data_overview.md](data_overview.md) | What is in the dataset, and which patients have problems? |
| 3 | [input_contract.md](input_contract.md) | Exactly which files the data-cleaning step must deliver, and the rules they must pass. |
| 4 | [resampling.md](resampling.md) | Why and how scans are put on a common voxel grid; how missing ADC values are handled. |
| 5 | [habitat_methods.md](habitat_methods.md) | The shared method grid, and the five methods: what each does, why, how to read its labels. |
| 6 | [evaluation_metrics.md](evaluation_metrics.md) | Each metric step by step, with worked examples and what it does *not* tell you. |
| 7 | [experiment_tracking.md](experiment_tracking.md) | Where runs are logged, how to compare them, and GPU use. |
| 8 | [benchmark_results_reference.md](benchmark_results_reference.md) | Every output file and column, and how to join results to other tables. |
| 9 | [adding_a_habitat_method.md](adding_a_habitat_method.md) | How to plug a new method into the same interface and evaluation. |

## Team roles

File and folder names describe their content, not who owns them. The work packages map to them as follows:

| Work package | Owns | Main touch points |
|---|---|---|
| P1: data cleaning and splits | `manifest.csv`, `cv_splits.json` | must pass [input_contract.md](input_contract.md); may replace `inputs/` |
| P2: resampling, baseline habitat methods, cluster evaluation | `src/habitat_analysis/`, `scripts/`, these docs | produces `data/resampled/` and `outputs/runs/` |
| P3: additional habitat methods | its own splitters | [adding_a_habitat_method.md](adding_a_habitat_method.md), [habitat_methods.md](habitat_methods.md) |
| P4: diagnostic benchmark | feature extraction, classifiers | [benchmark_results_reference.md](benchmark_results_reference.md) |

Feature extraction, classifier-ready habitat tables, feature selection and classifier training are not part of
this code.
