"""Pre-run check: how long Multi-Otsu takes per fit for K = 2..5 at several histogram bin counts.

Multi-Otsu searches over combinations of K-1 cut points, so its cost grows steeply with K and the bin count.
This times one representative training fold (the same equal-per-patient sample the benchmark uses) and shows
how much the thresholds move when fewer bins are used.

Writes outputs/parameter_selection/multiotsu_bin_timing.csv.

Usage:  uv run python scripts/parameter_selection/select_multiotsu_bin_count.py [--fold 0] [--budget-seconds 30]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from habitat_analysis.configuration import load_config, project_path
from habitat_analysis.data_contract import load_cv_splits, load_manifest
from habitat_analysis.clustering.thresholding import fit_multiotsu_thresholds
from habitat_analysis.volume_io import load_resampled_cases
from habitat_analysis.voxels import sample_cohort_voxels

BIN_COUNTS = (256, 128, 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--budget-seconds", type=float, default=30.0)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = load_manifest(project_path(config["paths"]["manifest"]))
    fold = load_cv_splits(project_path(config["paths"]["cv_splits"]), manifest).folds[args.fold]
    cases = load_resampled_cases(project_path(config["paths"]["resampled_dir"]), list(fold.train)).values()
    usable = [c for c in cases if c.n_valid_voxels >= config["benchmark"]["min_valid_voxels"]]
    values = sample_cohort_voxels(usable, config["cohort_sampling"]["voxels_per_patient"],
                                  config["benchmark"]["seed"])[0][:, 0]
    settings = config["multiotsu"]

    rows = []
    for n_habitats in (2, 3, 4, 5):
        reference = None
        for n_bins in BIN_COUNTS:
            start = time.perf_counter()
            fit = fit_multiotsu_thresholds(values, n_habitats, n_bins, settings["lower_percentile"],
                                           settings["upper_percentile"])
            seconds = time.perf_counter() - start
            reference = fit.thresholds if reference is None else reference
            rows.append({"fold": args.fold, "n_habitats": n_habitats, "n_bins": n_bins, "seconds": seconds,
                         "thresholds": [round(float(t), 1) for t in fit.thresholds],
                         "max_threshold_shift_vs_256_bins": float(abs(fit.thresholds - reference).max()),
                         "bin_width_adc": (fit.histogram_range[1] - fit.histogram_range[0]) / n_bins,
                         "n_training_samples": len(values)})
            print(rows[-1])
    table = pd.DataFrame(rows)
    out_dir = project_path(config["paths"]["parameter_selection_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "multiotsu_bin_timing.csv", index=False)
    within_budget = table[(table["n_habitats"] == 5) & (table["seconds"] <= args.budget_seconds)]
    choice = int(within_budget["n_bins"].max()) if len(within_budget) else int(table["n_bins"].min())
    print(f"\nLargest bin count with a K=5 fit under {args.budget_seconds:.0f} s: {choice} "
          f"(configured: {settings['n_bins']})")


if __name__ == "__main__":
    main()
