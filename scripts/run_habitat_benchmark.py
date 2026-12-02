"""Stages 4-6: run every habitat method at every K over the cross-validation folds, evaluate, and log the run.

Normal run (all folds, all methods, K = required + additional check):
    uv run python scripts/run_habitat_benchmark.py

Quick trial on one fold:
    uv run python scripts/run_habitat_benchmark.py --folds 0

Same workload on CPU and on GPU, measuring time, peak memory and label agreement:
    uv run python scripts/run_habitat_benchmark.py --device-benchmark --folds 0

Outputs go to outputs/runs/<timestamp>_<run_name>/ and are mirrored to MLflow (outputs/mlflow.db).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import SimpleITK as sitk
import torch
from sklearn.metrics import adjusted_rand_score

from habitat_analysis.benchmark import HabitatBenchmark
from habitat_analysis.configuration import device_description, load_config, project_path, resolve_device
from habitat_analysis.data_contract import load_cv_splits, load_manifest
from habitat_analysis.tracking import start_run
from habitat_analysis.volume_io import load_resampled_cases


def load_inputs(config: dict, fold_ids: list[int] | None):
    manifest = load_manifest(project_path(config["paths"]["manifest"]))
    splits = load_cv_splits(project_path(config["paths"]["cv_splits"]), manifest)
    folds = [f for f in splits.folds if fold_ids is None or f.fold in fold_ids]
    patient_ids = sorted({pid for f in folds for pid in (*f.train, *f.test)})
    return load_resampled_cases(project_path(config["paths"]["resampled_dir"]), patient_ids), folds


def benchmark_grid(config: dict, methods: list[str] | None) -> tuple[list[str], list[int]]:
    settings = config["benchmark"]
    return methods or settings["methods"], settings["required_n_habitats"] + settings["additional_check_n_habitats"]


def run_benchmark(config: dict, fold_ids: list[int] | None, methods: list[str] | None) -> None:
    device = resolve_device(config["compute"]["device"])
    cases, folds = load_inputs(config, fold_ids)
    method_ids, n_habitats_values = benchmark_grid(config, methods)
    run_config = config | {"run_selection": {"folds": [f.fold for f in folds], "methods": method_ids,
                                             "n_habitats": n_habitats_values}}
    with start_run(config["run_name"], run_config, project_path(config["paths"]["runs_dir"]),
                   project_path(config["paths"]["mlflow_database"]), config["experiment_name"],
                   device_description(device), config["logging"]["level"]) as run:
        resampled_manifest = project_path(config["paths"]["resampled_dir"]) / "resampled_manifest.csv"
        if resampled_manifest.exists():  # records the resampling settings the results depend on
            run.write_table(pd.read_csv(resampled_manifest), "inputs/resampled_manifest.csv")
        run.logger.info("Device %s; %d patients; folds %s", device, len(cases), [f.fold for f in folds])
        started = time.perf_counter()
        benchmark = HabitatBenchmark(cases, folds, config, device, run.run_id, run.run_dir)
        benchmark.run(method_ids, n_habitats_values)
        tables = benchmark.tables()
        for name, table in tables.items():
            run.write_table(table, f"metrics/{name}.csv")
        run.logger.info("Benchmark finished in %.1f s", time.perf_counter() - started)
        summary = tables["method_summary"]
        log_summary_table(run.logger, summary)
        for row in summary.itertuples():
            prefix = f"{row.method_id}.K{row.n_habitats}"
            run.log_metrics({f"{prefix}.silhouette_median": row.silhouette_median,
                             f"{prefix}.empty_habitat_rate": row.empty_habitat_rate,
                             f"{prefix}.ari_median": row.ari_median,
                             f"{prefix}.n_failed_transforms": row.n_failed_transforms})
        run.logger.info("Next: uv run python scripts/compare_methods.py --runs %s", run.run_dir)


def log_summary_table(logger, summary: pd.DataFrame) -> None:
    """Compact overview of every method and K, so the end of run.log can be read at a glance."""
    table = pd.DataFrame({
        "method": summary["method_id"],
        "K": summary["n_habitats"].astype(str) + np.where(summary["is_additional_check"], "*", ""),
        "split": summary["n_successful_transforms"].astype(str) + "/" + summary["n_transforms"].astype(str),
        "empty": summary["empty_habitat_rate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "-"),
        "silhouette": summary["silhouette_median"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-"),
        "ARI": summary["ari_median"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-"),
        "pieces/habitat": summary["mean_pieces_per_habitat_median"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "-"),
        "stability type": summary["stability_type"],
    })
    logger.info("")
    logger.info("SUMMARY (medians over held-out patients; * = additional check; details in metrics/)")
    for line in table.to_string(index=False).splitlines():
        logger.info("  %s", line)


def peak_process_memory_bytes() -> int:
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))  # peak working set on Windows; current RSS elsewhere


def device_benchmark_child(config: dict, fold_ids: list[int] | None, methods, device_name: str, output: Path) -> None:
    """Run the workload on one device in a fresh process and save timing, memory and labels."""
    device = resolve_device(device_name)
    cases, folds = load_inputs(config, fold_ids)
    method_ids, n_habitats_values = benchmark_grid(config, methods)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    memory_after_loading = peak_process_memory_bytes()
    config = config | {"benchmark": config["benchmark"] | {"save_habitat_maps": True}}
    started = time.perf_counter()
    benchmark = HabitatBenchmark(cases, folds, config, device, f"device_benchmark_{device_name}", output.parent / device_name)
    benchmark.run(method_ids, n_habitats_values)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started  # includes writing the habitat maps, identically on both devices
    output.write_text(json.dumps({
        "device": str(device), "elapsed_seconds": elapsed,
        "peak_process_memory_gb": peak_process_memory_bytes() / 1e9,
        "process_memory_after_loading_gb": memory_after_loading / 1e9,
        "peak_gpu_memory_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
        **device_description(device),
    }))


def run_device_benchmark(config: dict, config_path: str, fold_ids, methods) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Device benchmark needs a CUDA GPU")
    with start_run("device_benchmark", config, project_path(config["paths"]["runs_dir"]),
                   project_path(config["paths"]["mlflow_database"]), config["experiment_name"],
                   device_description(torch.device("cuda"))) as run, tempfile.TemporaryDirectory() as scratch:
        reports = {}
        for device_name in ("cpu", "cuda"):
            output = Path(scratch) / f"{device_name}.json"
            command = [sys.executable, __file__, "--config", config_path, "--benchmark-device", device_name,
                       "--benchmark-output", str(output)]
            if fold_ids is not None:
                command += ["--folds", *map(str, fold_ids)]
            if methods:
                command += ["--methods", *methods]
            run.logger.info("Running workload on %s", device_name)
            subprocess.run(command, check=True)
            reports[device_name] = json.loads(output.read_text())
        agreement = _label_agreement(Path(scratch) / "cpu" / "habitat_maps", Path(scratch) / "cuda" / "habitat_maps")
        rows = [{"device": name, **report} for name, report in reports.items()]
        table = pd.DataFrame(rows)
        table["speedup_vs_cpu"] = table.loc[table["device"] == "cpu", "elapsed_seconds"].iloc[0] / table["elapsed_seconds"]
        run.write_table(table, "metrics/device_benchmark.csv")
        run.write_table(agreement, "metrics/device_label_agreement.csv")
        run.log_metrics({"cpu_seconds": table["elapsed_seconds"].iloc[0], "cuda_seconds": table["elapsed_seconds"].iloc[1]})
        run.logger.info("\n%s\n%s", table.to_string(index=False), agreement.to_string(index=False))


def _label_agreement(cpu_maps: Path, cuda_maps: Path) -> pd.DataFrame:
    """Voxel-by-voxel comparison of the habitat maps each device produced for the same patients."""
    rows = []
    for cpu_path in sorted(cpu_maps.rglob("*.nrrd")):
        relative = cpu_path.relative_to(cpu_maps)
        cuda_path = cuda_maps / relative
        method_id, k_folder, patient_file = relative.parts
        row = {"method_id": method_id, "n_habitats": int(k_folder[1:]), "patient_id": patient_file[:-5]}
        if not cuda_path.exists():
            rows.append(row | {"both_succeeded": False})
            continue
        a = sitk.GetArrayFromImage(sitk.ReadImage(str(cpu_path))).ravel()
        b = sitk.GetArrayFromImage(sitk.ReadImage(str(cuda_path))).ravel()
        inside = (a > 0) | (b > 0)
        rows.append(row | {"both_succeeded": True, "share_identical_voxels": float((a[inside] == b[inside]).mean()),
                           "ari": adjusted_rand_score(a[inside], b[inside])})
    table = pd.DataFrame(rows)
    return table.groupby(["method_id", "n_habitats"]).agg(
        n_patients=("patient_id", "size"), share_both_succeeded=("both_succeeded", "mean"),
        median_share_identical_voxels=("share_identical_voxels", "median"),
        min_share_identical_voxels=("share_identical_voxels", "min"), min_ari=("ari", "min"),
    ).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    parser.add_argument("--folds", type=int, nargs="+", help="only these outer folds (default: all)")
    parser.add_argument("--methods", nargs="+", help="only these method IDs (default: config benchmark.methods)")
    parser.add_argument("--device-benchmark", action="store_true", help="run the same workload on CPU and CUDA")
    parser.add_argument("--benchmark-device", help=argparse.SUPPRESS)
    parser.add_argument("--benchmark-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.benchmark_device:
        device_benchmark_child(config, args.folds, args.methods, args.benchmark_device, args.benchmark_output)
    elif args.device_benchmark:
        run_device_benchmark(config, args.config, args.folds, args.methods)
    else:
        run_benchmark(config, args.folds, args.methods)


if __name__ == "__main__":
    main()
