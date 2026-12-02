"""End-to-end check of the benchmark runner on a small synthetic cohort (no real data involved)."""

import importlib.util

import numpy as np
import torch

from conftest import make_case
from habitat_analysis.benchmark import HabitatBenchmark
from habitat_analysis.configuration import PROJECT_ROOT, load_config
from habitat_analysis.data_models import Fold


def synthetic_cohort(n_patients=10):
    cases = {}
    for i in range(1, n_patients + 1):
        rng = np.random.default_rng(i)
        z, y, x = np.indices((4, 16, 16))
        tumor = (x - 8) ** 2 + (y - 8) ** 2 < 49
        adc = np.where(x < 8, 600 + 40 * i, 1800) + rng.normal(0, 60, tumor.shape)
        cases[f"P{i:03d}"] = make_case(f"P{i:03d}", adc, tumor, spacing_xyz=(1.5, 1.5, 6.0))
    cases["P011"] = make_case("P011", np.full((1, 3, 3), 900.0))  # 9 voxels < 20: must fail, not crash
    return cases


def run_synthetic_benchmark():
    config = load_config("configs/habitat_benchmark.yaml")
    config["stability"] |= {"n_refits": 3}
    config["benchmark"]["min_valid_voxels"] = 20
    cases = synthetic_cohort()
    ids = sorted(cases)
    folds = [Fold(0, tuple(ids[:6]), tuple(ids[6:])), Fold(1, tuple(ids[6:]), tuple(ids[:6]))]
    benchmark = HabitatBenchmark(cases, folds, config, torch.device("cpu"), "test_run")
    methods = config["benchmark"]["methods"]
    benchmark.run(methods, [2, 3])
    return benchmark.tables(), methods, ids


def test_benchmark_produces_one_row_per_method_k_and_patient():
    tables, methods, ids = run_synthetic_benchmark()

    patients = tables["patient_metrics"]
    assert len(patients) == len(methods) * 2 * len(ids)
    assert not patients.duplicated(["method_id", "n_habitats", "patient_id"]).any()
    assert set(patients.loc[patients["patient_id"] == "P011", "status"]) == {"failed_too_few_voxels"}
    assert patients.loc[patients["status"] == "success", "silhouette"].notna().all()
    assert (patients.loc[patients["status"] == "success", "mean_pieces_per_habitat"] >= 1).all()

    stability = tables["stability_metrics"]
    assert set(stability["stability_type"]) == {"training_subset_stability", "seed_stability", "deterministic_check"}
    shells = stability[(stability["stability_type"] == "deterministic_check") & stability["ari_mean"].notna()]
    assert (shells["ari_mean"] == 1.0).all()
    cohort = stability[(stability["stability_type"] == "training_subset_stability") & (stability["patient_id"] != "P011")]
    assert (cohort["n_valid_refit_pairs"] == 3).all()  # 3 refits -> 3 pairs

    folds_table = tables["fold_metrics"]
    assert len(folds_table) == 3 * 2 * 2  # cohort methods x K x folds
    assert folds_table.loc[folds_table["method_id"] == "cohort_gmm", "bic"].notna().all()

    summary = tables["method_summary"]
    assert len(summary) == len(methods) * 2
    assert summary.loc[summary["method_id"] == "per_tumor_gmm", "bic_preferred_share"].sum() == 1.0


def test_comparison_report_renders_from_a_summary(tmp_path):
    spec = importlib.util.spec_from_file_location("compare_methods", PROJECT_ROOT / "scripts" / "compare_methods.py")
    compare_methods = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_methods)
    summary = run_synthetic_benchmark()[0]["method_summary"]
    summary.loc[summary["n_habitats"] == 3, "is_additional_check"] = True
    report = compare_methods.markdown_report(summary, [tmp_path / "run"])
    assert "| cohort_gmm |" in report and "K=3 (additional check)" in report
    compare_methods.plot_metric_by_k(summary, tmp_path / "metric_by_k.png")
    assert (tmp_path / "metric_by_k.png").stat().st_size > 10_000


def test_habitat_map_figure_renders_including_a_failed_split(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts"))  # the script imports its sibling compare_methods
    spec = importlib.util.spec_from_file_location("plot_habitat_maps", PROJECT_ROOT / "scripts" / "plot_habitat_maps.py")
    plot_habitat_maps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_habitat_maps)
    tumor = np.zeros((20, 20), bool)
    tumor[5:15, 5:15] = True
    labels = np.where(tumor, 1 + (np.indices(tumor.shape)[1] > 9), 0)
    row = {"patient_id": "P001", "caption": "P001", "adc": np.full(tumor.shape, 1000.0), "valid": tumor,
           "tumor": tumor, "labels": {"cohort_gmm": labels, "depth_shells": None}}
    plot_habitat_maps.plot_habitat_comparison([row], ["cohort_gmm", "depth_shells"], 2, tmp_path / "maps.png")
    assert (tmp_path / "maps.png").stat().st_size > 5_000
