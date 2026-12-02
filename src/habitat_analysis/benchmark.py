"""The habitat benchmark: fit each method on training patients, split held-out patients, and evaluate.

Produces three long-format tables (see docs/benchmark_results_reference.md for every column):

* patient_metrics   one row per (method, K, held-out patient): status, habitat sizes, separation, BIC
* fold_metrics      one row per (cohort method, K, fold): training sample, fitted parameters, BIC
* stability_metrics one row per (method, K, patient): ARI over refits on identical reference voxels

Cohort methods are fitted per outer fold on that fold's training patients and applied to its test patients.
Per-tumor and depth-shell methods need no training data; they run once per patient and are reported under
the patient's test fold, so every method has exactly one row per (K, patient).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from habitat_analysis.data_models import AssignmentSet, Fold, PatientCase, SplitResult
from habitat_analysis.evaluation import (
    adjusted_rand_stability,
    habitat_availability,
    habitat_fragmentation,
    separation_metrics,
)
from habitat_analysis.splitters import (
    COHORT_METHOD_IDS,
    CohortGMMSplitter,
    CohortKMeansSplitter,
    CohortMultiOtsuSplitter,
    DepthShellSplitter,
    HabitatSplitter,
    PerTumorGMMSplitter,
)
from habitat_analysis.volume_io import habitat_labels_to_image, write_image
from habitat_analysis.voxels import adc_features, reference_voxel_indices

MAX_REPORTED_HABITATS = 5
logger = logging.getLogger("habitat_analysis")


def build_splitter(method_id: str, n_habitats: int, config: dict, device: torch.device,
                   seed: int | None = None) -> HabitatSplitter:
    """Create a splitter with the settings from the experiment configuration."""
    seed = config["benchmark"]["seed"] if seed is None else seed
    min_valid_voxels = config["benchmark"]["min_valid_voxels"]
    gmm, kmeans, otsu = config["gaussian_mixture"], config["kmeans"], config["multiotsu"]
    cohort = {"voxels_per_patient": config["cohort_sampling"]["voxels_per_patient"], "seed": seed,
              "min_valid_voxels": min_valid_voxels, "device": device}
    gmm_settings = {"n_init": gmm["n_init"], "max_iter": gmm["max_iter"], "tol": gmm["tol"], "reg_covar": gmm["reg_covar"]}
    if method_id == "cohort_gmm":
        return CohortGMMSplitter(n_habitats, **gmm_settings, **cohort)
    if method_id == "cohort_kmeans":
        return CohortKMeansSplitter(n_habitats, n_init=kmeans["n_init"], max_iter=kmeans["max_iter"], **cohort)
    if method_id == "cohort_multiotsu":
        return CohortMultiOtsuSplitter(n_habitats, n_bins=otsu["n_bins"], lower_percentile=otsu["lower_percentile"],
                                       upper_percentile=otsu["upper_percentile"], **cohort)
    if method_id == "per_tumor_gmm":
        return PerTumorGMMSplitter(n_habitats, seed=seed, min_valid_voxels=min_valid_voxels, device=device, **gmm_settings)
    if method_id == "depth_shells":
        return DepthShellSplitter(n_habitats, min_valid_voxels)
    raise ValueError(f"Unknown method_id {method_id!r}")


class HabitatBenchmark:
    def __init__(
        self,
        cases: dict[str, PatientCase],
        folds: Sequence[Fold],
        config: dict,
        device: torch.device,
        run_id: str,
        output_dir: Path | None = None,
    ) -> None:
        self.cases, self.folds, self.config, self.device = cases, list(folds), config, device
        self.run_id, self.output_dir = run_id, output_dir
        self.seed = config["benchmark"]["seed"]
        self.additional_check = set(config["benchmark"]["additional_check_n_habitats"])
        self.test_fold = {pid: fold.fold for fold in self.folds for pid in fold.test}
        self._reference_indices: dict[str, np.ndarray] = {}
        self.patient_rows: list[dict] = []
        self.fold_rows: list[dict] = []
        self.stability_rows: list[dict] = []
        self.results: dict[tuple[str, int], list[SplitResult]] = {}  # label volumes dropped after use

    def run(self, method_ids: Sequence[str], n_habitats_values: Sequence[int]) -> None:
        grid = [(m, k) for m in method_ids for k in n_habitats_values]
        for step, (method_id, n_habitats) in enumerate(grid, start=1):
            check = "   (additional check)" if n_habitats in self.additional_check else ""
            logger.info(RULE)
            logger.info("[%d/%d]  %s   K=%d%s", step, len(grid), method_id, n_habitats, check)
            logger.info(RULE)
            started = time.perf_counter()
            if method_id in COHORT_METHOD_IDS:
                self._run_cohort_method(method_id, n_habitats)
            else:
                self._run_patient_level_method(method_id, n_habitats)
            logger.info("done in %.1f s", time.perf_counter() - started)
            logger.info("")

    # ----- cohort methods: fit per outer fold -------------------------------------------------------------

    def _run_cohort_method(self, method_id: str, n_habitats: int) -> None:
        stability = self.config["stability"]
        for fold in self.folds:
            training = [self.cases[pid] for pid in fold.train]
            started = time.perf_counter()
            splitter = build_splitter(method_id, n_habitats, self.config, self.device).fit(training)
            _log_cohort_fit(fold.fold, splitter, time.perf_counter() - started)
            self._record_cohort_fit(method_id, n_habitats, fold, splitter)
            held_out = [splitter.transform(self.cases[pid]) for pid in fold.test]
            for result in held_out:
                self._record_result(result, fold.fold)
            _log_row("held-out", _describe_results(held_out, n_habitats))

            # Training-subset stability: refit on random subsets of this fold's training patients (same subsets
            # for every method and K) and compare assignments of the fold's held-out reference voxels.
            refits: dict[str, list[AssignmentSet]] = {pid: [] for pid in fold.test}
            n_subset = round(stability["training_subset_fraction"] * len(fold.train))
            for refit in range(stability["n_refits"]):
                rng = np.random.default_rng([self.seed, fold.fold, refit])
                subset = sorted(rng.choice(fold.train, size=n_subset, replace=False))
                refit_splitter = build_splitter(method_id, n_habitats, self.config, self.device)
                refit_splitter.fit([self.cases[pid] for pid in subset])
                logger.debug("          stability refit %d/%d on %d of %d training patients", refit + 1,
                             stability["n_refits"], n_subset, len(fold.train))
                for pid in fold.test:
                    result = refit_splitter.transform(self.cases[pid])
                    if result.succeeded:
                        refits[pid].append(AssignmentSet.from_result(result, self._reference(pid)))
            for pid, sets in refits.items():
                self._record_stability(method_id, n_habitats, fold.fold, pid, "training_subset_stability", sets)
            _log_row("stability", self._describe_stability(method_id, n_habitats, fold.fold))

    def _record_cohort_fit(self, method_id: str, n_habitats: int, fold: Fold, splitter) -> None:
        parameters = splitter.fitted_parameters or {}
        row = {
            "run_id": self.run_id, "method_id": method_id, "n_habitats": n_habitats,
            "is_additional_check": n_habitats in self.additional_check, "fold": fold.fold,
            **splitter.training_summary,
            "fit_status": "success" if splitter.fit_failure is None else str(splitter.fit_failure[0]),
            "fit_failure_reason": "" if splitter.fit_failure is None else splitter.fit_failure[1],
            "bic": parameters.get("bic", np.nan),
            "bic_applicability": "applicable" if method_id == "cohort_gmm" else "not_applicable",
            "seed": self.seed,
            "fitted_parameters": json.dumps(parameters),
        }
        self.fold_rows.append(row)
        if self.output_dir is not None:
            path = self.output_dir / "fitted_models" / method_id / f"K{n_habitats}" / f"fold{fold.fold}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"params": splitter.get_params(), "fitted": parameters,
                                        "training_patients": list(fold.train)}, indent=2))

    # ----- per-tumor and geometric methods: once per patient ----------------------------------------------

    def _run_patient_level_method(self, method_id: str, n_habitats: int) -> None:
        patient_ids = sorted(self.test_fold)
        cases = [self.cases[pid] for pid in patient_ids]
        started = time.perf_counter()
        results = build_splitter(method_id, n_habitats, self.config, self.device).transform_many(cases)
        _log_row("split", f"{len(cases)} patients in {time.perf_counter() - started:.1f} s")
        _log_row("result", _describe_results(results, n_habitats))
        for result in results:
            self._record_result(result, self.test_fold[result.patient_id])

        if method_id == "depth_shells":
            # Deterministic rule: repeating it must reproduce the labels exactly. Reported as a check.
            repeats = build_splitter(method_id, n_habitats, self.config, self.device).transform_many(cases)
            for first, second in zip(results, repeats):
                sets = [AssignmentSet.from_result(r, self._reference(r.patient_id))
                        for r in (first, second) if r.succeeded]
                self._record_stability(method_id, n_habitats, self.test_fold[first.patient_id],
                                       first.patient_id, "deterministic_check", sets)
            _log_row("determinism", self._describe_stability(method_id, n_habitats))
            return

        # Seed stability: refit every tumor with different random initializations.
        seeds = [self.seed + 1000 * r for r in range(self.config["stability"]["n_refits"])]
        refits: dict[str, list[AssignmentSet]] = {pid: [] for pid in patient_ids}
        for index, seed in enumerate(seeds, start=1):
            logger.debug("          seed-stability refit %d/%d (seed %d)", index, len(seeds), seed)
            for result in build_splitter(method_id, n_habitats, self.config, self.device, seed).transform_many(cases):
                if result.succeeded:
                    refits[result.patient_id].append(AssignmentSet.from_result(result, self._reference(result.patient_id)))
        for pid, sets in refits.items():
            self._record_stability(method_id, n_habitats, self.test_fold[pid], pid, "seed_stability", sets)
        _log_row("stability", f"{self._describe_stability(method_id, n_habitats)} (refits with "
                              f"{len(seeds)} random seeds)")

    def _describe_stability(self, method_id: str, n_habitats: int, fold: int | None = None) -> str:
        rows = [r for r in self.stability_rows if r["method_id"] == method_id and r["n_habitats"] == n_habitats
                and (fold is None or r["fold"] == fold)]
        ari = np.array([r["ari_mean"] for r in rows], dtype=float)
        ari = ari[~np.isnan(ari)]
        if not ari.size:
            return f"no ARI available for {len(rows)} patients"
        pairs = np.median([r["n_valid_refit_pairs"] for r in rows])
        return (f"ARI median {np.median(ari):.2f}, min {ari.min():.2f}   "
                f"({ari.size} patients x {pairs:.0f} refit pairs)")

    # ----- shared recording -------------------------------------------------------------------------------

    def _reference(self, patient_id: str) -> np.ndarray:
        if patient_id not in self._reference_indices:
            indices = reference_voxel_indices(self.cases[patient_id],
                                              self.config["stability"]["reference_max_voxels_per_patient"], self.seed)
            self._reference_indices[patient_id] = indices
            if self.output_dir is not None:
                path = self.output_dir / "reference_voxels" / f"{patient_id}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, indices)
        return self._reference_indices[patient_id]

    def _record_result(self, result: SplitResult, fold: int) -> None:
        case = self.cases[result.patient_id]
        evaluation = self.config["evaluation"]
        row = {
            "run_id": self.run_id, "method_id": result.method_id, "n_habitats": result.n_habitats,
            "is_additional_check": result.n_habitats in self.additional_check, "fold": fold,
            "patient_id": result.patient_id, "status": str(result.status),
            "failure_reason": result.metadata.get("failure_reason", ""), "n_valid_voxels": case.n_valid_voxels,
        }
        for k in range(1, MAX_REPORTED_HABITATS + 1):
            row[f"habitat_{k}_voxels"] = result.habitat_voxel_counts.get(k, np.nan)
        row["n_empty_habitats"] = sum(c == 0 for c in result.habitat_voxel_counts.values()) if result.succeeded else np.nan
        row["separation_feature_space"] = evaluation["feature_space"]
        if result.succeeded:
            labels = result.habitat_labels.ravel()[case.valid_voxel_flat_indices()]
            scores = separation_metrics(labels, adc_features(case), evaluation["max_samples_per_patient"],
                                        self.seed, case.patient_id, self.device)
        else:
            scores = {"n_samples_used": 0, "n_labels_present": 0, "calinski_harabasz": np.nan,
                      "silhouette": np.nan, "davies_bouldin": np.nan, "undefined_reason": "transform failed"}
        row |= {"calinski_harabasz": scores["calinski_harabasz"], "silhouette": scores["silhouette"],
                "davies_bouldin": scores["davies_bouldin"], "separation_n_samples": scores["n_samples_used"],
                "separation_n_habitats_present": scores["n_labels_present"],
                "separation_undefined_reason": scores["undefined_reason"]}
        row |= (habitat_fragmentation(result.habitat_labels, result.n_habitats) if result.succeeded
                else {"mean_pieces_per_habitat": np.nan, "largest_piece_share": np.nan})
        is_per_tumor_gmm = result.method_id == "per_tumor_gmm"
        row["bic"] = result.metadata.get("bic", np.nan) if is_per_tumor_gmm else np.nan
        row["bic_applicability"] = {"per_tumor_gmm": "per_patient", "cohort_gmm": "per_fold_see_fold_metrics"}.get(
            result.method_id, "not_applicable")
        self.patient_rows.append(row)

        if result.succeeded and self.output_dir is not None and self.config["benchmark"]["save_habitat_maps"] \
                and case.reference_image is not None:
            path = self.output_dir / "habitat_maps" / result.method_id / f"K{result.n_habitats}" / f"{result.patient_id}.nrrd"
            write_image(habitat_labels_to_image(result.habitat_labels, case.reference_image), path)
        self.results.setdefault((result.method_id, result.n_habitats), []).append(
            dataclasses.replace(result, habitat_labels=None))

    def _record_stability(self, method_id, n_habitats, fold, patient_id, stability_type, sets) -> None:
        scores = adjusted_rand_stability(sets)
        self.stability_rows.append({
            "run_id": self.run_id, "method_id": method_id, "n_habitats": n_habitats,
            "is_additional_check": n_habitats in self.additional_check, "stability_type": stability_type,
            "fold": fold, "patient_id": patient_id,
            "n_reference_voxels": int(self._reference(patient_id).size),
            "n_successful_refits": len(sets), **scores,
        })

    # ----- tables -------------------------------------------------------------------------------------------

    def tables(self) -> dict[str, pd.DataFrame]:
        patients = pd.DataFrame(self.patient_rows)
        folds = pd.DataFrame(self.fold_rows)
        stability = pd.DataFrame(self.stability_rows)
        return {"patient_metrics": patients, "fold_metrics": folds, "stability_metrics": stability,
                "method_summary": self.method_summary(patients, folds, stability)}

    def method_summary(self, patients: pd.DataFrame, folds: pd.DataFrame, stability: pd.DataFrame) -> pd.DataFrame:
        evaluation = self.config["evaluation"]
        required = self.config["benchmark"]["required_n_habitats"]
        bic_preference = _bic_preferences(patients, folds, required)
        rows = []
        for (method_id, n_habitats), results in self.results.items():
            group = patients[(patients["method_id"] == method_id) & (patients["n_habitats"] == n_habitats)]
            ok = group[group["status"] == "success"]
            availability = habitat_availability(results, n_habitats, evaluation["tiny_habitat_fraction"],
                                                evaluation["tiny_habitat_min_voxels"])
            row = {"run_id": self.run_id, "method_id": method_id, "n_habitats": n_habitats,
                   "is_additional_check": n_habitats in self.additional_check,
                   **{k: v for k, v in availability.items() if k != "failed_transforms_by_status"},
                   "failed_transforms_by_status": json.dumps(availability["failed_transforms_by_status"])}
            for metric in ("silhouette", "calinski_harabasz", "davies_bouldin", "mean_pieces_per_habitat",
                           "largest_piece_share"):
                values = ok[metric].dropna()
                row[f"{metric}_median"] = values.median() if len(values) else np.nan
                row[f"{metric}_q1"] = values.quantile(0.25) if len(values) else np.nan
                row[f"{metric}_q3"] = values.quantile(0.75) if len(values) else np.nan
                row[f"{metric}_n_defined"] = len(values)
            row |= bic_preference.get((method_id, n_habitats), {"bic_summary": np.nan, "bic_preferred_share": np.nan,
                                                                "bic_preference_basis": "not_applicable"})
            stab = stability[(stability["method_id"] == method_id) & (stability["n_habitats"] == n_habitats)] \
                if len(stability) else stability
            ari = stab["ari_mean"].dropna() if len(stab) else pd.Series(dtype=float)
            row |= {
                "stability_type": stab["stability_type"].iloc[0] if len(stab) else "",
                "ari_median": ari.median() if len(ari) else np.nan,
                "ari_q1": ari.quantile(0.25) if len(ari) else np.nan,
                "ari_q3": ari.quantile(0.75) if len(ari) else np.nan,
                "ari_n_patients": len(ari),
                "median_n_valid_refit_pairs": stab["n_valid_refit_pairs"].median() if len(stab) else np.nan,
            }
            rows.append(row)
        return pd.DataFrame(rows).sort_values(["is_additional_check", "method_id", "n_habitats"]).reset_index(drop=True)


RULE = "-" * 78
LABEL_WIDTH = 11


def _log_row(label: str, text: str, prefix: str = "        ") -> None:
    """One aligned log line: an indent (or 'fold N'), a fixed-width label, then the text."""
    logger.info("%s%-*s %s", prefix, LABEL_WIDTH, label, text)


def _habitat_table(parameters: dict) -> list[str]:
    """Fitted values per habitat (H1 = lowest ADC), as aligned text rows."""
    if "means" in parameters:  # Gaussian mixture
        rows = ["       mean ADC   spread   share"]
        rows += [f"H{k}  {m:>9.0f} {s:>8.0f} {w:>7.0%}" for k, (m, s, w) in enumerate(
            zip(parameters["means"], parameters["standard_deviations"], parameters["weights"]), start=1)]
        return rows
    if "centers" in parameters:  # K-means
        sizes = parameters["cluster_sizes"]
        return ["       center ADC   share"] + [
            f"H{k}  {c:>11.0f} {n / sum(sizes):>7.0%}" for k, (c, n) in enumerate(zip(parameters["centers"], sizes), 1)]
    if "thresholds" in parameters:  # Multi-Otsu
        edges = [None, *parameters["thresholds"], None]
        rows = ["       ADC range"]
        for k in range(1, len(edges)):
            low, high = edges[k - 1], edges[k]
            low_text = f"> {low:.0f}" if low is not None else ""
            high_text = f"<= {high:.0f}" if high is not None else ""
            rows.append(f"H{k}     {low_text}{' and ' if low_text and high_text else ''}{high_text}")
        return rows
    return []


def _log_cohort_fit(fold: int, splitter, seconds: float) -> None:
    summary = splitter.training_summary
    prefix = f"fold {fold}  "
    if splitter.fit_failure is not None:
        logger.warning("%s cohort fit FAILED (%s: %s)", prefix, *splitter.fit_failure)
        return
    parameters = splitter.fitted_parameters
    fit_text = (f"{summary['n_training_patients_used']} training patients, {summary['n_training_samples']:,} "
                f"voxels, {seconds:.2f} s")
    if "n_iterations" in parameters:
        fit_text += f", {parameters['n_iterations']} iterations, " + ("converged" if parameters["converged"]
                                                                    else "NOT converged")
    _log_row("fit", fit_text, prefix)
    for index, row in enumerate(_habitat_table(parameters)):
        _log_row("habitats" if index == 0 else "", row)
    if "bic" in parameters:
        _log_row("BIC", f"{parameters['bic']:,.0f}   (lower = better; compare K within this fold only)")


def _describe_results(results: Sequence[SplitResult], n_habitats: int) -> str:
    failed = [f"{r.patient_id} ({str(r.status).removeprefix('failed_')})" for r in results if not r.succeeded]
    successes = [r for r in results if r.succeeded]
    empty = sum(count == 0 for r in successes for count in r.habitat_voxel_counts.values())
    requested = len(successes) * n_habitats
    text = (f"{len(successes)}/{len(results)} patients split   |   empty habitats {empty}/{requested}"
            f" ({empty / requested:.0%})" if requested else f"0/{len(results)} patients split")
    return text + (f"   |   failed: {', '.join(failed)}" if failed else "")


def _bic_preferences(patients: pd.DataFrame, folds: pd.DataFrame, required: Sequence[int]) -> dict:
    """Which K the BIC prefers, compared only on identical observations within one fitting scope.

    Cohort GMM: per fold, all K were fitted on the same training sample -> share of folds where K has the
    lowest BIC among the required K. Per-tumor GMM: per patient (same voxels for every K) -> share of
    patients where K has the lowest BIC among the required K (patients that succeeded at every required K).
    """
    preferences: dict = {}
    if len(folds) and (folds["method_id"] == "cohort_gmm").any():
        cohort = folds[(folds["method_id"] == "cohort_gmm") & folds["n_habitats"].isin(required)]
        table = cohort.pivot(index="fold", columns="n_habitats", values="bic").dropna()
        best = table.idxmin(axis=1) if len(table) else pd.Series(dtype=int)
        for k in folds.loc[folds["method_id"] == "cohort_gmm", "n_habitats"].unique():
            preferences[("cohort_gmm", int(k))] = {
                "bic_summary": folds[(folds["method_id"] == "cohort_gmm") & (folds["n_habitats"] == k)]["bic"].mean(),
                "bic_preferred_share": float((best == k).mean()) if k in required and len(best) else np.nan,
                "bic_preference_basis": "share of folds (same training sample for every K)",
            }
    per_tumor = patients[(patients["method_id"] == "per_tumor_gmm") & (patients["status"] == "success")]
    if len(per_tumor):
        table = per_tumor[per_tumor["n_habitats"].isin(required)].pivot(
            index="patient_id", columns="n_habitats", values="bic").dropna()
        best = table.idxmin(axis=1) if len(table) else pd.Series(dtype=int)
        for k in per_tumor["n_habitats"].unique():
            preferences[("per_tumor_gmm", int(k))] = {
                "bic_summary": per_tumor.loc[per_tumor["n_habitats"] == k, "bic"].median(),
                "bic_preferred_share": float((best == k).mean()) if k in required and len(best) else np.nan,
                "bic_preference_basis": "share of patients (same voxels for every K)",
            }
    return preferences
