"""Build the analysis inputs from the raw data: the patient manifest and the cross-validation splits.

Writes inputs/manifest.csv, inputs/cv_splits.json and inputs/id_reconciliation.csv.
These follow the input contract in src/habitat_analysis/data_contract.py, so the real files can replace them
without code changes. The folder is gitignored because it holds patient IDs and diagnosis labels.
Exclusion and label choices made here are listed in docs/input_contract.md for the data-cleaning owner to confirm.

Usage:  uv run python scripts/build_manifest_and_splits.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from habitat_analysis.configuration import load_config, project_path
from habitat_analysis.data_contract import canonical_patient_id, load_cv_splits, load_manifest

N_FOLDS = 5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    config = load_config(parser.parse_args().config)
    manifest_path = project_path(config["paths"]["manifest"])
    splits_path = project_path(config["paths"]["cv_splits"])
    out_dir = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    scans_dir = project_path(config["paths"]["raw_scans_dir"])

    def manifest_relative(path: Path) -> str:  # the manifest resolves paths relative to its own folder
        return Path(os.path.relpath(path, out_dir)).as_posix()

    clinical = pd.read_excel(project_path(config["paths"]["clinical_spreadsheet"]))
    clinical["patient_id"] = clinical["patient_id"].map(canonical_patient_id)
    clinical["label_conflict"] = (clinical["malignant_code"] == 1) != (clinical["behavior_label"] == "malignant")
    scan_ids = sorted(p.name for p in scans_dir.iterdir() if p.is_dir())

    all_ids = sorted(set(scan_ids) | set(clinical["patient_id"]))
    rows = []
    for pid in all_ids:
        has_scan = pid in scan_ids
        clinical_row = clinical[clinical["patient_id"] == pid]
        has_label = len(clinical_row) == 1
        reasons = []
        if not has_scan:
            reasons.append("no scan folder")
        if not has_label:
            reasons.append("no row in clinical spreadsheet")
        if has_label and int(clinical_row["include_in_analysis"].iloc[0]) != 1:
            reasons.append("include_in_analysis=0 in spreadsheet")
        rows.append({
            "patient_id": pid,
            "adc_path": manifest_relative(scans_dir / pid / f"{pid}_ADC_x10minus6.nrrd") if has_scan else "",
            "mask_path": manifest_relative(scans_dir / pid / f"{pid}_SEG_ADCspace.nrrd") if has_scan else "",
            "diagnosis_label": int(clinical_row["malignant_code"].iloc[0]) if has_label else pd.NA,
            "include_in_analysis": int(not reasons),
            "exclusion_reason": "; ".join(reasons),
            "has_scan": has_scan,
            "has_clinical_row": has_label,
            "label_conflict_malignant_code_vs_behavior_label": bool(clinical_row["label_conflict"].iloc[0]) if has_label else False,
        })
    reconciliation = pd.DataFrame(rows)
    reconciliation.to_csv(out_dir / "id_reconciliation.csv", index=False)

    manifest = reconciliation[reconciliation["has_scan"]].drop(columns=["has_scan", "has_clinical_row"])
    manifest.to_csv(manifest_path, index=False)

    included = manifest[manifest["include_in_analysis"] == 1].reset_index(drop=True)
    seed = int(config["benchmark"]["seed"])
    folds = []
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(included, included["diagnosis_label"].astype(int))):
        folds.append({
            "fold": fold,
            "train": sorted(included.loc[train_idx, "patient_id"]),
            "test": sorted(included.loc[test_idx, "patient_id"]),
        })
    splits = {
        "schema_version": 1,
        "id_column": "patient_id",
        "n_folds": N_FOLDS,
        "seed": seed,
        "stratified_on": "diagnosis_label (malignant_code)",
        "note": "Built by scripts/build_manifest_and_splits.py from the raw data.",
        "folds": folds,
    }
    splits_path.write_text(json.dumps(splits, indent=2))

    # Round-trip through the contract validators so these files obey the input contract.
    load_cv_splits(splits_path, load_manifest(manifest_path))
    print(f"Included {len(included)} patients; excluded {int((reconciliation['include_in_analysis'] == 0).sum())}.")
    print(reconciliation.loc[reconciliation["include_in_analysis"] == 0, ["patient_id", "exclusion_reason"]].to_string(index=False))
    conflicts = reconciliation.loc[reconciliation["label_conflict_malignant_code_vs_behavior_label"], "patient_id"]
    print("Label conflicts (malignant_code vs behavior_label):", conflicts.tolist())
    print(f"Wrote {manifest_path}, {splits_path}")


if __name__ == "__main__":
    main()
