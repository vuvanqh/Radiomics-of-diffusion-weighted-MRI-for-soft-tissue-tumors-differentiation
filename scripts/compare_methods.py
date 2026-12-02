"""Side-by-side comparison of all habitat methods from one or more benchmark runs.

Reads metrics/method_summary.csv from each run folder (runs produced by other teams' methods in the same
format can be combined) and writes, to outputs/reports/<name>/:

    method_comparison.csv   one row per (method, K) with every summary metric
    method_comparison.md    readable tables: methods as rows, K as columns, one table per metric
    metric_by_k.png         small multiples: one panel per metric, one line per method, K on the x axis

Usage:
    uv run python scripts/compare_methods.py                          # latest run
    uv run python scripts/compare_methods.py --runs outputs/runs/A outputs/runs/B --name combined
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from habitat_analysis.configuration import load_config, project_path

# Fixed slot per method so a method keeps its color in every chart and report (color follows the entity).
METHOD_ORDER = ("cohort_gmm", "cohort_multiotsu", "cohort_kmeans", "per_tumor_gmm", "depth_shells")
CATEGORICAL_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
TEXT_PRIMARY, TEXT_SECONDARY, GRIDLINE = "#191919", "#666666", "#e7e7e7"

# (column, panel title, how to read it)
PANELS = (
    ("silhouette_median", "Silhouette (median over patients)", "higher = more separated, in ADC space"),
    ("davies_bouldin_median", "Davies-Bouldin (median)", "lower = more separated, in ADC space"),
    ("calinski_harabasz_median", "Calinski-Harabasz (median)", "higher = more separated (log scale)"),
    ("ari_median", "Stability ARI (median)", "1 = identical on refit; see stability_type"),
    ("empty_habitat_rate", "Empty-habitat rate", "share of requested habitats with 0 voxels"),
    ("n_failed_transforms", "Failed transforms", "patients without a usable split"),
    ("mean_pieces_per_habitat_median", "Pieces per habitat (median)", "1 = one solid region; higher = scattered"),
    ("largest_piece_share_median", "Largest-piece share (median)", "1 = habitat is one region; lower = scattered"),
)


def latest_run(runs_dir: Path) -> Path:
    candidates = sorted(p for p in runs_dir.iterdir() if (p / "metrics" / "method_summary.csv").exists())
    if not candidates:
        raise SystemExit(f"No run with metrics/method_summary.csv in {runs_dir}")
    return candidates[-1]


def method_style(method_ids: list[str]) -> dict[str, tuple[str, str]]:
    ordered = [m for m in METHOD_ORDER if m in method_ids] + sorted(set(method_ids) - set(METHOD_ORDER))
    if len(ordered) > len(CATEGORICAL_COLORS):
        raise SystemExit("More than 8 methods: split the comparison into several reports")
    slots = {m: METHOD_ORDER.index(m) if m in METHOD_ORDER else None for m in ordered}
    free = iter(i for i in range(len(CATEGORICAL_COLORS)) if i not in slots.values())
    return {m: (CATEGORICAL_COLORS[s if s is not None else next(free)], MARKERS[s if s is not None else 0])
            for m, s in slots.items()}


def plot_metric_by_k(summary: pd.DataFrame, out_path: Path) -> None:
    styles = method_style(summary["method_id"].unique().tolist())
    k_values = sorted(summary["n_habitats"].unique())
    additional = sorted(summary.loc[summary["is_additional_check"], "n_habitats"].unique())
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRIDLINE, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), facecolor="#ffffff")
    for ax, (column, title, hint) in zip(axes.ravel(), PANELS):
        for method_id, (color, marker) in styles.items():
            rows = summary[summary["method_id"] == method_id].sort_values("n_habitats")
            if rows[column].notna().any():
                ax.plot(rows["n_habitats"], rows[column], color=color, linewidth=2, marker=marker, markersize=7,
                        markeredgecolor="#ffffff", markeredgewidth=1.5, label=method_id)
        if additional:  # K values outside the required grid are shaded (explained in the footnote)
            ax.axvspan(min(additional) - 0.5, max(additional) + 0.5, color="#f3f3f3", zorder=0)
        if column == "n_failed_transforms":
            ax.set_ylim(bottom=0)
            ax.yaxis.get_major_locator().set_params(integer=True)
        if column == "calinski_harabasz_median":
            ax.set_yscale("log")
        ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=10, pad=14)
        ax.text(0, 1.0, hint, transform=ax.transAxes, fontsize=7.5, color=TEXT_SECONDARY, va="bottom")
        ax.set_xticks(k_values)
        ax.set_xlabel("K (number of habitats)")
        ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=len(labels), frameon=False,
               fontsize=9, labelcolor=TEXT_PRIMARY)
    shading_note = f"Shaded K = additional check ({', '.join(map(str, additional))}), outside the required grid. " \
        if additional else ""
    fig.text(0.01, 0.005, shading_note + "Separation is measured in ADC space, which favours ADC-based methods by "
             "construction; depth shells are defined by geometry. Exact values: method_comparison.md.",
             fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def format_cell(row: pd.Series, column: str) -> str:
    if row.get("n_successful_transforms", 1) == 0:
        return "all failed"
    value = row[column]
    if pd.isna(value):
        return "n/a"
    q1, q3 = column.replace("_median", "_q1"), column.replace("_median", "_q3")
    if column.endswith("_median") and q1 in row and pd.notna(row[q1]):
        return f"{value:.3g} ({row[q1]:.3g}-{row[q3]:.3g})"
    return f"{value:.3g}"


def markdown_report(summary: pd.DataFrame, run_dirs: list[Path]) -> str:
    styles = method_style(summary["method_id"].unique().tolist())
    k_values = sorted(summary["n_habitats"].unique())
    additional = set(summary.loc[summary["is_additional_check"], "n_habitats"])
    header = [f"K={k}" + (" (additional check)" if k in additional else "") for k in k_values]
    lines = ["# Habitat method comparison", "", "Runs: " + ", ".join(f"`{d.name}`" for d in run_dirs), "",
             "Median (interquartile range) over held-out patients where applicable. `n/a` = metric not defined "
             "or not applicable (see benchmark_results_reference.md).", ""]
    extra = (("bic_preferred_share", "BIC: share of folds/patients where this K is preferred (GMM only)"),
             ("pct_patients_with_empty_habitat", "Patients with at least one empty habitat (%)"),
             ("tiny_habitat_rate", "Tiny-habitat rate"))
    for column, title in [(c, t) for c, t, _ in PANELS] + list(extra):
        lines += [f"## {title}", "", "| method | " + " | ".join(header) + " |",
                  "|---" * (len(k_values) + 1) + "|"]
        for method_id in styles:
            cells = []
            for k in k_values:
                match = summary[(summary["method_id"] == method_id) & (summary["n_habitats"] == k)]
                cells.append(format_cell(match.iloc[0], column) if len(match) else "")
            lines.append(f"| {method_id} | " + " | ".join(cells) + " |")
        lines.append("")
    stability_types = summary.groupby("method_id")["stability_type"].first()
    lines += ["## Stability protocol per method", ""] + [f"- `{m}`: {t}" for m, t in stability_types.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    parser.add_argument("--runs", type=Path, nargs="+", help="run folders (default: the latest run)")
    parser.add_argument("--name", help="report folder name (default: the first run's folder name)")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dirs = [project_path(r) for r in args.runs] if args.runs else [latest_run(project_path(config["paths"]["runs_dir"]))]
    summary = pd.concat([pd.read_csv(d / "metrics" / "method_summary.csv") for d in run_dirs], ignore_index=True)
    duplicated = summary.duplicated(["method_id", "n_habitats"])
    if duplicated.any():
        raise SystemExit(f"Same method and K in several runs: {summary.loc[duplicated, ['method_id', 'n_habitats']].values.tolist()}")

    out_dir = project_path(config["paths"]["reports_dir"]) / (args.name or run_dirs[0].name)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.sort_values(["is_additional_check", "method_id", "n_habitats"]).to_csv(out_dir / "method_comparison.csv", index=False)
    (out_dir / "method_comparison.md").write_text(markdown_report(summary, run_dirs), encoding="utf-8")
    plot_metric_by_k(summary, out_dir / "metric_by_k.png")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
