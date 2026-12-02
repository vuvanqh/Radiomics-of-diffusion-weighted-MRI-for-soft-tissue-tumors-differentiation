"""Visual comparison: every habitat method side by side on the same real tumors.

Reads the habitat maps a benchmark run saved (habitat_maps/<method>/K<k>/<patient>.nrrd) and the resampled
ADC, and draws one row per patient: the ADC slice, then each method's habitats on that slice. Nothing is
refitted. By default it shows the largest, a middle-sized and the smallest tumor that every method could split.

Writes outputs/reports/<run>/habitat_maps_K<k>.png.

Usage:
    uv run python scripts/plot_habitat_maps.py                         # latest run, K = 3
    uv run python scripts/plot_habitat_maps.py --k 4 --patients P035 P063 P098
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from compare_methods import METHOD_ORDER, TEXT_PRIMARY, TEXT_SECONDARY, latest_run  # sibling script
from habitat_analysis.configuration import load_config, project_path
from habitat_analysis.volume_io import load_resampled_case

# Ordinal blue ramp (light = H1, dark = HK); starts at step 250 so H1 still stands out (dataviz palette).
HABITAT_RAMP = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e")


def habitat_colors(n_habitats: int) -> list[str]:
    return [HABITAT_RAMP[i] for i in np.linspace(0, len(HABITAT_RAMP) - 1, n_habitats).round().astype(int)]


def plot_habitat_comparison(rows: list[dict], methods: list[str], n_habitats: int, out_path: Path) -> None:
    """rows: dicts with patient_id, caption, adc, valid, tumor (2D) and labels {method: 2D array or None}."""
    colors = habitat_colors(n_habitats)
    cmap = ListedColormap(colors)
    fig, axes = plt.subplots(len(rows), len(methods) + 1, figsize=(2.3 * (len(methods) + 1), 2.5 * len(rows) + 0.9),
                             squeeze=False, facecolor="#ffffff")
    for r, row in enumerate(rows):
        ys, xs = np.where(row["tumor"])
        pad = 6
        crop = (slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1))
        for c, method in enumerate(["adc", *methods]):
            ax = axes[r, c]
            ax.imshow(row["adc"][crop], cmap="gray", vmin=0, vmax=3000, interpolation="nearest")
            if method != "adc":
                labels = row["labels"].get(method)
                if labels is None:
                    ax.text(0.5, 0.5, "no split\n(failed)", transform=ax.transAxes, ha="center", va="center",
                            color=TEXT_PRIMARY, fontsize=8, bbox={"facecolor": "#ffffff", "edgecolor": "none"})
                else:
                    shown = np.ma.masked_where(labels[crop] == 0, labels[crop] - 1)
                    ax.imshow(shown, cmap=cmap, vmin=-0.5, vmax=n_habitats - 0.5, interpolation="nearest")
            ax.contour(row["tumor"][crop], levels=[0.5], colors="#ec4647", linewidths=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title("ADC" if method == "adc" else method, fontsize=9, color=TEXT_PRIMARY)
        axes[r, 0].set_ylabel(row["caption"], fontsize=8.5, color=TEXT_PRIMARY)
    handles = [Patch(facecolor=color, label=f"H{k}") for k, color in enumerate(colors, start=1)]
    handles.append(Patch(facecolor="none", edgecolor="#ec4647", label="tumor outline"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.045))
    fig.text(0.01, 0.01, "H1 = lowest ADC ... H{k} = highest ADC (per_tumor_gmm: within that tumor only); depth_shells: "
             "H1 = rim ... H{k} = core. Gray inside the outline = no usable ADC. ADC shown 0-3000 x1e-6 mm2/s."
             .format(k=n_habitats), fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def default_patients(maps_dir: Path, methods: list[str], n_habitats: int, resampled_dir: Path) -> list[str]:
    """Largest, middle and smallest tumor (by usable voxels) among patients every method split."""
    common = set.intersection(*[{p.stem for p in (maps_dir / m / f"K{n_habitats}").glob("*.nrrd")} for m in methods])
    sizes = {pid: int(sitk.GetArrayFromImage(sitk.ReadImage(str(resampled_dir / pid / "valid_adc_mask.nrrd"))).sum())
             for pid in common}
    ordered = sorted(sizes, key=sizes.get, reverse=True)
    return [ordered[0], ordered[len(ordered) // 2], ordered[-1]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/habitat_benchmark.yaml")
    parser.add_argument("--run", type=Path, help="run folder (default: the latest run)")
    parser.add_argument("--k", type=int, default=3, help="number of habitats to show")
    parser.add_argument("--patients", nargs="+", help="patient IDs (default: largest, middle, smallest tumor)")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = project_path(args.run) if args.run else latest_run(project_path(config["paths"]["runs_dir"]))
    maps_dir = run_dir / "habitat_maps"
    resampled_dir = project_path(config["paths"]["resampled_dir"])
    methods = [m for m in METHOD_ORDER if (maps_dir / m / f"K{args.k}").exists()]
    if not methods:
        raise SystemExit(f"No habitat maps for K={args.k} in {maps_dir}")
    patients = args.patients or default_patients(maps_dir, methods, args.k, resampled_dir)

    rows = []
    for pid in patients:
        case = load_resampled_case(resampled_dir, pid)
        z = int(case.valid_adc_mask.sum(axis=(1, 2)).argmax())  # slice with the most usable voxels
        labels = {}
        for method in methods:
            path = maps_dir / method / f"K{args.k}" / f"{pid}.nrrd"
            labels[method] = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))[z] if path.exists() else None
        rows.append({"patient_id": pid, "adc": case.adc[z], "valid": case.valid_adc_mask[z],
                     "tumor": case.tumor_mask[z], "labels": labels,
                     "caption": f"{pid}\n{case.n_valid_voxels:,} voxels, slice {z}"})

    out_dir = project_path(config["paths"]["reports_dir"]) / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"habitat_maps_K{args.k}.png"
    plot_habitat_comparison(rows, methods, args.k, out_path)
    print(f"Wrote {out_path} (patients {', '.join(patients)})")


if __name__ == "__main__":
    main()
