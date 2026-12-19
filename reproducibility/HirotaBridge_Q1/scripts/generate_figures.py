"""Generate publication-ready figures from frozen full-experiment metrics.

Uncertainty bars are computed from seed-level means.  Trajectories and
snapshots are therefore never treated as independent replicates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


MODEL_LABELS = {
    "direct_fno": "FNO",
    "direct_fno_matched": "FNO (matched)",
    "tau_fno_periodic": "Periodic-tau FNO",
    "tau_fno_periodic_matched": "Periodic-tau FNO (matched)",
    "deeponet": "DeepONet",
    "bridge_linear_no_tau": "Bridge, no tau",
    "bridge_linear": "Bridge, canonical tau",
    "bridge_linear_periodic": "HirotaBridge (linear)",
    "bridge_source_periodic": "HirotaBridge (source jet)",
    "hirota_bridge_periodic": "HirotaBridge (quadratic)",
    "integrable_solver": "Integrable solver",
    "first_order_sensitivity": "First-order sensitivity",
    "bridge_solver_source_periodic": "HirotaBridge (solver anchor)",
    "bridge_solver_source_periodic_ungated": "Solver bridge, no support gate",
    "bridge_solver_source_no_tau": "Solver bridge, no tau",
    "bridge_solver_quadratic_periodic": "Solver bridge (quadratic)",
}

SPLIT_LABELS = {
    "validation": "Validation",
    "test_id": "ID",
    "test_ood_family": "OOD family",
    "test_ood_pulse_parameter": "OOD pulse",
    "test_ood_equation_parameter": "OOD equation",
    "test_ood_defect": "OOD defect",
    "test_ood_parameter": "Compound stress",
}

SPLIT_SHORT_LABELS = {
    "validation": "Validation",
    "test_id": "ID",
    "test_ood_family": "Family",
    "test_ood_pulse_parameter": "Pulse shift",
    "test_ood_equation_parameter": "Equation shift",
    "test_ood_defect": "Defect",
    "test_ood_parameter": "Compound",
}

MODEL_ORDER = [
    "direct_fno",
    "direct_fno_matched",
    "deeponet",
    "integrable_solver",
    "first_order_sensitivity",
    "tau_fno_periodic",
    "bridge_solver_source_no_tau",
    "bridge_solver_source_periodic_ungated",
    "bridge_solver_source_periodic",
    "bridge_solver_quadratic_periodic",
    "bridge_linear_no_tau",
    "bridge_linear",
    "bridge_linear_periodic",
    "bridge_source_periodic",
    "hirota_bridge_periodic",
]

# Main-text figures should remain legible at IEEE two-column width.  The
# remaining trained ablations are retained in the statistical tables and the
# paired-difference forest plot rather than being squeezed into every panel.
MAIN_MODEL_ORDER = [
    "direct_fno_matched",
    "deeponet",
    "integrable_solver",
    "first_order_sensitivity",
    "tau_fno_periodic",
    "bridge_solver_source_periodic",
]

SPLIT_ORDER = [
    "test_id",
    "test_ood_family",
    "test_ood_pulse_parameter",
    "test_ood_equation_parameter",
    "test_ood_defect",
    "test_ood_parameter",
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.35,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ordered_present(values: pd.Series, desired: list[str]) -> list[str]:
    present = set(values.unique())
    return [value for value in desired if value in present]


def seed_interval(values: pd.Series) -> tuple[float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(array.mean())
    if array.size < 2:
        return mean, 0.0
    radius = float(stats.t.ppf(0.975, array.size - 1) * stats.sem(array))
    return mean, radius


def save_both(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{stem}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def endpoint_panel(raw: pd.DataFrame, output: Path) -> None:
    endpoint = raw[(raw["horizon"] == "extrapolation") & raw["split"].isin(SPLIT_ORDER)]
    per_seed = (
        endpoint.groupby(["model", "seed", "split"], as_index=False)
        .agg(relative_l2=("relative_l2", "mean"))
    )
    models = ordered_present(per_seed["model"], MAIN_MODEL_ORDER)
    splits = ordered_present(per_seed["split"], SPLIT_ORDER)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(models), 1)))
    x = np.arange(len(splits), dtype=float)
    fig, ax = plt.subplots(figsize=(7.15, 3.15))
    line_styles = ["-", "--", "-.", ":", "-", "--"]
    markers = ["o", "s", "^", "D", "v", "P"]
    for index, model in enumerate(models):
        means, radii = [], []
        for split in splits:
            subset = per_seed[(per_seed["model"] == model) & (per_seed["split"] == split)]
            mean, radius = seed_interval(subset["relative_l2"])
            means.append(mean)
            radii.append(radius)
        ax.errorbar(
            x,
            means,
            color=colors[index],
            linestyle=line_styles[index % len(line_styles)],
            marker=markers[index % len(markers)],
            markersize=3.4,
            label=MODEL_LABELS.get(model, model),
            yerr=radii,
            capsize=2.0,
            elinewidth=0.75,
            capthick=0.75,
        )
    ax.set_ylabel("Relative $L^2$ error")
    ax.set_yscale("log")
    ax.set_xticks(x, [SPLIT_SHORT_LABELS.get(split, split) for split in splits], rotation=16, ha="right")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    save_both(fig, output, "endpoint_error_by_regime")


def horizon_curves(raw: pd.DataFrame, output: Path) -> None:
    selected_splits = [
        split
        for split in ["test_id", "test_ood_family", "test_ood_defect", "test_ood_parameter"]
        if split in set(raw["split"])
    ]
    models = ordered_present(raw["model"], MAIN_MODEL_ORDER)
    colors = dict(zip(models, plt.cm.tab10(np.linspace(0, 1, max(len(models), 1)))))
    fig, axes = plt.subplots(1, len(selected_splits), figsize=(7.15, 2.75), sharey=False)
    if len(selected_splits) == 1:
        axes = [axes]
    for ax, split in zip(axes, selected_splits):
        subset = raw[raw["split"] == split]
        per_seed = (
            subset.groupby(["model", "seed", "z"], as_index=False)
            .agg(relative_l2=("relative_l2", "mean"))
        )
        for model in models:
            curve = per_seed[per_seed["model"] == model]
            if curve.empty:
                continue
            summary = curve.groupby("z")["relative_l2"].agg(["mean", "sem", "count"]).reset_index()
            critical = summary["count"].map(lambda n: stats.t.ppf(0.975, n - 1) if n > 1 else 0.0)
            if (summary["count"] > 1).any() and summary.loc[summary["count"] > 1, "sem"].isna().any():
                raise ValueError(f"Unexpected NaN SEM for multi-seed curve of {model}")
            radius = np.where(summary["count"] > 1, critical * summary["sem"], 0.0)
            ax.plot(summary["z"], summary["mean"], color=colors[model], label=MODEL_LABELS.get(model, model))
            ax.fill_between(
                summary["z"].to_numpy(),
                (summary["mean"] - radius).to_numpy(),
                (summary["mean"] + radius).to_numpy(),
                color=colors[model],
                alpha=0.10,
                linewidth=0,
            )
        ax.axvline(1.0, color="0.25", linestyle="--", linewidth=0.75)
        ax.set_title(SPLIT_SHORT_LABELS.get(split, split))
        ax.set_xlabel("Propagation distance $z$")
        ax.grid(alpha=0.20, linewidth=0.55)
    axes[0].set_ylabel("Relative $L^2$ error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=0.8)
    save_both(fig, output, "error_vs_propagation_distance")


def paired_difference_forest(analysis: Path, output: Path) -> None:
    path = analysis / "hierarchical_comparisons.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    frame = frame[frame["split"].isin(SPLIT_ORDER)].copy()
    if frame.empty:
        return
    frame["label"] = frame.apply(
        lambda row: f"{SPLIT_LABELS.get(row['split'], row['split'])} vs {MODEL_LABELS.get(row['baseline'], row['baseline'])}",
        axis=1,
    )
    frame = frame.sort_values(["split", "baseline"]).reset_index(drop=True)
    y = np.arange(len(frame))
    x = frame["mean_difference"].to_numpy()
    lo = frame["hierarchical_ci_low"].to_numpy()
    hi = frame["hierarchical_ci_high"].to_numpy()
    fig_height = max(2.4, 0.25 * len(frame) + 0.8)
    fig, ax = plt.subplots(figsize=(7.15, fig_height))
    ax.errorbar(x, y, xerr=np.vstack([x - lo, hi - x]), fmt="o", color="#244f75", ecolor="#5d7f9f", capsize=2.2, markersize=3.8)
    ax.axvline(0.0, color="0.25", linestyle="--", linewidth=0.8)
    ax.set_yticks(y, frame["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Candidate minus baseline relative $L^2$ error")
    ax.grid(axis="x", alpha=0.22, linewidth=0.6)
    save_both(fig, output, "hierarchical_paired_differences")


def reliability_panel(reliability_evaluation: Path, output: Path) -> None:
    path = reliability_evaluation / "reliability_metrics.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    if frame.empty:
        return
    summary = (
        frame.groupby(["model", "split"], as_index=False)
        .agg(
            spearman=("spearman_error_risk", "mean"),
            auroc=("top20_error_auroc", "mean"),
            average_precision=("top20_error_average_precision", "mean"),
        )
    )
    splits = ordered_present(summary["split"], SPLIT_ORDER)
    models = ordered_present(summary["model"], MODEL_ORDER)
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.70), sharex=True)
    metrics = [("spearman", "Spearman $\\rho$"), ("auroc", "Top-20% AUROC"), ("average_precision", "Average precision")]
    x = np.arange(len(splits))
    for ax, (metric, title) in zip(axes, metrics):
        for model in models:
            values = summary[summary["model"] == model].set_index("split").reindex(splits)
            ax.plot(x, values[metric], marker="o", markersize=3, label=MODEL_LABELS.get(model, model))
        ax.set_title(title)
        ax.set_xticks(x, [SPLIT_SHORT_LABELS.get(split, split) for split in splits], rotation=28, ha="right")
        ax.grid(alpha=0.20, linewidth=0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=min(3, max(1, len(models))), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.8)
    save_both(fig, output, "reliability_summary")


def risk_coverage_panel(reliability_evaluation: Path, output: Path) -> None:
    path = reliability_evaluation / "risk_coverage.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    splits = ordered_present(frame["split"], SPLIT_ORDER)
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.35), sharex=True)
    for ax, split in zip(axes.flat, splits):
        subset = frame[frame["split"] == split]
        grouped = subset.groupby("coverage", as_index=False).agg(
            selected=("risk_selected_error", "mean"),
            oracle=("oracle_error", "mean"),
            unselective=("unselective_error", "mean"),
        )
        ax.plot(grouped["coverage"], grouped["selected"], marker="o", markersize=2.4, label="Risk-ranked")
        ax.plot(grouped["coverage"], grouped["oracle"], linestyle="--", label="Oracle")
        ax.plot(grouped["coverage"], grouped["unselective"], linestyle=":", label="No selection")
        ax.set_title(SPLIT_SHORT_LABELS.get(split, split))
        ax.set_yscale("log")
        ax.grid(alpha=0.20, linewidth=0.55)
    for ax in axes[-1]:
        ax.set_xlabel("Coverage retained")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean relative $L^2$ error")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=1.0, h_pad=1.0)
    save_both(fig, output, "risk_coverage")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", default="results/full/evaluation")
    parser.add_argument(
        "--reliability-evaluation",
        default="results/full/reliability_candidate",
    )
    parser.add_argument("--analysis", default="results/full/analysis")
    parser.add_argument("--output", default="results/full/figures")
    args = parser.parse_args()
    evaluation = Path(args.evaluation)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    raw = pd.read_csv(evaluation / "snapshot_metrics.csv")
    endpoint_panel(raw, output)
    horizon_curves(raw, output)
    paired_difference_forest(Path(args.analysis), output)
    reliability_panel(Path(args.reliability_evaluation), output)
    risk_coverage_panel(Path(args.reliability_evaluation), output)
    print(f"Figures written to {output.resolve()}")


if __name__ == "__main__":
    main()
