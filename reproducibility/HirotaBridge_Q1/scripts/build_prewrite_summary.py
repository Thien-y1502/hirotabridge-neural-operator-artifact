"""Freeze manuscript-facing tables and a machine-audited readiness report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PRIMARY_METRICS = [
    "relative_l2",
    "amplitude_l2",
    "spectral_magnitude_l2",
    "weighted_phase_rmse",
    "mass_balance_error",
]
MAIN_MODELS = [
    "bridge_solver_source_periodic",
    "integrable_solver",
    "first_order_sensitivity",
    "direct_fno",
    "direct_fno_matched",
    "deeponet",
    "tau_fno_periodic",
]
ABLATIONS = [
    "bridge_solver_source_periodic",
    "bridge_solver_source_periodic_ungated",
    "bridge_solver_source_no_tau",
    "bridge_solver_quadratic_periodic",
    "bridge_source_periodic",
    "bridge_linear_periodic",
]


def aggregate_seed_table(frame: pd.DataFrame) -> pd.DataFrame:
    per_seed = (
        frame.groupby(["model", "seed", "split"], as_index=False)
        .agg(relative_l2=("relative_l2", "mean"))
    )
    rows = []
    for (model, split), values in per_seed.groupby(["model", "split"]):
        array = values["relative_l2"].to_numpy(dtype=np.float64)
        radius = (
            float(stats.t.ppf(0.975, array.size - 1) * stats.sem(array))
            if array.size > 1
            else 0.0
        )
        rows.append(
            {
                "model": model,
                "split": split,
                "mean_relative_l2": float(array.mean()),
                "seed_std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
                "seed_t95_low": float(array.mean() - radius),
                "seed_t95_high": float(array.mean() + radius),
                "n_seeds": int(array.size),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/full")
    parser.add_argument("--checkpoints", default="results/full/checkpoints")
    args = parser.parse_args()
    root = Path(args.root)
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(root / "evaluation" / "snapshot_metrics.csv")
    endpoint = raw[raw["horizon"] == "extrapolation"].copy()
    primary_nonfinite = int((~np.isfinite(raw[PRIMARY_METRICS])).sum().sum())
    main_table = aggregate_seed_table(endpoint[endpoint["model"].isin(MAIN_MODELS)])
    ablation_table = aggregate_seed_table(endpoint[endpoint["model"].isin(ABLATIONS)])
    main_table.to_csv(tables / "main_endpoint_seed_statistics.csv", index=False)
    ablation_table.to_csv(tables / "ablation_endpoint_seed_statistics.csv", index=False)

    reliability = pd.read_csv(root / "reliability_candidate" / "reliability_metrics.csv")
    reliability_summary = (
        reliability.groupby(["model", "split"], as_index=False)
        .agg(
            spearman_mean=("spearman_error_risk", "mean"),
            spearman_std=("spearman_error_risk", "std"),
            auroc_mean=("top20_error_auroc", "mean"),
            auroc_std=("top20_error_auroc", "std"),
            average_precision_mean=("top20_error_average_precision", "mean"),
            average_precision_std=("top20_error_average_precision", "std"),
            n_valid=("n_valid", "sum"),
            n_total=("n_total", "sum"),
            n_seeds=("seed", "nunique"),
        )
    )
    reliability_summary.to_csv(tables / "reliability_seed_statistics.csv", index=False)

    comparisons = pd.read_csv(root / "analysis" / "hierarchical_comparisons.csv")
    comparisons.to_csv(tables / "hierarchical_comparisons.csv", index=False)
    runtime = json.loads((root / "runtime_benchmark.json").read_text(encoding="utf-8"))
    runtime_rows = []
    for row in runtime["candidate"]:
        runtime_rows.append({"method": "HirotaBridge", "device": runtime["cuda_device"], **row})
    for row in runtime["classical_cpu"]:
        runtime_rows.append({"method": "Classical PDE comparators", "device": "CPU", **row})
    pd.DataFrame(runtime_rows).to_csv(tables / "runtime_benchmark.csv", index=False)

    training_rows = []
    for path in Path(args.checkpoints).glob("*_training.json"):
        item = json.loads(path.read_text(encoding="utf-8"))
        training_rows.append(
            {
                "model": item["model_name"],
                "seed": int(path.stem.rsplit("_seed", 1)[-1].split("_", 1)[0]),
                "parameter_count": int(item["parameter_count"]),
                "training_seconds": float(item["training_seconds"]),
                "best_epoch": int(item["best_epoch"]),
                "best_validation_loss": float(item["best_validation_loss"]),
            }
        )
    training = pd.DataFrame(training_rows)
    training.to_csv(tables / "training_runs.csv", index=False)
    training.groupby("model", as_index=False).agg(
        parameter_count=("parameter_count", "first"),
        training_seconds_mean=("training_seconds", "mean"),
        training_seconds_std=("training_seconds", "std"),
        completed_seeds=("seed", "nunique"),
    ).to_csv(tables / "training_summary.csv", index=False)

    anchor_rows = []
    for label in ("robust_parameter", "robust_pulse_parameter"):
        path = root / "anchor_audit" / label / "coarse_anchor_convergence.csv"
        item = pd.read_csv(path)
        item.insert(0, "audit_split", label)
        anchor_rows.append(item)
    anchor = pd.concat(anchor_rows, ignore_index=True)
    anchor.to_csv(tables / "hard_split_anchor_audit.csv", index=False)

    figure_pdfs = sorted((root / "figures").glob("*.pdf"))
    figure_pngs = sorted((root / "figures").glob("*.png"))
    checkpoint_files = sorted(Path(args.checkpoints).glob("*.pt"))
    reliability_complete = bool((reliability["n_valid"] == reliability["n_total"]).all())
    audit = {
        "primary_metrics_all_finite": primary_nonfinite == 0,
        "primary_nonfinite_values": primary_nonfinite,
        "reliability_all_rows_valid": reliability_complete,
        "reliability_seed_split_rows": int(len(reliability)),
        "trained_checkpoint_count": len(checkpoint_files),
        "training_metadata_count": len(training),
        "publication_pdf_figures": len(figure_pdfs),
        "publication_png_figures": len(figure_pngs),
        "hard_anchor_snapshots": int(anchor["snapshots"].sum()),
        "hard_anchor_refined_samples": int(anchor["refined_samples"].sum()),
        "hard_anchor_max_refinement": int(anchor["max_refinement"].max()),
    }
    (root / "prewrite_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    candidate = main_table[main_table["model"] == "bridge_solver_source_periodic"]
    sensitivity = main_table[main_table["model"] == "first_order_sensitivity"]
    candidate_map = candidate.set_index("split")["mean_relative_l2"]
    sensitivity_map = sensitivity.set_index("split")["mean_relative_l2"]
    report = f"""# Pre-manuscript readiness report

## Frozen experimental scope

- 800 training, 160 validation, and six 200-trajectory test splits; complete trajectories are disjoint across splits.
- 40 completed neural checkpoints: five-seed core/baseline runs and prespecified three-seed architectural ablations.
- Eleven stored propagation horizons per trajectory are not treated as independent statistical replicates; paired inference is seed- and trajectory-aware.
- Main candidate: `bridge_solver_source_periodic` with periodic tau descriptor, exact initial defect jet, audited numerical anchor, and train-support gate.

## Integrity gates

- Primary field/physics metric values all finite: **{audit['primary_metrics_all_finite']}**.
- Reliability rows complete: **{audit['reliability_all_rows_valid']}** ({audit['reliability_seed_split_rows']} seed--split rows).
- Checkpoints with training metadata: **{audit['trained_checkpoint_count']} / {audit['training_metadata_count']}**.
- Publication figures: **{audit['publication_pdf_figures']} PDF + {audit['publication_png_figures']} PNG**.
- Hard-anchor audit: {audit['hard_anchor_snapshots']} snapshots; {audit['hard_anchor_refined_samples']} required deterministic step doubling; maximum depth {audit['hard_anchor_max_refinement']}.

## Claim boundary frozen before writing

- The solver-anchored candidate improves the integrable-only anchor on ID, unseen defect, unseen equation-parameter, unseen family, and validation endpoints; compound and pulse stress tests are approximately anchor-level and remain negative controls.
- The centered finite-difference sensitivity comparator remains more accurate on every split. Any superiority statement is therefore restricted to hardware-specific speed--accuracy and repeated-query amortization.
- Reliability is an empirical ranking device, not a rigorous a posteriori certificate; the residual-to-error theorem remains conditional on regularity and amplitude bounds.
- The train-support gate contracts the learned correction toward the numerical anchor outside support, but does not prove contraction toward the unknown exact perturbed field.
- The user-provided Hirota-BiNN classification layer and exact-solution BNN literature are terminologically adjacent but algorithmically distinct from this neural solution operator.

## Representative extrapolation errors

| Split | HirotaBridge | Centered sensitivity |
|---|---:|---:|
"""
    for split in candidate_map.index:
        report += f"| {split} | {candidate_map[split]:.6f} | {sensitivity_map.get(split, float('nan')):.6f} |\n"
    report += """

## Writing handoff

All numerical claims must be copied from the frozen CSV tables in `results/full/tables`, not recomputed manually. Bibliographic provenance and prose/style rules remain the only manuscript-stage inputs; no result should be changed to improve narrative alignment.
"""
    (root / "PREWRITE_READINESS_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
