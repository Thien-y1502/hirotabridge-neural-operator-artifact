"""Calibrate empirical risk scores and write risk--coverage audits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hirotabridge.evaluation import fit_reliability_model, reliability_summary


FEATURES = ["pde_residual_score", "composition_score", "mass_balance_error"]


def risk_scores(frame: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    raw = frame[FEATURES].to_numpy(dtype=np.float64)
    finite = np.isfinite(raw).all(axis=1)
    scores = np.full(len(frame), np.nan, dtype=np.float64)
    transformed = np.log10(np.maximum(raw[finite], 0.0) + 1e-10)
    scores[finite] = np.column_stack(
        [np.ones(transformed.shape[0]), transformed]
    ) @ weights
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics", default="results/full/reliability_candidate/snapshot_metrics.csv"
    )
    parser.add_argument(
        "--output", default="results/full/reliability_candidate"
    )
    parser.add_argument("--coverage-points", type=int, default=19)
    args = parser.parse_args()

    frame = pd.read_csv(args.metrics)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, float | int | str]] = []
    curve_rows: list[dict[str, float | int | str]] = []
    weight_rows: list[dict[str, float | int | str]] = []
    coverages = np.linspace(0.1, 1.0, args.coverage_points)

    for (model, seed), indices in frame.groupby(["model", "seed"]).groups.items():
        subset = frame.loc[indices]
        validation = subset[subset["split"] == "validation"]
        weights = fit_reliability_model(validation)
        frame.loc[indices, "risk_score"] = risk_scores(subset, weights)
        weight_rows.append(
            {
                "model": model,
                "seed": int(seed),
                "intercept": float(weights[0]),
                "pde_residual_weight": float(weights[1]),
                "composition_weight": float(weights[2]),
                "mass_balance_weight": float(weights[3]),
            }
        )
        for split, split_frame in subset.groupby("split"):
            if split == "validation":
                continue
            split_indices = split_frame.index
            scores = frame.loc[split_indices, "risk_score"].to_numpy(dtype=np.float64)
            errors = split_frame["relative_l2"].to_numpy(dtype=np.float64)
            finite = np.isfinite(scores) & np.isfinite(errors)
            scores = scores[finite]
            errors = errors[finite]
            summary = reliability_summary(split_frame, weights)
            summary.update({"model": model, "seed": int(seed), "split": split})
            summary_rows.append(summary)
            risk_order = np.argsort(scores)
            oracle_order = np.argsort(errors)
            overall = float(errors.mean())
            for coverage in coverages:
                kept = max(1, int(np.ceil(coverage * errors.size)))
                curve_rows.append(
                    {
                        "model": model,
                        "seed": int(seed),
                        "split": split,
                        "coverage": float(coverage),
                        "risk_selected_error": float(errors[risk_order[:kept]].mean()),
                        "oracle_error": float(errors[oracle_order[:kept]].mean()),
                        "unselective_error": overall,
                        "n_valid": int(errors.size),
                    }
                )

    frame.to_csv(args.metrics, index=False)
    pd.DataFrame(summary_rows).to_csv(output / "reliability_metrics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(output / "risk_coverage.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(output / "reliability_calibration_weights.csv", index=False)
    print(f"Augmented {len(frame)} rows and wrote {len(curve_rows)} risk--coverage points")


if __name__ == "__main__":
    main()
