"""Trajectory-level pilot comparisons with paired uncertainty estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    seed: int,
    n_resamples: int,
) -> dict[str, float]:
    """Estimate uncertainty by resampling complete trajectories."""

    if candidate.shape != baseline.shape:
        raise ValueError("Paired endpoint arrays must have identical shapes.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, candidate.size, size=(n_resamples, candidate.size))
    difference = np.mean(candidate[indices] - baseline[indices], axis=1)
    relative_gain = np.mean(
        (baseline[indices] - candidate[indices])
        / np.maximum(baseline[indices], 1e-12),
        axis=1,
    )
    observed_difference = float(np.mean(candidate - baseline))
    observed_gain = float(
        np.mean((baseline - candidate) / np.maximum(baseline, 1e-12))
    )
    try:
        wilcoxon_p = float(
            wilcoxon(candidate, baseline, alternative="less", zero_method="pratt").pvalue
        )
    except ValueError:
        wilcoxon_p = float("nan")
    return {
        "candidate_mean": float(np.mean(candidate)),
        "baseline_mean": float(np.mean(baseline)),
        "mean_difference": observed_difference,
        "mean_difference_ci_low": float(np.quantile(difference, 0.025)),
        "mean_difference_ci_high": float(np.quantile(difference, 0.975)),
        "mean_paired_relative_gain": observed_gain,
        "mean_paired_relative_gain_ci_low": float(np.quantile(relative_gain, 0.025)),
        "mean_paired_relative_gain_ci_high": float(np.quantile(relative_gain, 0.975)),
        "win_fraction": float(np.mean(candidate < baseline)),
        "wilcoxon_less_p": wilcoxon_p,
        "n_trajectories": int(candidate.size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics", default="results/pilot_v2/evaluation/snapshot_metrics.csv"
    )
    parser.add_argument("--candidate", default="bridge_linear")
    parser.add_argument("--baseline", default="tau_fno_matched")
    parser.add_argument("--output", default="results/pilot_v2/analysis")
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    raw = pd.read_csv(args.metrics)
    raw = raw[raw["horizon"] == "extrapolation"].copy()
    endpoint = (
        raw.groupby(["model", "seed", "split", "trajectory"], as_index=False)
        .agg(relative_l2=("relative_l2", "mean"))
    )
    rows: list[dict[str, float | int | str]] = []
    for split in sorted(endpoint["split"].unique()):
        current = endpoint[endpoint["split"] == split]
        candidate = current[current["model"] == args.candidate].set_index("trajectory")
        baseline = current[current["model"] == args.baseline].set_index("trajectory")
        shared = candidate.index.intersection(baseline.index)
        result = paired_bootstrap(
            candidate.loc[shared, "relative_l2"].to_numpy(),
            baseline.loc[shared, "relative_l2"].to_numpy(),
            seed=args.seed,
            n_resamples=args.bootstrap_resamples,
        )
        result.update(
            {
                "candidate": args.candidate,
                "baseline": args.baseline,
                "split": split,
                "horizon": "extrapolation",
            }
        )
        rows.append(result)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "paired_trajectory_comparison.csv", index=False)
    (output / "paired_trajectory_comparison.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
