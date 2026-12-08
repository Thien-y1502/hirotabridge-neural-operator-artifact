"""Seed- and trajectory-aware comparisons for the full experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def hierarchical_bootstrap(
    merged: pd.DataFrame,
    *,
    rng: np.random.Generator,
    n_resamples: int,
) -> np.ndarray:
    """Resample seeds and complete trajectories within each sampled seed."""

    seeds = np.asarray(sorted(merged["seed"].unique()))
    draws = np.empty(n_resamples, dtype=np.float64)
    grouped = {seed: merged[merged["seed"] == seed] for seed in seeds}
    for draw in range(n_resamples):
        sampled_seeds = rng.choice(seeds, size=seeds.size, replace=True)
        seed_means = []
        for seed in sampled_seeds:
            frame = grouped[seed]
            indices = rng.integers(0, len(frame), size=len(frame))
            seed_means.append(float(frame["difference"].to_numpy()[indices].mean()))
        draws[draw] = float(np.mean(seed_means))
    return draws


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics", default="results/full/evaluation/snapshot_metrics.csv"
    )
    parser.add_argument("--candidate", default="bridge_solver_source_periodic")
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=[
            "direct_fno",
            "direct_fno_matched",
            "deeponet",
            "tau_fno_periodic",
            "bridge_solver_source_periodic_ungated",
            "bridge_solver_source_no_tau",
            "bridge_solver_quadratic_periodic",
            "bridge_source_periodic",
            "bridge_linear_periodic",
            "integrable_solver",
            "first_order_sensitivity",
        ],
    )
    parser.add_argument("--output", default="results/full/analysis")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    raw = pd.read_csv(args.metrics)
    raw = raw[raw["horizon"] == "extrapolation"]
    endpoint = (
        raw.groupby(["model", "seed", "split", "trajectory"], as_index=False)
        .agg(relative_l2=("relative_l2", "mean"))
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    comparison_rows = []
    seed_rows = []
    candidate = endpoint[endpoint["model"] == args.candidate]
    for baseline_name in args.baselines:
        baseline = endpoint[endpoint["model"] == baseline_name]
        for split in sorted(set(candidate["split"]) & set(baseline["split"])):
            left = candidate[candidate["split"] == split]
            right = baseline[baseline["split"] == split]
            if set(right["seed"].unique()) == {-1}:
                # A deterministic numerical reference has no training seed.
                # Pair the same trajectory with every candidate seed, while
                # retaining the candidate seed as the statistical replicate.
                right_deterministic = right.drop(columns="seed")
                merged = left.merge(
                    right_deterministic,
                    on=["split", "trajectory"],
                    suffixes=("_candidate", "_baseline"),
                )
            else:
                merged = left.merge(
                    right,
                    on=["seed", "split", "trajectory"],
                    suffixes=("_candidate", "_baseline"),
                )
            if merged.empty:
                continue
            merged["difference"] = (
                merged["relative_l2_candidate"] - merged["relative_l2_baseline"]
            )
            per_seed = (
                merged.groupby("seed", as_index=False)
                .agg(
                    candidate_mean=("relative_l2_candidate", "mean"),
                    baseline_mean=("relative_l2_baseline", "mean"),
                    mean_difference=("difference", "mean"),
                    win_fraction=("difference", lambda x: float(np.mean(x < 0))),
                )
            )
            per_seed["candidate"] = args.candidate
            per_seed["baseline"] = baseline_name
            per_seed["split"] = split
            seed_rows.extend(per_seed.to_dict("records"))

            differences = per_seed["mean_difference"].to_numpy()
            if differences.size > 1:
                sem = stats.sem(differences)
                radius = stats.t.ppf(0.975, differences.size - 1) * sem
                try:
                    seed_wilcoxon = float(
                        stats.wilcoxon(differences, alternative="less").pvalue
                    )
                except ValueError:
                    seed_wilcoxon = float("nan")
            else:
                radius = float("nan")
                seed_wilcoxon = float("nan")
            draws = hierarchical_bootstrap(
                merged, rng=rng, n_resamples=args.resamples
            )
            comparison_rows.append(
                {
                    "candidate": args.candidate,
                    "baseline": baseline_name,
                    "split": split,
                    "candidate_mean": float(merged["relative_l2_candidate"].mean()),
                    "baseline_mean": float(merged["relative_l2_baseline"].mean()),
                    "mean_difference": float(differences.mean()),
                    "seed_t_ci_low": float(differences.mean() - radius),
                    "seed_t_ci_high": float(differences.mean() + radius),
                    "hierarchical_ci_low": float(np.quantile(draws, 0.025)),
                    "hierarchical_ci_high": float(np.quantile(draws, 0.975)),
                    "seed_wilcoxon_less_p": seed_wilcoxon,
                    "n_seeds": int(differences.size),
                    "n_trajectory_pairs": int(len(merged)),
                }
            )

    comparison = pd.DataFrame(comparison_rows)
    per_seed_frame = pd.DataFrame(seed_rows)
    comparison.to_csv(output / "hierarchical_comparisons.csv", index=False)
    per_seed_frame.to_csv(output / "per_seed_comparisons.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
