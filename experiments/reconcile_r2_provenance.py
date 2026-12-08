"""Reconcile R2 provenance between T4_v1_RESULTS raw CSVs and manuscript tables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"
OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hierarchical_bootstrap_mean(
    df: pd.DataFrame, col: str, rng: np.random.Generator, n_resamples: int = 10_000
) -> tuple[float, float, float]:
    seeds = np.asarray(sorted(df["seed"].unique()))
    # Build shape (n_seeds, n_traj) assuming equal n_traj per seed
    arrays = [df[df["seed"] == s].sort_values("trajectory_id")[col].to_numpy() for s in seeds]
    mat = np.stack(arrays, axis=0)  # (S, T)
    S, T = mat.shape
    if S == 1:
        draws = np.empty(n_resamples, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_resamples, chunk):
            end = min(start + chunk, n_resamples)
            idx = rng.integers(0, T, size=(end - start, T))
            draws[start:end] = mat[0, idx].mean(axis=1)
    else:
        draws = np.empty(n_resamples, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_resamples, chunk):
            end = min(start + chunk, n_resamples)
            b = end - start
            seed_idx = rng.integers(0, S, size=(b, S))
            traj_idx = rng.integers(0, T, size=(b, S, T))
            draws[start:end] = mat[seed_idx[:, :, None], traj_idx].mean(axis=(1, 2))
    return float(mat.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def hierarchical_bootstrap_paired(
    left: pd.DataFrame,
    right: pd.DataFrame,
    col: str,
    rng: np.random.Generator,
    n_resamples: int = 10_000,
) -> tuple[float, float, float]:
    right_seeds = set(right["seed"].unique())
    if right_seeds == {-1}:
        merged = left.merge(
            right.drop(columns=["seed"]),
            on=["regime", "trajectory_id"],
            suffixes=("_left", "_right"),
        )
    else:
        merged = left.merge(
            right,
            on=["seed", "regime", "trajectory_id"],
            suffixes=("_left", "_right"),
        )
    merged["diff"] = merged[f"{col}_left"] - merged[f"{col}_right"]
    return hierarchical_bootstrap_mean(merged, "diff", rng, n_resamples=n_resamples)


def main() -> None:
    raw_path = T4 / "processed_results" / "confirmation_raw.csv"
    ep_path = T4 / "statistics" / "endpoint_summary.csv"
    pe_path = T4 / "statistics" / "paired_effects.csv"
    rt_path = T4 / "cost" / "online_runtime.csv"
    tr_path = T4 / "cost" / "training_resources.csv"
    ab_tr_path = T4 / "cost" / "ablation_training_resources.csv"

    raw = pd.read_csv(raw_path)
    ep = pd.read_csv(ep_path)
    pe = pd.read_csv(pe_path)
    rt = pd.read_csv(rt_path)
    tr = pd.read_csv(tr_path)
    ab_tr = pd.read_csv(ab_tr_path)

    recomputed_means = (
        raw.groupby(["method", "regime"], as_index=False)["endpoint_relative_complex_L2_z2"]
        .mean()
        .rename(columns={"endpoint_relative_complex_L2_z2": "recomputed_mean"})
    )
    merged_ep = ep.merge(recomputed_means, on=["method", "regime"], how="outer")
    merged_ep["abs_diff_mean"] = (merged_ep["mean"] - merged_ep["recomputed_mean"]).abs()
    max_mean_diff = float(merged_ep["abs_diff_mean"].max())

    rng = np.random.default_rng(20261208)
    boot_ep_rows = []
    for (method, regime), grp in raw.groupby(["method", "regime"]):
        m, lo, hi = hierarchical_bootstrap_mean(grp, "endpoint_relative_complex_L2_z2", rng, 10_000)
        ref = ep[(ep["method"] == method) & (ep["regime"] == regime)].iloc[0]
        boot_ep_rows.append(
            {
                "method": method,
                "regime": regime,
                "raw_mean": m,
                "frozen_mean": float(ref["mean"]),
                "recomputed_ci_lo": lo,
                "frozen_ci_lo": float(ref["ci_lo"]),
                "recomputed_ci_hi": hi,
                "frozen_ci_hi": float(ref["ci_hi"]),
                "ci_lo_diff": abs(lo - float(ref["ci_lo"])),
                "ci_hi_diff": abs(hi - float(ref["ci_hi"])),
            }
        )
    boot_ep = pd.DataFrame(boot_ep_rows)
    boot_ep.to_csv(OUT / "reconciled_endpoint_bootstrap.csv", index=False)

    hb = raw[raw["method"] == "HirotaBridge"]
    paired_rows = []
    for _, row in pe.iterrows():
        comp = row["comparator"]
        reg = row["regime"]
        grp_hb = hb[hb["regime"] == reg]
        grp_comp = raw[(raw["method"] == comp) & (raw["regime"] == reg)]
        diff_m, lo, hi = hierarchical_bootstrap_paired(
            grp_hb, grp_comp, "endpoint_relative_complex_L2_z2", rng, 10_000
        )
        paired_rows.append(
            {
                "comparison_group": row["comparison_group"],
                "comparator": comp,
                "regime": reg,
                "recomputed_diff": diff_m,
                "frozen_diff": float(row["difference_HB_minus_comparator"]),
                "abs_diff": abs(diff_m - float(row["difference_HB_minus_comparator"])),
                "recomputed_ci_lo": lo,
                "frozen_ci_lo": float(row["ci_lo"]),
                "recomputed_ci_hi": hi,
                "frozen_ci_hi": float(row["ci_hi"]),
            }
        )
    boot_pe = pd.DataFrame(paired_rows)
    boot_pe.to_csv(OUT / "reconciled_paired_bootstrap.csv", index=False)

    sec_cols = [
        "endpoint_relative_complex_L2_z2",
        "trajectory_mean_relative_complex_L2",
        "endpoint_relative_Linf",
        "endpoint_intensity_relative_L2",
        "endpoint_peak_amplitude_relative_error",
        "endpoint_peak_position_error",
        "endpoint_spectral_magnitude_relative_L2",
        "endpoint_mass_balance_relative_error",
    ]
    sec_summary = raw.groupby(["method", "regime"], as_index=False)[sec_cols].mean()
    sec_summary.to_csv(OUT / "secondary_diagnostics_summary.csv", index=False)

    tr_all = pd.concat([tr, ab_tr], ignore_index=True)
    tr_summary = tr_all.groupby("name", as_index=False).agg(
        seeds=("seed", "count"),
        mean_train_s=("elapsed_seconds", "mean"),
        sd_train_s=("elapsed_seconds", "std"),
        parameter_elements=("parameter_elements", "first"),
        real_dof=("real_degrees_of_freedom", "first"),
        peak_gpu_mb=("peak_gpu_memory_mb", "max"),
        mean_best_val=("best_val", "mean"),
    )
    tr_summary.to_csv(OUT / "reconciled_training_resources.csv", index=False)

    report = {
        "confirmation_raw_rows": int(len(raw)),
        "methods": sorted(raw["method"].unique().tolist()),
        "regimes": sorted(raw["regime"].unique().tolist()),
        "max_mean_abs_diff_vs_endpoint_summary": max_mean_diff,
        "max_ci_lo_diff_endpoint_bootstrap": float(boot_ep["ci_lo_diff"].max()),
        "max_ci_hi_diff_endpoint_bootstrap": float(boot_ep["ci_hi_diff"].max()),
        "max_paired_diff_abs_diff": float(boot_pe["abs_diff"].max()),
        "max_paired_ci_lo_diff": float((boot_pe["recomputed_ci_lo"] - boot_pe["frozen_ci_lo"]).abs().max()),
        "max_paired_ci_hi_diff": float((boot_pe["recomputed_ci_hi"] - boot_pe["frozen_ci_hi"]).abs().max()),
        "key_checks": {
            "HirotaBridge_ID": float(ep[(ep["method"] == "HirotaBridge") & (ep["regime"] == "ID")]["mean"].iloc[0]),
            "HirotaBridge_DEFECT": float(ep[(ep["method"] == "HirotaBridge") & (ep["regime"] == "DEFECT")]["mean"].iloc[0]),
            "ResidualFNO_DEFECT": float(ep[(ep["method"] == "ResidualFNO") & (ep["regime"] == "DEFECT")]["mean"].iloc[0]),
            "HirotaBridge_COMPOUND": float(ep[(ep["method"] == "HirotaBridge") & (ep["regime"] == "COMPOUND")]["mean"].iloc[0]),
            "HB_NoGate_COMPOUND": float(ep[(ep["method"] == "HB_NoGate") & (ep["regime"] == "COMPOUND")]["mean"].iloc[0]),
        },
        "source_sha256": {
            "confirmation_raw.csv": sha256(raw_path),
            "endpoint_summary.csv": sha256(ep_path),
            "paired_effects.csv": sha256(pe_path),
            "online_runtime.csv": sha256(rt_path),
            "training_resources.csv": sha256(tr_path),
        },
    }
    (OUT / "r2_reconciliation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
