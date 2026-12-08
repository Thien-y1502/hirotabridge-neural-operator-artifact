#!/usr/bin/env python3
"""Arithmetic/provenance audit of the numbers printed in HirotaBridge Table 6.

This checks transcription consistency and derived arithmetic only. It does not
reconstruct predictions, rerun the hierarchical bootstrap, or validate model
training, reference trajectories, hardware measurements, or statistical coverage.
"""
from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE / "table6_transcription.json"
OUT = HERE / "table6_arithmetic_audit.json"


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    regimes = data["regimes"]
    methods = data["methods"]

    interval_checks = []
    for method, values in methods.items():
        assert len(values["means"]) == len(regimes)
        assert len(values["ci95"]) == len(regimes)
        for regime, mean, (lo, hi) in zip(regimes, values["means"], values["ci95"]):
            ok = lo <= mean <= hi
            interval_checks.append({"method": method, "regime": regime, "mean_inside_printed_ci": ok})
            assert ok, f"Printed mean outside interval: {method}/{regime}"

    widths = {
        method: [round(hi - lo, 10) for lo, hi in values["ci95"]]
        for method, values in methods.items()
    }
    ab = methods["Integrable anchor"]["ci95"]
    hb = methods["HirotaBridge"]["ci95"]
    width_ratios = {}
    for regime in ["Family", "Pulse", "Equation", "Compound"]:
        i = regimes.index(regime)
        width_ratios[regime] = (ab[i][1] - ab[i][0]) / (hb[i][1] - hb[i][0])

    latency = data["source_reported_latency_ms_batch1_over_11_distances"]
    hb_over_anchor = (latency["HirotaBridge"] / latency["Integrable anchor"] - 1.0) * 100.0
    centered_over_hb = latency["Centered sensitivity"] / latency["HirotaBridge"]

    means = methods
    anchor_hb_diffs = {
        regime: means["HirotaBridge"]["means"][i] - means["Integrable anchor"]["means"][i]
        for i, regime in enumerate(regimes)
    }
    result = {
        "source": data["source"],
        "input_file": DATA.name,
        "scope": "Arithmetic over rounded values transcribed from the paper PDF only; no raw predictions or bootstrap code were available.",
        "checks": {
            "all_42_printed_mean_intervals_contain_mean": all(x["mean_inside_printed_ci"] for x in interval_checks),
            "interval_count": len(interval_checks),
            "anchor_to_hirotabridge_marginal_ci_width_ratio": width_ratios,
            "marginal_ci_widths": widths,
            "hirota_bridge_minus_anchor_printed_mean_differences": anchor_hb_diffs,
            "hirota_bridge_batch1_overhead_vs_anchor_percent": hb_over_anchor,
            "centered_sensitivity_to_hirota_bridge_batch1_latency_ratio": centered_over_hb,
        },
        "not_checked": [
            "raw endpoint predictions or independent trajectory IDs",
            "paired bootstrap resampling and estimand",
            "training-seed dependence and cluster handling",
            "numerical reference convergence",
            "code-to-PDF result identity",
            "T4 timing logs and full cost accounting",
            "coverage or validity of the reported 95% intervals",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["checks"], indent=2, ensure_ascii=False))
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
