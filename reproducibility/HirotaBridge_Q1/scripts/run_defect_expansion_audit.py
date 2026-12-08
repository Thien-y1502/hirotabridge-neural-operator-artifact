"""Numerically test the first- and second-order integrability-defect scaling."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hirotabridge.data import DEFECT_SCALES, smooth_periodic_taper, solve_variable_batch


ROOT = Path(__file__).resolve().parents[1]


def pulses(t: np.ndarray, n: int, *, tapered: bool) -> np.ndarray:
    rng = np.random.default_rng(90817)
    result = []
    for _ in range(n):
        amplitude = rng.uniform(0.8, 1.25)
        width = rng.uniform(0.9, 1.4)
        center = rng.uniform(-1.0, 1.0)
        chirp = rng.uniform(-0.35, 0.35)
        carrier = rng.uniform(-0.3, 0.3)
        x = t - center
        result.append(
            amplitude / np.cosh(x / width)
            * np.exp(1j * (carrier * x + 0.5 * chirp * x**2))
        )
    values = np.asarray(result)
    if tapered:
        values = values * smooth_periodic_taper(t)[None, :]
    return values


def main() -> None:
    raw = ROOT / "results" / "raw"
    figures = ROOT / "results" / "figures"
    audits = ROOT / "results" / "audits"
    for directory in (raw, figures, audits):
        directory.mkdir(parents=True, exist_ok=True)
    t = np.linspace(-15.0, 15.0, 256, endpoint=False)
    z = np.asarray([0.0, 1.0])
    lambdas = np.asarray([0.025, 0.05, 0.10, 0.20, 0.40])
    rows: list[dict[str, float | str | int]] = []
    for boundary_condition, tapered in (("untapered_negative_control", False), ("smooth_periodic", True)):
        q0 = pulses(t, 16, tapered=tapered)
        base = np.zeros((q0.shape[0], 5), dtype=np.float64)
        base[:, 0] = 0.5
        base[:, 1] = 0.05
        q_h = solve_variable_batch(q0, t, z, 0.005, base)[:, -1]
        denominator = np.linalg.norm(q_h, axis=-1)
        for defect_index, defect_name in ((1, "raman"), (2, "fourth_order_dispersion")):
            for lam in lambdas:
                plus = base.copy()
                minus = base.copy()
                plus[:, 2 + defect_index] = lam * DEFECT_SCALES[defect_index]
                minus[:, 2 + defect_index] = -lam * DEFECT_SCALES[defect_index]
                q_plus = solve_variable_batch(q0, t, z, 0.005, plus)[:, -1]
                q_minus = solve_variable_batch(q0, t, z, 0.005, minus)[:, -1]
                odd = np.linalg.norm(0.5 * (q_plus - q_minus), axis=-1) / denominator
                even = np.linalg.norm(0.5 * (q_plus + q_minus) - q_h, axis=-1) / denominator
                for sample in range(q0.shape[0]):
                    rows.append(
                        {
                            "boundary_condition": boundary_condition,
                            "defect": defect_name,
                            "sample": sample,
                            "lambda": float(lam),
                            "odd_first_order_response": float(odd[sample]),
                            "even_second_order_response": float(even[sample]),
                        }
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(raw / "defect_expansion.csv", index=False)
    summary = frame.groupby(["boundary_condition", "defect", "lambda"], as_index=False).agg(
        odd_first_order_response=("odd_first_order_response", "mean"),
        even_second_order_response=("even_second_order_response", "mean"),
    )
    slopes = {}
    for (boundary, name), group in summary.groupby(["boundary_condition", "defect"]):
        first_three = group.sort_values("lambda").iloc[:3]
        slopes[f"{boundary}:{name}"] = {
            "odd_response_slope": float(
                np.polyfit(
                    np.log(first_three["lambda"]),
                    np.log(first_three["odd_first_order_response"]),
                    1,
                )[0]
            ),
            "even_response_slope": float(
                np.polyfit(
                    np.log(first_three["lambda"]),
                    np.log(first_three["even_second_order_response"]),
                    1,
                )[0]
            ),
        }
    smooth_items = [value for key, value in slopes.items() if key.startswith("smooth_periodic:")]
    audit = {
        "slopes_smallest_three_defects": slopes,
        "pass": all(
            0.90 <= item["odd_response_slope"] <= 1.10
            and 1.80 <= item["even_response_slope"] <= 2.20
            for item in smooth_items
        ),
    }
    (audits / "defect_expansion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    for (boundary, name), group in summary.groupby(["boundary_condition", "defect"]):
        style = "-" if boundary == "smooth_periodic" else "--"
        label = f"{name}, {boundary}"
        axes[0].loglog(group["lambda"], group["odd_first_order_response"], "o" + style, label=label)
        axes[1].loglog(group["lambda"], group["even_second_order_response"], "o" + style, label=label)
    axes[0].set_title("Odd response: predicted first order")
    axes[1].set_title("Even response: predicted second order")
    for axis in axes:
        axis.set_xlabel("normalized defect magnitude")
        axis.set_ylabel("relative complex-field L2")
        axis.grid(alpha=0.25, which="both")
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "defect_expansion.png", dpi=220)
    plt.close(fig)
    print(json.dumps(audit, indent=2))
    if not audit["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
