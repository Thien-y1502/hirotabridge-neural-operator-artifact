"""Audit convergence and runtime of the fixed coarse integrable anchor."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hirotabridge.models import coarse_integrable_anchor, effective_anchor_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/full/test_id.npz")
    parser.add_argument("--output", default="results/full/anchor_audit")
    parser.add_argument("--steps", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    payload = np.load(args.data)
    required = {"q_integrable", "parameters", "z", "t"}
    missing = required.difference(payload.files)
    if missing:
        raise KeyError(f"Missing arrays in {args.data}: {sorted(missing)}")

    integrable_complex = payload["q_integrable"][: args.samples]
    q0_complex = integrable_complex[:, 0]
    q0_all = np.stack([q0_complex.real, q0_complex.imag], axis=1)
    parameters_all = payload["parameters"][: args.samples]
    z_grid = payload["z"]
    t_np = payload["t"]
    reference_all = np.stack(
        [integrable_complex.real, integrable_complex.imag], axis=2
    )
    device = torch.device(args.device)
    t = torch.as_tensor(t_np, dtype=torch.float32, device=device)
    rows: list[dict[str, float | int]] = []

    for steps in args.steps:
        start = time.perf_counter()
        errors: list[float] = []
        diagnostics: dict[str, int] = {}
        for left in range(0, len(q0_all), args.batch_size):
            right = min(left + args.batch_size, len(q0_all))
            q0 = torch.as_tensor(q0_all[left:right], dtype=torch.float32, device=device)
            parameters = torch.as_tensor(
                parameters_all[left:right], dtype=torch.float32, device=device
            )
            for horizon_index, z_value in enumerate(z_grid):
                z = torch.full(
                    (right - left,), float(z_value), dtype=torch.float32, device=device
                )
                with torch.no_grad():
                    prediction = coarse_integrable_anchor(
                        q0, parameters, z, t, steps=steps, diagnostics=diagnostics
                    ).cpu().numpy()
                reference = reference_all[left:right, horizon_index]
                numerator = np.linalg.norm(
                    (prediction - reference).reshape(right - left, -1), axis=1
                )
                denominator = np.linalg.norm(
                    reference.reshape(right - left, -1), axis=1
                )
                errors.extend((numerator / np.maximum(denominator, 1e-12)).tolist())
        elapsed = time.perf_counter() - start
        values = np.asarray(errors)
        rows.append(
            {
                "steps": steps,
                "effective_steps": effective_anchor_steps(t_np.size, steps),
                "relative_l2_mean": float(values.mean()),
                "relative_l2_median": float(np.median(values)),
                "relative_l2_p95": float(np.quantile(values, 0.95)),
                "relative_l2_max": float(values.max()),
                "seconds_per_snapshot": elapsed / len(values),
                "samples": len(q0_all),
                "snapshots": len(values),
                "refined_samples": diagnostics["refined_samples"] if "refined_samples" in diagnostics else 0,
                "refinement_events": diagnostics["refinement_events"] if "refinement_events" in diagnostics else 0,
                "max_refinement": diagnostics["max_refinement"] if "max_refinement" in diagnostics else 0,
            }
        )

    frame = pd.DataFrame(rows).sort_values("steps")
    rates = [float("nan")]
    means = frame["relative_l2_mean"].to_numpy()
    step_values = frame["steps"].to_numpy()
    for index in range(1, len(frame)):
        rates.append(
            float(
                np.log(means[index - 1] / means[index])
                / np.log(step_values[index] / step_values[index - 1])
            )
        )
    frame["empirical_rate"] = rates
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "coarse_anchor_convergence.csv", index=False)
    (output / "audit_metadata.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
