"""Evaluate intrusive numerical baselines stored with each trajectory split.

The data generator stores both the zero-defect integrable trajectory and
centered finite-difference sensitivities.  They define two non-neural
baselines: an integrable solver that ignores defects, and its first-order
perturbation correction.  Accuracy uses the frozen stored arrays; a small
online rerun separately measures numerical-solver cost.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hirotabridge.data import DEFECT_SCALES, solve_variable_batch


def relative_norm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-12)


def metric_rows(
    *,
    prediction: np.ndarray,
    target: np.ndarray,
    q0: np.ndarray,
    parameters: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    pulse_codes: np.ndarray,
    trajectory_ids: np.ndarray,
    split: str,
    model: str,
    train_z_max: float,
) -> list[dict[str, float | int | str]]:
    dt = float(t[1] - t[0])
    field_error = relative_norm(prediction, target)
    amplitude_error = relative_norm(np.abs(prediction), np.abs(target))
    spectral_error = relative_norm(
        np.abs(np.fft.fft(prediction, axis=-1)),
        np.abs(np.fft.fft(target, axis=-1)),
    )
    phase_difference = np.angle(prediction * np.conj(target))
    phase_weights = np.abs(target) ** 2
    phase_error = np.sqrt(
        np.sum(phase_weights * phase_difference**2, axis=-1)
        / np.maximum(np.sum(phase_weights, axis=-1), 1e-12)
    )
    predicted_mass = np.sum(np.abs(prediction) ** 2, axis=-1) * dt
    initial_mass = np.sum(np.abs(q0) ** 2, axis=-1) * dt
    expected_mass = initial_mass[:, None] * np.exp(-2.0 * parameters[:, 2:3] * z[None, :])
    balance_error = np.abs(predicted_mass - expected_mass) / np.maximum(expected_mass, 1e-12)

    rows: list[dict[str, float | int | str]] = []
    for trajectory in range(prediction.shape[0]):
        for snapshot in range(prediction.shape[1]):
            rows.append(
                {
                    "split": split,
                    "model": model,
                    "seed": -1,
                    "trajectory": int(trajectory_ids[trajectory]),
                    "pulse_code": int(pulse_codes[trajectory]),
                    "z": float(z[snapshot]),
                    "horizon": "interpolation" if z[snapshot] <= train_z_max + 1e-7 else "extrapolation",
                    "relative_l2": float(field_error[trajectory, snapshot]),
                    "amplitude_l2": float(amplitude_error[trajectory, snapshot]),
                    "spectral_magnitude_l2": float(spectral_error[trajectory, snapshot]),
                    "weighted_phase_rmse": float(phase_error[trajectory, snapshot]),
                    "mass_balance_error": float(balance_error[trajectory, snapshot]),
                    "pde_residual_score": float("nan"),
                    "composition_score": float("nan"),
                    "inference_seconds_per_sample": float("nan"),
                }
            )
    return rows


def evaluate_split(path: Path, split: str, train_z_max: float) -> pd.DataFrame:
    payload = np.load(path)
    target = payload["q_full"][:, 1:].astype(np.complex128)
    integrable = payload["q_integrable"][:, 1:].astype(np.complex128)
    tangent = payload["q_tangent"][:, 1:].astype(np.complex128)
    parameters = payload["parameters"].astype(np.float64)
    normalized_defects = parameters[:, 2:] / np.asarray(DEFECT_SCALES)[None, :]
    first_order = integrable + np.einsum("bk,bskn->bsn", normalized_defects, tangent)
    common = {
        "target": target,
        "q0": payload["q_full"][:, 0].astype(np.complex128),
        "parameters": parameters,
        "z": payload["z"][1:].astype(np.float64),
        "t": payload["t"].astype(np.float64),
        "pulse_codes": payload["pulse_codes"],
        "trajectory_ids": payload["trajectory_ids"],
        "split": split,
        "train_z_max": train_z_max,
    }
    rows = metric_rows(prediction=integrable, model="integrable_solver", **common)
    rows.extend(metric_rows(prediction=first_order, model="first_order_sensitivity", **common))
    return pd.DataFrame(rows)


def benchmark_runtime(
    data_path: Path,
    *,
    dz: float,
    count: int,
    tangent_epsilon: float,
) -> dict[str, float | int]:
    payload = np.load(data_path)
    count = min(count, payload["q_full"].shape[0])
    q0 = payload["q_full"][:count, 0].astype(np.complex128)
    t = payload["t"].astype(np.float64)
    z = payload["z"].astype(np.float64)
    parameters = payload["parameters"][:count].astype(np.float64)
    integrable_parameters = parameters.copy()
    integrable_parameters[:, 2:] = 0.0
    started = time.perf_counter()
    solve_variable_batch(q0, t, z, dz, integrable_parameters)
    integrable_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for defect_index, scale in enumerate(DEFECT_SCALES):
        plus = integrable_parameters.copy()
        minus = integrable_parameters.copy()
        plus[:, 2 + defect_index] = tangent_epsilon * scale
        minus[:, 2 + defect_index] = -tangent_epsilon * scale
        solve_variable_batch(q0, t, z, dz, plus)
        solve_variable_batch(q0, t, z, dz, minus)
    tangent_seconds = time.perf_counter() - started
    return {
        "n_trajectories": count,
        "dz": dz,
        "tangent_epsilon": tangent_epsilon,
        "integrable_solver_seconds_per_trajectory": integrable_seconds / count,
        "first_order_sensitivity_seconds_per_trajectory": (integrable_seconds + tangent_seconds) / count,
        "sensitivity_extra_solve_factor": 6,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--output", default="results/full/evaluation/classical_baseline_metrics.csv")
    parser.add_argument("--append-to")
    parser.add_argument("--train-z-max", type=float, default=1.0)
    parser.add_argument("--dz", type=float, default=0.005)
    parser.add_argument("--runtime-trajectories", type=int, default=8)
    parser.add_argument("--tangent-epsilon", type=float, default=0.05)
    args = parser.parse_args()
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    frames = [
        evaluate_split(data / f"{split}.npz", split, args.train_z_max)
        for split in manifest["splits"]
        if split != "train"
    ]
    classical = pd.concat(frames, ignore_index=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    classical.to_csv(output, index=False)
    runtime = benchmark_runtime(
        data / "test_id.npz",
        dz=args.dz,
        count=args.runtime_trajectories,
        tangent_epsilon=args.tangent_epsilon,
    )
    (output.parent / "classical_baseline_runtime.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )
    if args.append_to:
        destination = Path(args.append_to)
        neural = pd.read_csv(destination)
        neural = neural[~neural["model"].isin(classical["model"].unique())]
        pd.concat([neural, classical], ignore_index=True).to_csv(destination, index=False)
    print(classical.groupby(["model", "split", "horizon"])["relative_l2"].mean())
    print(json.dumps(runtime, indent=2))


if __name__ == "__main__":
    main()
