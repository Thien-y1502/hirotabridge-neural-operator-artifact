"""Hardware-explicit online runtime benchmark for repeated trajectory queries."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from evaluate_classical_baselines import benchmark_runtime as benchmark_classical
from hirotabridge.training import build_model


def candidate_timing(
    checkpoint: Path,
    data_path: Path,
    *,
    trajectory_batch: int,
    repetitions: int,
    device: torch.device,
) -> dict[str, float | int]:
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model(saved["model_name"], saved["training_config"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    payload = np.load(data_path)
    count = min(trajectory_batch, payload["q_full"].shape[0])
    q0_complex = payload["q_full"][:count, 0]
    q0 = torch.as_tensor(
        np.stack([q0_complex.real, q0_complex.imag], axis=1),
        dtype=torch.float32,
        device=device,
    )
    parameters = torch.as_tensor(
        payload["parameters"][:count], dtype=torch.float32, device=device
    )
    t = torch.as_tensor(payload["t"], dtype=torch.float32, device=device)
    z_grid = torch.as_tensor(payload["z"], dtype=torch.float32, device=device)
    snapshots = int(z_grid.numel())
    q0_query = q0[:, None].expand(-1, snapshots, -1, -1).reshape(
        count * snapshots, 2, q0.shape[-1]
    )
    parameters_query = parameters[:, None].expand(-1, snapshots, -1).reshape(
        count * snapshots, parameters.shape[-1]
    )
    z_query = z_grid[None, :].expand(count, -1).reshape(-1)

    def run_once() -> None:
        with torch.no_grad():
            prediction = model(q0_query, parameters_query, z_query, t)["prediction"]
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("Non-finite prediction during runtime benchmark")
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    run_once()
    timings = []
    for _ in range(repetitions):
        start = time.perf_counter()
        run_once()
        timings.append(time.perf_counter() - start)
    values = np.asarray(timings, dtype=np.float64) / count
    return {
        "trajectory_batch": count,
        "snapshots_per_trajectory": snapshots,
        "repetitions": repetitions,
        "seconds_per_trajectory_median": float(np.median(values)),
        "seconds_per_trajectory_mean": float(values.mean()),
        "seconds_per_trajectory_std": float(values.std(ddof=1)),
        "seconds_per_snapshot_median": float(np.median(values) / snapshots),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="results/full/checkpoints/bridge_solver_source_periodic_seed0.pt",
    )
    parser.add_argument("--data", default="data/full/test_id.npz")
    parser.add_argument("--output", default="results/full/runtime_benchmark.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--candidate-batches", nargs="+", type=int, default=[1, 16, 64])
    parser.add_argument("--candidate-repetitions", type=int, default=10)
    parser.add_argument("--classical-batches", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--classical-repetitions", type=int, default=7)
    args = parser.parse_args()

    device = torch.device(args.device)
    candidate = [
        candidate_timing(
            Path(args.checkpoint),
            Path(args.data),
            trajectory_batch=batch,
            repetitions=args.candidate_repetitions,
            device=device,
        )
        for batch in args.candidate_batches
    ]
    classical = []
    for batch in args.classical_batches:
        repetitions = [
            benchmark_classical(
                Path(args.data), dz=0.005, count=batch, tangent_epsilon=0.05
            )
            for _ in range(args.classical_repetitions)
        ]
        classical.append(
            {
                "trajectory_batch": batch,
                "repetitions": args.classical_repetitions,
                "integrable_solver_seconds_per_trajectory_median": float(
                    np.median(
                        [row["integrable_solver_seconds_per_trajectory"] for row in repetitions]
                    )
                ),
                "first_order_sensitivity_seconds_per_trajectory_median": float(
                    np.median(
                        [row["first_order_sensitivity_seconds_per_trajectory"] for row in repetitions]
                    )
                ),
                "sensitivity_full_pde_solves": 7,
            }
        )
    payload = {
        "timing_scope": "online full-trajectory query over every stored horizon",
        "candidate_device": str(device),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_platform": platform.platform(),
        "candidate": candidate,
        "classical_cpu": classical,
        "comparison_warning": (
            "Wall-clock values are hardware- and batching-specific: the learned operator "
            "uses the stated accelerator, whereas the double-precision reference solvers use CPU."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
