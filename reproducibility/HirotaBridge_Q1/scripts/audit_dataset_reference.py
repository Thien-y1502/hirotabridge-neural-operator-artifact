"""Audit trajectory splits, balance laws, and reference discretization error."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample

from hirotabridge.data import solve_variable_batch
from hirotabridge.equations import relative_l2


def pulse_hash(q: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(q).view(np.uint8)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/pilot_v2")
    parser.add_argument("--output", default="results/audits/dataset_reference_pilot_v2.json")
    parser.add_argument("--coarse-dz", type=float, default=0.01)
    parser.add_argument("--mass-tolerance", type=float, default=2e-4)
    parser.add_argument("--refinement-tolerance", type=float, default=2e-3)
    parser.add_argument("--refinement-trajectories", type=int, default=4)
    args = parser.parse_args()
    data_dir = Path(args.data)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        split_names = list(
            json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]
        )
    else:
        split_names = sorted(path.stem for path in data_dir.glob("*.npz"))
    hashes: dict[str, set[str]] = {}
    split_shapes = {}
    mass_errors = {}
    for split in split_names:
        payload = np.load(data_dir / f"{split}.npz")
        q = payload["q_full"]
        hashes[split] = {pulse_hash(item) for item in q[:, 0]}
        split_shapes[split] = list(q.shape)
        t, z, parameters = payload["t"], payload["z"], payload["parameters"]
        dt = float(t[1] - t[0])
        observed = np.sum(np.abs(q) ** 2, axis=-1) * dt
        expected = observed[:, :1] * np.exp(-2.0 * parameters[:, 2:3] * z[None, :])
        mass_errors[split] = float(np.max(np.abs(observed - expected) / np.maximum(expected, 1e-12)))

    overlaps = {}
    for i, first in enumerate(split_names):
        for second in split_names[i + 1 :]:
            overlaps[f"{first}:{second}"] = len(hashes[first] & hashes[second])

    # Every evaluation regime is refined because the hardest OOD split, rather
    # than validation, commonly determines the required resolution.
    refinement_by_split = {}
    for split in split_names:
        payload = np.load(data_dir / f"{split}.npz")
        count = min(args.refinement_trajectories, payload["q_full"].shape[0])
        t_coarse = payload["t"].astype(np.float64)
        domain_length = float((t_coarse[1] - t_coarse[0]) * t_coarse.size)
        t_fine = np.linspace(
            float(t_coarse[0]),
            float(t_coarse[0] + domain_length),
            2 * t_coarse.size,
            endpoint=False,
        )
        q0_fine = resample(
            payload["q_full"][:count, 0].astype(np.complex128),
            2 * t_coarse.size,
            axis=-1,
        )
        fine = solve_variable_batch(
            q0_fine,
            t_fine,
            payload["z"].astype(np.float64),
            args.coarse_dz / 2.0,
            payload["parameters"][:count].astype(np.float64),
        )
        fine_on_coarse = fine[:, :, ::2]
        coarse = payload["q_full"][:count].astype(np.complex128)
        refinement_errors = relative_l2(
            coarse[:, 1:].reshape(-1, coarse.shape[-1]),
            fine_on_coarse[:, 1:].reshape(-1, coarse.shape[-1]),
        )
        refinement_by_split[split] = {
            "n_trajectories": count,
            "coarse_grid": int(t_coarse.size),
            "fine_grid": int(t_fine.size),
            "coarse_dz": args.coarse_dz,
            "fine_dz": args.coarse_dz / 2.0,
            "mean_relative_l2": float(np.mean(refinement_errors)),
            "max_relative_l2": float(np.max(refinement_errors)),
        }
    audit = {
        "split_shapes": split_shapes,
        "pairwise_exact_pulse_hash_overlap": overlaps,
        "no_exact_overlap_pass": all(value == 0 for value in overlaps.values()),
        "max_mass_balance_error_by_split": mass_errors,
        "reference_refinement_by_split": refinement_by_split,
    }
    audit["mass_balance_tolerance"] = args.mass_tolerance
    audit["mass_balance_pass"] = all(
        value < args.mass_tolerance for value in mass_errors.values()
    )
    audit["reference_refinement_tolerance"] = args.refinement_tolerance
    audit["reference_refinement_pass"] = all(
        value["max_relative_l2"] < args.refinement_tolerance
        for value in refinement_by_split.values()
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if (
        not audit["no_exact_overlap_pass"]
        or not audit["mass_balance_pass"]
        or not audit["reference_refinement_pass"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
