"""Regenerate only under-resolved hard evaluation splits at a finer grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hirotabridge.data import GenerationConfig, generate_split
from generate_datasets import SPECS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_colab_core.json")
    parser.add_argument("--output", default="data/full")
    parser.add_argument("--n-grid", type=int, default=512)
    parser.add_argument("--dz", type=float, default=0.0025)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test_ood_parameter", "test_ood_pulse_parameter"],
    )
    args = parser.parse_args()
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data = payload["data"]
    generation = GenerationConfig(
        n_grid=args.n_grid,
        t_min=data["t_min"],
        t_max=data["t_max"],
        z_max=data["z_max"],
        dz=args.dz,
        n_snapshots=data["n_snapshots"],
        batch_size=args.batch_size,
        tangent_epsilon=data.get("tangent_epsilon", 0.05),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name in args.splits:
        if name not in data["splits"]:
            raise KeyError(f"Split {name!r} is absent from {args.config}")
        regime, families, seed = SPECS[name]
        count = int(data["splits"][name])
        print(
            f"Regenerating {name}: {count} trajectories, "
            f"N={args.n_grid}, dz={args.dz}",
            flush=True,
        )
        generate_split(
            output / f"{name}.npz",
            n_trajectories=count,
            seed=seed,
            regime=regime,
            families=families,
            config=generation,
        )
    # The original manifest deliberately remains intact because the split set,
    # seeds, and trajectory counts are unchanged.  The reference audit records
    # the actual per-split array shapes.


if __name__ == "__main__":
    main()
