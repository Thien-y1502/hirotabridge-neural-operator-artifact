"""Generate every prespecified trajectory-level split from a JSON config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hirotabridge.data import GenerationConfig, generate_split


SPECS = {
    "train": ("id", ("sech", "gaussian"), 1101),
    "validation": ("id", ("sech", "gaussian"), 2202),
    "test_id": ("id", ("sech", "gaussian"), 3303),
    "test_ood_family": ("id", ("supergaussian", "double"), 4404),
    "test_ood_parameter": ("ood_parameter", ("sech", "gaussian"), 5505),
    "test_ood_defect": ("ood_defect", ("sech", "gaussian"), 6606),
    "test_ood_pulse_parameter": (
        "ood_pulse_parameter",
        ("sech", "gaussian"),
        7707,
    ),
    "test_ood_equation_parameter": (
        "ood_equation_parameter",
        ("sech", "gaussian"),
        8808,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--output", default="data/pilot")
    args = parser.parse_args()
    config_path = Path(args.config)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    data = payload["data"]
    generation = GenerationConfig(
        n_grid=data["n_grid"],
        t_min=data["t_min"],
        t_max=data["t_max"],
        z_max=data["z_max"],
        dz=data["dz"],
        n_snapshots=data["n_snapshots"],
        batch_size=data["batch_size"],
        tangent_epsilon=data.get("tangent_epsilon", 0.05),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, count in data["splits"].items():
        regime, families, seed = SPECS[name]
        print(f"Generating {name}: {count} trajectories")
        generate_split(
            output / f"{name}.npz",
            n_trajectories=count,
            seed=seed,
            regime=regime,
            families=families,
            config=generation,
        )
    manifest = {
        "source_config": str(config_path),
        "splits": data["splits"],
        "split_policy": "disjoint seeds and entire trajectories",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
