"""Train every prespecified model and seed."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from hirotabridge.training import train_one


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--data", default="data/pilot")
    parser.add_argument("--output", default="results/pilot/checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of configured model names to train.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip runs that already have both a checkpoint and training metadata.",
    )
    args = parser.parse_args()
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    configured_models = payload["models"]
    selected_models = args.models or configured_models
    unknown = sorted(set(selected_models) - set(configured_models))
    if unknown:
        raise ValueError(f"Models not present in the configuration: {unknown}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for model_name in selected_models:
        for seed in payload["training"]["seeds"]:
            checkpoint = output / f"{model_name}_seed{seed}.pt"
            metadata = output / f"{model_name}_seed{seed}_training.json"
            if args.skip_completed and checkpoint.exists() and metadata.exists():
                results.append(json.loads(metadata.read_text(encoding="utf-8")))
                print(f"Skipping completed run: {model_name} seed={seed}")
                continue
            result = train_one(
                model_name,
                seed,
                args.data,
                args.output,
                payload["training"],
                args.device,
            )
            results.append(asdict(result))
    (output / "training_manifest.json").write_text(
        json.dumps({"device": args.device, "runs": results}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
