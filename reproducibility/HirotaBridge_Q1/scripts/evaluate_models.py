"""Evaluate all checkpoints on ID and prespecified OOD splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from hirotabridge.evaluation import (
    evaluate_checkpoint,
    fit_reliability_model,
    reliability_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--data", default="data/pilot")
    parser.add_argument("--checkpoints", default="results/pilot/checkpoints")
    parser.add_argument("--output", default="results/pilot/evaluation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Only evaluate these model names; the default evaluates every checkpoint.",
    )
    parser.add_argument(
        "--reliability-models",
        nargs="+",
        default=["all"],
        help="Model names for expensive residual/composition reliability metrics.",
    )
    args = parser.parse_args()
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    splits = [
        name
        for name in payload.get("data", {}).get("splits", {})
        if name != "train"
    ]
    if not splits:
        splits = [
            "validation",
            "test_id",
            "test_ood_family",
            "test_ood_parameter",
            "test_ood_defect",
        ]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    anchor_cache_dir = output.parent / "anchor_cache"
    all_frames = []
    reliability_rows = []
    for checkpoint in sorted(Path(args.checkpoints).glob("*.pt")):
        checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model_name = checkpoint_payload["model_name"]
        if "all" not in args.models and model_name not in args.models:
            continue
        with_reliability = (
            "all" in args.reliability_models or model_name in args.reliability_models
        )
        frames = {}
        for split in splits:
            frame = evaluate_checkpoint(
                checkpoint,
                Path(args.data) / f"{split}.npz",
                batch_size=payload["training"]["batch_size"],
                device=args.device,
                train_z_max=payload["training"]["train_z_max"],
                with_reliability=with_reliability,
                anchor_cache_dir=anchor_cache_dir,
            )
            frame.insert(0, "split", split)
            frames[split] = frame
            all_frames.append(frame)
        if with_reliability:
            weights = fit_reliability_model(frames["validation"])
            for split in [name for name in splits if name != "validation"]:
                summary = reliability_summary(frames[split], weights)
                summary.update(
                    {
                        "model": frames[split]["model"].iloc[0],
                        "seed": int(frames[split]["seed"].iloc[0]),
                        "split": split,
                    }
                )
                reliability_rows.append(summary)
    if not all_frames:
        raise RuntimeError(
            "No checkpoints matched --models. Available checkpoint files: "
            + ", ".join(path.name for path in sorted(Path(args.checkpoints).glob("*.pt")))
        )
    raw = pd.concat(all_frames, ignore_index=True)
    raw.to_csv(output / "snapshot_metrics.csv", index=False)
    reliability = pd.DataFrame(reliability_rows)
    reliability.to_csv(output / "reliability_metrics.csv", index=False)
    summary = (
        raw.groupby(["model", "seed", "split", "horizon"], as_index=False)
        .agg(
            relative_l2_mean=("relative_l2", "mean"),
            relative_l2_median=("relative_l2", "median"),
            amplitude_l2_mean=("amplitude_l2", "mean"),
            spectral_l2_mean=("spectral_magnitude_l2", "mean"),
            phase_rmse_mean=("weighted_phase_rmse", "mean"),
            mass_balance_mean=("mass_balance_error", "mean"),
            inference_seconds=("inference_seconds_per_sample", "mean"),
        )
    )
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print("\nReliability\n", reliability.to_string(index=False))


if __name__ == "__main__":
    main()
