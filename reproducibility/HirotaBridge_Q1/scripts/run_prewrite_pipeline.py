"""Run the frozen Colab experiment with resumable, audited stages."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "full"
STAGE_DIR = RESULTS / "pipeline_stages"


STAGES: list[tuple[str, list[list[str]]]] = [
    (
        "integrity_tests",
        [[sys.executable, "-m", "pytest", "-q", "--junitxml=results/full/audits/pytest.xml"]],
    ),
    (
        "theory_and_solver_audits",
        [
            [sys.executable, "scripts/verify_bilinear_identities.py"],
            [sys.executable, "scripts/run_solver_audit.py"],
            [sys.executable, "scripts/run_defect_expansion_audit.py"],
            [sys.executable, "scripts/run_independent_solver_crosscheck.py"],
        ],
    ),
    (
        "dataset_generation",
        [
            [
                sys.executable,
                "-u",
                "scripts/generate_datasets.py",
                "--config",
                "configs/full_colab_core.json",
                "--output",
                "data/full",
            ],
            [
                sys.executable,
                "-u",
                "scripts/regenerate_hard_splits.py",
                "--config",
                "configs/full_colab_core.json",
                "--output",
                "data/full",
                "--n-grid",
                "512",
                "--dz",
                "0.0025",
                "--batch-size",
                "16",
            ],
        ],
    ),
    (
        "dataset_reference_audit",
        [[
            sys.executable,
            "scripts/audit_dataset_reference.py",
            "--data",
            "data/full",
            "--output",
            "results/full/dataset_reference_audit.json",
            "--coarse-dz",
            "0.005",
            "--mass-tolerance",
            "0.0002",
            "--refinement-tolerance",
            "0.002",
        ]],
    ),
    (
        "hard_split_anchor_audits",
        [
            [
                sys.executable,
                "-u",
                "scripts/audit_coarse_anchor.py",
                "--data",
                "data/full/test_ood_parameter.npz",
                "--output",
                "results/full/anchor_audit/robust_parameter",
                "--steps",
                "64",
                "--samples",
                "200",
                "--batch-size",
                "16",
                "--device",
                "cuda",
            ],
            [
                sys.executable,
                "-u",
                "scripts/audit_coarse_anchor.py",
                "--data",
                "data/full/test_ood_pulse_parameter.npz",
                "--output",
                "results/full/anchor_audit/robust_pulse_parameter",
                "--steps",
                "64",
                "--samples",
                "200",
                "--batch-size",
                "16",
                "--device",
                "cuda",
            ],
        ],
    ),
    (
        "training_core",
        [[
            sys.executable,
            "-u",
            "scripts/train_models.py",
            "--config",
            "configs/full_colab_core.json",
            "--data",
            "data/full",
            "--output",
            "results/full/checkpoints",
            "--device",
            "cuda",
            "--skip-completed",
        ]],
    ),
    (
        "training_baselines",
        [[
            sys.executable,
            "-u",
            "scripts/train_models.py",
            "--config",
            "configs/full_colab_baselines.json",
            "--data",
            "data/full",
            "--output",
            "results/full/checkpoints",
            "--device",
            "cuda",
            "--skip-completed",
        ]],
    ),
    (
        "training_ablations",
        [[
            sys.executable,
            "-u",
            "scripts/train_models.py",
            "--config",
            "configs/full_colab_ablations.json",
            "--data",
            "data/full",
            "--output",
            "results/full/checkpoints",
            "--device",
            "cuda",
            "--skip-completed",
        ]],
    ),
    (
        "neural_evaluation",
        [[
            sys.executable,
            "-u",
            "scripts/evaluate_models.py",
            "--config",
            "configs/full_colab_core.json",
            "--data",
            "data/full",
            "--checkpoints",
            "results/full/checkpoints",
            "--output",
            "results/full/evaluation",
            "--device",
            "cuda",
            "--reliability-models",
            "none",
        ]],
    ),
    (
        "classical_comparators",
        [[
            sys.executable,
            "-u",
            "scripts/evaluate_classical_baselines.py",
            "--data",
            "data/full",
            "--output",
            "results/full/evaluation/classical_baseline_metrics.csv",
            "--append-to",
            "results/full/evaluation/snapshot_metrics.csv",
            "--runtime-trajectories",
            "16",
            "--dz",
            "0.005",
        ]],
    ),
    (
        "hierarchical_statistics",
        [[
            sys.executable,
            "-u",
            "scripts/analyze_full.py",
            "--metrics",
            "results/full/evaluation/snapshot_metrics.csv",
            "--output",
            "results/full/analysis",
            "--resamples",
            "10000",
        ]],
    ),
    (
        "candidate_reliability",
        [
            [
                sys.executable,
                "-u",
                "scripts/evaluate_models.py",
                "--config",
                "configs/full_colab_core.json",
                "--data",
                "data/full",
                "--checkpoints",
                "results/full/checkpoints",
                "--output",
                "results/full/reliability_candidate",
                "--device",
                "cuda",
                "--models",
                "bridge_solver_source_periodic",
                "--reliability-models",
                "bridge_solver_source_periodic",
            ],
            [
                sys.executable,
                "scripts/postprocess_reliability.py",
                "--metrics",
                "results/full/reliability_candidate/snapshot_metrics.csv",
                "--output",
                "results/full/reliability_candidate",
            ],
        ],
    ),
    (
        "runtime_benchmark",
        [[
            sys.executable,
            "scripts/benchmark_runtime.py",
            "--checkpoint",
            "results/full/checkpoints/bridge_solver_source_periodic_seed0.pt",
            "--data",
            "data/full/test_id.npz",
            "--output",
            "results/full/runtime_benchmark.json",
            "--device",
            "cuda",
        ]],
    ),
    (
        "figures_and_frozen_tables",
        [
            [
                sys.executable,
                "scripts/generate_figures.py",
                "--evaluation",
                "results/full/evaluation",
                "--reliability-evaluation",
                "results/full/reliability_candidate",
                "--analysis",
                "results/full/analysis",
                "--output",
                "results/full/figures",
            ],
            [sys.executable, "scripts/build_prewrite_summary.py", "--root", "results/full", "--checkpoints", "results/full/checkpoints"],
        ],
    ),
    (
        "submission_archives",
        [[
            sys.executable,
            "scripts/package_artifacts.py",
            "--project",
            ".",
            "--prefix",
            "HirotaBridge_Q1_prewrite",
        ]],
    ),
]


def write_environment() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (RESULTS / "environment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


def marker_passed(name: str) -> bool:
    marker = STAGE_DIR / f"{name}.json"
    if not marker.exists():
        return False
    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("status") == "passed"
    except (json.JSONDecodeError, OSError):
        return False


def run_stage(name: str, commands: list[list[str]], *, resume: bool) -> None:
    marker = STAGE_DIR / f"{name}.json"
    if resume and marker_passed(name):
        print(f"\n=== SKIP {name}: passed marker exists ===", flush=True)
        return
    started = time.time()
    record: dict[str, object] = {
        "stage": name,
        "status": "running",
        "started_unix": started,
        "commands": commands,
    }
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\n=== START {name} ===", flush=True)
    try:
        for command in commands:
            print("$ " + " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
    except Exception as exc:
        record.update(
            status="failed",
            finished_unix=time.time(),
            duration_seconds=time.time() - started,
            error=repr(exc),
        )
        marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise
    record.update(
        status="passed",
        finished_unix=time.time(),
        duration_seconds=time.time() - started,
    )
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"=== PASS {name} ({record['duration_seconds']:.1f} s) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-stage", choices=[name for name, _ in STAGES])
    parser.add_argument("--through-stage", choices=[name for name, _ in STAGES])
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    write_environment()
    names = [name for name, _ in STAGES]
    first = names.index(args.from_stage) if args.from_stage else 0
    last = names.index(args.through_stage) if args.through_stage else len(STAGES) - 1
    if first > last:
        parser.error("--from-stage must precede --through-stage")
    for name, commands in STAGES[first : last + 1]:
        run_stage(name, commands, resume=not args.no_resume)
    print("\nPREWRITE_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
