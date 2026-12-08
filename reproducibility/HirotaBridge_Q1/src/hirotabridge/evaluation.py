"""Field, physics, extrapolation, and reliability evaluation."""

from __future__ import annotations

import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from torch.utils.data import DataLoader

from .equations import HirotaParameters, hirota_rhs
from .models import (
    ANCHOR_SCHEME_VERSION,
    SolverAnchoredHirotaBridge,
    effective_anchor_steps,
)
from .training import SnapshotDataset, attach_solver_anchor_cache, build_model


def channels_to_complex(values: np.ndarray) -> np.ndarray:
    return values[:, 0] + 1j * values[:, 1]


def _relative_norm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-12)


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(bool)
    n_positive = int(labels.sum())
    n_negative = int((~labels).sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float(
        (ranks[labels].sum() - n_positive * (n_positive + 1) / 2.0)
        / (n_positive * n_negative)
    )


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)[::-1]
    labels = labels[order].astype(np.float64)
    positives = labels.sum()
    if positives == 0:
        return float("nan")
    precision = np.cumsum(labels) / np.arange(1, labels.size + 1)
    return float(np.sum(precision * labels) / positives)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_path: str | Path,
    *,
    batch_size: int,
    device: str | torch.device,
    train_z_max: float,
    with_reliability: bool = True,
    anchor_cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    device = torch.device(device)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(saved["model_name"], saved["training_config"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    dataset = SnapshotDataset(data_path)
    t_tensor = torch.from_numpy(dataset.t).to(device)
    anchor_seconds_per_snapshot = 0.0
    if isinstance(model, SolverAnchoredHirotaBridge) and anchor_cache_dir is not None:
        cache_dir = Path(anchor_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        effective_steps = effective_anchor_steps(dataset.t.size, model.anchor_steps)
        cache_stem = (
            f"{Path(data_path).stem}_{ANCHOR_SCHEME_VERSION}_"
            f"steps{model.anchor_steps}_effective{effective_steps}_n{dataset.t.size}"
        )
        cache_path = cache_dir / f"{cache_stem}.npz"
        metadata_path = cache_dir / f"{cache_stem}.json"
        if cache_path.exists() and metadata_path.exists():
            cached = np.load(cache_path)
            dataset.anchor_cache = {
                int(key.removeprefix("snapshot_")): cached[key] for key in cached.files
            }
            anchor_seconds_per_snapshot = float(
                json.loads(metadata_path.read_text(encoding="utf-8"))[
                    "seconds_per_snapshot"
                ]
            )
        else:
            anchor_started = time.perf_counter()
            attach_solver_anchor_cache(
                dataset, model, t_tensor, device, batch_size=batch_size
            )
            anchor_elapsed = time.perf_counter() - anchor_started
            anchor_seconds_per_snapshot = anchor_elapsed / max(len(dataset.indices), 1)
            np.savez_compressed(
                cache_path,
                **{
                    f"snapshot_{snapshot}": values
                    for snapshot, values in dataset.anchor_cache.items()
                },
            )
            metadata_path.write_text(
                json.dumps(
                    {
                        "seconds_per_snapshot": anchor_seconds_per_snapshot,
                        "snapshots": len(dataset.indices),
                        "anchor_steps": model.anchor_steps,
                        "effective_anchor_steps": effective_steps,
                        "anchor_scheme_version": ANCHOR_SCHEME_VERSION,
                        "n_grid": int(dataset.t.size),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    dt = float(dataset.t[1] - dataset.t[0])
    rows: list[dict[str, float | int | str]] = []
    with torch.no_grad():
        for batch in loader:
            q0 = batch["q0"].to(device)
            target = batch["target"].to(device)
            parameters = batch["parameters"].to(device)
            z = batch["z"].to(device)
            started = time.perf_counter()
            if isinstance(model, SolverAnchoredHirotaBridge) and "integrable_anchor" in batch:
                output = model(
                    q0,
                    parameters,
                    z,
                    t_tensor,
                    integrable_anchor=batch["integrable_anchor"].to(device),
                )
            else:
                output = model(q0, parameters, z, t_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            prediction_np = channels_to_complex(output["prediction"].cpu().numpy())
            support_gate = output.get(
                "support_gate",
                torch.ones(q0.shape[0], device=device, dtype=q0.dtype),
            ).cpu().numpy()
            target_np = channels_to_complex(target.cpu().numpy())
            q0_np = channels_to_complex(q0.cpu().numpy())
            params_np = parameters.cpu().numpy()
            z_np = z.cpu().numpy()
            field_error = _relative_norm(prediction_np, target_np)
            amplitude_error = _relative_norm(np.abs(prediction_np), np.abs(target_np))
            pred_spectrum = np.abs(np.fft.fft(prediction_np, axis=-1))
            target_spectrum = np.abs(np.fft.fft(target_np, axis=-1))
            spectral_error = _relative_norm(pred_spectrum, target_spectrum)
            phase_difference = np.angle(prediction_np * np.conj(target_np))
            phase_weights = np.abs(target_np) ** 2
            phase_error = np.sqrt(
                np.sum(phase_weights * phase_difference**2, axis=-1)
                / np.maximum(np.sum(phase_weights, axis=-1), 1e-12)
            )
            predicted_mass = np.sum(np.abs(prediction_np) ** 2, axis=-1) * dt
            initial_mass = np.sum(np.abs(q0_np) ** 2, axis=-1) * dt
            expected_mass = initial_mass * np.exp(-2.0 * params_np[:, 2] * z_np)
            balance_error = np.abs(predicted_mass - expected_mass) / np.maximum(expected_mass, 1e-12)

            residual_score = np.full(q0.shape[0], np.nan)
            composition_score = np.full(q0.shape[0], np.nan)
            if with_reliability:
                epsilon_z = 0.01
                z_minus = torch.clamp(z - epsilon_z, min=0.0)
                z_plus = z + epsilon_z
                minus = channels_to_complex(model(q0, parameters, z_minus, t_tensor)["prediction"].cpu().numpy())
                plus = channels_to_complex(model(q0, parameters, z_plus, t_tensor)["prediction"].cpu().numpy())
                denominator_z = (z_plus - z_minus).cpu().numpy()[:, None]
                q_z = (plus - minus) / denominator_z
                for index in range(q0.shape[0]):
                    p = HirotaParameters(*[float(value) for value in params_np[index]])
                    rhs = hirota_rhs(prediction_np[index], dt, p)
                    residual_score[index] = np.linalg.norm(q_z[index] - rhs) / max(
                        np.linalg.norm(rhs), 1e-12
                    )
                half_z = 0.5 * z
                midpoint_channels = model(q0, parameters, half_z, t_tensor)["prediction"]
                composed = channels_to_complex(
                    model(midpoint_channels, parameters, half_z, t_tensor)["prediction"].cpu().numpy()
                )
                composition_score = _relative_norm(composed, prediction_np)

            for index in range(q0.shape[0]):
                rows.append(
                    {
                        "model": saved["model_name"],
                        "seed": int(saved["seed"]),
                        "trajectory": int(batch["trajectory"][index]),
                        "pulse_code": int(batch["pulse_code"][index]),
                        "z": float(z_np[index]),
                        "horizon": "interpolation" if z_np[index] <= train_z_max + 1e-7 else "extrapolation",
                        "relative_l2": float(field_error[index]),
                        "amplitude_l2": float(amplitude_error[index]),
                        "spectral_magnitude_l2": float(spectral_error[index]),
                        "weighted_phase_rmse": float(phase_error[index]),
                        "mass_balance_error": float(balance_error[index]),
                        "pde_residual_score": float(residual_score[index]),
                        "composition_score": float(composition_score[index]),
                        "support_gate": float(support_gate[index]),
                        "inference_seconds_per_sample": (
                            elapsed / q0.shape[0] + anchor_seconds_per_snapshot
                        ),
                    }
                )
    return pd.DataFrame(rows)


def fit_reliability_model(validation: pd.DataFrame) -> np.ndarray:
    raw_features = validation[
        ["pde_residual_score", "composition_score", "mass_balance_error"]
    ].to_numpy(dtype=np.float64)
    raw_target = validation["relative_l2"].to_numpy(dtype=np.float64)
    finite = np.isfinite(raw_target) & np.isfinite(raw_features).all(axis=1)
    if int(finite.sum()) < 4:
        raise ValueError("At least four finite validation rows are required for reliability calibration")
    features = np.log10(np.maximum(raw_features[finite], 0.0) + 1e-10)
    target = np.log10(np.maximum(raw_target[finite], 0.0) + 1e-10)
    design = np.column_stack([np.ones(features.shape[0]), features])
    return np.linalg.lstsq(design, target, rcond=None)[0]


def reliability_summary(
    frame: pd.DataFrame, weights: np.ndarray
) -> dict[str, float | int]:
    raw_features = frame[
        ["pde_residual_score", "composition_score", "mass_balance_error"]
    ].to_numpy(dtype=np.float64)
    errors = frame["relative_l2"].to_numpy(dtype=np.float64)
    finite = np.isfinite(errors) & np.isfinite(raw_features).all(axis=1)
    n_total = int(len(frame))
    n_valid = int(finite.sum())
    if n_valid < 2:
        return {
            "spearman_error_risk": float("nan"),
            "top20_error_auroc": float("nan"),
            "top20_error_average_precision": float("nan"),
            "n_valid": n_valid,
            "n_total": n_total,
        }
    features = np.log10(np.maximum(raw_features[finite], 0.0) + 1e-10)
    score = np.column_stack([np.ones(features.shape[0]), features]) @ weights
    errors = errors[finite]
    threshold = np.quantile(errors, 0.8)
    labels = errors >= threshold
    correlation = spearmanr(score, errors).statistic
    return {
        "spearman_error_risk": float(correlation),
        "top20_error_auroc": _binary_auc(labels, score),
        "top20_error_average_precision": _average_precision(labels, score),
        "n_valid": n_valid,
        "n_total": n_total,
    }
