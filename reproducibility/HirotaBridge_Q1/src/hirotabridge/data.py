"""Leakage-resistant trajectory generation for HirotaBridge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .equations import spectral_wavenumbers
from .solver import phi


DEFECT_SCALES = np.asarray([0.05, 0.02, 0.002], dtype=np.float64)
PARAMETER_NAMES = ["alpha", "beta", "attenuation", "raman", "fourth_order_dispersion"]
PULSE_CODES = {"sech": 0, "gaussian": 1, "supergaussian": 2, "double": 3}


@dataclass(frozen=True)
class GenerationConfig:
    n_grid: int = 256
    t_min: float = -15.0
    t_max: float = 15.0
    z_max: float = 2.0
    dz: float = 0.005
    n_snapshots: int = 11
    batch_size: int = 32
    tangent_epsilon: float = 0.05

    @property
    def t(self) -> np.ndarray:
        return np.linspace(self.t_min, self.t_max, self.n_grid, endpoint=False)

    @property
    def z(self) -> np.ndarray:
        return np.linspace(0.0, self.z_max, self.n_snapshots)


def smooth_periodic_taper(t: np.ndarray, flat_fraction: float = 0.75) -> np.ndarray:
    """C-infinity taper that is flat centrally and zero at the window edges.

    High-order dispersion makes a merely small endpoint mismatch numerically
    significant.  This taper enforces compatibility with the periodic spectral
    representation without modifying the central pulse region.
    """

    if not 0.0 < flat_fraction < 1.0:
        raise ValueError("flat_fraction must lie strictly between zero and one.")
    t = np.asarray(t, dtype=np.float64)
    half_width = max(abs(float(t[0])), abs(float(t[-1] + (t[1] - t[0]))))
    radius = np.abs(t) / half_width
    window = np.ones_like(radius)
    transition = radius > flat_fraction
    y = (radius[transition] - flat_fraction) / (1.0 - flat_fraction)
    y = np.clip(y, 0.0, 1.0)
    left = np.exp(-1.0 / np.clip(y, 1e-15, None))
    right = np.exp(-1.0 / np.clip(1.0 - y, 1e-15, None))
    window[transition] = right / (left + right)
    window[radius >= 1.0] = 0.0
    return window


def _sample_initial_pulses(
    rng: np.random.Generator,
    t: np.ndarray,
    n: int,
    families: tuple[str, ...],
    regime: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q0 = np.empty((n, t.size), dtype=np.complex128)
    codes = np.empty(n, dtype=np.int64)
    pulse_parameters = np.empty((n, 6), dtype=np.float64)
    taper = smooth_periodic_taper(t)
    for i in range(n):
        family = families[int(rng.integers(0, len(families)))]
        if regime in {"ood_parameter", "ood_pulse_parameter"}:
            amplitude = rng.uniform(1.45, 1.8)
            width = rng.choice([rng.uniform(0.5, 0.7), rng.uniform(1.6, 1.9)])
            chirp = rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.2)
        else:
            amplitude = rng.uniform(0.65, 1.35)
            width = rng.uniform(0.8, 1.5)
            chirp = rng.uniform(-0.55, 0.55)
        center = rng.uniform(-1.5, 1.5)
        carrier = rng.uniform(-0.45, 0.45)
        phase = rng.uniform(-np.pi, np.pi)
        x = (t - center) / width
        phase_field = carrier * (t - center) + 0.5 * chirp * (t - center) ** 2 + phase
        if family == "sech":
            envelope = amplitude / np.cosh(x)
        elif family == "gaussian":
            envelope = amplitude * np.exp(-0.5 * x**2)
        elif family == "supergaussian":
            envelope = amplitude * np.exp(-0.5 * x**4)
        elif family == "double":
            separation = rng.uniform(1.5, 3.5) * width
            relative_phase = rng.uniform(-np.pi, np.pi)
            envelope = amplitude / np.cosh((t - center - separation / 2.0) / width)
            envelope = envelope + 0.75 * amplitude / np.cosh((t - center + separation / 2.0) / width) * np.exp(
                1j * relative_phase
            )
        else:
            raise ValueError(f"Unknown pulse family: {family}")
        q0[i] = envelope * np.exp(1j * phase_field) * taper
        codes[i] = PULSE_CODES[family]
        pulse_parameters[i] = [amplitude, width, center, carrier, chirp, phase]
    return q0, codes, pulse_parameters


def _sample_equation_parameters(
    rng: np.random.Generator,
    n: int,
    regime: str,
) -> np.ndarray:
    parameters = np.zeros((n, 5), dtype=np.float64)
    if regime in {"ood_parameter", "ood_equation_parameter"}:
        alpha_low = rng.uniform(0.30, 0.37, n)
        alpha_high = rng.uniform(0.63, 0.70, n)
        beta_low = rng.uniform(0.012, 0.022, n)
        beta_high = rng.uniform(0.082, 0.10, n)
        parameters[:, 0] = np.where(rng.random(n) < 0.5, alpha_low, alpha_high)
        parameters[:, 1] = np.where(rng.random(n) < 0.5, beta_low, beta_high)
    else:
        parameters[:, 0] = rng.uniform(0.40, 0.60, n)
        parameters[:, 1] = rng.uniform(0.03, 0.07, n)
    if regime == "integrable":
        return parameters
    if regime == "ood_defect":
        normalized = rng.uniform(1.05, 1.55, size=(n, 3))
    else:
        normalized = rng.uniform(0.0, 0.85, size=(n, 3))
    normalized[:, 1:] *= rng.choice([-1.0, 1.0], size=(n, 2))
    if regime not in {
        "ood_defect",
        "ood_parameter",
        "ood_pulse_parameter",
        "ood_equation_parameter",
    }:
        normalized[rng.random(n) < 0.20] = 0.0
    parameters[:, 2:] = normalized * DEFECT_SCALES
    return parameters


def solve_variable_batch(
    q0: np.ndarray,
    t: np.ndarray,
    z_save: np.ndarray,
    dz: float,
    parameters: np.ndarray,
    *,
    dealias: bool = True,
) -> np.ndarray:
    """Vectorized ETDRK4 for samples with different physical parameters."""

    q0 = np.asarray(q0, dtype=np.complex128)
    parameters = np.asarray(parameters, dtype=np.float64)
    if q0.ndim != 2 or q0.shape[1] != t.size:
        raise ValueError("q0 must have shape [batch, time].")
    if parameters.shape != (q0.shape[0], 5):
        raise ValueError("parameters must have shape [batch, 5].")
    dt = float(t[1] - t[0])
    k = spectral_wavenumbers(t.size, dt)[None, :]
    alpha = parameters[:, 0:1]
    beta = parameters[:, 1:2]
    attenuation = parameters[:, 2:3]
    raman = parameters[:, 3:4]
    d4 = parameters[:, 4:5]
    linear = -attenuation - 1j * alpha * k**2 + 1j * beta * k**3 + 1j * d4 * k**4
    zz = dz * linear
    E = np.exp(zz)
    E2 = np.exp(zz / 2.0)
    Q = 0.5 * dz * phi(zz / 2.0, 1)
    p1, p2, p3 = phi(zz, 1), phi(zz, 2), phi(zz, 3)
    f1 = dz * (p1 - 3.0 * p2 + 4.0 * p3)
    f2 = dz * (p2 - 2.0 * p3)
    f3 = dz * (-p2 + 4.0 * p3)
    mask = np.ones(t.size, dtype=np.float64)
    if dealias:
        mode = np.fft.fftfreq(t.size) * t.size
        mask[np.abs(mode) > t.size / 3.0] = 0.0

    def nonlinear_hat(q_hat: np.ndarray) -> np.ndarray:
        q = np.fft.ifft(q_hat, axis=-1)
        q_t = np.fft.ifft(1j * k * q_hat, axis=-1)
        intensity = np.abs(q) ** 2
        nonlinear = 2j * alpha * intensity * q - 6.0 * beta * intensity * q_t
        intensity_t = np.fft.ifft(1j * k * np.fft.fft(intensity, axis=-1), axis=-1).real
        nonlinear = nonlinear - raman * q * intensity_t
        return mask[None, :] * np.fft.fft(nonlinear, axis=-1)

    requested_steps = np.rint(z_save / dz).astype(int)
    # Saved datasets store coordinates as float32, so a mathematically aligned
    # snapshot such as 0.2 may reload as 0.200000003.  Accept only round-off at
    # a tiny fraction of one propagation step; larger misalignment remains an
    # error because the solver saves exclusively at integer steps.
    float32_roundoff = (
        4.0
        * np.finfo(np.float32).eps
        * max(1.0, float(np.max(np.abs(z_save))))
    )
    alignment_tolerance = max(
        1e-11,
        min(1e-3 * abs(float(dz)), float32_roundoff),
    )
    if not np.allclose(
        requested_steps * dz,
        z_save,
        atol=alignment_tolerance,
        rtol=1e-10,
    ):
        raise ValueError("Every requested z must be an integer multiple of dz.")
    step_to_index = {int(step): index for index, step in enumerate(requested_steps)}
    result = np.empty((q0.shape[0], z_save.size, t.size), dtype=np.complex128)
    q_hat = np.fft.fft(q0, axis=-1)
    if 0 in step_to_index:
        result[:, step_to_index[0]] = q0
    for step in range(1, int(requested_steps.max()) + 1):
        Nv = nonlinear_hat(q_hat)
        aa = E2 * q_hat + Q * Nv
        Na = nonlinear_hat(aa)
        bb = E2 * q_hat + Q * Na
        Nb = nonlinear_hat(bb)
        cc = E2 * aa + Q * (2.0 * Nb - Nv)
        Nc = nonlinear_hat(cc)
        q_hat = E * q_hat + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
        if step in step_to_index:
            result[:, step_to_index[step]] = np.fft.ifft(q_hat, axis=-1)
    return result


def generate_split(
    output_path: str | Path,
    *,
    n_trajectories: int,
    seed: int,
    regime: str,
    families: Iterable[str],
    config: GenerationConfig,
) -> None:
    """Generate one trajectory-level split and its metadata."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    families_tuple = tuple(families)
    rng = np.random.default_rng(seed)
    t, z = config.t, config.z
    q0, pulse_codes, pulse_parameters = _sample_initial_pulses(
        rng, t, n_trajectories, families_tuple, regime
    )
    parameters = _sample_equation_parameters(rng, n_trajectories, regime)
    q_full_batches: list[np.ndarray] = []
    q_integrable_batches: list[np.ndarray] = []
    q_tangent_batches: list[np.ndarray] = []
    for start in range(0, n_trajectories, config.batch_size):
        end = min(start + config.batch_size, n_trajectories)
        batch_q0 = q0[start:end]
        batch_params = parameters[start:end]
        q_full_batches.append(solve_variable_batch(batch_q0, t, z, config.dz, batch_params))
        integrable_params = batch_params.copy()
        integrable_params[:, 2:] = 0.0
        q_integrable_batches.append(
            solve_variable_batch(batch_q0, t, z, config.dz, integrable_params)
        )
        tangent_directions = []
        for defect_index in range(3):
            plus = integrable_params.copy()
            minus = integrable_params.copy()
            plus[:, 2 + defect_index] = config.tangent_epsilon * DEFECT_SCALES[defect_index]
            minus[:, 2 + defect_index] = -config.tangent_epsilon * DEFECT_SCALES[defect_index]
            q_plus = solve_variable_batch(batch_q0, t, z, config.dz, plus)
            q_minus = solve_variable_batch(batch_q0, t, z, config.dz, minus)
            tangent_directions.append((q_plus - q_minus) / (2.0 * config.tangent_epsilon))
        q_tangent_batches.append(np.stack(tangent_directions, axis=2))
    q_full = np.concatenate(q_full_batches, axis=0).astype(np.complex64)
    q_integrable = np.concatenate(q_integrable_batches, axis=0).astype(np.complex64)
    q_tangent = np.concatenate(q_tangent_batches, axis=0).astype(np.complex64)
    np.savez_compressed(
        output_path,
        t=t.astype(np.float32),
        z=z.astype(np.float32),
        q_full=q_full,
        q_integrable=q_integrable,
        q_tangent=q_tangent,
        parameters=parameters.astype(np.float32),
        pulse_codes=pulse_codes,
        pulse_parameters=pulse_parameters.astype(np.float32),
        trajectory_ids=np.arange(n_trajectories, dtype=np.int64),
    )
    metadata = {
        "seed": seed,
        "regime": regime,
        "families": list(families_tuple),
        "n_trajectories": n_trajectories,
        "generation_config": config.__dict__,
        "parameter_names": PARAMETER_NAMES,
        "defect_scales": DEFECT_SCALES.tolist(),
        "split_unit": "entire trajectory",
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
