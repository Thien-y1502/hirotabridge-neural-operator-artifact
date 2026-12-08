"""Second near-integrable PDE system: Perturbed Korteweg-de Vries (KdV) equation
with two-soliton overtaking collisions and dissipative-dispersive defects.

Integrable core (eps = 0):
    u_t + alpha * u * u_x + beta * u_xxx = 0

Perturbed system:
    u_t + alpha * u * u_x + beta * u_xxx = -eps_1 * u + eps_2 * u_xx - eps_3 * u_xxxxx
where:
    eps_1 >= 0 : linear damping (-eps_1 u)
    eps_2 >= 0 : Burgers-type viscosity (+eps_2 u_xx, dissipative in Fourier space: -eps_2 k^2)
    eps_3 in R : 5th-order Kawahara dispersive perturbation (-eps_3 u_xxxxx, purely dispersive: -i eps_3 k^5)

Domain: x in [-20, 20), N = 256 periodic grid; t in [0, 2.0].
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reproducibility" / "HirotaBridge_Q1" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hirotabridge.models import FNOFeatures1d  # noqa: E402
from hirotabridge.solver import phi  # noqa: E402


KDV_DEFECT_SCALES = np.asarray([0.08, 0.01, 0.001], dtype=np.float64)
KDV_DEFECT_SCALES_TORCH = (0.08, 0.01, 0.001)
KDV_PARAM_NAMES = ["alpha", "beta", "damping", "viscosity", "fifth_order_dispersion"]
KDV_PULSE_CODES = {"two_soliton": 0, "one_soliton": 1, "three_soliton": 2, "wave_packet": 3}


@dataclass(frozen=True)
class KdVConfig:
    n_grid: int = 256
    x_min: float = -20.0
    x_max: float = 20.0
    t_max: float = 2.0
    dt_ref: float = 0.002
    n_snapshots: int = 11
    batch_size: int = 32
    tangent_epsilon: float = 0.05

    @property
    def x(self) -> np.ndarray:
        return np.linspace(self.x_min, self.x_max, self.n_grid, endpoint=False)

    @property
    def t(self) -> np.ndarray:
        return np.linspace(0.0, self.t_max, self.n_snapshots)


def kdv_soliton(x: np.ndarray, t: float, *, amp: float, x0: float, alpha: float = 6.0, beta: float = 1.0) -> np.ndarray:
    """Exact 1-soliton solution of u_t + alpha u u_x + beta u_xxx = 0."""
    kappa = math.sqrt(max(alpha * amp / (12.0 * beta), 1e-12))
    speed = alpha * amp / 3.0
    return amp / np.cosh(kappa * (x - x0 - speed * t)) ** 2


def _sample_kdv_initial(
    rng: np.random.Generator, x: np.ndarray, n: int, families: tuple[str, ...], regime: str, parameters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    u0 = np.empty((n, x.size), dtype=np.float64)
    codes = np.empty(n, dtype=np.int64)
    for i in range(n):
        alpha = float(parameters[i, 0])
        beta = float(parameters[i, 1])
        fam = families[int(rng.integers(0, len(families)))]
        ood_p = regime in {"ood_parameter", "ood_pulse_parameter"}
        if fam == "two_soliton":
            a1 = rng.uniform(1.6, 2.1) if ood_p else rng.uniform(1.0, 1.55)
            a2 = rng.uniform(0.25, 0.45) if ood_p else rng.uniform(0.45, 0.80)
            x1 = rng.uniform(-7.0, -4.5)
            x2 = x1 + rng.uniform(2.5, 4.5)
            field = kdv_soliton(x, 0.0, amp=a1, x0=x1, alpha=alpha, beta=beta) + kdv_soliton(
                x, 0.0, amp=a2, x0=x2, alpha=alpha, beta=beta
            )
        elif fam == "one_soliton":
            a1 = rng.uniform(1.6, 2.2) if ood_p else rng.uniform(0.7, 1.5)
            x1 = rng.uniform(-5.0, -1.0)
            field = kdv_soliton(x, 0.0, amp=a1, x0=x1, alpha=alpha, beta=beta)
        elif fam == "three_soliton":
            a1, a2, a3 = rng.uniform(1.1, 1.5), rng.uniform(0.7, 1.0), rng.uniform(0.35, 0.6)
            x1 = rng.uniform(-8.5, -6.5)
            x2 = x1 + rng.uniform(2.5, 3.8)
            x3 = x2 + rng.uniform(2.5, 3.8)
            field = (
                kdv_soliton(x, 0.0, amp=a1, x0=x1, alpha=alpha, beta=beta)
                + kdv_soliton(x, 0.0, amp=a2, x0=x2, alpha=alpha, beta=beta)
                + kdv_soliton(x, 0.0, amp=a3, x0=x3, alpha=alpha, beta=beta)
            )
        elif fam == "wave_packet":
            a1 = rng.uniform(0.8, 1.3)
            w = rng.uniform(1.6, 2.4)
            x0 = rng.uniform(-4.0, 0.0)
            field = a1 * np.exp(-0.5 * ((x - x0) / w) ** 4) * (1.0 + 0.3 * np.cos(1.5 * (x - x0)))
        else:
            raise ValueError(f"Unknown KdV family: {fam}")
        u0[i] = field
        codes[i] = KDV_PULSE_CODES[fam]
    return u0, codes


def _sample_kdv_params(rng: np.random.Generator, n: int, regime: str) -> np.ndarray:
    params = np.zeros((n, 5), dtype=np.float64)
    if regime in {"ood_parameter", "ood_equation_parameter"}:
        a_lo = rng.uniform(3.8, 4.4, n)
        a_hi = rng.uniform(7.6, 8.2, n)
        b_lo = rng.uniform(0.60, 0.72, n)
        b_hi = rng.uniform(1.28, 1.42, n)
        params[:, 0] = np.where(rng.random(n) < 0.5, a_lo, a_hi)
        params[:, 1] = np.where(rng.random(n) < 0.5, b_lo, b_hi)
    else:
        params[:, 0] = rng.uniform(5.0, 7.0, n)
        params[:, 1] = rng.uniform(0.85, 1.15, n)

    if regime == "ood_defect":
        norm = rng.uniform(1.05, 1.55, size=(n, 3))
    else:
        norm = rng.uniform(0.0, 0.85, size=(n, 3))
    # Damping and Burgers viscosity stay nonnegative for physical stability; 5th-order dispersion is signed
    norm[:, 2] *= rng.choice([-1.0, 1.0], size=n)
    if regime not in {"ood_defect", "ood_parameter", "ood_pulse_parameter", "ood_equation_parameter"}:
        norm[rng.random(n) < 0.20] = 0.0
    params[:, 2:] = norm * KDV_DEFECT_SCALES
    return params


def solve_kdv_etdrk4_batch(
    u0: np.ndarray,
    x: np.ndarray,
    t_save: np.ndarray,
    dt_ref: float,
    parameters: np.ndarray,
    *,
    dealias: bool = True,
) -> np.ndarray:
    """Vectorized 2/3-dealiased ETDRK4 solver for Perturbed KdV."""
    u0 = np.asarray(u0, dtype=np.float64)
    parameters = np.asarray(parameters, dtype=np.float64)
    dx = float(x[1] - x[0])
    n_grid = x.size
    k = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=dx)[None, :]

    alpha = parameters[:, 0:1]
    beta = parameters[:, 1:2]
    eps1 = parameters[:, 2:3]
    eps2 = parameters[:, 3:4]
    eps3 = parameters[:, 4:5]

    # u_t = -beta u_xxx - eps1 u + eps2 u_xx - eps3 u_xxxxx - alpha (0.5 u^2)_x
    # Fourier symbols: d/dx -> ik, d^2/dx^2 -> -k^2, d^3/dx^3 -> -ik^3, d^5/dx^5 -> ik^5
    linear = 1j * beta * (k ** 3) - eps1 - eps2 * (k ** 2) - 1j * eps3 * (k ** 5)
    zz = dt_ref * linear
    E = np.exp(zz)
    E2 = np.exp(zz / 2.0)
    Q = 0.5 * dt_ref * phi(zz / 2.0, 1)
    p1, p2, p3 = phi(zz, 1), phi(zz, 2), phi(zz, 3)
    f1 = dt_ref * (p1 - 3.0 * p2 + 4.0 * p3)
    f2 = dt_ref * (p2 - 2.0 * p3)
    f3 = dt_ref * (-p2 + 4.0 * p3)

    mask = np.ones(n_grid, dtype=np.float64)
    if dealias:
        mode = np.fft.fftfreq(n_grid) * n_grid
        mask[np.abs(mode) > n_grid / 3.0] = 0.0

    def nonlin_hat(u_hat: np.ndarray) -> np.ndarray:
        u = np.fft.ifft(u_hat, axis=-1).real
        return mask[None, :] * (-0.5 * alpha * (1j * k) * np.fft.fft(u * u, axis=-1))

    req_steps = np.rint(t_save / dt_ref).astype(int)
    step_to_idx = {int(s): idx for idx, s in enumerate(req_steps)}
    result = np.empty((u0.shape[0], t_save.size, n_grid), dtype=np.float64)
    u_hat = np.fft.fft(u0.astype(np.complex128), axis=-1)
    if 0 in step_to_idx:
        result[:, step_to_idx[0]] = u0
    for step in range(1, int(req_steps.max()) + 1):
        Nv = nonlin_hat(u_hat)
        aa = E2 * u_hat + Q * Nv
        Na = nonlin_hat(aa)
        bb = E2 * u_hat + Q * Na
        Nb = nonlin_hat(bb)
        cc = E2 * aa + Q * (2.0 * Nb - Nv)
        Nc = nonlin_hat(cc)
        u_hat = E * u_hat + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
        if step in step_to_idx:
            result[:, step_to_idx[step]] = np.fft.ifft(u_hat, axis=-1).real
    return result


def generate_kdv_split(
    output_path: str | Path,
    *,
    n_trajectories: int,
    seed: int,
    regime: str,
    families: Iterable[str],
    config: KdVConfig,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return
    fam_tuple = tuple(families)
    rng = np.random.default_rng(seed)
    x, t = config.x, config.t
    parameters = _sample_kdv_params(rng, n_trajectories, regime)
    u0, codes = _sample_kdv_initial(rng, x, n_trajectories, fam_tuple, regime, parameters)

    u_full_b, u_int_b, u_tan_b = [], [], []
    for s in range(0, n_trajectories, config.batch_size):
        e = min(s + config.batch_size, n_trajectories)
        bu0 = u0[s:e]
        bp = parameters[s:e]
        u_full_b.append(solve_kdv_etdrk4_batch(bu0, x, t, config.dt_ref, bp))
        ip = bp.copy()
        ip[:, 2:] = 0.0
        u_int_b.append(solve_kdv_etdrk4_batch(bu0, x, t, config.dt_ref, ip))
        tan_dirs = []
        for d in range(3):
            plus = ip.copy()
            minus = ip.copy()
            plus[:, 2 + d] = config.tangent_epsilon * KDV_DEFECT_SCALES[d]
            minus[:, 2 + d] = -config.tangent_epsilon * KDV_DEFECT_SCALES[d]
            up = solve_kdv_etdrk4_batch(bu0, x, t, config.dt_ref, plus)
            um = solve_kdv_etdrk4_batch(bu0, x, t, config.dt_ref, minus)
            tan_dirs.append((up - um) / (2.0 * config.tangent_epsilon))
        u_tan_b.append(np.stack(tan_dirs, axis=2))

    np.savez_compressed(
        output_path,
        x=x.astype(np.float32),
        t=t.astype(np.float32),
        u_full=np.concatenate(u_full_b, axis=0).astype(np.float32),
        u_integrable=np.concatenate(u_int_b, axis=0).astype(np.float32),
        u_tangent=np.concatenate(u_tan_b, axis=0).astype(np.float32),
        parameters=parameters.astype(np.float32),
        pulse_codes=codes,
        trajectory_ids=np.arange(n_trajectories, dtype=np.int64),
    )
    meta = {
        "seed": seed,
        "regime": regime,
        "families": list(fam_tuple),
        "n_trajectories": n_trajectories,
        "parameter_names": KDV_PARAM_NAMES,
        "defect_scales": KDV_DEFECT_SCALES.tolist(),
    }
    output_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class KdVSnapshotDataset(Dataset):
    def __init__(self, path: str | Path, *, t_max: float | None = None) -> None:
        payload = np.load(path)
        self.x = payload["x"].astype(np.float32)
        self.t_grid = payload["t"].astype(np.float32)
        self.u_full = payload["u_full"].astype(np.float32)
        self.u_integrable = payload["u_integrable"].astype(np.float32)
        self.u_tangent = payload["u_tangent"].astype(np.float32)
        self.parameters = payload["parameters"].astype(np.float32)
        target_idx = np.flatnonzero(self.t_grid > 0)
        if t_max is not None:
            target_idx = target_idx[self.t_grid[target_idx] <= t_max + 1e-7]
        self.indices = [(traj, int(sn)) for traj in range(self.u_full.shape[0]) for sn in target_idx]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        traj, sn = self.indices[idx]
        item = {
            "u0": torch.from_numpy(self.u_full[traj, 0 : 1]),  # [1, N]
            "target": torch.from_numpy(self.u_full[traj, sn : sn + 1]),
            "integrable_target": torch.from_numpy(self.u_integrable[traj, sn : sn + 1]),
            "tangent_target": torch.from_numpy(self.u_tangent[traj, sn][:, None, :]),  # [3, 1, N]
            "parameters": torch.from_numpy(self.parameters[traj]),
            "t": torch.tensor(self.t_grid[sn], dtype=torch.float32),
            "trajectory": torch.tensor(traj, dtype=torch.int64),
        }
        if hasattr(self, "anchor_cache") and sn in self.anchor_cache:
            item["integrable_anchor"] = torch.from_numpy(self.anchor_cache[sn][traj])
        return item


def kdv_coarse_integrable_anchor(
    u0: torch.Tensor,
    parameters: torch.Tensor,
    t_eval: torch.Tensor,
    x: torch.Tensor,
    *,
    steps: int = 128,
    _refinement: int = 0,
) -> torch.Tensor:
    """Spectral Strang-RK4 anchor for integrable KdV u_t + alpha u u_x + beta u_xxx = 0
    with deterministic step-doubling fallback if any sample is non-finite."""
    u = u0[:, 0].to(torch.float32)
    n = u.shape[-1]
    dx = float((x[1] - x[0]).detach().cpu())
    k = 2.0 * math.pi * torch.fft.rfftfreq(n, d=dx).to(u0.device)
    alpha = parameters[:, 0:1]
    beta = parameters[:, 1:2]
    step = t_eval[:, None] / float(steps)
    linear = 1j * beta * (k[None, :] ** 3)
    half_step = torch.exp(0.5 * step * linear)

    mode = torch.fft.rfftfreq(n) * n
    dealias = (torch.abs(mode) <= n / 3.0).to(u0.device, dtype=torch.float32)[None, :]

    def nonlin(field: torch.Tensor) -> torch.Tensor:
        sq_hat = torch.fft.rfft(field * field, dim=-1) * dealias
        return torch.fft.irfft(-0.5 * alpha * (1j * k[None, :]) * sq_hat, n=n, dim=-1)

    for _ in range(steps):
        u = torch.fft.irfft(half_step * torch.fft.rfft(u, dim=-1), n=n, dim=-1)
        k1 = nonlin(u)
        k2 = nonlin(u + 0.5 * step * k1)
        k3 = nonlin(u + 0.5 * step * k2)
        k4 = nonlin(u + step * k3)
        u = u + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        u = torch.fft.irfft(half_step * torch.fft.rfft(u, dim=-1), n=n, dim=-1)

    out = torch.where((t_eval == 0)[:, None, None], u0, u[:, None, :])
    nonfinite = ~torch.isfinite(out).all(dim=(1, 2))
    if torch.any(nonfinite):
        if _refinement >= 3:
            raise FloatingPointError(f"KdV coarse anchor non-finite after {steps} steps.")
        refined = kdv_coarse_integrable_anchor(
            u0[nonfinite], parameters[nonfinite], t_eval[nonfinite], x,
            steps=2 * steps, _refinement=_refinement + 1,
        )
        out = out.clone()
        out[nonfinite] = refined
    return out


@torch.no_grad()
def attach_kdv_anchor_cache(
    dataset: KdVSnapshotDataset, x: torch.Tensor, device: torch.device, *, steps: int = 128, batch_size: int = 64
) -> None:
    snapshots = sorted({sn for _, sn in dataset.indices})
    u0_all = dataset.u_full[:, 0 : 1]
    cache = {}
    for sn in snapshots:
        chunks = []
        for s in range(0, len(u0_all), batch_size):
            e = min(s + batch_size, len(u0_all))
            u0b = torch.from_numpy(u0_all[s:e]).to(device)
            pb = torch.from_numpy(dataset.parameters[s:e]).to(device)
            tb = torch.full((e - s,), float(dataset.t_grid[sn]), device=device, dtype=torch.float32)
            chunks.append(kdv_coarse_integrable_anchor(u0b, pb, tb, x, steps=steps).cpu().numpy())
        cache[sn] = np.concatenate(chunks, axis=0)
    dataset.anchor_cache = cache


def kdv_periodic_curvature_features(u0: torch.Tensor, dx: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Periodic Hirota potential analog: sigma_xx = u - mean(u) (since u ~ 12*(log f)_xx)."""
    u = u0[:, 0]
    mean_u = torch.mean(u, dim=-1, keepdim=True)
    centered = u - mean_u
    n = u.shape[-1]
    k = 2.0 * math.pi * torch.fft.rfftfreq(n, d=dx).to(u0.device)
    c_hat = torch.fft.rfft(centered, dim=-1)
    inv_k2 = torch.zeros_like(k)
    inv_k2[1:] = -1.0 / (k[1:] ** 2)
    sig_hat = c_hat * inv_k2[None, :]
    sig = torch.fft.irfft(sig_hat, n=n, dim=-1)
    sig_x = torch.fft.irfft(1j * k[None, :] * sig_hat, n=n, dim=-1)
    return torch.tanh(mean_u).expand(-1, n), torch.tanh(sig / 4.0), torch.tanh(sig_x / 2.0)


def kdv_defect_sources(u0: torch.Tensor, dx: float) -> torch.Tensor:
    """Exact t=0 defect tangent sources for normalized KdV defects [-s0 u0, +s1 u0_xx, -s2 u0_xxxxx]."""
    u = u0[:, 0]
    n = u.shape[-1]
    k = 2.0 * math.pi * torch.fft.rfftfreq(n, d=dx).to(u0.device)
    u_hat = torch.fft.rfft(u, dim=-1)
    u_xx = torch.fft.irfft(-(k[None, :] ** 2) * u_hat, n=n, dim=-1)
    u_xxxxx = torch.fft.irfft(1j * (k[None, :] ** 5) * u_hat, n=n, dim=-1)
    sc = torch.as_tensor(KDV_DEFECT_SCALES_TORCH, device=u0.device, dtype=u0.dtype)
    sources = torch.stack([-sc[0] * u, sc[1] * u_xx, -sc[2] * u_xxxxx], dim=1)
    return sources[:, :, None, :]  # [B, 3, 1, N]


def kdv_operator_inputs(
    u0: torch.Tensor, parameters: torch.Tensor, t_eval: torch.Tensor, x: torch.Tensor, *, include_tau: bool
) -> torch.Tensor:
    batch, _, n = u0.shape
    x_scale = torch.clamp(torch.max(torch.abs(x)), min=1.0)
    x_ch = (x / x_scale).view(1, 1, n).expand(batch, -1, -1)
    t_ch = (t_eval / 2.0).view(batch, 1, 1).expand(-1, -1, n)
    norm_p = torch.stack(
        [
            (parameters[:, 0] - 6.0) / 1.0,
            (parameters[:, 1] - 1.0) / 0.2,
            parameters[:, 2] / KDV_DEFECT_SCALES_TORCH[0],
            parameters[:, 3] / KDV_DEFECT_SCALES_TORCH[1],
            parameters[:, 4] / KDV_DEFECT_SCALES_TORCH[2],
        ],
        dim=1,
    )
    p_ch = norm_p[:, :, None].expand(-1, -1, n)
    ch = [u0, x_ch, t_ch, p_ch]
    if include_tau:
        dx = float((x[1] - x[0]).detach().cpu())
        m_u, sig, sig_x = kdv_periodic_curvature_features(u0, dx)
        ch.extend([m_u[:, None], sig[:, None], sig_x[:, None]])
    return torch.cat(ch, dim=1)


class KdVDefectAdaptiveGate(nn.Module):
    """Two-factor base-state + defect-norm support gate for Perturbed KdV."""

    def __init__(self, base_softness: float = 0.10, defect_softness: float = 0.25, remainder_scale: float = 0.60) -> None:
        super().__init__()
        self.base_softness = float(base_softness)
        self.defect_softness = float(defect_softness)
        self.remainder_scale = float(remainder_scale)
        self.register_buffer("base_lower", torch.zeros(6))
        self.register_buffer("base_upper", torch.ones(6))
        self.register_buffer("defect_lower", torch.zeros(3))
        self.register_buffer("defect_upper", torch.ones(3))
        self.register_buffer("defect_radius_cal", torch.tensor(1.5))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def base_features(u0: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        u = u0[:, 0]
        intensity = u ** 2
        mass_d = torch.mean(intensity, dim=-1).clamp_min(1e-12)
        peak = torch.amax(torch.abs(u), dim=-1).clamp_min(1e-12)
        w = intensity / torch.sum(intensity, dim=-1, keepdim=True).clamp_min(1e-12)
        center = torch.sum(w * x[None, :], dim=-1)
        centered = x[None, :] - center[:, None]
        var = torch.sum(w * centered ** 2, dim=-1).clamp_min(1e-12)
        kurt = (torch.sum(w * centered ** 4, dim=-1) / var.square()).clamp_min(1e-12)
        dx = float((x[1] - x[0]).detach().cpu())
        k = 2.0 * math.pi * torch.fft.rfftfreq(u.shape[-1], d=dx).to(u0.device)
        spec = torch.abs(torch.fft.rfft(u, dim=-1)) ** 2
        bw = torch.sqrt(torch.sum(spec * k[None, :] ** 2, dim=-1) / torch.sum(spec, dim=-1).clamp_min(1e-12))
        return torch.stack(
            [parameters[:, 0], parameters[:, 1], torch.log1p(peak), torch.log1p(mass_d), torch.log1p(bw), torch.log1p(kurt)],
            dim=1,
        )

    @torch.no_grad()
    def calibrate(self, u0: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor, *, quantile: float = 0.005, pad: float = 0.02) -> None:
        bf = self.base_features(u0, parameters, x)
        b_lo, b_hi = torch.quantile(bf, quantile, dim=0), torch.quantile(bf, 1.0 - quantile, dim=0)
        b_sp = (b_hi - b_lo).clamp_min(1e-6)
        self.base_lower.copy_(b_lo - pad * b_sp)
        self.base_upper.copy_(b_hi + pad * b_sp)

        sc = torch.as_tensor(KDV_DEFECT_SCALES_TORCH, device=parameters.device, dtype=parameters.dtype)
        eps = parameters[:, 2:] / sc[None, :]
        d_lo, d_hi = torch.quantile(eps, quantile, dim=0), torch.quantile(eps, 1.0 - quantile, dim=0)
        d_sp = (d_hi - d_lo).clamp_min(1e-6)
        self.defect_lower.copy_(d_lo - pad * d_sp)
        self.defect_upper.copy_(d_hi + pad * d_sp)
        self.defect_radius_cal.copy_(torch.quantile(torch.linalg.norm(eps, dim=1), 1.0 - quantile))
        self.calibrated.fill_(True)

    def forward(self, u0: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = u0.shape[0]
        if not bool(self.calibrated):
            ones = torch.ones(batch, device=u0.device, dtype=u0.dtype)
            return {"gamma_base": ones, "gamma_defect": ones, "gamma_total": ones}
        bf = self.base_features(u0, parameters, x)
        b_sp = (self.base_upper - self.base_lower).clamp_min(1e-6)
        d2_b = torch.sum(((torch.relu(self.base_lower[None, :] - bf) + torch.relu(bf - self.base_upper[None, :])) / (self.base_softness * b_sp)) ** 2, dim=1)
        g_base = torch.exp(-d2_b.clamp_max(50.0)).to(u0.dtype)

        sc = torch.as_tensor(KDV_DEFECT_SCALES_TORCH, device=u0.device, dtype=u0.dtype)
        eps = parameters[:, 2:] / sc[None, :]
        d_sp = (self.defect_upper - self.defect_lower).clamp_min(1e-6)
        d2_d = torch.sum(((torch.relu(self.defect_lower[None, :] - eps) + torch.relu(eps - self.defect_upper[None, :])) / (self.defect_softness * d_sp)) ** 2, dim=1)
        excess = torch.relu(torch.linalg.norm(eps, dim=1) - self.defect_radius_cal)
        g_rem = 1.0 / (1.0 + (excess / self.remainder_scale) ** 2)
        g_def = (torch.exp(-d2_d.clamp_max(50.0)) * g_rem).to(u0.dtype)
        return {"gamma_base": g_base, "gamma_defect": g_def, "gamma_total": g_base * g_def}


class ResidualAnchorFNO_KdV(nn.Module):
    """Matched solver-plus-residual FNO baseline for Perturbed KdV (no tau, source jet, tangent, or gate)."""

    def __init__(self, width: int, modes: int, depth: int, *, anchor_steps: int = 128) -> None:
        super().__init__()
        self.anchor_steps = int(anchor_steps)
        # 1 (u0) + 1 (x) + 1 (t) + 5 (params) = 8 channels
        self.core = FNOFeatures1d(8, width, modes, depth)
        self.head = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 1, 1))

    def forward(
        self, u0: torch.Tensor, parameters: torch.Tensor, t_eval: torch.Tensor, x: torch.Tensor, integrable_anchor: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if integrable_anchor is None:
            with torch.no_grad():
                u_h = kdv_coarse_integrable_anchor(u0, parameters, t_eval, x, steps=self.anchor_steps)
        else:
            u_h = integrable_anchor
        feat = kdv_operator_inputs(u0, parameters, t_eval, x, include_tau=False)
        pred = u_h + t_eval[:, None, None] * self.head(self.core(feat))
        return {"prediction": pred, "integrable": u_h}


class KdVBridge(nn.Module):
    """Solver-anchored Hirota-curvature bridge for Perturbed KdV with Base, Adaptive, or No gate."""

    def __init__(self, width: int, modes: int, depth: int, *, gate_mode: str = "adaptive", anchor_steps: int = 128) -> None:
        super().__init__()
        assert gate_mode in {"none", "base", "adaptive"}
        self.gate_mode = gate_mode
        self.anchor_steps = int(anchor_steps)
        # 1 (u0) + 1 (x) + 1 (t) + 5 (params) + 3 (periodic curvature) = 11 channels
        self.core = FNOFeatures1d(11, width, modes, depth)
        self.tangent_head = nn.Conv1d(width, 3, 1)
        self.gate = KdVDefectAdaptiveGate(base_softness=0.10, defect_softness=0.25, remainder_scale=0.60)

    @torch.no_grad()
    def calibrate_support(self, u0: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> None:
        self.gate.calibrate(u0, parameters, x)

    def forward(
        self, u0: torch.Tensor, parameters: torch.Tensor, t_eval: torch.Tensor, x: torch.Tensor, integrable_anchor: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if integrable_anchor is None:
            with torch.no_grad():
                u_h = kdv_coarse_integrable_anchor(u0, parameters, t_eval, x, steps=self.anchor_steps)
        else:
            u_h = integrable_anchor
        feat = kdv_operator_inputs(u0, parameters, t_eval, x, include_tau=True)
        corr = self.tangent_head(self.core(feat)).reshape(u0.shape[0], 3, 1, u0.shape[-1])
        dx = float((x[1] - x[0]).detach().cpu())
        src = kdv_defect_sources(u0, dx)
        tangent = t_eval[:, None, None, None] * src + (t_eval[:, None, None, None] ** 2) * corr
        sc = torch.as_tensor(KDV_DEFECT_SCALES_TORCH, device=u0.device, dtype=u0.dtype)
        eps = parameters[:, 2:] / sc[None, :]
        raw_disp = torch.einsum("bk,bkcn->bcn", eps, tangent)
        g_out = self.gate(u0, parameters, x)
        if self.gate_mode == "none":
            gamma = torch.ones_like(g_out["gamma_total"])
        elif self.gate_mode == "base":
            gamma = g_out["gamma_base"]
        else:
            gamma = g_out["gamma_total"]
        pred = u_h + gamma[:, None, None] * raw_disp
        return {
            "prediction": pred,
            "integrable": u_h,
            "tangent": tangent,
            "gamma_base": g_out["gamma_base"],
            "gamma_defect": g_out["gamma_defect"],
            "gamma_total": gamma,
        }


def run_kdv_solver_audit() -> dict:
    """Verify ETDRK4 4th-order convergence and integrable soliton conservation."""
    cfg = KdVConfig()
    x = cfg.x
    u0 = kdv_soliton(x, 0.0, amp=1.2, x0=-3.0, alpha=6.0, beta=1.0)[None, :]
    u_exact = kdv_soliton(x, 1.0, amp=1.2, x0=-3.0, alpha=6.0, beta=1.0)
    params = np.array([[6.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    errs = {}
    for dt in (0.016, 0.008, 0.004, 0.002):
        sol = solve_kdv_etdrk4_batch(u0, x, np.array([0.0, 1.0]), dt, params)[0, -1]
        errs[str(dt)] = float(np.linalg.norm(sol - u_exact) / np.linalg.norm(u_exact))
    order = math.log(errs["0.008"] / errs["0.004"], 2.0)

    # Check 2-soliton collision with defects remains smooth and bounded
    p2 = np.array([[6.0, 1.0, 0.08 * 1.3, 0.01 * 1.3, 0.001 * 1.3]], dtype=np.float64)
    u2_0 = (
        kdv_soliton(x, 0.0, amp=1.4, x0=-6.0, alpha=6.0, beta=1.0)
        + kdv_soliton(x, 0.0, amp=0.6, x0=-2.0, alpha=6.0, beta=1.0)
    )[None, :]
    sol2 = solve_kdv_etdrk4_batch(u2_0, x, np.array([0.0, 1.0, 2.0]), 0.002, p2)
    return {
        "soliton_l2_errors": errs,
        "measured_etdrk4_order": order,
        "two_soliton_finite": bool(np.isfinite(sol2).all()),
        "two_soliton_l2_decay_ratio": float(np.linalg.norm(sol2[0, -1]) / np.linalg.norm(sol2[0, 0])),
    }
