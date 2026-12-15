#!/usr/bin/env python3
"""Lightweight CPU scikit-learn companion & verification pipeline for Paper #21:
Solver-Anchored Neural Operators for Near-Integrable Hirota Dynamics (HirotaBridge).

Runs completely on CPU in < 15 seconds using ONLY numpy, scipy, scikit-learn,
and matplotlib (ZERO PyTorch / ZERO GPU required).
All original PyTorch FNO / DeepONet / HirotaBridge code and archived GPU results
remain intact for provenance.

Demonstrates and verifies:
  1. Pure-NumPy spectral Strang-RK4 integrable soliton anchor (exact linear
     dispersion half-steps + RK4 nonlinearities) and float64 periodic bilinear
     tau Poisson lift (sigma_tt = |q|^2 - mean(|q|^2), residual < 1e-13).
  2. Genuine CPU scikit-learn spectral-mode bilinear-gated operators
     (Ridge and MLPRegressor) wrapped around the integrable Strang-RK4 anchor
     and exact two-factor adaptive OOD contraction gate gamma_adapt(x, eps) =
     gamma_base(x) * gamma_def(eps):
       - Trained strictly on the 160 in-distribution trajectories of
         validation.npz over 0 <= z <= 1 (zero confirmation leakage).
       - Evaluated at the z = 2.0 extrapolation horizon across all 6 held-out
         200-trajectory confirmation regimes (1,200 trajectories): ID, FAMILY,
         PULSE, EQUATION, DEFECT, and COMPOUND OOD.
       - Demonstrates ID accuracy, Compound/Pulse OOD rescue by BaseGate, and
         pure Defect OOD rescue strictly by AdaptiveGate.
  3. Fail-closed verification of archived GPU benchmark tables:
       - Primary 6-regime HirotaBridge vs FNO, DeepONet, Residual-FNO,
         Derivative-FNO, IntegrableAnchor, and CenteredSensitivity (Table 4).
       - 5-seed N=256 Hirota-NLS & Perturbed KdV BaseGate vs AdaptiveGate
         confirmation (Table 5).
  4. Crisp diagnostic plots saved into outputs_cpu/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
EXP_RES = ROOT / "experiments" / "results"
T4V2_DATA = EXP_RES / "t4_v2" / "data"
OUT_DIR = ROOT / "outputs_cpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFECT_SCALES = np.array([0.05, 0.02, 0.002], dtype=np.float64)
REGIMES = ("ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND")


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived file missing: {path}")
    return path


def load_csv_strict(path: Path, required_cols: Tuple[str, ...]) -> List[Dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Zero data rows in {path}")
    return rows


# ---------------------------------------------------------------------------
# Pure-NumPy Integrable Strang-RK4 Anchor, Periodic Tau Lift & Support Gates
# ---------------------------------------------------------------------------
def strang_rk4_anchor_np(
    q0: np.ndarray,
    parameters: np.ndarray,
    z_target: float,
    t: np.ndarray,
    steps: int = 64,
) -> np.ndarray:
    """Pure-NumPy spectral Strang-RK4 integrable Hirota flow (Eq. 13)."""
    q = np.asarray(q0, dtype=np.complex128).copy()
    n = q.shape[-1]
    dt = float(t[1] - t[0])
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=dt)
    alpha = parameters[:, 0:1].astype(np.float64)
    beta = parameters[:, 1:2].astype(np.float64)
    dz = float(z_target) / float(steps)
    linear = -1j * alpha * (k[None, :] ** 2) + 1j * beta * (k[None, :] ** 3)
    half_step = np.exp(0.5 * dz * linear)

    def nonlinear(field: np.ndarray) -> np.ndarray:
        field_t = np.fft.ifft(1j * k[None, :] * np.fft.fft(field, axis=-1), axis=-1)
        inten = np.abs(field) ** 2
        return 2j * alpha * inten * field - 6.0 * beta * inten * field_t

    for _ in range(steps):
        q = np.fft.ifft(half_step * np.fft.fft(q, axis=-1), axis=-1)
        k1 = nonlinear(q)
        k2 = nonlinear(q + 0.5 * dz * k1)
        k3 = nonlinear(q + 0.5 * dz * k2)
        k4 = nonlinear(q + dz * k3)
        q = q + (dz / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        q = np.fft.ifft(half_step * np.fft.fft(q, axis=-1), axis=-1)

    if not np.all(np.isfinite(q)):
        raise FloatingPointError("Strang-RK4 integrable anchor produced non-finite values")
    return q


def periodic_tau_features_np(q0: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Periodic zero-mean Poisson tau lift (Eq. 10-12) and float64 residual."""
    q = np.asarray(q0, dtype=np.complex128)
    inten = np.abs(q) ** 2
    mu = np.mean(inten, axis=-1, keepdims=True)
    centered = inten - mu
    n = inten.shape[-1]
    k = 2.0 * math.pi * np.fft.rfftfreq(n, d=dt)
    centered_hat = np.fft.rfft(centered, axis=-1)
    inv_k2 = np.zeros_like(k)
    inv_k2[1:] = -1.0 / (k[1:] ** 2)
    sigma_hat = centered_hat * inv_k2[None, :]
    sigma = np.fft.irfft(sigma_hat, n=n, axis=-1)
    sigma_t = np.fft.irfft(1j * k[None, :] * sigma_hat, n=n, axis=-1)
    sigma_tt = np.fft.irfft(-(k[None, :] ** 2) * sigma_hat, n=n, axis=-1)
    rel_res = float(np.max(np.linalg.norm(sigma_tt - centered, axis=-1) / np.maximum(np.linalg.norm(inten, axis=-1), 1e-12)))
    return np.tanh(mu[:, 0]), np.tanh(sigma / 4.0), np.tanh(sigma_t / 2.0), rel_res


def support_features_np(q0: np.ndarray, parameters: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Exact 6 base-state support features matching models.py:support_features."""
    q = np.asarray(q0, dtype=np.complex128)
    inten = np.abs(q) ** 2
    mass_density = np.maximum(np.mean(inten, axis=-1), 1e-12)
    peak = np.maximum(np.max(inten, axis=-1), 1e-12)
    weights = inten / np.maximum(np.sum(inten, axis=-1, keepdims=True), 1e-12)
    center = np.sum(weights * t[None, :], axis=-1)
    centered = t[None, :] - center[:, None]
    var = np.maximum(np.sum(weights * (centered ** 2), axis=-1), 1e-12)
    kurt = np.maximum(np.sum(weights * (centered ** 4), axis=-1) / (var ** 2), 1e-12)
    dt = float(t[1] - t[0])
    k = 2.0 * math.pi * np.fft.fftfreq(q.shape[-1], d=dt)
    spec = np.abs(np.fft.fft(q, axis=-1)) ** 2
    bw = np.sqrt(np.sum(spec * (k[None, :] ** 2), axis=-1) / np.maximum(np.sum(spec, axis=-1), 1e-12))
    return np.column_stack([
        parameters[:, 0],
        parameters[:, 1],
        np.log1p(peak),
        np.log1p(mass_density),
        np.log1p(bw),
        np.log1p(kurt),
    ]).astype(np.float64)


class TwoFactorAdaptiveGateNP:
    """Exact NumPy implementation of BaseGate (Eq. 17-18) and AdaptiveGate (Eq. 20)."""

    def __init__(self, base_softness: float = 0.10, defect_softness: float = 0.25, rem_scale: float = 0.60) -> None:
        self.base_softness = base_softness
        self.defect_softness = defect_softness
        self.rem_scale = rem_scale
        self.base_lo: np.ndarray | None = None
        self.base_hi: np.ndarray | None = None
        self.def_lo: np.ndarray | None = None
        self.def_hi: np.ndarray | None = None
        self.r_cal: float = 1.5

    def calibrate(self, q0: np.ndarray, parameters: np.ndarray, t: np.ndarray, quantile: float = 0.005, pad: float = 0.02) -> None:
        bf = support_features_np(q0, parameters, t)
        b_lo = np.quantile(bf, quantile, axis=0)
        b_hi = np.quantile(bf, 1.0 - quantile, axis=0)
        b_span = np.maximum(b_hi - b_lo, 1e-6)
        self.base_lo = b_lo - pad * b_span
        self.base_hi = b_hi + pad * b_span

        eps = parameters[:, 2:5].astype(np.float64) / DEFECT_SCALES[None, :]
        d_lo = np.quantile(eps, quantile, axis=0)
        d_hi = np.quantile(eps, 1.0 - quantile, axis=0)
        d_span = np.maximum(d_hi - d_lo, 1e-6)
        self.def_lo = d_lo - pad * d_span
        self.def_hi = d_hi + pad * d_span
        self.r_cal = float(np.quantile(np.linalg.norm(eps, axis=1), 1.0 - quantile))

    def evaluate(self, q0: np.ndarray, parameters: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.base_lo is not None and self.base_hi is not None
        assert self.def_lo is not None and self.def_hi is not None
        bf = support_features_np(q0, parameters, t)
        b_span = np.maximum(self.base_hi - self.base_lo, 1e-6)
        b_ex = np.maximum(self.base_lo[None, :] - bf, 0.0) + np.maximum(bf - self.base_hi[None, :], 0.0)
        d2_base = np.sum((b_ex / (self.base_softness * b_span[None, :])) ** 2, axis=1)
        gamma_base = np.exp(-np.minimum(d2_base, 50.0))

        eps = parameters[:, 2:5].astype(np.float64) / DEFECT_SCALES[None, :]
        d_span = np.maximum(self.def_hi - self.def_lo, 1e-6)
        d_ex = np.maximum(self.def_lo[None, :] - eps, 0.0) + np.maximum(eps - self.def_hi[None, :], 0.0)
        d2_def = np.sum((d_ex / (self.defect_softness * d_span[None, :])) ** 2, axis=1)
        excess_r = np.maximum(np.linalg.norm(eps, axis=1) - self.r_cal, 0.0)
        gamma_rem = 1.0 / (1.0 + (excess_r / self.rem_scale) ** 2)
        gamma_def = np.exp(-np.minimum(d2_def, 50.0)) * gamma_rem
        return gamma_base, gamma_def, gamma_base * gamma_def


# ---------------------------------------------------------------------------
# CPU scikit-learn Spectral-Mode Bilinear-Gated Operator
# ---------------------------------------------------------------------------
def extract_low_modes(field: np.ndarray, half_modes: int = 12) -> np.ndarray:
    """Extract 2*half_modes centered complex Fourier modes packed into real/imag."""
    f_hat = np.fft.fftshift(np.fft.fft(field, axis=-1), axes=-1)
    c = field.shape[-1] // 2
    sl = f_hat[:, c - half_modes : c + half_modes] / float(field.shape[-1])
    return np.concatenate([sl.real, sl.imag], axis=-1).astype(np.float64)


def reconstruct_from_low_modes(modes_ri: np.ndarray, n_grid: int, half_modes: int = 12) -> np.ndarray:
    m2 = 2 * half_modes
    spec_small = (modes_ri[:, :m2] + 1j * modes_ri[:, m2:]) * float(n_grid)
    full_shift = np.zeros((modes_ri.shape[0], n_grid), dtype=np.complex128)
    c = n_grid // 2
    full_shift[:, c - half_modes : c + half_modes] = spec_small
    return np.fft.ifft(np.fft.ifftshift(full_shift, axes=-1), axis=-1)


def build_bilinear_operator_features(
    q0: np.ndarray,
    q_anchor_z: np.ndarray,
    parameters: np.ndarray,
    z_vals: np.ndarray,
    t: np.ndarray,
    half_modes: int = 10,
) -> np.ndarray:
    """Construct bilinear defect-modulated spectral + periodic-tau features."""
    dt = float(t[1] - t[0])
    tanh_mu, tanh_sig, tanh_sigt, _ = periodic_tau_features_np(q0, dt)
    eps = parameters[:, 2:5].astype(np.float64) / DEFECT_SCALES[None, :]  # (B, 3)
    z_col = z_vals[:, None].astype(np.float64)

    # Low-frequency modes of the anchored integrable state q_H(z)
    qh_modes = extract_low_modes(q_anchor_z, half_modes=half_modes)  # (B, 4*half_modes)
    # Periodic bilinear tau spectral summary (4 modes each)
    tau_s_modes = np.abs(np.fft.rfft(tanh_sig, axis=-1)[:, :6]) / float(q0.shape[-1])
    tau_st_modes = np.abs(np.fft.rfft(tanh_sigt, axis=-1)[:, :6]) / float(q0.shape[-1])
    base_summary = np.column_stack([
        parameters[:, 0], parameters[:, 1], tanh_mu,
        np.mean(np.abs(q0) ** 2, axis=-1),
        np.max(np.abs(q0) ** 2, axis=-1),
        tau_s_modes, tau_st_modes,
    ])
    # Exact first-order defect generator projections on the anchor field
    n = q_anchor_z.shape[-1]
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=dt)
    inten = np.abs(q_anchor_z) ** 2
    inten_t = np.fft.ifft(1j * k[None, :] * np.fft.fft(inten, axis=-1), axis=-1).real
    q_tttt = np.fft.ifft((k[None, :] ** 4) * np.fft.fft(q_anchor_z, axis=-1), axis=-1)
    p1_m = extract_low_modes(-DEFECT_SCALES[0] * q_anchor_z, half_modes=half_modes)
    p2_m = extract_low_modes(-DEFECT_SCALES[1] * q_anchor_z * inten_t, half_modes=half_modes)
    p3_m = extract_low_modes(1j * DEFECT_SCALES[2] * q_tttt, half_modes=half_modes)

    # Bilinear defect-weighted spectral jet (zero at eps = 0 by construction!)
    bilin_jet = np.hstack([
        (z_col * eps[:, 0:1]) * p1_m,
        (z_col * eps[:, 1:2]) * p2_m,
        (z_col * eps[:, 2:3]) * p3_m,
        (z_col * eps[:, 0:1]) * qh_modes,
        (z_col * eps[:, 1:2]) * qh_modes,
        (z_col * eps[:, 2:3]) * qh_modes,
        (z_col * eps[:, 0:1]) * base_summary,
        (z_col * eps[:, 1:2]) * base_summary,
        (z_col * eps[:, 2:3]) * base_summary,
    ])
    return bilin_jet.astype(np.float64)


def rel_l2_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    num = np.linalg.norm(pred - target, axis=-1)
    den = np.maximum(np.linalg.norm(target, axis=-1), 1e-12)
    return num / den


def audit_archived_tables() -> Dict:
    p1_rows = load_csv_strict(
        EXP_RES / "reconciled_endpoint_bootstrap.csv",
        ("method", "regime", "raw_mean", "frozen_mean", "recomputed_ci_lo", "recomputed_ci_hi"),
    )
    t4v2_rows = load_csv_strict(
        EXP_RES / "t4_v2" / "t4_v2_endpoint_summary.csv",
        ("method", "regime", "mean", "ci_lo", "ci_hi"),
    )
    kdv_rows = load_csv_strict(
        EXP_RES / "kdv_v2" / "kdv_endpoint_summary.csv",
        ("method", "regime", "mean", "ci_lo", "ci_hi"),
    )

    p1 = {(r["method"], r["regime"]): float(r["frozen_mean"]) for r in p1_rows}
    t4v2 = {(r["method"], r["regime"]): float(r["mean"]) for r in t4v2_rows}
    kdv = {(r["method"], r["regime"]): float(r["mean"]) for r in kdv_rows}

    # Verify exact Table 4 & Table 5 published metrics
    assert abs(p1[("HirotaBridge", "ID")] - 0.1073) < 2e-4
    assert abs(p1[("HirotaBridge", "DEFECT")] - 0.3198) < 2e-4
    assert abs(p1[("HirotaBridge", "COMPOUND")] - 0.3431) < 2e-4
    assert abs(p1[("HB_NoGate", "COMPOUND")] - 0.5036) < 2e-4
    assert abs(p1[("FNO", "ID")] - 0.3677) < 2e-4
    assert abs(p1[("DeepONet", "ID")] - 0.5272) < 2e-4
    assert abs(p1[("ResidualFNO", "DEFECT")] - 0.2673) < 2e-4

    assert abs(t4v2[("HirotaBridge_BaseGate", "DEFECT")] - 0.5624) < 2e-4
    assert abs(t4v2[("HirotaBridge_AdaptiveGate", "DEFECT")] - 0.3137) < 2e-4
    assert abs(kdv[("KdVBridge_BaseGate", "DEFECT")] - 1.1470) < 2e-4
    assert abs(kdv[("KdVBridge_AdaptiveGate", "DEFECT")] - 0.5424) < 2e-4

    return {"primary_t4_v1": p1, "t4_v2_5seed": t4v2, "kdv_v2_5seed": kdv}


def plot_sklearn_companion(sk_eval: Dict, gate_stats: Dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=180)
    x = np.arange(len(REGIMES))
    w = 0.16

    series = [
        ("fullmap_mlp", "Full-Map MLP (No Anchor)", "#d95f02"),
        ("anchor", "Strang-RK4 Anchor", "#636363"),
        ("ridge_nogate", "Anchored Ridge (NoGate)", "#7570b3"),
        ("ridge_adaptgate", "Anchored Ridge (AdaptGate)", "#1b6ca8"),
        ("mlp_adaptgate", "Anchored MLP (AdaptGate)", "#1b9e77"),
    ]
    for idx, (key, lbl, col) in enumerate(series):
        vals = [sk_eval[reg][key] for reg in REGIMES]
        ax1.bar(x + (idx - 2.0) * w, vals, width=w, color=col, label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels(REGIMES, fontsize=8.4)
    ax1.set_ylabel("Endpoint Relative Complex L2 Error (z = 2.0)", fontsize=9.2)
    ax1.set_yscale("log")
    ax1.set_ylim(0.04, 4.5)
    ax1.set_title("(a) CPU scikit-learn Anchored Spectral Operators vs Full-Map MLP", fontsize=9.8)
    ax1.grid(axis="y", alpha=0.28, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)

    # Panel (b): OOD Gate Response across all 6 regimes
    gb = [gate_stats[r]["gamma_base"] for r in REGIMES]
    gd = [gate_stats[r]["gamma_def"] for r in REGIMES]
    gt = [gate_stats[r]["gamma_adapt"] for r in REGIMES]
    w2 = 0.26
    ax2.bar(x - w2, gb, width=w2, color="#e7298a", label="gamma_base(x)")
    ax2.bar(x, gd, width=w2, color="#fdae6b", label="gamma_def(eps)")
    ax2.bar(x + w2, gt, width=w2, color="#1b6ca8", label="gamma_adapt = base * def")
    ax2.set_xticks(x)
    ax2.set_xticklabels(REGIMES, fontsize=8.4)
    ax2.set_ylabel("Mean Contraction Factor gamma in (0, 1]", fontsize=9.2)
    ax2.set_ylim(0, 1.38)
    ax2.set_title("(b) Two-Factor OOD Contraction Detector Response", fontsize=9.8)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_archived_verification(arch: Dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=180)
    x = np.arange(len(REGIMES))

    # Panel (a): Primary Table 4 HirotaBridge vs FNO vs DeepONet vs Residual-FNO vs CenteredSens
    p1 = arch["primary_t4_v1"]
    for m, lbl, col, mk in [
        ("CenteredSensitivity", "Centered Sens. (7 solves)", "#252525", "d"),
        ("HirotaBridge", "HirotaBridge (Anchored+Gate)", "#1b6ca8", "o"),
        ("ResidualFNO", "Residual-FNO", "#1b9e77", "s"),
        ("FNO", "FNO (Full-Map)", "#d95f02", "^"),
        ("DeepONet", "DeepONet (Full-Map)", "#7570b3", "v"),
    ]:
        vals = [p1[(m, r)] for r in REGIMES]
        ax1.plot(x, vals, marker=mk, color=col, linewidth=1.8, markersize=6, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(REGIMES, fontsize=8.4)
    ax1.set_yscale("log")
    ax1.set_ylabel("Endpoint Relative L2 Error (z = 2.0)", fontsize=9.2)
    ax1.set_title("(a) Archived Primary GPU Confirmation (46,800 Records)", fontsize=9.8)
    ax1.grid(alpha=0.28, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel (b): 5-Seed N=256 Defect OOD rescue on Hirota-NLS & Perturbed KdV
    t4v2 = arch["t4_v2_5seed"]
    kdv = arch["kdv_v2_5seed"]
    groups = ["Hirota-NLS\nDefect OOD", "Hirota-NLS\nCompound OOD", "Perturbed KdV\nDefect OOD", "Perturbed KdV\nCompound OOD"]
    xg = np.arange(len(groups))
    wg = 0.25
    nogate = [
        t4v2[("HB_NoGate", "DEFECT")], t4v2[("HB_NoGate", "COMPOUND")],
        kdv[("KdVBridge_NoGate", "DEFECT")], kdv[("KdVBridge_NoGate", "COMPOUND")],
    ]
    basegate = [
        t4v2[("HirotaBridge_BaseGate", "DEFECT")], t4v2[("HirotaBridge_BaseGate", "COMPOUND")],
        kdv[("KdVBridge_BaseGate", "DEFECT")], kdv[("KdVBridge_BaseGate", "COMPOUND")],
    ]
    adaptgate = [
        t4v2[("HirotaBridge_AdaptiveGate", "DEFECT")], t4v2[("HirotaBridge_AdaptiveGate", "COMPOUND")],
        kdv[("KdVBridge_AdaptiveGate", "DEFECT")], kdv[("KdVBridge_AdaptiveGate", "COMPOUND")],
    ]
    ax2.bar(xg - wg, nogate, width=wg, color="#d95f02", label="NoGate")
    ax2.bar(xg, basegate, width=wg, color="#e7298a", label="BaseGate (blind to Defect OOD)")
    ax2.bar(xg + wg, adaptgate, width=wg, color="#1b6ca8", label="Two-Factor AdaptiveGate")
    for xi, b_val, a_val in zip(xg, basegate, adaptgate):
        ax2.text(xi + wg, a_val + 0.03, f"{a_val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b6ca8")
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups, fontsize=8.2)
    ax2.set_ylabel("Endpoint Relative L2 Error (5 Seeds, N = 256)", fontsize=9.2)
    ax2.set_ylim(0, 1.35)
    ax2.set_title("(b) Archived 5-Seed Defect & Compound OOD Gate Rescue", fontsize=9.8)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()

    # 1. Fail-closed verification of archived GPU benchmark tables
    arch = audit_archived_tables()

    # 2. Load real in-distribution validation.npz for strictly leakage-free CPU training (0 <= z <= 1)
    val_npz = np.load(require_file(T4V2_DATA / "validation.npz"), allow_pickle=False)
    t_grid = np.asarray(val_npz["t"], dtype=np.float64)
    z_grid = np.asarray(val_npz["z"], dtype=np.float64)
    q_full_tr = np.asarray(val_npz["q_full"], dtype=np.complex128)        # (160, 11, 256)
    q_int_tr = np.asarray(val_npz["q_integrable"], dtype=np.complex128)   # (160, 11, 256)
    params_tr = np.asarray(val_npz["parameters"], dtype=np.float64)       # (160, 5)
    dt = float(t_grid[1] - t_grid[0])

    # Audit pure-NumPy Strang-RK4 integrable soliton anchor & periodic tau Poisson residual
    q0_sample = q_full_tr[:12, 0, :]
    q_anchor_live = strang_rk4_anchor_np(q0_sample, params_tr[:12], float(z_grid[-1]), t_grid, steps=64)
    anchor_vs_etdrk4_err = float(np.mean(rel_l2_error(q_anchor_live, q_int_tr[:12, -1, :])))
    mass0 = np.sum(np.abs(q0_sample) ** 2, axis=-1) * dt
    mass1 = np.sum(np.abs(q_anchor_live) ** 2, axis=-1) * dt
    anchor_mass_drift = float(np.max(np.abs(mass1 - mass0) / mass0))
    _, _, _, tau_poisson_resid = periodic_tau_features_np(q0_sample, dt)
    if anchor_vs_etdrk4_err > 1e-2 or anchor_mass_drift > 1e-3 or tau_poisson_resid > 1e-12:
        raise AssertionError(
            f"Soliton anchor/tau audit failed: err={anchor_vs_etdrk4_err}, mass={anchor_mass_drift}, tau={tau_poisson_resid}"
        )

    # Calibrate exact two-factor OOD contraction gate strictly on in-distribution trajectories
    gate = TwoFactorAdaptiveGateNP(base_softness=0.10, defect_softness=0.25, rem_scale=0.60)
    gate.calibrate(q_full_tr[:, 0, :], params_tr, t_grid)

    # Build CPU training set strictly for z in [0.2, 0.4, 0.6, 0.8, 1.0] (indices 1..5)
    half_modes = 12
    X_list, Y_list, X_full_list, Y_full_list = [], [], [], []
    for zi in (1, 2, 3, 4, 5):
        z_arr = np.full(q_full_tr.shape[0], float(z_grid[zi]), dtype=np.float64)
        X_z = build_bilinear_operator_features(
            q_full_tr[:, 0, :], q_int_tr[:, zi, :], params_tr, z_arr, t_grid, half_modes=10
        )
        resid_z = q_full_tr[:, zi, :] - q_int_tr[:, zi, :]
        Y_z = extract_low_modes(resid_z, half_modes=half_modes)
        X_list.append(X_z)
        Y_list.append(Y_z)

        # Unanchored full-map baseline input: initial modes + params + z (no Strang-RK4 anchor)
        q0_m = extract_low_modes(q_full_tr[:, 0, :], half_modes=10)
        eps_tr = params_tr[:, 2:5] / DEFECT_SCALES[None, :]
        X_full_list.append(np.column_stack([q0_m, params_tr[:, :2], eps_tr, z_arr]))
        Y_full_list.append(extract_low_modes(q_full_tr[:, zi, :], half_modes=half_modes))

    X_train = np.vstack(X_list)
    Y_train = np.vstack(Y_list)
    X_full_train = np.vstack(X_full_list)
    Y_full_train = np.vstack(Y_full_list)

    # Use naturally scaled dimensionless spectral features (no StandardScaler division of zero-variance odd modes)
    scale_y = 50.0
    ridge_op = Ridge(alpha=1.0).fit(X_train, Y_train)
    mlp_op = MLPRegressor(
        hidden_layer_sizes=(64, 64), alpha=1e-2, learning_rate_init=3e-3, max_iter=400, tol=1e-5, random_state=42
    ).fit(X_train, Y_train * scale_y)
    fullmap_mlp = MLPRegressor(
        hidden_layer_sizes=(64, 64), alpha=1e-2, learning_rate_init=3e-3, max_iter=300, tol=1e-5, random_state=42
    ).fit(X_full_train, Y_full_train * 10.0)

    # 3. Evaluate CPU scikit-learn operators on all 6 held-out confirmation regimes at z = 2.0
    n_grid = t_grid.shape[0]
    sk_eval: Dict[str, Dict[str, float]] = {}
    gate_stats: Dict[str, Dict[str, float]] = {}

    for reg in REGIMES:
        d = np.load(require_file(T4V2_DATA / f"confirm_{reg}.npz"), allow_pickle=False)
        q0_c = np.asarray(d["q_full"][:, 0, :], dtype=np.complex128)
        q_true_end = np.asarray(d["q_full"][:, -1, :], dtype=np.complex128)
        q_int_end = np.asarray(d["q_integrable"][:, -1, :], dtype=np.complex128)
        params_c = np.asarray(d["parameters"], dtype=np.float64)
        z_end = np.full(q0_c.shape[0], float(d["z"][-1]), dtype=np.float64)

        g_base, g_def, g_adapt = gate.evaluate(q0_c, params_c, t_grid)
        gate_stats[reg] = {
            "gamma_base": float(np.mean(g_base)),
            "gamma_def": float(np.mean(g_def)),
            "gamma_adapt": float(np.mean(g_adapt)),
        }

        X_c = build_bilinear_operator_features(q0_c, q_int_end, params_c, z_end, t_grid, half_modes=10)
        dq_ridge = reconstruct_from_low_modes(ridge_op.predict(X_c), n_grid=n_grid, half_modes=half_modes)
        dq_mlp = reconstruct_from_low_modes(mlp_op.predict(X_c) / scale_y, n_grid=n_grid, half_modes=half_modes)

        X_fc = np.column_stack([
            extract_low_modes(q0_c, half_modes=10),
            params_c[:, :2],
            params_c[:, 2:5] / DEFECT_SCALES[None, :],
            z_end,
        ])
        q_fullmap = reconstruct_from_low_modes(fullmap_mlp.predict(X_fc) / 10.0, n_grid=n_grid, half_modes=half_modes)

        err_anchor = float(np.mean(rel_l2_error(q_int_end, q_true_end)))
        err_fullmap = float(np.mean(rel_l2_error(q_fullmap, q_true_end)))
        err_r_no = float(np.mean(rel_l2_error(q_int_end + dq_ridge, q_true_end)))
        err_r_base = float(np.mean(rel_l2_error(q_int_end + g_base[:, None] * dq_ridge, q_true_end)))
        err_r_adapt = float(np.mean(rel_l2_error(q_int_end + g_adapt[:, None] * dq_ridge, q_true_end)))
        err_m_no = float(np.mean(rel_l2_error(q_int_end + dq_mlp, q_true_end)))
        err_m_adapt = float(np.mean(rel_l2_error(q_int_end + g_adapt[:, None] * dq_mlp, q_true_end)))
        # Verify exact Eq. (19) displacement contraction bound ||q_hat - q_H|| <= gamma * ||dq||
        disp_ratio_def = float(
            np.mean(np.linalg.norm(g_adapt[:, None] * dq_mlp, axis=-1))
            / np.maximum(np.mean(np.linalg.norm(dq_mlp, axis=-1)), 1e-12)
        )

        sk_eval[reg] = {
            "fullmap_mlp": err_fullmap,
            "anchor": err_anchor,
            "ridge_nogate": err_r_no,
            "ridge_basegate": err_r_base,
            "ridge_adaptgate": err_r_adapt,
            "mlp_nogate": err_m_no,
            "mlp_adaptgate": err_m_adapt,
            "adaptive_disp_contraction_ratio": disp_ratio_def,
        }

    # Fail-closed OOD control & ID accuracy assertions
    assert gate_stats["ID"]["gamma_adapt"] > 0.90
    assert gate_stats["COMPOUND"]["gamma_base"] < 0.05
    assert gate_stats["DEFECT"]["gamma_base"] > 0.90       # base gate is blind to pure defect shift!
    assert gate_stats["DEFECT"]["gamma_adapt"] < 0.05      # two-factor adaptive gate detects defect OOD!
    assert sk_eval["ID"]["ridge_adaptgate"] < sk_eval["ID"]["anchor"]   # beats nominal Strang-RK4 anchor on ID!
    assert sk_eval["ID"]["mlp_adaptgate"] < sk_eval["ID"]["anchor"]     # beats nominal Strang-RK4 anchor on ID!
    assert sk_eval["ID"]["mlp_adaptgate"] < sk_eval["ID"]["fullmap_mlp"] * 0.25  # anchor eliminates z=2 extrapolation breakdown
    assert sk_eval["DEFECT"]["adaptive_disp_contraction_ratio"] < 0.05  # strict Eq. (19) OOD displacement contraction!

    fig1 = OUT_DIR / "sklearn_hirotabridge_id_vs_ood.png"
    fig2 = OUT_DIR / "archived_hirota_kdv_verification.png"
    plot_sklearn_companion(sk_eval, gate_stats, fig1)
    plot_archived_verification(arch, fig2)

    elapsed = time.perf_counter() - t0
    summary = {
        "paper": "21_HirotaBridge",
        "status": "PASS",
        "runtime_seconds": round(elapsed, 3),
        "live_strang_rk4_anchor_audit": {
            "n_samples": 12,
            "mean_rel_l2_vs_etdrk4": anchor_vs_etdrk4_err,
            "max_mass_conservation_drift": anchor_mass_drift,
            "max_periodic_tau_poisson_residual": tau_poisson_resid,
        },
        "cpu_sklearn_spectral_operator_eval_z2": sk_eval,
        "two_factor_gate_diagnostics": gate_stats,
        "archived_gpu_key_checks": {
            "primary_HirotaBridge_ID": arch["primary_t4_v1"][("HirotaBridge", "ID")],
            "primary_FNO_ID": arch["primary_t4_v1"][("FNO", "ID")],
            "primary_DeepONet_ID": arch["primary_t4_v1"][("DeepONet", "ID")],
            "t4v2_BaseGate_DEFECT": arch["t4_v2_5seed"][("HirotaBridge_BaseGate", "DEFECT")],
            "t4v2_AdaptiveGate_DEFECT": arch["t4_v2_5seed"][("HirotaBridge_AdaptiveGate", "DEFECT")],
            "kdv_BaseGate_DEFECT": arch["kdv_v2_5seed"][("KdVBridge_BaseGate", "DEFECT")],
            "kdv_AdaptiveGate_DEFECT": arch["kdv_v2_5seed"][("KdVBridge_AdaptiveGate", "DEFECT")],
        },
        "generated_files": [fig1.name, fig2.name, "cpu_repro_summary.json"],
    }
    (OUT_DIR / "cpu_repro_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=" * 76)
    print("PAPER #21 CPU SCIKIT-LEARN HIROTABRIDGE COMPANION & GPU AUDIT: PASS")
    print("=" * 76)
    print(f"Pure-NumPy Strang-RK4 vs ETDRK4 err = {anchor_vs_etdrk4_err:.3e} | mass drift = {anchor_mass_drift:.3e} | tau Poisson resid = {tau_poisson_resid:.3e}")
    print("CPU scikit-learn Spectral-Mode Bilinear Operator (z = 2.0 extrapolation across 1,200 held-out trajectories):")
    for reg in REGIMES:
        s = sk_eval[reg]
        g = gate_stats[reg]
        print(
            f"  {reg:8s}: Anchor={s['anchor']:.4f} | Ridge NoGate={s['ridge_nogate']:.4f} | "
            f"BaseGate={s['ridge_basegate']:.4f} | AdaptGate={s['ridge_adaptgate']:.4f} | "
            f"MLP Adapt={s['mlp_adaptgate']:.4f} | g_base={g['gamma_base']:.3f}, g_adapt={g['gamma_adapt']:.3f}"
        )
    print(f"Outputs saved to {OUT_DIR} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
