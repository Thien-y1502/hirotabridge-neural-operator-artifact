"""Defect-aware adaptive contraction gate prototype and local CPU benchmark.

This module extends the base-state support gate in ``SolverAnchoredHirotaBridge``
with an independent defect-coordinate and quadratic-remainder trust factor,
separating in-equation integrable support from normalized defect exceedance.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reproducibility" / "HirotaBridge_Q1" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hirotabridge.models import (  # noqa: E402
    DEFECT_SCALES_TORCH,
    FNOFeatures1d,
    SolverAnchoredHirotaBridge,
    coarse_integrable_anchor,
    operator_inputs,
)
from hirotabridge.training import (  # noqa: E402
    SnapshotDataset,
    attach_solver_anchor_cache,
    mass_balance_mse,
    relative_field_mse,
    seed_everything,
    tangent_mse,
)


class DefectAwareAdaptiveGate(nn.Module):
    """Two-factor support gate separating base-state support from defect norm.

    Factor 1 (base-state integrable support):
        gamma_base(x) = exp(-min(d_sup^2(x), 50))
        using the 6 base-state features (alpha, beta, log1p peak, log1p mean,
        log1p spectral bandwidth, log1p temporal kurtosis).

    Factor 2 (defect-coordinate & remainder trust factor):
        gamma_def(eps) = exp(-min(d_def^2(eps), 50)) * 1 / (1 + (excess_r / tau_rem)^2)
        where d_def measures axis-aligned exceedance outside the training-calibrated
        defect box [ell_def, u_def], and excess_r = max(0, ||eps||_2 - r_cal)
        tracks quadratic remainder growth predicted by Theorem thm:defect-expansion.
    """

    def __init__(
        self,
        base_softness: float = 0.10,
        defect_softness: float = 0.25,
        remainder_scale: float = 0.60,
    ) -> None:
        super().__init__()
        self.base_softness = float(base_softness)
        self.defect_softness = float(defect_softness)
        self.remainder_scale = float(remainder_scale)
        self.register_buffer("base_lower", torch.zeros(6))
        self.register_buffer("base_upper", torch.ones(6))
        self.register_buffer("defect_lower", -torch.ones(3))
        self.register_buffer("defect_upper", torch.ones(3))
        self.register_buffer("defect_radius_cal", torch.tensor(1.5))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def calibrate(
        self,
        q0: torch.Tensor,
        parameters: torch.Tensor,
        t: torch.Tensor,
        *,
        quantile: float = 0.005,
        padding_fraction: float = 0.02,
    ) -> None:
        base_feat = SolverAnchoredHirotaBridge.support_features(q0, parameters, t)
        b_lo = torch.quantile(base_feat, quantile, dim=0)
        b_hi = torch.quantile(base_feat, 1.0 - quantile, dim=0)
        b_span = (b_hi - b_lo).clamp_min(1e-6)
        self.base_lower.copy_(b_lo - padding_fraction * b_span)
        self.base_upper.copy_(b_hi + padding_fraction * b_span)

        scales = torch.as_tensor(DEFECT_SCALES_TORCH, device=parameters.device, dtype=parameters.dtype)
        eps = parameters[:, 2:] / scales[None, :]
        d_lo = torch.quantile(eps, quantile, dim=0)
        d_hi = torch.quantile(eps, 1.0 - quantile, dim=0)
        d_span = (d_hi - d_lo).clamp_min(1e-6)
        self.defect_lower.copy_(d_lo - padding_fraction * d_span)
        self.defect_upper.copy_(d_hi + padding_fraction * d_span)
        norms = torch.linalg.norm(eps, dim=1)
        self.defect_radius_cal.copy_(torch.quantile(norms, 1.0 - quantile))
        self.calibrated.fill_(True)

    def forward(
        self, q0: torch.Tensor, parameters: torch.Tensor, t: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch = q0.shape[0]
        if not bool(self.calibrated):
            ones = torch.ones(batch, device=q0.device, dtype=q0.dtype)
            return {"gamma_base": ones, "gamma_defect": ones, "gamma_total": ones}

        base_feat = SolverAnchoredHirotaBridge.support_features(q0, parameters, t)
        b_span = (self.base_upper - self.base_lower).clamp_min(1e-6)
        b_below = torch.relu(self.base_lower[None, :] - base_feat)
        b_above = torch.relu(base_feat - self.base_upper[None, :])
        d2_base = torch.sum(((b_below + b_above) / (self.base_softness * b_span)) ** 2, dim=1)
        gamma_base = torch.exp(-d2_base.clamp_max(50.0)).to(q0.dtype)

        scales = torch.as_tensor(DEFECT_SCALES_TORCH, device=q0.device, dtype=q0.dtype)
        eps = parameters[:, 2:] / scales[None, :]
        d_span = (self.defect_upper - self.defect_lower).clamp_min(1e-6)
        d_below = torch.relu(self.defect_lower[None, :] - eps)
        d_above = torch.relu(eps - self.defect_upper[None, :])
        d2_def = torch.sum(((d_below + d_above) / (self.defect_softness * d_span)) ** 2, dim=1)
        excess_r = torch.relu(torch.linalg.norm(eps, dim=1) - self.defect_radius_cal)
        gamma_rem = 1.0 / (1.0 + (excess_r / self.remainder_scale) ** 2)
        gamma_defect = (torch.exp(-d2_def.clamp_max(50.0)) * gamma_rem).to(q0.dtype)
        gamma_total = gamma_base * gamma_defect
        return {
            "gamma_base": gamma_base,
            "gamma_defect": gamma_defect,
            "gamma_total": gamma_total,
        }


class ResidualAnchorFNO(nn.Module):
    """Genuine matched solver-plus-residual FNO baseline.

    Retains the identical Strang--RK4 nominal integrable anchor while omitting
    defect-direction decomposition, periodic tau descriptors, source-consistent
    first jets, tangent supervision, and support contraction.
    """

    def __init__(
        self,
        width: int,
        modes: int,
        depth: int,
        *,
        anchor_steps: int = 64,
    ) -> None:
        super().__init__()
        self.anchor_steps = int(anchor_steps)
        # 2 (q0) + 1 (t) + 1 (z) + 5 (alpha, beta, eps_1..3) = 9 channels, no tau
        self.core = FNOFeatures1d(9, width, modes, depth)
        self.head = nn.Sequential(
            nn.Conv1d(width, width, 1),
            nn.GELU(),
            nn.Conv1d(width, 2, 1),
        )

    def forward(
        self,
        q0: torch.Tensor,
        parameters: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
        integrable_anchor: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if integrable_anchor is None:
            with torch.no_grad():
                q_h = coarse_integrable_anchor(
                    q0, parameters, z, t, steps=self.anchor_steps
                )
        else:
            q_h = integrable_anchor
        features = operator_inputs(
            q0,
            parameters,
            z,
            t,
            include_tau=False,
            include_defects=True,
        )
        prediction = q_h + z[:, None, None] * self.head(self.core(features))
        return {"prediction": prediction, "integrable": q_h}


class AdaptiveSolverAnchoredHirotaBridge(SolverAnchoredHirotaBridge):
    """HirotaBridge equipped with the two-factor defect-aware adaptive gate."""

    def __init__(
        self,
        width: int,
        modes: int,
        depth: int,
        *,
        include_tau: bool = True,
        include_quadratic: bool = False,
        include_support_gate: bool = True,
        anchor_steps: int = 64,
        defect_softness: float = 0.25,
        remainder_scale: float = 0.60,
    ) -> None:
        super().__init__(
            width,
            modes,
            depth,
            include_tau=include_tau,
            include_quadratic=include_quadratic,
            include_support_gate=include_support_gate,
            anchor_steps=anchor_steps,
        )
        self.adaptive_gate = DefectAwareAdaptiveGate(
            base_softness=0.10,
            defect_softness=defect_softness,
            remainder_scale=remainder_scale,
        )

    @torch.no_grad()
    def calibrate_support(
        self,
        q0: torch.Tensor,
        parameters: torch.Tensor,
        t: torch.Tensor,
        *,
        quantile: float = 0.005,
        padding_fraction: float = 0.02,
    ) -> None:
        super().calibrate_support(
            q0, parameters, t, quantile=quantile, padding_fraction=padding_fraction
        )
        self.adaptive_gate.calibrate(
            q0, parameters, t, quantile=quantile, padding_fraction=padding_fraction
        )

    def support_gate(
        self, q0: torch.Tensor, parameters: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        if not self.include_support_gate or not bool(self.adaptive_gate.calibrated):
            return torch.ones(q0.shape[0], device=q0.device, dtype=q0.dtype)
        return self.adaptive_gate(q0, parameters, t)["gamma_total"]


def run_unit_tests() -> dict[str, bool]:
    """Deterministic unit verification of adaptive gate invariance and monotonicity."""
    torch.manual_seed(42)
    t = torch.linspace(-15.0, 15.0, 129)[:-1]
    n = 64
    amp = torch.empty(n).uniform_(0.7, 1.3)
    w = torch.empty(n).uniform_(0.85, 1.45)
    q_c = amp[:, None] / torch.cosh(t[None, :] / w[:, None])
    q0 = torch.stack([q_c, torch.zeros_like(q_c)], dim=1)
    params = torch.zeros(n, 5)
    params[:, 0] = torch.empty(n).uniform_(0.40, 0.60)
    params[:, 1] = torch.empty(n).uniform_(0.03, 0.07)
    scales = torch.as_tensor(DEFECT_SCALES_TORCH)
    eps = torch.empty(n, 3).uniform_(-0.85, 0.85)
    eps[:, 0] = torch.empty(n).uniform_(0.0, 0.85)
    params[:, 2:] = eps * scales[None, :]

    gate = DefectAwareAdaptiveGate()
    gate.calibrate(q0, params, t)

    # Test 1: Interior ID point gives gamma_base == 1 and gamma_defect == 1
    q_in = (1.0 / torch.cosh(t / 1.1))[None, :]
    q_in_ch = torch.stack([q_in, torch.zeros_like(q_in)], dim=1)
    p_in = torch.tensor([[0.5, 0.05, 0.3 * scales[0], 0.2 * scales[1], -0.2 * scales[2]]])
    out_in = gate(q_in_ch, p_in, t)
    test_id_unity = bool(
        torch.isclose(out_in["gamma_base"], torch.ones(1), atol=1e-6).all()
        and torch.isclose(out_in["gamma_defect"], torch.ones(1), atol=1e-6).all()
    )

    # Test 2: Pure Defect OOD leaves gamma_base == 1 while gamma_defect < 1
    p_def = torch.tensor([[0.5, 0.05, 1.35 * scales[0], 1.35 * scales[1], 1.35 * scales[2]]])
    out_def = gate(q_in_ch, p_def, t)
    test_defect_separated = bool(
        torch.isclose(out_def["gamma_base"], torch.ones(1), atol=1e-6).all()
        and (out_def["gamma_defect"] < 0.85).all()
    )

    # Test 3: Monotone contraction as defect amplitude increases beyond training support
    mults = [0.8, 1.1, 1.4, 1.8, 2.4]
    gammas = []
    for m in mults:
        pm = torch.tensor([[0.5, 0.05, m * scales[0], m * scales[1], m * scales[2]]])
        gammas.append(float(gate(q_in_ch, pm, t)["gamma_total"].item()))
    test_monotone = all(gammas[i] >= gammas[i + 1] for i in range(len(gammas) - 1)) and gammas[0] > gammas[-1]

    # Test 4: Compound base-state OOD triggers gamma_base < 1 even at nominal defect
    p_comp = torch.tensor([[0.72, 0.10, 0.3 * scales[0], 0.2 * scales[1], -0.2 * scales[2]]])
    q_comp = (1.75 / torch.cosh(t / 0.55))[None, :]
    q_comp_ch = torch.stack([q_comp, torch.zeros_like(q_comp)], dim=1)
    out_comp = gate(q_comp_ch, p_comp, t)
    test_compound_contraction = bool((out_comp["gamma_base"] < 0.2).all() and (out_comp["gamma_total"] < 0.2).all())

    # Test 5: Genuine ResidualAnchorFNO excludes tau, tangent, and support gate
    res_fno = ResidualAnchorFNO(width=16, modes=8, depth=2, anchor_steps=8)
    out_rf = res_fno(q_in_ch, p_in, torch.tensor([0.5]), t, integrable_anchor=q_in_ch)
    test_residual_fno = bool(
        out_rf["prediction"].shape == q_in_ch.shape
        and "tangent" not in out_rf
        and "support_gate" not in out_rf
        and not hasattr(res_fno, "calibrate_support")
    )

    return {
        "test_id_unity": test_id_unity,
        "test_defect_separated": test_defect_separated,
        "test_monotone": test_monotone,
        "test_compound_contraction": test_compound_contraction,
        "test_residual_fno": test_residual_fno,
        "all_passed": (
            test_id_unity
            and test_defect_separated
            and test_monotone
            and test_compound_contraction
            and test_residual_fno
        ),
    }


def evaluate_pilot_cpu() -> dict:
    """Train a compact CPU pilot (pilot_v2, N=128) and compare Base Gate vs Adaptive Gate."""
    data_dir = ROOT / "reproducibility" / "HirotaBridge_Q1" / "data" / "pilot_v2"
    seed_everything(0)
    device = torch.device("cpu")
    train_ds = SnapshotDataset(data_dir / "train.npz", z_max=0.8)
    val_ds = SnapshotDataset(data_dir / "validation.npz", z_max=0.8)
    t = torch.from_numpy(train_ds.t).to(device)

    model = AdaptiveSolverAnchoredHirotaBridge(
        width=24, modes=16, depth=3, include_tau=True, include_quadratic=False, anchor_steps=32
    ).to(device)
    q0_cal = torch.stack(
        [torch.from_numpy(train_ds.q_full[:, 0].real), torch.from_numpy(train_ds.q_full[:, 0].imag)],
        dim=1,
    ).float()
    p_cal = torch.from_numpy(train_ds.parameters).float()
    model.calibrate_support(q0_cal, p_cal, t)

    attach_solver_anchor_cache(train_ds, model, t, device, batch_size=32)
    attach_solver_anchor_cache(val_ds, model, t, device, batch_size=32)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=24, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)

    train_start = time.perf_counter()
    dt = float(t[1] - t[0])
    model.train()
    for epoch in range(25):
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            out = model(
                batch["q0"],
                batch["parameters"],
                batch["z"],
                t,
                integrable_anchor=batch["integrable_anchor"],
            )
            loss = (
                relative_field_mse(out["prediction"], batch["target"])
                + 0.2 * tangent_mse(out["tangent"], batch["tangent_target"], batch["integrable_target"])
                + 0.02 * mass_balance_mse(out["prediction"], batch["q0"], batch["parameters"], batch["z"], dt)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    train_elapsed = time.perf_counter() - train_start

    # Evaluate on pilot_v2 test splits at endpoint z_max = 1.2 under three gate modes:
    # (1) Ungated (gamma=1), (2) Base-only Gate (frozen HirotaBridge gate), (3) Adaptive Defect-Aware Gate
    model.eval()
    test_splits = {
        "ID": data_dir / "test_id.npz",
        "FAMILY": data_dir / "test_ood_family.npz",
        "PARAMETER": data_dir / "test_ood_parameter.npz",
        "DEFECT": data_dir / "test_ood_defect.npz",
    }
    rows = []
    with torch.no_grad():
        for reg_name, sp_path in test_splits.items():
            ds = SnapshotDataset(sp_path)
            z_end = float(ds.z_grid.max())
            attach_solver_anchor_cache(ds, model, t, device, batch_size=32)
            loader_ev = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False)
            errs_anchor, errs_ungated, errs_base, errs_adapt = [], [], [], []
            g_base_vals, g_def_vals, g_tot_vals = [], [], []
            gate_t0 = time.perf_counter()
            for batch in loader_ev:
                mask = torch.isclose(batch["z"], torch.tensor(z_end), atol=1e-5)
                if not mask.any():
                    continue
                q0_b = batch["q0"][mask]
                par_b = batch["parameters"][mask]
                z_b = batch["z"][mask]
                tgt_b = batch["target"][mask]
                anc_b = batch["integrable_anchor"][mask]

                # Raw correction without gate
                model.include_support_gate = False
                out_raw = model(q0_b, par_b, z_b, t, integrable_anchor=anc_b)
                disp = out_raw["prediction"] - anc_b

                gates = model.adaptive_gate(q0_b, par_b, t)
                gb = gates["gamma_base"]
                gd = gates["gamma_defect"]
                gt = gates["gamma_total"]

                pred_base = anc_b + gb[:, None, None] * disp
                pred_adapt = anc_b + gt[:, None, None] * disp

                def rel_l2(p: torch.Tensor, y: torch.Tensor) -> list[float]:
                    num = torch.linalg.norm((p - y).reshape(p.shape[0], -1), dim=1)
                    den = torch.linalg.norm(y.reshape(y.shape[0], -1), dim=1).clamp_min(1e-12)
                    return (num / den).tolist()

                errs_anchor.extend(rel_l2(anc_b, tgt_b))
                errs_ungated.extend(rel_l2(out_raw["prediction"], tgt_b))
                errs_base.extend(rel_l2(pred_base, tgt_b))
                errs_adapt.extend(rel_l2(pred_adapt, tgt_b))
                g_base_vals.extend(gb.tolist())
                g_def_vals.extend(gd.tolist())
                g_tot_vals.extend(gt.tolist())
            gate_ms = (time.perf_counter() - gate_t0) * 1000.0
            rows.append(
                {
                    "regime": reg_name,
                    "n_traj": len(errs_anchor),
                    "anchor_mean": float(np.mean(errs_anchor)),
                    "ungated_mean": float(np.mean(errs_ungated)),
                    "base_gate_mean": float(np.mean(errs_base)),
                    "adaptive_gate_mean": float(np.mean(errs_adapt)),
                    "gamma_base_mean": float(np.mean(g_base_vals)),
                    "gamma_defect_mean": float(np.mean(g_def_vals)),
                    "gamma_total_mean": float(np.mean(g_tot_vals)),
                    "eval_ms": gate_ms,
                }
            )
    return {
        "pilot_dataset": "pilot_v2 (N=128, z_train<=0.8, z_eval=1.2, 96 train / 32 per test)",
        "train_epochs": 25,
        "train_seconds_cpu": train_elapsed,
        "regime_results": rows,
    }


def main() -> None:
    tests = run_unit_tests()
    assert tests["all_passed"], f"Unit tests failed: {tests}"
    pilot = evaluate_pilot_cpu()
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"unit_tests": tests, "cpu_pilot_benchmark": pilot}
    (out_dir / "adaptive_gate_cpu_pilot.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
