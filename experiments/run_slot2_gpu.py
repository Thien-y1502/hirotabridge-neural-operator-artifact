"""Slot 2 GPU Experiment Runner for 11_J14_HirotaBridge.

Executes on local RTX A2000 8GB CUDA GPU:
  Part A (T4_v2): 5-seed N=256 confirmation on Near-Integrable Hirota-NLS with
    fresh independent confirmation seeds (31001..36001), 2-LR validation search
    [7.5e-4, 1.5e-3], genuine ResidualAnchorFNO (ResidualFNO_Anchor),
    HirotaBridge_BaseGate, HirotaBridge_AdaptiveGate, HB_NoGate, and IntegrableAnchor.
  Part B (KdV_v2): 5-seed N=256 evaluation on a second near-integrable PDE system
    (Perturbed KdV with two-soliton overtaking collisions and damping/viscosity/5th-order
    dispersion defects) across all 6 ID and OOD regimes.

Preserves R2-reconciled T4_v1 files (r2_reconciliation_report.json, reconciled_*.csv) untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
SRC = ROOT / "reproducibility" / "HirotaBridge_Q1" / "src"
for p in (str(EXP_DIR), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adaptive_gate_prototype import (  # noqa: E402
    AdaptiveSolverAnchoredHirotaBridge,
    ResidualAnchorFNO,
    run_unit_tests,
)
from hirotabridge.data import GenerationConfig, generate_split  # noqa: E402
from hirotabridge.training import (  # noqa: E402
    SnapshotDataset,
    attach_solver_anchor_cache,
    build_model,
    mass_balance_mse,
    relative_field_mse,
    seed_everything,
    tangent_mse,
)
from kdv_system import (  # noqa: E402
    KdVBridge,
    KdVConfig,
    KdVSnapshotDataset,
    ResidualAnchorFNO_KdV,
    attach_kdv_anchor_cache,
    generate_kdv_split,
    run_kdv_solver_audit,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_ROOT = EXP_DIR / "results"


def hierarchical_bootstrap_mean(df: pd.DataFrame, col: str, rng: np.random.Generator, n_resamples: int = 10_000) -> tuple[float, float, float]:
    seeds = np.asarray(sorted(df["seed"].unique()))
    arrays = [df[df["seed"] == s].sort_values("trajectory_id")[col].to_numpy() for s in seeds]
    mat = np.stack(arrays, axis=0)
    S, T = mat.shape
    draws = np.empty(n_resamples, dtype=np.float64)
    if S == 1:
        for start in range(0, n_resamples, 1000):
            end = min(start + 1000, n_resamples)
            idx = rng.integers(0, T, size=(end - start, T))
            draws[start:end] = mat[0, idx].mean(axis=1)
    else:
        for start in range(0, n_resamples, 1000):
            end = min(start + 1000, n_resamples)
            b = end - start
            s_idx = rng.integers(0, S, size=(b, S))
            t_idx = rng.integers(0, T, size=(b, S, T))
            draws[start:end] = mat[s_idx[:, :, None], t_idx].mean(axis=(1, 2))
    return float(mat.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def hierarchical_bootstrap_paired(left: pd.DataFrame, right: pd.DataFrame, col: str, rng: np.random.Generator, n_resamples: int = 10_000) -> tuple[float, float, float]:
    if set(right["seed"].unique()) == {-1}:
        merged = left.merge(right.drop(columns=["seed"]), on=["regime", "trajectory_id"], suffixes=("_l", "_r"))
    else:
        merged = left.merge(right, on=["seed", "regime", "trajectory_id"], suffixes=("_l", "_r"))
    merged["diff"] = merged[f"{col}_l"] - merged[f"{col}_r"]
    return hierarchical_bootstrap_mean(merged, "diff", rng, n_resamples=n_resamples)


# =============================================================================
# PART A: T4_v2 Near-Integrable Hirota-NLS (N=256, 5 seeds, seeds 31001..36001)
# =============================================================================
NLS_CFG = {
    "n_grid": 256, "t_min": -15.0, "t_max": 15.0, "z_max": 2.0, "train_z_max": 1.0,
    "dz": 0.005, "n_snapshots": 11, "train_count": 800, "val_count": 160, "confirm_count": 200,
    "seeds": [0, 1, 2, 3, 4],
    "generator_seeds": {
        "train": 11001, "validation": 12001,
        "ID": 31001, "FAMILY": 32001, "PULSE": 33001, "EQUATION": 34001, "DEFECT": 35001, "COMPOUND": 36001,
    },
    "width": 40, "modes": 28, "depth": 4, "epochs": 60, "minimum_epochs": 25,
    "early_stopping_patience": 10, "tune_epochs": 15, "tune_lrs": [7.5e-4, 1.5e-3],
    "tune_seed": 777, "lr_factor": 0.5, "lr_patience": 5, "batch_size": 64, "weight_decay": 1e-5,
    "defect_softness": 0.25, "remainder_scale": 0.60, "bootstrap_draws": 10000,
}


def make_nls_candidate(mname: str) -> torch.nn.Module:
    if mname == "ResidualFNO_Anchor":
        return ResidualAnchorFNO(NLS_CFG["width"], NLS_CFG["modes"], NLS_CFG["depth"], anchor_steps=64)
    if mname == "HirotaBridge_BaseGate":
        return build_model("bridge_solver_source_periodic", NLS_CFG)
    if mname == "HB_NoGate":
        return build_model("bridge_solver_source_periodic_ungated", NLS_CFG)
    if mname == "HirotaBridge_AdaptiveGate":
        return AdaptiveSolverAnchoredHirotaBridge(
            NLS_CFG["width"], NLS_CFG["modes"], NLS_CFG["depth"],
            include_tau=True, include_quadratic=False, include_support_gate=True,
            anchor_steps=64, defect_softness=NLS_CFG["defect_softness"], remainder_scale=NLS_CFG["remainder_scale"],
        )
    raise ValueError(mname)


def train_nls_one(mname: str, seed: int, lr: float, max_ep: int, min_ep: int, pat: int | None, train_ds, val_ds, t_ten, dt_val: float) -> dict:
    seed_everything(seed)
    model = make_nls_candidate(mname).to(DEVICE)
    if hasattr(model, "calibrate_support"):
        q0_c = torch.stack([torch.from_numpy(train_ds.q_full[:, 0].real), torch.from_numpy(train_ds.q_full[:, 0].imag)], dim=1).float().to(DEVICE)
        p_c = torch.from_numpy(train_ds.parameters).float().to(DEVICE)
        model.calibrate_support(q0_c, p_c, t_ten)
    tr_loader = DataLoader(train_ds, batch_size=NLS_CFG["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(val_ds, batch_size=NLS_CFG["batch_size"], shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=NLS_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=NLS_CFG["lr_factor"], patience=NLS_CFG["lr_patience"])

    best_val, best_ep, best_state, no_imp = float("inf"), -1, None, 0
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for ep in range(max_ep):
        model.train()
        for b in tr_loader:
            opt.zero_grad(set_to_none=True)
            out = model(b["q0"].to(DEVICE), b["parameters"].to(DEVICE), b["z"].to(DEVICE), t_ten, integrable_anchor=b["integrable_anchor"].to(DEVICE))
            loss = (
                relative_field_mse(out["prediction"], b["target"].to(DEVICE))
                + 0.02 * mass_balance_mse(out["prediction"], b["q0"].to(DEVICE), b["parameters"].to(DEVICE), b["z"].to(DEVICE), dt_val)
            )
            if "tangent" in out:
                loss = loss + 0.2 * tangent_mse(out["tangent"], b["tangent_target"].to(DEVICE), b["integrable_target"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_sum, v_cnt = 0.0, 0
        with torch.no_grad():
            for b in va_loader:
                out = model(b["q0"].to(DEVICE), b["parameters"].to(DEVICE), b["z"].to(DEVICE), t_ten, integrable_anchor=b["integrable_anchor"].to(DEVICE))
                v_sum += float(relative_field_mse(out["prediction"], b["target"].to(DEVICE))) * b["q0"].shape[0]
                v_cnt += b["q0"].shape[0]
        val_loss = v_sum / max(v_cnt, 1)
        sched.step(val_loss)
        if val_loss < best_val:
            best_val, best_ep, no_imp = val_loss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if pat is not None and (ep + 1) >= min_ep and no_imp >= pat:
            break
    elapsed = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if DEVICE.type == "cuda" else 0.0
    return {
        "best_val": best_val, "best_epoch": best_ep, "best_state": best_state,
        "elapsed_s": elapsed, "peak_vram_mb": peak_mb,
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def run_part_a_nls() -> None:
    print("\n================ PART A: T4_v2 Near-Integrable Hirota-NLS (N=256) ================")
    out_dir = RES_ROOT / "t4_v2"
    data_dir = out_dir / "data"
    ckpt_dir = out_dir / "checkpoints"
    data_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    gen_cfg = GenerationConfig(
        n_grid=NLS_CFG["n_grid"], t_min=NLS_CFG["t_min"], t_max=NLS_CFG["t_max"],
        z_max=NLS_CFG["z_max"], dz=NLS_CFG["dz"], n_snapshots=NLS_CFG["n_snapshots"],
        batch_size=32, tangent_epsilon=0.05,
    )
    split_specs = [
        ("train", NLS_CFG["train_count"], NLS_CFG["generator_seeds"]["train"], "id", ("sech", "gaussian")),
        ("validation", NLS_CFG["val_count"], NLS_CFG["generator_seeds"]["validation"], "id", ("sech", "gaussian")),
        ("confirm_ID", NLS_CFG["confirm_count"], NLS_CFG["generator_seeds"]["ID"], "id", ("sech", "gaussian")),
        ("confirm_FAMILY", NLS_CFG["confirm_count"], NLS_CFG["generator_seeds"]["FAMILY"], "id", ("supergaussian", "double")),
        ("confirm_PULSE", NLS_CFG["confirm_count"], NLS_CFG["generator_seeds"]["PULSE"], "ood_pulse_parameter", ("sech", "gaussian")),
        ("confirm_EQUATION", NLS_CFG["confirm_count"], NLS_CFG["generator_seeds"]["EQUATION"], "ood_equation_parameter", ("sech", "gaussian")),
        ("confirm_DEFECT", NLS_CFG["confirm_count"], NLS_CFG["generator_seeds"]["DEFECT"], "ood_defect", ("sech", "gaussian")),
        ("confirm_COMPOUND", NLS_CFG["confirm_count"], NLS_CFG["generator_seeds"]["COMPOUND"], "ood_parameter", ("sech", "gaussian")),
    ]
    for name, cnt, s, reg, fam in split_specs:
        npz_p = data_dir / f"{name}.npz"
        if npz_p.exists():
            print(f"  [Data] Skip existing {name}.npz")
        else:
            t0 = time.time()
            generate_split(npz_p, n_trajectories=cnt, seed=s, regime=reg, families=fam, config=gen_cfg)
            print(f"  [Data] Generated {name}.npz (n={cnt}) in {time.time()-t0:.1f}s")

    train_ds = SnapshotDataset(data_dir / "train.npz", z_max=NLS_CFG["train_z_max"])
    val_ds = SnapshotDataset(data_dir / "validation.npz", z_max=NLS_CFG["train_z_max"])
    t_ten = torch.from_numpy(train_ds.t).to(DEVICE)
    dt_val = float(train_ds.t[1] - train_ds.t[0])
    anchor_ref = make_nls_candidate("HirotaBridge_BaseGate").to(DEVICE)
    attach_solver_anchor_cache(train_ds, anchor_ref, t_ten, DEVICE, batch_size=64)
    attach_solver_anchor_cache(val_ds, anchor_ref, t_ten, DEVICE, batch_size=64)

    models_list = ["ResidualFNO_Anchor", "HirotaBridge_BaseGate", "HirotaBridge_AdaptiveGate", "HB_NoGate"]
    tune_path = out_dir / "t4_v2_tuning_manifest.json"
    tune_sel = json.loads(tune_path.read_text()) if tune_path.exists() else {}
    res_rows = []

    for mname in models_list:
        if mname not in tune_sel:
            cands = []
            for lr in NLS_CFG["tune_lrs"]:
                r = train_nls_one(mname, NLS_CFG["tune_seed"], lr, NLS_CFG["tune_epochs"], NLS_CFG["tune_epochs"], None, train_ds, val_ds, t_ten, dt_val)
                cands.append({"lr": lr, "best_val": r["best_val"], "best_epoch": r["best_epoch"]})
            best_c = min(cands, key=lambda x: x["best_val"])
            tune_sel[mname] = {"selected_lr": best_c["lr"], "candidates": cands}
            tune_path.write_text(json.dumps(tune_sel, indent=2), encoding="utf-8")
        chosen_lr = float(tune_sel[mname]["selected_lr"])
        print(f"  [Train] {mname} selected_lr={chosen_lr}")

        for seed in NLS_CFG["seeds"]:
            ckpt_p = ckpt_dir / f"{mname}_seed{seed}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                res_rows.append({
                    "method": mname, "seed": seed, "selected_lr": chosen_lr, "best_val": ck["best_val"],
                    "best_epoch": ck["best_epoch"], "elapsed_s": ck["elapsed_s"], "peak_vram_mb": ck["peak_vram_mb"], "params": ck["params"],
                })
                continue
            r = train_nls_one(mname, seed, chosen_lr, NLS_CFG["epochs"], NLS_CFG["minimum_epochs"], NLS_CFG["early_stopping_patience"], train_ds, val_ds, t_ten, dt_val)
            torch.save({
                "model": r["best_state"], "method": mname, "seed": seed, "lr": chosen_lr,
                "best_val": r["best_val"], "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"],
                "peak_vram_mb": r["peak_vram_mb"], "params": r["params"],
            }, ckpt_p)
            res_rows.append({
                "method": mname, "seed": seed, "selected_lr": chosen_lr, "best_val": r["best_val"],
                "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"], "peak_vram_mb": r["peak_vram_mb"], "params": r["params"],
            })
            print(f"    seed={seed}: best_val={r['best_val']:.5f} ep={r['best_epoch']} time={r['elapsed_s']:.1f}s vram={r['peak_vram_mb']:.1f}MB")

    pd.DataFrame(res_rows).to_csv(out_dir / "t4_v2_training_resources.csv", index=False)

    # Evaluate on all 6 fresh confirmation regimes
    raw_rows = []
    gate_rows = []
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    for reg in regimes:
        ds = SnapshotDataset(data_dir / f"confirm_{reg}.npz")
        attach_solver_anchor_cache(ds, anchor_ref, t_ten, DEVICE, batch_size=64)
        z_end = float(ds.z_grid.max())
        loader = DataLoader(ds, batch_size=64, shuffle=False)

        # Anchor baseline (seed=-1)
        with torch.no_grad():
            for b in loader:
                mask = torch.isclose(b["z"], torch.tensor(z_end), atol=1e-5)
                if not mask.any():
                    continue
                anc = b["integrable_anchor"][mask]
                tgt = b["target"][mask]
                errs = (torch.linalg.norm((anc - tgt).reshape(anc.shape[0], -1), dim=1) / torch.linalg.norm(tgt.reshape(tgt.shape[0], -1), dim=1).clamp_min(1e-12)).numpy()
                for tid, e in zip(b["trajectory"][mask].numpy(), errs):
                    raw_rows.append({"method": "IntegrableAnchor", "seed": -1, "regime": reg, "trajectory_id": int(tid), "endpoint_l2": float(e)})

        for mname in models_list:
            for seed in NLS_CFG["seeds"]:
                ck = torch.load(ckpt_dir / f"{mname}_seed{seed}.pt", map_location=DEVICE, weights_only=False)
                model = make_nls_candidate(mname).to(DEVICE)
                model.load_state_dict(ck["model"])
                model.eval()
                gb_l, gd_l, gt_l = [], [], []
                with torch.no_grad():
                    for b in loader:
                        mask = torch.isclose(b["z"], torch.tensor(z_end), atol=1e-5)
                        if not mask.any():
                            continue
                        q0m, pm, zm, ancm = b["q0"][mask].to(DEVICE), b["parameters"][mask].to(DEVICE), b["z"][mask].to(DEVICE), b["integrable_anchor"][mask].to(DEVICE)
                        out = model(q0m, pm, zm, t_ten, integrable_anchor=ancm)
                        pred = out["prediction"].cpu()
                        tgt = b["target"][mask]
                        errs = (torch.linalg.norm((pred - tgt).reshape(pred.shape[0], -1), dim=1) / torch.linalg.norm(tgt.reshape(tgt.shape[0], -1), dim=1).clamp_min(1e-12)).numpy()
                        for tid, e in zip(b["trajectory"][mask].numpy(), errs):
                            raw_rows.append({"method": mname, "seed": seed, "regime": reg, "trajectory_id": int(tid), "endpoint_l2": float(e)})
                        if mname == "HirotaBridge_AdaptiveGate":
                            gout = model.adaptive_gate(q0m, pm, t_ten)
                            gb_l.extend(gout["gamma_base"].cpu().tolist())
                            gd_l.extend(gout["gamma_defect"].cpu().tolist())
                            gt_l.extend(gout["gamma_total"].cpu().tolist())
                        elif mname == "HirotaBridge_BaseGate":
                            gb_l.extend(out["support_gate"].cpu().tolist())
                if gb_l:
                    gate_rows.append({
                        "method": mname, "seed": seed, "regime": reg,
                        "gamma_base_mean": float(np.mean(gb_l)),
                        "gamma_defect_mean": float(np.mean(gd_l)) if gd_l else 1.0,
                        "gamma_total_mean": float(np.mean(gt_l)) if gt_l else float(np.mean(gb_l)),
                    })

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(out_dir / "t4_v2_confirmation_raw.csv", index=False)
    pd.DataFrame(gate_rows).groupby(["method", "regime"], as_index=False).mean(numeric_only=True).to_csv(
        out_dir / "t4_v2_gate_diagnostics.csv", index=False
    )

    rng = np.random.default_rng(20261209)
    ep_rows = []
    for (mname, reg), grp in df_raw.groupby(["method", "regime"]):
        m, lo, hi = hierarchical_bootstrap_mean(grp, "endpoint_l2", rng, NLS_CFG["bootstrap_draws"])
        ep_rows.append({"method": mname, "regime": reg, "mean": m, "ci_lo": lo, "ci_hi": hi, "n_seeds": grp["seed"].nunique()})
    df_ep = pd.DataFrame(ep_rows)
    df_ep.to_csv(out_dir / "t4_v2_endpoint_summary.csv", index=False)
    print("\n--- T4_v2 Confirmation Mean Endpoint Relative L2 (N=256, seeds 31001..36001) ---")
    print(df_ep.pivot(index="method", columns="regime", values="mean")[regimes].round(4).to_string())

    pe_rows = []
    hb_adapt = df_raw[df_raw["method"] == "HirotaBridge_AdaptiveGate"]
    for comp in ["ResidualFNO_Anchor", "HirotaBridge_BaseGate", "HB_NoGate", "IntegrableAnchor"]:
        for reg in regimes:
            gl = hb_adapt[hb_adapt["regime"] == reg]
            gr = df_raw[(df_raw["method"] == comp) & (df_raw["regime"] == reg)]
            dm, lo, hi = hierarchical_bootstrap_paired(gl, gr, "endpoint_l2", rng, NLS_CFG["bootstrap_draws"])
            pe_rows.append({"comparator": comp, "regime": reg, "diff_adapt_minus_comp": dm, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(pe_rows).to_csv(out_dir / "t4_v2_paired_effects.csv", index=False)


# =============================================================================
# PART B: Second Near-Integrable PDE System — Perturbed KdV 2-Soliton Collision
# =============================================================================
KDV_TRAIN_CFG = {
    "train_count": 600, "val_count": 120, "confirm_count": 150,
    "seeds": [0, 1, 2, 3, 4],
    "generator_seeds": {
        "train": 41001, "validation": 42001,
        "ID": 51001, "FAMILY": 52001, "PULSE": 53001, "EQUATION": 54001, "DEFECT": 55001, "COMPOUND": 56001,
    },
    "width": 40, "modes": 28, "depth": 4, "epochs": 60, "minimum_epochs": 25,
    "early_stopping_patience": 10, "tune_epochs": 15, "tune_lrs": [7.5e-4, 1.5e-3],
    "tune_seed": 777, "lr_factor": 0.5, "lr_patience": 5, "batch_size": 64, "weight_decay": 1e-5,
    "bootstrap_draws": 10000,
}


def make_kdv_candidate(mname: str) -> torch.nn.Module:
    w, m, d = KDV_TRAIN_CFG["width"], KDV_TRAIN_CFG["modes"], KDV_TRAIN_CFG["depth"]
    if mname == "ResidualFNO_Anchor":
        return ResidualAnchorFNO_KdV(w, m, d, anchor_steps=128)
    if mname == "KdVBridge_BaseGate":
        return KdVBridge(w, m, d, gate_mode="base", anchor_steps=128)
    if mname == "KdVBridge_AdaptiveGate":
        return KdVBridge(w, m, d, gate_mode="adaptive", anchor_steps=128)
    if mname == "KdVBridge_NoGate":
        return KdVBridge(w, m, d, gate_mode="none", anchor_steps=128)
    raise ValueError(mname)


def train_kdv_one(mname: str, seed: int, lr: float, max_ep: int, min_ep: int, pat: int | None, train_ds, val_ds, x_ten) -> dict:
    seed_everything(seed)
    model = make_kdv_candidate(mname).to(DEVICE)
    if hasattr(model, "calibrate_support"):
        u0_c = torch.from_numpy(train_ds.u_full[:, 0:1]).float().to(DEVICE)
        p_c = torch.from_numpy(train_ds.parameters).float().to(DEVICE)
        model.calibrate_support(u0_c, p_c, x_ten)
    tr_loader = DataLoader(train_ds, batch_size=KDV_TRAIN_CFG["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(val_ds, batch_size=KDV_TRAIN_CFG["batch_size"], shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=KDV_TRAIN_CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=KDV_TRAIN_CFG["lr_factor"], patience=KDV_TRAIN_CFG["lr_patience"])

    best_val, best_ep, best_state, no_imp = float("inf"), -1, None, 0
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for ep in range(max_ep):
        model.train()
        for b in tr_loader:
            opt.zero_grad(set_to_none=True)
            out = model(b["u0"].to(DEVICE), b["parameters"].to(DEVICE), b["t"].to(DEVICE), x_ten, integrable_anchor=b["integrable_anchor"].to(DEVICE))
            loss = relative_field_mse(out["prediction"], b["target"].to(DEVICE))
            if "tangent" in out:
                loss = loss + 0.2 * tangent_mse(out["tangent"], b["tangent_target"].to(DEVICE), b["integrable_target"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        v_sum, v_cnt = 0.0, 0
        with torch.no_grad():
            for b in va_loader:
                out = model(b["u0"].to(DEVICE), b["parameters"].to(DEVICE), b["t"].to(DEVICE), x_ten, integrable_anchor=b["integrable_anchor"].to(DEVICE))
                v_sum += float(relative_field_mse(out["prediction"], b["target"].to(DEVICE))) * b["u0"].shape[0]
                v_cnt += b["u0"].shape[0]
        val_loss = v_sum / max(v_cnt, 1)
        sched.step(val_loss)
        if val_loss < best_val:
            best_val, best_ep, no_imp = val_loss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if pat is not None and (ep + 1) >= min_ep and no_imp >= pat:
            break
    elapsed = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if DEVICE.type == "cuda" else 0.0
    return {
        "best_val": best_val, "best_epoch": best_ep, "best_state": best_state,
        "elapsed_s": elapsed, "peak_vram_mb": peak_mb,
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def run_part_b_kdv() -> None:
    print("\n================ PART B: Second PDE System — Perturbed KdV 2-Soliton Collision (N=256) ================")
    out_dir = RES_ROOT / "kdv_v2"
    data_dir = out_dir / "data"
    ckpt_dir = out_dir / "checkpoints"
    data_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    audit = run_kdv_solver_audit()
    (out_dir / "kdv_solver_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("  [KdV Audit]", audit)

    kcfg = KdVConfig()
    specs = [
        ("train", KDV_TRAIN_CFG["train_count"], KDV_TRAIN_CFG["generator_seeds"]["train"], "id", ("two_soliton", "one_soliton")),
        ("validation", KDV_TRAIN_CFG["val_count"], KDV_TRAIN_CFG["generator_seeds"]["validation"], "id", ("two_soliton", "one_soliton")),
        ("confirm_ID", KDV_TRAIN_CFG["confirm_count"], KDV_TRAIN_CFG["generator_seeds"]["ID"], "id", ("two_soliton", "one_soliton")),
        ("confirm_FAMILY", KDV_TRAIN_CFG["confirm_count"], KDV_TRAIN_CFG["generator_seeds"]["FAMILY"], "id", ("three_soliton", "wave_packet")),
        ("confirm_PULSE", KDV_TRAIN_CFG["confirm_count"], KDV_TRAIN_CFG["generator_seeds"]["PULSE"], "ood_pulse_parameter", ("two_soliton", "one_soliton")),
        ("confirm_EQUATION", KDV_TRAIN_CFG["confirm_count"], KDV_TRAIN_CFG["generator_seeds"]["EQUATION"], "ood_equation_parameter", ("two_soliton", "one_soliton")),
        ("confirm_DEFECT", KDV_TRAIN_CFG["confirm_count"], KDV_TRAIN_CFG["generator_seeds"]["DEFECT"], "ood_defect", ("two_soliton", "one_soliton")),
        ("confirm_COMPOUND", KDV_TRAIN_CFG["confirm_count"], KDV_TRAIN_CFG["generator_seeds"]["COMPOUND"], "ood_parameter", ("two_soliton", "one_soliton")),
    ]
    for name, cnt, s, reg, fam in specs:
        npz_p = data_dir / f"{name}.npz"
        if npz_p.exists():
            print(f"  [Data] Skip existing {name}.npz")
        else:
            t0 = time.time()
            generate_kdv_split(npz_p, n_trajectories=cnt, seed=s, regime=reg, families=fam, config=kcfg)
            print(f"  [Data] Generated {name}.npz (n={cnt}) in {time.time()-t0:.1f}s")

    train_ds = KdVSnapshotDataset(data_dir / "train.npz", t_max=1.0)
    val_ds = KdVSnapshotDataset(data_dir / "validation.npz", t_max=1.0)
    x_ten = torch.from_numpy(train_ds.x).to(DEVICE)
    attach_kdv_anchor_cache(train_ds, x_ten, DEVICE, steps=128, batch_size=64)
    attach_kdv_anchor_cache(val_ds, x_ten, DEVICE, steps=128, batch_size=64)

    models_list = ["ResidualFNO_Anchor", "KdVBridge_BaseGate", "KdVBridge_AdaptiveGate", "KdVBridge_NoGate"]
    tune_path = out_dir / "kdv_tuning_manifest.json"
    tune_sel = json.loads(tune_path.read_text()) if tune_path.exists() else {}
    res_rows = []

    for mname in models_list:
        if mname not in tune_sel:
            cands = []
            for lr in KDV_TRAIN_CFG["tune_lrs"]:
                r = train_kdv_one(mname, KDV_TRAIN_CFG["tune_seed"], lr, KDV_TRAIN_CFG["tune_epochs"], KDV_TRAIN_CFG["tune_epochs"], None, train_ds, val_ds, x_ten)
                cands.append({"lr": lr, "best_val": r["best_val"], "best_epoch": r["best_epoch"]})
            best_c = min(cands, key=lambda x: x["best_val"])
            tune_sel[mname] = {"selected_lr": best_c["lr"], "candidates": cands}
            tune_path.write_text(json.dumps(tune_sel, indent=2), encoding="utf-8")
        chosen_lr = float(tune_sel[mname]["selected_lr"])
        print(f"  [Train] {mname} selected_lr={chosen_lr}")

        for seed in KDV_TRAIN_CFG["seeds"]:
            ckpt_p = ckpt_dir / f"{mname}_seed{seed}.pt"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                res_rows.append({
                    "method": mname, "seed": seed, "selected_lr": chosen_lr, "best_val": ck["best_val"],
                    "best_epoch": ck["best_epoch"], "elapsed_s": ck["elapsed_s"], "peak_vram_mb": ck["peak_vram_mb"], "params": ck["params"],
                })
                continue
            r = train_kdv_one(mname, seed, chosen_lr, KDV_TRAIN_CFG["epochs"], KDV_TRAIN_CFG["minimum_epochs"], KDV_TRAIN_CFG["early_stopping_patience"], train_ds, val_ds, x_ten)
            torch.save({
                "model": r["best_state"], "method": mname, "seed": seed, "lr": chosen_lr,
                "best_val": r["best_val"], "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"],
                "peak_vram_mb": r["peak_vram_mb"], "params": r["params"],
            }, ckpt_p)
            res_rows.append({
                "method": mname, "seed": seed, "selected_lr": chosen_lr, "best_val": r["best_val"],
                "best_epoch": r["best_epoch"], "elapsed_s": r["elapsed_s"], "peak_vram_mb": r["peak_vram_mb"], "params": r["params"],
            })
            print(f"    seed={seed}: best_val={r['best_val']:.5f} ep={r['best_epoch']} time={r['elapsed_s']:.1f}s")

    pd.DataFrame(res_rows).to_csv(out_dir / "kdv_training_resources.csv", index=False)

    raw_rows, gate_rows = [], []
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    for reg in regimes:
        ds = KdVSnapshotDataset(data_dir / f"confirm_{reg}.npz")
        attach_kdv_anchor_cache(ds, x_ten, DEVICE, steps=128, batch_size=64)
        t_end = float(ds.t_grid.max())
        loader = DataLoader(ds, batch_size=64, shuffle=False)

        with torch.no_grad():
            for b in loader:
                mask = torch.isclose(b["t"], torch.tensor(t_end), atol=1e-5)
                if not mask.any():
                    continue
                anc, tgt = b["integrable_anchor"][mask], b["target"][mask]
                errs = (torch.linalg.norm((anc - tgt).reshape(anc.shape[0], -1), dim=1) / torch.linalg.norm(tgt.reshape(tgt.shape[0], -1), dim=1).clamp_min(1e-12)).numpy()
                for tid, e in zip(b["trajectory"][mask].numpy(), errs):
                    raw_rows.append({"method": "IntegrableAnchor", "seed": -1, "regime": reg, "trajectory_id": int(tid), "endpoint_l2": float(e)})

        for mname in models_list:
            for seed in KDV_TRAIN_CFG["seeds"]:
                ck = torch.load(ckpt_dir / f"{mname}_seed{seed}.pt", map_location=DEVICE, weights_only=False)
                model = make_kdv_candidate(mname).to(DEVICE)
                model.load_state_dict(ck["model"])
                model.eval()
                gb_l, gd_l, gt_l = [], [], []
                with torch.no_grad():
                    for b in loader:
                        mask = torch.isclose(b["t"], torch.tensor(t_end), atol=1e-5)
                        if not mask.any():
                            continue
                        u0m, pm, tm, ancm = b["u0"][mask].to(DEVICE), b["parameters"][mask].to(DEVICE), b["t"][mask].to(DEVICE), b["integrable_anchor"][mask].to(DEVICE)
                        out = model(u0m, pm, tm, x_ten, integrable_anchor=ancm)
                        pred = out["prediction"].cpu()
                        tgt = b["target"][mask]
                        errs = (torch.linalg.norm((pred - tgt).reshape(pred.shape[0], -1), dim=1) / torch.linalg.norm(tgt.reshape(tgt.shape[0], -1), dim=1).clamp_min(1e-12)).numpy()
                        for tid, e in zip(b["trajectory"][mask].numpy(), errs):
                            raw_rows.append({"method": mname, "seed": seed, "regime": reg, "trajectory_id": int(tid), "endpoint_l2": float(e)})
                        if "gamma_base" in out:
                            gb_l.extend(out["gamma_base"].cpu().tolist())
                            gd_l.extend(out["gamma_defect"].cpu().tolist())
                            gt_l.extend(out["gamma_total"].cpu().tolist())
                if gb_l:
                    gate_rows.append({
                        "method": mname, "seed": seed, "regime": reg,
                        "gamma_base_mean": float(np.mean(gb_l)),
                        "gamma_defect_mean": float(np.mean(gd_l)),
                        "gamma_total_mean": float(np.mean(gt_l)),
                    })

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(out_dir / "kdv_confirmation_raw.csv", index=False)
    pd.DataFrame(gate_rows).groupby(["method", "regime"], as_index=False).mean(numeric_only=True).to_csv(
        out_dir / "kdv_gate_diagnostics.csv", index=False
    )

    rng = np.random.default_rng(20261210)
    ep_rows = []
    for (mname, reg), grp in df_raw.groupby(["method", "regime"]):
        m, lo, hi = hierarchical_bootstrap_mean(grp, "endpoint_l2", rng, KDV_TRAIN_CFG["bootstrap_draws"])
        ep_rows.append({"method": mname, "regime": reg, "mean": m, "ci_lo": lo, "ci_hi": hi, "n_seeds": grp["seed"].nunique()})
    df_ep = pd.DataFrame(ep_rows)
    df_ep.to_csv(out_dir / "kdv_endpoint_summary.csv", index=False)
    print("\n--- KdV_v2 Confirmation Mean Endpoint Relative L2 (N=256) ---")
    print(df_ep.pivot(index="method", columns="regime", values="mean")[regimes].round(4).to_string())

    pe_rows = []
    kdv_adapt = df_raw[df_raw["method"] == "KdVBridge_AdaptiveGate"]
    for comp in ["ResidualFNO_Anchor", "KdVBridge_BaseGate", "KdVBridge_NoGate", "IntegrableAnchor"]:
        for reg in regimes:
            gl = kdv_adapt[kdv_adapt["regime"] == reg]
            gr = df_raw[(df_raw["method"] == comp) & (df_raw["regime"] == reg)]
            dm, lo, hi = hierarchical_bootstrap_paired(gl, gr, "endpoint_l2", rng, KDV_TRAIN_CFG["bootstrap_draws"])
            pe_rows.append({"comparator": comp, "regime": reg, "diff_adapt_minus_comp": dm, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(pe_rows).to_csv(out_dir / "kdv_paired_effects.csv", index=False)


def write_manifest() -> None:
    manifest = {}
    for p in sorted(RES_ROOT.rglob("*")):
        if not p.is_file() or p.name == "manifest_sha256.json":
            continue
        # Keep large .npz data/checkpoint blobs optional or hash summary CSV/JSON deliverables cleanly
        if p.suffix in {".csv", ".json"}:
            rel = str(p.relative_to(RES_ROOT)).replace("\\", "/")
            manifest[rel] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (RES_ROOT / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    ut = run_unit_tests()
    assert ut["all_passed"], f"Unit tests failed: {ut}"
    print("Unit tests passed:", ut)
    if not (RES_ROOT / "t4_v2" / "t4_v2_paired_effects.csv").exists():
        run_part_a_nls()
    else:
        print("Skipping completed Part A (t4_v2).")
    run_part_b_kdv()
    write_manifest()
    print(f"\nSLOT 2 COMPLETE in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
