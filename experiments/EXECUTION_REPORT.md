# Execution Report: `11_J14_HirotaBridge`

**Date:** 2026-12-10  
**Environments:**
- **CPU Verification:** Windows 11, `py -3.12` (`Python 3.12.10`), `numpy 2.2.6`, `scipy 1.18.1`, `sympy 1.14.0`, `pandas 3.1.0`, `matplotlib 3.11.2`.
- **GPU Confirmation (`experiments/run_slot2_gpu.py`):** NVIDIA RTX A2000 8GB CUDA GPU (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `N=256`, 5 matched seeds `0..4`).

## 1. Step A — R2 Provenance Reconciliation (`VERIFIED_R2`)
All recovered verification scripts and `HirotaBridge_PhysicaD_T4_v1_RESULTS.zip` records were reconciled deterministically:
- `pytest tests/`: **14/14 passed** in 8.76 s.
- `scripts/verify_bilinear_identities.py`: **PASS** (`Dz = 0`, `Dt2 = 0`, `Dt3 = 0`, `Dff2 = 0` under `sympy 1.14.0`).
- `scripts/run_defect_expansion_audit.py`: **PASS** (`smooth_periodic:raman` odd slope `1.0000`, even slope `2.0000`; `smooth_periodic:fourth_order_dispersion` odd slope `1.0000`, even slope `1.9715`; `untapered_negative_control:fourth_order_dispersion` even slope degrades to `0.5872`).
- `scripts/run_solver_audit.py`: **PASS** (ETDRK4 step order `3.9947` vs `4.0`, finest integrable error `2.81e-11`, mass drift `3.33e-15`, attenuation balance error `1.49e-14`).
- `experiments/reconcile_r2_provenance.py`:
  - Parsed all `46,800` rows of `confirmation_raw.csv` (`11` methods $\times$ `6` regimes $\times$ `200` trajectories $\times$ `5` or `3` or `1` seeds).
  - Exact mean discrepancy against `endpoint_summary.csv` across all `66` `(method, regime)` pairs: **`2.22e-16`** (IEEE-754 machine precision).
  - Independent `10,000`-draw hierarchical bootstrap (`seed` resampled first, `trajectory_id` resampled second) reproduced all marginal and paired CIs within Monte Carlo resampling tolerance (`max_ci_diff <= 0.00295`).
  - Confirmed all primary benchmark headline figures: `HirotaBridge` ID `0.1073`, Defect OOD `0.3198` vs `ResidualFNO` `0.2673` (paired diff `+0.0523`, `[0.0108, 0.0928]`), Compound OOD `0.3431` vs `HB_NoGate` `0.5036` (paired diff `-0.1607`, `[-0.1966, -0.1332]`).

## 2. Step B — Defect-Aware Adaptive Gate & Executed 5-Seed RTX A2000 GPU Confirmation
- **Prototype (`experiments/adaptive_gate_prototype.py`):** Implemented `DefectAwareAdaptiveGate` and `AdaptiveSolverAnchoredHirotaBridge` separating 6-feature integrable base-state support $\gamma_{\mathrm{base}}(x)$ from 3-coordinate normalized defect exceedance and quadratic-remainder trust damping $\gamma_{\mathrm{def}}(\bm\varepsilon)$. All 5 unit invariant checks pass (`test_id_unity`, `test_defect_separated`, `test_monotone`, `test_compound_contraction`, `test_residual_fno`).
- **Executed Local CPU Pilot (`pilot_v2`, $N=128$, 21.04 s CPU):** Verified adaptive gate contraction on `DEFECT` (`0.1465` -> `0.1264`, $\gamma_{\mathrm{def}}=0.0031$) prior to full GPU scaling.
- **Executed 5-Seed RTX A2000 GPU Confirmation — Hirota-NLS (`t4_v2`, $N=256$, 800 train / 160 val / six 200-traj confirmation regimes, seeds `31001..36001`, LR `1.5e-3` selected from `{7.5e-4, 1.5e-3}`):**
  - Results saved in `experiments/results/t4_v2/` (`t4_v2_endpoint_summary.csv`, `t4_v2_paired_effects.csv`, `t4_v2_gate_diagnostics.csv`, `t4_v2_training_resources.csv`, `t4_v2_tuning_manifest.json`).
  - Training runtime per seed: `63.4–67.7 s` (`ResidualFNO_Anchor`, 188,202 params, 126.6 MB peak VRAM), `75.4–86.8 s` (`HB_NoGate` / `BaseGate` / `AdaptiveGate`, 186,846 params, 127.4–127.5 MB peak VRAM).
  - `AdaptiveGate` rescues `DEFECT` shift relative to `BaseGate`: **`0.3137`** (`[0.3022, 0.3255]`) vs **`0.5624`** (`[0.4961, 0.6286]`), paired diff **`-0.2486`** (`[-0.3103, -0.1861]`), with mean $\gamma_{\mathrm{def}}=0.0060$ on `DEFECT` and $0.99995$ on `ID`.
  - `AdaptiveGate` outperforms `ResidualFNO_Anchor` on `FAMILY` (`0.1098` vs `0.1713`), `PULSE` (`0.3603` vs `0.4347`), `EQUATION` (`0.1086` vs `0.1733`), and `COMPOUND` (`0.3320` vs `0.4157`), whereas `ResidualFNO_Anchor` wins `ID` (`0.1412` vs `0.1799`, paired `+0.0386`, `[-0.0081, 0.0852]`) due to quadratic $z^2$ tangent-extrapolation variance.
- **Executed 5-Seed RTX A2000 GPU Confirmation — Perturbed KdV Two-Soliton Overtaking Collisions (`kdv_v2`, $N=256$, 600 train / 120 val / six 150-traj regimes, seeds `51001..56001`, LR `1.5e-3`):**
  - Results saved in `experiments/results/kdv_v2/` (`kdv_endpoint_summary.csv`, `kdv_paired_effects.csv`, `kdv_gate_diagnostics.csv`, `kdv_solver_audit.json`, `kdv_training_resources.csv`, `kdv_tuning_manifest.json`).
  - ETDRK4 KdV solver audit: measured order **`4.1188`**, soliton $L^2$ error `2.299e-9` at $\Delta t=0.002$, two-soliton decay ratio `0.8078`.
  - Training runtime per seed: `37.4–40.4 s` (`ResidualFNO_Anchor`, 188,121 params, 124.8 MB VRAM), `49.4–53.4 s` (`KdVBridge` variants, 186,683 params, 123.5 MB VRAM).
  - `KdVBridge_AdaptiveGate` eliminates catastrophic `BaseGate` `DEFECT` overshoot: **`0.5424`** (`[0.5322, 0.5524]`) vs **`1.1470`** (`[1.0640, 1.2364]`), paired diff **`-0.6047`** (`[-0.6894, -0.5251]`), and outperforms `ResidualFNO_Anchor` on `PULSE` (`0.3667` vs `0.5178`), `EQUATION` (`0.1701` vs `0.2125`), and `COMPOUND` (`0.3012` vs `0.4051`).
  - `ResidualFNO_Anchor` honestly wins `ID` (`0.2080` vs `0.3215`, paired `+0.1135`), `FAMILY` (`0.2822` vs `0.4058`, paired `+0.1236`), and `DEFECT` (`0.4949` vs `0.5424`, paired `+0.0474`).
