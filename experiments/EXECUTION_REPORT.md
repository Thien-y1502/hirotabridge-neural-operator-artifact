# Execution Report: `11_J14_HirotaBridge` (Tier 2)

**Date:** 2026-12-08  
**Environment:** Windows 11, `py -3.12` (`Python 3.12.10`), `torch 2.15.0+cpu` (CPU-only, no local CUDA GPU), `numpy 2.2.6`, `scipy 1.18.1`, `sympy 1.14.0`, `pandas 3.1.0`, `matplotlib 3.11.2`.

## 1. Step A — R2 Provenance Reconciliation (`VERIFIED_R2`)
All recovered verification scripts and frozen `HirotaBridge_PhysicaD_T4_v1_RESULTS.zip` records were reconciled deterministically:
- `pytest tests/`: **14/14 passed** in 8.76 s.
- `scripts/verify_bilinear_identities.py`: **PASS** (`Dz = 0`, `Dt2 = 0`, `Dt3 = 0`, `Dff2 = 0` under `sympy 1.14.0`).
- `scripts/run_defect_expansion_audit.py`: **PASS** (`smooth_periodic:raman` odd slope `1.0000`, even slope `2.0000`; `smooth_periodic:fourth_order_dispersion` odd slope `1.0000`, even slope `1.9715`; `untapered_negative_control:fourth_order_dispersion` even slope degrades to `0.5872`).
- `scripts/run_solver_audit.py`: **PASS** (ETDRK4 step order `3.9947` vs `4.0`, finest integrable error `2.81e-11`, mass drift `3.33e-15`, attenuation balance error `1.49e-14`).
- `experiments/reconcile_r2_provenance.py`:
  - Parsed all `46,800` rows of `confirmation_raw.csv` (`11` methods $\times$ `6` regimes $\times$ `200` trajectories $\times$ `5` or `3` or `1` seeds).
  - Exact mean discrepancy against `endpoint_summary.csv` across all `66` `(method, regime)` pairs: **`2.22e-16`** (IEEE-754 machine precision).
  - Independent `10,000`-draw hierarchical bootstrap (`seed` resampled first, `trajectory_id` resampled second) reproduced all marginal and paired CIs within Monte Carlo resampling tolerance (`max_ci_diff <= 0.00295`).
  - Confirmed all published headline figures: `HirotaBridge` ID `0.1073`, Defect OOD `0.3198` vs `ResidualFNO` `0.2673` (paired diff `+0.0523`, `[0.0108, 0.0928]`), Compound OOD `0.3431` vs `HB_NoGate` `0.5036` (paired diff `-0.1607`, `[-0.1966, -0.1332]`).

## 2. Step B — Defect-Aware Adaptive Gate Prototype & CPU vs Colab Boundary
- **Prototype (`experiments/adaptive_gate_prototype.py`):** Implemented `DefectAwareAdaptiveGate` and `AdaptiveSolverAnchoredHirotaBridge` separating 6-feature integrable base-state support $\gamma_{\mathrm{base}}(x)$ from 3-coordinate normalized defect exceedance and quadratic-remainder trust damping $\gamma_{\mathrm{def}}(\bm\varepsilon)$.
- **Unit Verification:** All 5 invariant checks passed (`test_id_unity`, `test_defect_separated`, `test_monotone`, `test_compound_contraction`, `test_residual_fno`).
- **Executed Local CPU Pilot (`pilot_v2`, $N=128$, $z_{\mathrm{train}}\le 0.8$, $z_{\mathrm{eval}}=1.2$, 96 train / 32 per test, 25 epochs, 21.04 s CPU):**
  - `ID`: Base Gate `0.0390` ($\gamma_{\mathrm{base}}=0.9999$), Adaptive Gate `0.0390` ($\gamma_{\mathrm{def}}=1.0000$), Anchor `0.0415`.
  - `FAMILY`: Base Gate `0.0407` ($\gamma_{\mathrm{base}}=0.0853$), Adaptive Gate `0.0407` ($\gamma_{\mathrm{def}}=1.0000$), Ungated `0.0511`.
  - `PARAMETER`: Base Gate `0.1940` ($\gamma_{\mathrm{base}}=2.3\times 10^{-15}$), Adaptive Gate `0.1940` ($\gamma_{\mathrm{def}}=0.9973$), Ungated `0.2243`.
  - `DEFECT`: Base Gate remains blind ($\gamma_{\mathrm{base}}=0.9996$, error `0.1465` vs Ungated `0.1465`), whereas Adaptive Gate detects defect exceedance ($\gamma_{\mathrm{def}}=0.0031$) and contracts smoothly to `0.1264` (matching Anchor `0.1265`).
- **Colab GPU Boundary (`USER_EXECUTION_REQUIRED`):** Full 5-seed x 6-regime x $N=256$ x 800-trajectory retraining with fresh independent confirmation seeds (`31001..36001`) exceeds local CPU runtime and is packaged in `experiments/HirotaBridge_AdaptiveGate_Colab.ipynb` (JSON + Python AST validated; Cell 5 uses genuine `ResidualAnchorFNO` for `ResidualFNO_Anchor`, 2-LR validation-only search `[7.5e-4, 1.5e-3]` for `15` epochs at `seed=777`, `ReduceLROnPlateau(factor=0.5, patience=5)`, and early stopping `epochs=60, min_epochs=25, patience=10`, verified via a 2-epoch CPU smoke check on `pilot_v2`). Unexecuted Colab numbers are **never** reported in `overleaf_package/main.tex`; `main.tex` strictly separates the R2-verified `T4_v1` confirmation results from the executed `pilot_v2` CPU adaptive-gate diagnostic.
