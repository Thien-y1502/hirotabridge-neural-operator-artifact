"""Run deterministic step/grid convergence and mass-balance audits."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hirotabridge.equations import HirotaParameters, mass, relative_l2
from hirotabridge.solver import ETDRK4Solver, bright_soliton


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
FIGURES = ROOT / "results" / "figures"
AUDITS = ROOT / "results" / "audits"


def one_soliton_error(n: int, dz: float, z_max: float = 1.0) -> dict[str, float]:
    t = np.linspace(-25.0, 25.0, n, endpoint=False)
    params = HirotaParameters(alpha=0.5, beta=0.05)
    kwargs = dict(eta=1.0, xi=0.3, alpha=params.alpha, beta=params.beta)
    q0 = bright_soliton(t, 0.0, **kwargs)
    solver = ETDRK4Solver(t, dz, params)
    _, trajectory, diagnostics = solver.solve(q0, z_max, save_every=max(1, round(z_max / dz)))
    exact = bright_soliton(t, z_max, **kwargs)
    return {
        "n": n,
        "dz": dz,
        "relative_l2": float(relative_l2(trajectory[-1], exact)),
        "mass_drift": diagnostics.relative_mass_drift,
    }


def attenuation_balance() -> dict[str, float]:
    n = 1024
    t = np.linspace(-25.0, 25.0, n, endpoint=False)
    params = HirotaParameters(alpha=0.5, beta=0.05, attenuation=0.08)
    q0 = bright_soliton(t, 0.0, eta=1.0, xi=0.3, alpha=params.alpha, beta=params.beta)
    z, trajectory, _ = ETDRK4Solver(t, 0.002, params).solve(q0, 1.0, save_every=25)
    observed = mass(trajectory, t)
    expected = observed[0] * np.exp(-2.0 * params.attenuation * z)
    return {
        "max_relative_balance_error": float(np.max(np.abs(observed - expected) / expected)),
        "final_observed_mass": float(observed[-1]),
        "final_expected_mass": float(expected[-1]),
    }


def fit_slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main() -> None:
    for directory in (RAW, FIGURES, AUDITS):
        directory.mkdir(parents=True, exist_ok=True)

    step_rows = [one_soliton_error(2048, dz) for dz in (0.04, 0.02, 0.01, 0.005, 0.0025)]
    grid_rows = [one_soliton_error(n, 0.005) for n in (128, 256, 512, 1024, 2048)]
    step = pd.DataFrame(step_rows)
    grid = pd.DataFrame(grid_rows)
    step.to_csv(RAW / "solver_step_convergence.csv", index=False)
    grid.to_csv(RAW / "solver_grid_convergence.csv", index=False)

    # The finest two step errors are spatial/roundoff limited; estimate order
    # only on the first three prespecified step sizes.
    step_order = fit_slope(step["dz"].to_numpy()[:3], step["relative_l2"].to_numpy()[:3])
    balance = attenuation_balance()
    audit = {
        "step_order_first_three": step_order,
        "expected_step_order": 4.0,
        "step_order_pass": 3.7 <= step_order <= 4.3,
        "finest_integrable_error": float(step["relative_l2"].iloc[-1]),
        "finest_integrable_mass_drift": float(step["mass_drift"].iloc[-1]),
        "attenuation_balance": balance,
        "attenuation_balance_pass": balance["max_relative_balance_error"] < 2e-5,
    }
    (AUDITS / "solver_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    axes[0].loglog(step["dz"], step["relative_l2"], "o-", label="ETDRK4")
    reference = step["relative_l2"].iloc[0] * (step["dz"] / step["dz"].iloc[0]) ** 4
    axes[0].loglog(step["dz"], reference, "--", label="fourth order")
    axes[0].set_xlabel("propagation step dz")
    axes[0].set_ylabel("relative complex-field L2 error")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25, which="both")

    axes[1].semilogy(grid["n"], grid["relative_l2"], "o-")
    axes[1].set_xlabel("temporal grid size")
    axes[1].set_ylabel("relative complex-field L2 error")
    axes[1].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(FIGURES / "solver_convergence.png", dpi=220)
    plt.close(fig)
    print(json.dumps(audit, indent=2))
    if not audit["step_order_pass"] or not audit["attenuation_balance_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
