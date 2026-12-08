"""Cross-check ETDRK4 against SciPy's independent adaptive DOP853 solver."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from hirotabridge.data import smooth_periodic_taper
from hirotabridge.equations import HirotaParameters, hirota_rhs, relative_l2
from hirotabridge.solver import ETDRK4Solver


def solve_dop853(
    q0: np.ndarray,
    dt: float,
    z_max: float,
    parameters: HirotaParameters,
) -> tuple[np.ndarray, int]:
    result = solve_ivp(
        lambda _z, q: hirota_rhs(q, dt, parameters),
        (0.0, z_max),
        q0,
        method="DOP853",
        rtol=2e-11,
        atol=2e-12,
        t_eval=[z_max],
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[:, -1], int(result.nfev)


def main() -> None:
    n = 96
    t = np.linspace(-15.0, 15.0, n, endpoint=False)
    dt = float(t[1] - t[0])
    taper = smooth_periodic_taper(t)
    q0 = (
        1.1
        * np.exp(-0.5 * ((t - 0.25) / 1.15) ** 2)
        * np.exp(1j * (0.18 * t + 0.08 * t**2))
        * taper
    )
    cases = {
        "integrable": HirotaParameters(alpha=0.5, beta=0.05),
        "near_integrable": HirotaParameters(
            alpha=0.53,
            beta=0.045,
            attenuation=0.015,
            raman=-0.004,
            fourth_order_dispersion=0.0003,
        ),
    }
    z_max = 0.15
    rows = {}
    for name, parameters in cases.items():
        adaptive, nfev = solve_dop853(q0, dt, z_max, parameters)
        solver = ETDRK4Solver(t, 0.0005, parameters, dealias=False)
        _, trajectory, _ = solver.solve(q0, z_max, save_every=300)
        error = float(relative_l2(trajectory[-1], adaptive))
        rows[name] = {"relative_l2": error, "dop853_function_evaluations": nfev}
    audit = {"cases": rows, "tolerance": 2e-7}
    audit["pass"] = all(
        row["relative_l2"] < audit["tolerance"] for row in rows.values()
    )
    output = Path("results/audits/independent_solver_crosscheck.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if not audit["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
