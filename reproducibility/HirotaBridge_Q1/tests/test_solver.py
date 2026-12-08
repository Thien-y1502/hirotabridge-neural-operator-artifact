from __future__ import annotations

import numpy as np

from hirotabridge.equations import HirotaParameters, mass, relative_l2
from hirotabridge.solver import ETDRK4Solver, bright_soliton


def _solve(dz: float, n: int = 1024) -> tuple[float, float]:
    t = np.linspace(-20.0, 20.0, n, endpoint=False)
    params = HirotaParameters(alpha=0.5, beta=0.05)
    q0 = bright_soliton(t, 0.0, eta=1.0, xi=0.3, alpha=params.alpha, beta=params.beta)
    solver = ETDRK4Solver(t, dz, params)
    _, trajectory, diagnostics = solver.solve(q0, 0.2, save_every=max(1, round(0.2 / dz)))
    exact = bright_soliton(t, 0.2, eta=1.0, xi=0.3, alpha=params.alpha, beta=params.beta)
    return float(relative_l2(trajectory[-1], exact)), diagnostics.relative_mass_drift


def test_etdrk4_matches_bright_soliton() -> None:
    error, drift = _solve(0.002)
    assert error < 3e-5
    assert drift < 2e-6


def test_etdrk4_refinement_reduces_error() -> None:
    coarse, _ = _solve(0.01)
    fine, _ = _solve(0.005)
    assert fine < coarse


def test_periodic_mass_includes_wraparound_cell() -> None:
    t = np.linspace(-np.pi, np.pi, 128, endpoint=False)
    q = np.ones_like(t, dtype=np.complex128)
    assert abs(float(mass(q, t)) - 2.0 * np.pi) < 1e-12
