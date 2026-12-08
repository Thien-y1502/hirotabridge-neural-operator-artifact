"""Definitions shared by theory, solvers, training, and evaluation.

The normalized integrable flow is

    i q_z + alpha (q_tt + 2 |q|^2 q)
          + i beta (q_ttt + 6 |q|^2 q_t) = 0.

All arrays use the last axis for retarded time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HirotaParameters:
    """Dimensionless coefficients for integrable and defect dynamics."""

    alpha: float = 0.5
    beta: float = 0.05
    attenuation: float = 0.0
    raman: float = 0.0
    fourth_order_dispersion: float = 0.0

    @property
    def defect_vector(self) -> np.ndarray:
        return np.asarray(
            [self.attenuation, self.raman, self.fourth_order_dispersion],
            dtype=np.float64,
        )

    @property
    def defect_norm(self) -> float:
        return float(np.linalg.norm(self.defect_vector))


def cumulative_trapezoid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal integral with zero left boundary."""

    values = np.asarray(values)
    grid = np.asarray(grid, dtype=np.float64)
    if values.shape[-1] != grid.size:
        raise ValueError("The last value dimension must equal the grid size.")
    increments = 0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(grid)
    zeros = np.zeros(values.shape[:-1] + (1,), dtype=values.dtype)
    return np.concatenate([zeros, np.cumsum(increments, axis=-1)], axis=-1)


def canonical_tau_lift(q: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the canonical log-tau ``s`` and normalized numerator ``q``.

    The gauge conditions are ``s(t_min)=0`` and ``s_t(t_min)=0``.  Therefore,

        s(t) = integral_{t_min}^t (t-xi) |q(xi)|^2 dxi,

    and ``s_tt = |q|^2`` in the continuum.  Returning ``q`` rather than
    ``g = q exp(s)`` avoids overflow; every bilinear residual is normalized by
    ``f^2 = exp(2s)`` before it is evaluated.
    """

    q = np.asarray(q)
    intensity = np.abs(q) ** 2
    s_t = cumulative_trapezoid(intensity, t)
    s = cumulative_trapezoid(s_t, t)
    return s, q.copy()


def spectral_wavenumbers(n: int, spacing: float) -> np.ndarray:
    """Angular wavenumbers ordered for NumPy FFTs."""

    return 2.0 * np.pi * np.fft.fftfreq(n, d=spacing)


def spectral_derivative(q: np.ndarray, spacing: float, order: int) -> np.ndarray:
    """Periodic spectral derivative along the last axis."""

    if order < 0:
        raise ValueError("Derivative order must be nonnegative.")
    k = spectral_wavenumbers(q.shape[-1], spacing)
    return np.fft.ifft((1j * k) ** order * np.fft.fft(q, axis=-1), axis=-1)


def hirota_rhs(q: np.ndarray, dt: float, params: HirotaParameters) -> np.ndarray:
    """Right-hand side ``q_z`` of the normalized near-integrable equation.

    Defect conventions:

    * attenuation: ``-a q``;
    * Raman: ``-r q (|q|^2)_t``;
    * fourth-order dispersion: ``i d4 q_tttt``.

    These dimensionless conventions are used to test the method's
    perturbation consistency.  Mapping to dimensional fiber coefficients is a
    separate, auditable preprocessing step.
    """

    q_t = spectral_derivative(q, dt, 1)
    q_tt = spectral_derivative(q, dt, 2)
    q_ttt = spectral_derivative(q, dt, 3)
    intensity = np.abs(q) ** 2
    rhs = (
        1j * params.alpha * (q_tt + 2.0 * intensity * q)
        - params.beta * (q_ttt + 6.0 * intensity * q_t)
    )
    if params.attenuation:
        rhs = rhs - params.attenuation * q
    if params.raman:
        intensity_t = spectral_derivative(intensity, dt, 1).real
        rhs = rhs - params.raman * q * intensity_t
    if params.fourth_order_dispersion:
        q_tttt = spectral_derivative(q, dt, 4)
        rhs = rhs + 1j * params.fourth_order_dispersion * q_tttt
    return rhs


def mass(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Periodic rectangle-rule mass on a uniform endpoint-excluded grid."""

    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("t must be a one-dimensional grid with at least two points.")
    steps = np.diff(t)
    if not np.allclose(steps, steps[0], atol=1e-12, rtol=1e-10):
        raise ValueError("Periodic mass requires a uniform grid.")
    return np.sum(np.abs(q) ** 2, axis=-1) * float(steps[0])


def relative_l2(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-sample relative complex-field L2 error."""

    diff = np.linalg.norm(prediction - reference, axis=-1)
    denom = np.linalg.norm(reference, axis=-1)
    return diff / np.maximum(denom, np.finfo(np.float64).eps)
