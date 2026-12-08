"""Auditable pseudo-spectral reference solvers for HirotaBridge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .equations import HirotaParameters, mass, spectral_wavenumbers


@dataclass(frozen=True)
class SolverDiagnostics:
    step_size: float
    n_steps: int
    grid_size: int
    initial_mass: float
    final_mass: float
    relative_mass_drift: float


def bright_soliton(
    t: np.ndarray,
    z: float | np.ndarray,
    *,
    eta: float = 1.0,
    xi: float = 0.0,
    t0: float = 0.0,
    phase0: float = 0.0,
    alpha: float = 0.5,
    beta: float = 0.05,
) -> np.ndarray:
    """Analytic bright soliton of the normalized Hirota equation.

    The convention matches :func:`hirota_rhs`.  ``z`` can be scalar or a
    one-dimensional array; the last output axis is time.
    """

    t = np.asarray(t, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    velocity = 2.0 * alpha * xi + beta * (eta**2 - 3.0 * xi**2)
    omega = alpha * (eta**2 - xi**2) - beta * (3.0 * xi * eta**2 - xi**3)
    coordinate = t - np.expand_dims(z_arr, -1) * velocity - t0
    envelope = eta / np.cosh(eta * coordinate)
    phase = xi * t + np.expand_dims(z_arr, -1) * omega + phase0
    result = envelope * np.exp(1j * phase)
    if z_arr.ndim == 0:
        return result.reshape(t.shape)
    return result


class ETDRK4Solver:
    """Fourth-order exponential time-differencing solver in propagation ``z``.

    The linear dispersive terms are integrated exactly in Fourier space.  The
    nonlinear derivative terms are evaluated pseudo-spectrally with optional
    two-thirds dealiasing.
    """

    def __init__(
        self,
        t: np.ndarray,
        dz: float,
        params: HirotaParameters,
        *,
        dealias: bool = True,
        contour_points: int = 32,
    ) -> None:
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 1 or t.size < 16:
            raise ValueError("t must be a one-dimensional grid with at least 16 points.")
        spacings = np.diff(t)
        if not np.allclose(spacings, spacings[0], rtol=1e-10, atol=1e-12):
            raise ValueError("ETDRK4 requires a uniform time grid.")
        if dz <= 0:
            raise ValueError("dz must be positive.")
        self.t = t
        self.dt = float(spacings[0])
        self.dz = float(dz)
        self.params = params
        self.k = spectral_wavenumbers(t.size, self.dt)
        self.linear = (
            -params.attenuation
            - 1j * params.alpha * self.k**2
            + 1j * params.beta * self.k**3
            + 1j * params.fourth_order_dispersion * self.k**4
        )
        self.dealias_mask = np.ones(t.size, dtype=np.float64)
        if dealias:
            mode = np.fft.fftfreq(t.size) * t.size
            self.dealias_mask[np.abs(mode) > t.size / 3.0] = 0.0
        self._prepare_coefficients(contour_points)

    def _prepare_coefficients(self, contour_points: int) -> None:
        # ``contour_points`` is retained in the public signature for backward
        # compatibility with early pilot configurations.  Direct stable phi
        # functions are required here because the Hirota linear spectrum is
        # complex; the common upper-half-circle shortcut is valid only when a
        # final real-part projection is justified.
        if contour_points < 8:
            raise ValueError("At least eight contour points are required.")
        h = self.dz
        L = self.linear
        z = h * L
        self.E = np.exp(z)
        self.E2 = np.exp(z / 2.0)
        phi1_half = phi(z / 2.0, 1)
        phi1 = phi(z, 1)
        phi2 = phi(z, 2)
        phi3 = phi(z, 3)
        self.Q = 0.5 * h * phi1_half
        self.f1 = h * (phi1 - 3.0 * phi2 + 4.0 * phi3)
        self.f2 = h * (phi2 - 2.0 * phi3)
        self.f3 = h * (-phi2 + 4.0 * phi3)

    def _nonlinear_hat(self, q_hat: np.ndarray) -> np.ndarray:
        q = np.fft.ifft(q_hat)
        q_t = np.fft.ifft(1j * self.k * q_hat)
        intensity = np.abs(q) ** 2
        nonlinear = (
            2j * self.params.alpha * intensity * q
            - 6.0 * self.params.beta * intensity * q_t
        )
        if self.params.raman:
            intensity_t = np.fft.ifft(1j * self.k * np.fft.fft(intensity)).real
            nonlinear = nonlinear - self.params.raman * q * intensity_t
        return self.dealias_mask * np.fft.fft(nonlinear)

    def step_hat(self, q_hat: np.ndarray) -> np.ndarray:
        Nv = self._nonlinear_hat(q_hat)
        a = self.E2 * q_hat + self.Q * Nv
        Na = self._nonlinear_hat(a)
        b = self.E2 * q_hat + self.Q * Na
        Nb = self._nonlinear_hat(b)
        c = self.E2 * a + self.Q * (2.0 * Nb - Nv)
        Nc = self._nonlinear_hat(c)
        return self.E * q_hat + self.f1 * Nv + 2.0 * self.f2 * (Na + Nb) + self.f3 * Nc

    def solve(
        self,
        q0: np.ndarray,
        z_max: float,
        *,
        save_every: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, SolverDiagnostics]:
        q0 = np.asarray(q0, dtype=np.complex128)
        if q0.shape != self.t.shape:
            raise ValueError("q0 must have the same shape as the solver time grid.")
        n_steps_float = z_max / self.dz
        n_steps = int(round(n_steps_float))
        if not np.isclose(n_steps * self.dz, z_max, rtol=1e-10, atol=1e-12):
            raise ValueError("z_max must be an integer multiple of dz.")
        if save_every < 1:
            raise ValueError("save_every must be positive.")
        saved_z = [0.0]
        saved_q = [q0.copy()]
        q_hat = np.fft.fft(q0)
        for step in range(1, n_steps + 1):
            q_hat = self.step_hat(q_hat)
            if step % save_every == 0 or step == n_steps:
                saved_z.append(step * self.dz)
                saved_q.append(np.fft.ifft(q_hat))
        trajectory = np.asarray(saved_q)
        z_grid = np.asarray(saved_z, dtype=np.float64)
        initial_mass = float(mass(trajectory[0], self.t))
        final_mass = float(mass(trajectory[-1], self.t))
        diagnostics = SolverDiagnostics(
            step_size=self.dz,
            n_steps=n_steps,
            grid_size=self.t.size,
            initial_mass=initial_mass,
            final_mass=final_mass,
            relative_mass_drift=abs(final_mass - initial_mass) / max(abs(initial_mass), 1e-15),
        )
        return z_grid, trajectory, diagnostics


def phi(z: np.ndarray, order: int) -> np.ndarray:
    """Stable exponential phi functions of order one through three."""

    z = np.asarray(z, dtype=np.complex128)
    result = np.empty_like(z)
    # Direct formulas for phi_2 and phi_3 suffer cancellation well before
    # machine epsilon becomes visible in exp(z).  The fifth-order series is
    # accurate to roughly 3e-12 at |z|=0.1 and keeps parameter sensitivities
    # continuous across small dispersive perturbations.
    small = np.abs(z) < 1e-1
    large = ~small
    if order == 1:
        result[large] = np.expm1(z[large]) / z[large]
        result[small] = (
            1.0
            + z[small] / 2.0
            + z[small] ** 2 / 6.0
            + z[small] ** 3 / 24.0
            + z[small] ** 4 / 120.0
            + z[small] ** 5 / 720.0
        )
    elif order == 2:
        result[large] = (np.expm1(z[large]) - z[large]) / z[large] ** 2
        result[small] = (
            0.5
            + z[small] / 6.0
            + z[small] ** 2 / 24.0
            + z[small] ** 3 / 120.0
            + z[small] ** 4 / 720.0
            + z[small] ** 5 / 5040.0
        )
    elif order == 3:
        result[large] = (
            np.expm1(z[large]) - z[large] - 0.5 * z[large] ** 2
        ) / z[large] ** 3
        result[small] = (
            1.0 / 6.0
            + z[small] / 24.0
            + z[small] ** 2 / 120.0
            + z[small] ** 3 / 720.0
            + z[small] ** 4 / 5040.0
            + z[small] ** 5 / 40320.0
        )
    else:
        raise ValueError("Only phi functions of order 1, 2, and 3 are implemented.")
    return result
