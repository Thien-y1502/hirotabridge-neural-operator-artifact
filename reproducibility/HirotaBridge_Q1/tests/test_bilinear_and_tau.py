from __future__ import annotations

import numpy as np
import torch

from hirotabridge.equations import canonical_tau_lift
from hirotabridge.models import (
    HirotaBridgeFNO,
    SolverAnchoredHirotaBridge,
    coarse_integrable_anchor,
    normalized_defect_sources,
    periodic_tau_features,
)
from hirotabridge.solver import bright_soliton


def test_canonical_tau_lift_boundary_gauge_and_curvature() -> None:
    t = np.linspace(-8.0, 8.0, 4097)
    q = 1.2 / np.cosh(1.2 * (t - 0.3)) * np.exp(0.4j * t)
    s, q_normalized = canonical_tau_lift(q, t)
    dt = t[1] - t[0]
    s_t = np.gradient(s, dt, edge_order=2)
    s_tt = np.gradient(s_t, dt, edge_order=2)
    interior = slice(8, -8)
    assert abs(s[0]) < 1e-14
    assert abs(s_t[0]) < 2e-3
    assert np.max(np.abs(s_tt[interior] - np.abs(q[interior]) ** 2)) < 4e-5
    assert np.allclose(q_normalized, q)


def test_periodic_tau_descriptor_curvature_and_translation() -> None:
    n = 256
    t = torch.linspace(-8.0, 8.0, n + 1, dtype=torch.float64)[:-1]
    dt = float(t[1] - t[0])
    complex_q = 1.1 / torch.cosh(1.1 * (t - 0.4)) * torch.exp(0.3j * t)
    q = torch.stack([complex_q.real, complex_q.imag], dim=0)[None]
    mean_intensity, sigma_feature, sigma_t_feature = periodic_tau_features(q, dt)

    # The test pulse keeps the tanh transforms in their nearly linear regime;
    # invert those transforms before checking the defining curvature identity.
    sigma = 4.0 * torch.atanh(sigma_feature.clamp(-0.999999, 0.999999))
    k = 2.0 * np.pi * torch.fft.rfftfreq(n, d=dt)
    sigma_tt = torch.fft.irfft(
        -(k[None, :] ** 2) * torch.fft.rfft(sigma, dim=-1), n=n, dim=-1
    )
    intensity = q[:, 0] ** 2 + q[:, 1] ** 2
    assert torch.max(torch.abs(sigma_tt - (intensity - intensity.mean(-1, keepdim=True)))) < 1e-8
    assert torch.max(torch.abs(mean_intensity - torch.tanh(intensity.mean(-1, keepdim=True)))) < 1e-12

    shift = 37
    shifted = torch.roll(q, shift, dims=-1)
    shifted_features = periodic_tau_features(shifted, dt)
    for original, translated in zip(
        (mean_intensity, sigma_feature, sigma_t_feature), shifted_features
    ):
        assert torch.max(torch.abs(torch.roll(original, shift, dims=-1) - translated)) < 1e-9


def test_source_consistent_tangent_has_exact_initial_jet() -> None:
    n = 64
    t = torch.linspace(-10.0, 10.0, n + 1, dtype=torch.float32)[:-1]
    q_complex = torch.exp(-0.5 * t**2) * torch.exp(0.2j * t)
    q0 = torch.stack([q_complex.real, q_complex.imag], dim=0)[None]
    parameters = torch.tensor([[0.5, 0.05, 0.0, 0.0, 0.0]])
    model = HirotaBridgeFNO(
        width=8,
        modes=6,
        depth=2,
        include_tau=True,
        include_quadratic=False,
        tau_representation="periodic",
        source_consistent=True,
    )
    epsilon = torch.tensor([1e-5])
    tangent = model(q0, parameters, epsilon, t)["tangent"]
    expected = normalized_defect_sources(q0, float(t[1] - t[0]))
    assert torch.max(torch.abs(tangent / epsilon[:, None, None, None] - expected)) < 2e-4


def test_coarse_integrable_anchor_tracks_bright_soliton() -> None:
    grid = np.linspace(-20.0, 20.0, 256, endpoint=False)
    q_initial = bright_soliton(grid, 0.0, eta=0.8, xi=0.1)
    q_target = bright_soliton(grid, 1.0, eta=0.8, xi=0.1)
    q0 = torch.tensor(
        np.stack([q_initial.real, q_initial.imag])[None], dtype=torch.float64
    )
    parameters = torch.tensor([[0.5, 0.05, 0.0, 0.0, 0.0]], dtype=torch.float64)
    z = torch.tensor([1.0], dtype=torch.float64)
    t = torch.tensor(grid, dtype=torch.float64)
    prediction = coarse_integrable_anchor(q0, parameters, z, t, steps=8)
    prediction_complex = prediction[0, 0].numpy() + 1j * prediction[0, 1].numpy()
    error = np.linalg.norm(prediction_complex - q_target) / np.linalg.norm(q_target)
    assert error < 1e-2


def test_coarse_anchor_refines_only_unstable_sample_paths() -> None:
    grid = np.linspace(-10.0, 10.0, 256, endpoint=False)
    stable = 1.2 / np.cosh(grid / 0.5) * np.exp(0.8j * grid)
    stiff = 1.5 / np.cosh(grid / 0.5) * np.exp(0.8j * grid)
    q0 = torch.tensor(
        np.stack(
            [
                np.stack([stable.real, stable.imag]),
                np.stack([stiff.real, stiff.imag]),
            ]
        ),
        dtype=torch.float32,
    )
    parameters = torch.tensor(
        [[0.7, 0.1, 0.0, 0.0, 0.0], [0.7, 0.1, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    diagnostics: dict[str, int] = {}
    prediction = coarse_integrable_anchor(
        q0,
        parameters,
        torch.tensor([2.0, 2.0]),
        torch.tensor(grid, dtype=torch.float32),
        steps=2,
        diagnostics=diagnostics,
    )
    assert torch.isfinite(prediction).all()
    assert diagnostics["evaluated_samples"] == 2
    assert diagnostics["refined_samples"] == 1
    assert 1 <= diagnostics["max_refinement"] <= 3


def test_solver_anchored_bridge_preserves_initial_value_and_source_jet() -> None:
    n = 64
    t = torch.linspace(-10.0, 10.0, n + 1, dtype=torch.float32)[:-1]
    q_complex = torch.exp(-0.5 * t**2) * torch.exp(0.2j * t)
    q0 = torch.stack([q_complex.real, q_complex.imag], dim=0)[None]
    parameters = torch.tensor([[0.5, 0.05, 0.0, 0.0, 0.0]])
    model = SolverAnchoredHirotaBridge(
        width=8, modes=6, depth=2, include_tau=True, anchor_steps=4
    )
    zero = torch.tensor([0.0])
    output_zero = model(q0, parameters, zero, t)
    assert torch.max(torch.abs(output_zero["prediction"] - q0)) < 1e-7
    epsilon = torch.tensor([1e-5])
    tangent = model(q0, parameters, epsilon, t)["tangent"]
    expected = normalized_defect_sources(q0, float(t[1] - t[0]))
    assert torch.max(torch.abs(tangent / epsilon[:, None, None, None] - expected)) < 2e-4


def test_solver_support_gate_reverts_outside_calibrated_integrable_box() -> None:
    n = 64
    t = torch.linspace(-10.0, 10.0, n + 1, dtype=torch.float32)[:-1]
    q_complex = torch.exp(-0.5 * t**2) * torch.exp(0.2j * t)
    q0 = torch.stack([q_complex.real, q_complex.imag], dim=0)[None].repeat(8, 1, 1)
    parameters = torch.zeros(8, 5)
    parameters[:, 0] = torch.linspace(0.4, 0.6, 8)
    parameters[:, 1] = torch.linspace(0.03, 0.07, 8)
    model = SolverAnchoredHirotaBridge(
        width=8, modes=6, depth=2, include_tau=True, anchor_steps=4
    )
    model.calibrate_support(q0, parameters, t)
    inside = model.support_gate(q0[3:4], parameters[3:4], t)
    outside_parameters = parameters[3:4].clone()
    outside_parameters[:, 0] = 0.9
    outside = model.support_gate(q0[3:4], outside_parameters, t)
    assert 0.99 <= float(inside) <= 1.0
    assert float(outside) < 1e-4
