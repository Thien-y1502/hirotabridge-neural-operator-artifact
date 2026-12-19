"""PyTorch neural-operator models for the controlled comparison."""

from __future__ import annotations

import math

import torch
from torch import nn


DEFECT_SCALES_TORCH = (0.05, 0.02, 0.002)
ANCHOR_SCHEME_VERSION = "strang_rk4_gridrefined_adaptive_v1"


def canonical_tau_features(q0: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable gauge-fixed log-tau features from real/imaginary channels."""

    intensity = q0[:, 0] ** 2 + q0[:, 1] ** 2
    increments = 0.5 * (intensity[:, 1:] + intensity[:, :-1]) * dt
    zero = torch.zeros_like(intensity[:, :1])
    s_t = torch.cat([zero, torch.cumsum(increments, dim=-1)], dim=-1)
    s_increments = 0.5 * (s_t[:, 1:] + s_t[:, :-1]) * dt
    s = torch.cat([zero, torch.cumsum(s_increments, dim=-1)], dim=-1)
    return torch.tanh(s / 4.0), torch.tanh(s_t / 2.0)


def periodic_tau_features(
    q0: torch.Tensor, dt: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bounded periodic descriptor of the gauge-fixed tau curvature.

    A periodic solution of ``s_tt = |q|^2`` cannot exist for a nonzero field.
    The descriptor therefore separates the mean intensity and solves
    ``sigma_tt = |q|^2 - mean(|q|^2)`` with zero-mean ``sigma``.  The triple
    ``(mean intensity, sigma, sigma_t)`` retains the curvature information
    while remaining compatible with Fourier layers and translations.
    """

    intensity = q0[:, 0] ** 2 + q0[:, 1] ** 2
    mean_intensity = torch.mean(intensity, dim=-1, keepdim=True)
    centered = intensity - mean_intensity
    n = intensity.shape[-1]
    k = 2.0 * math.pi * torch.fft.rfftfreq(n, d=dt).to(q0.device)
    centered_hat = torch.fft.rfft(centered, dim=-1)
    inverse_k2 = torch.zeros_like(k)
    inverse_k2[1:] = -1.0 / (k[1:] ** 2)
    sigma_hat = centered_hat * inverse_k2[None, :]
    sigma = torch.fft.irfft(sigma_hat, n=n, dim=-1)
    sigma_t = torch.fft.irfft(1j * k[None, :] * sigma_hat, n=n, dim=-1)
    return (
        torch.tanh(mean_intensity).expand(-1, n),
        torch.tanh(sigma / 4.0),
        torch.tanh(sigma_t / 2.0),
    )


def normalized_defect_sources(q0: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact initial tangent generators for normalized defect coordinates."""

    n = q0.shape[-1]
    q = torch.complex(q0[:, 0], q0[:, 1])
    k = 2.0 * math.pi * torch.fft.fftfreq(n, d=dt).to(q0.device)
    q_hat = torch.fft.fft(q, dim=-1)
    intensity = torch.abs(q) ** 2
    intensity_t = torch.fft.ifft(
        1j * k[None, :] * torch.fft.fft(intensity, dim=-1), dim=-1
    ).real
    q_tttt = torch.fft.ifft(k[None, :] ** 4 * q_hat, dim=-1)
    scales = torch.as_tensor(DEFECT_SCALES_TORCH, device=q0.device, dtype=q0.dtype)
    sources = torch.stack(
        [
            -scales[0] * q,
            -scales[1] * q * intensity_t,
            1j * scales[2] * q_tttt,
        ],
        dim=1,
    )
    return torch.stack([sources.real, sources.imag], dim=2).to(q0.dtype)


def effective_anchor_steps(n_grid: int, nominal_steps: int) -> int:
    """Return the audited grid-refined number of anchor substeps."""

    if nominal_steps < 1:
        raise ValueError("nominal_steps must be positive")
    grid_factor = max(1, int(math.ceil((n_grid / 256.0) ** 2)))
    return nominal_steps * grid_factor


def coarse_integrable_anchor(
    q0: torch.Tensor,
    parameters: torch.Tensor,
    z: torch.Tensor,
    t: torch.Tensor,
    *,
    steps: int = 8,
    diagnostics: dict[str, int] | None = None,
    _refinement: int = 0,
) -> torch.Tensor:
    """Audited spectral Strang--RK4 anchor for the integrable flow.

    Linear dispersion is applied exactly in Fourier space over each half
    step. The remaining cubic and derivative nonlinearities are advanced by
    classical RK4. Different samples may have different propagation distances
    and Hirota coefficients because the step size is batched.  If a sample
    becomes non-finite, only that sample is recomputed deterministically with
    twice as many nominal steps, up to three refinements; a remaining failure
    is raised rather than silently replaced.
    """

    if _refinement == 0 and diagnostics is not None:
        prev_eval = diagnostics["evaluated_samples"] if "evaluated_samples" in diagnostics else 0
        diagnostics["evaluated_samples"] = prev_eval + int(q0.shape[0])

    q = torch.complex(q0[:, 0], q0[:, 1])
    n = q.shape[-1]
    effective_steps = effective_anchor_steps(n, steps)
    dt = float((t[1] - t[0]).detach().cpu())
    k = 2.0 * math.pi * torch.fft.fftfreq(n, d=dt).to(q0.device)
    alpha = parameters[:, 0:1]
    beta = parameters[:, 1:2]
    step = z[:, None] / float(effective_steps)
    linear = -1j * alpha * k[None, :] ** 2 + 1j * beta * k[None, :] ** 3
    half_step = torch.exp(0.5 * step * linear)

    def nonlinear(field: torch.Tensor) -> torch.Tensor:
        field_t = torch.fft.ifft(
            1j * k[None, :] * torch.fft.fft(field, dim=-1), dim=-1
        )
        intensity = torch.abs(field) ** 2
        return 2j * alpha * intensity * field - 6.0 * beta * intensity * field_t

    for _ in range(effective_steps):
        q = torch.fft.ifft(half_step * torch.fft.fft(q, dim=-1), dim=-1)
        k1 = nonlinear(q)
        k2 = nonlinear(q + 0.5 * step * k1)
        k3 = nonlinear(q + 0.5 * step * k2)
        k4 = nonlinear(q + step * k3)
        q = q + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        q = torch.fft.ifft(half_step * torch.fft.fft(q, dim=-1), dim=-1)
    result = torch.stack([q.real, q.imag], dim=1).to(q0.dtype)
    # Preserve the flow identity exactly at zero propagation distance.  The
    # complex round trip through FFTs can otherwise introduce a few float32
    # ulps even though every numerical step has size zero.
    zero_distance = z == 0
    result = torch.where(zero_distance[:, None, None], q0, result)
    nonfinite = ~torch.isfinite(result).all(dim=(1, 2))
    if torch.any(nonfinite):
        bad_count = int(nonfinite.sum().item())
        if _refinement >= 3:
            raise FloatingPointError(
                f"Coarse anchor remained non-finite for {bad_count} sample(s) "
                f"after {effective_steps} effective steps and three refinements."
            )
        if diagnostics is not None:
            prev_ev = diagnostics["refinement_events"] if "refinement_events" in diagnostics else 0
            diagnostics["refinement_events"] = prev_ev + bad_count
            if _refinement == 0:
                prev_ref = diagnostics["refined_samples"] if "refined_samples" in diagnostics else 0
                diagnostics["refined_samples"] = prev_ref + bad_count
            prev_max = diagnostics["max_refinement"] if "max_refinement" in diagnostics else 0
            diagnostics["max_refinement"] = max(prev_max, _refinement + 1)
        refined = coarse_integrable_anchor(
            q0[nonfinite],
            parameters[nonfinite],
            z[nonfinite],
            t,
            steps=2 * steps,
            diagnostics=diagnostics,
            _refinement=_refinement + 1,
        )
        result = result.clone()
        result[nonfinite] = refined
    return result


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / math.sqrt(in_channels * out_channels)
        weight = scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ft = torch.fft.rfft(x, dim=-1)
        n_modes = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros(
            x.shape[0], self.out_channels, x_ft.shape[-1],
            dtype=torch.cfloat, device=x.device,
        )
        out_ft[:, :, :n_modes] = torch.einsum(
            "bim,iom->bom", x_ft[:, :, :n_modes], self.weight[:, :, :n_modes]
        )
        return torch.fft.irfft(out_ft, n=x.shape[-1], dim=-1)


class FNOFeatures1d(nn.Module):
    def __init__(self, in_channels: int, width: int, modes: int, depth: int) -> None:
        super().__init__()
        self.lift = nn.Conv1d(in_channels, width, 1)
        self.spectral = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(depth)])
        self.local = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(depth)])
        self.norm = nn.ModuleList([nn.GroupNorm(1, width) for _ in range(depth)])
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for spectral, local, norm in zip(self.spectral, self.local, self.norm):
            x = self.activation(norm(spectral(x) + local(x)))
        return x


def operator_inputs(
    q0: torch.Tensor,
    parameters: torch.Tensor,
    z: torch.Tensor,
    t: torch.Tensor,
    *,
    include_tau: bool,
    include_defects: bool,
    tau_representation: str = "canonical",
) -> torch.Tensor:
    batch, _, n = q0.shape
    t_scale = torch.clamp(torch.max(torch.abs(t)), min=1.0)
    t_channel = (t / t_scale).view(1, 1, n).expand(batch, -1, -1)
    z_channel = (z / 2.0).view(batch, 1, 1).expand(-1, -1, n)
    parameter_count = 5 if include_defects else 2
    normalized_parameters = torch.stack(
        [
            (parameters[:, 0] - 0.5) / 0.2,
            (parameters[:, 1] - 0.05) / 0.05,
            parameters[:, 2] / DEFECT_SCALES_TORCH[0],
            parameters[:, 3] / DEFECT_SCALES_TORCH[1],
            parameters[:, 4] / DEFECT_SCALES_TORCH[2],
        ],
        dim=1,
    )
    parameter_channels = normalized_parameters[:, :parameter_count, None].expand(-1, -1, n)
    channels = [q0, t_channel, z_channel, parameter_channels]
    if include_tau:
        dt = float((t[1] - t[0]).detach().cpu())
        if tau_representation == "canonical":
            s, s_t = canonical_tau_features(q0, dt)
            channels.extend([s[:, None], s_t[:, None]])
        elif tau_representation == "periodic":
            mean_intensity, sigma, sigma_t = periodic_tau_features(q0, dt)
            channels.extend(
                [mean_intensity[:, None], sigma[:, None], sigma_t[:, None]]
            )
        else:
            raise ValueError(f"Unknown tau representation: {tau_representation}")
    return torch.cat(channels, dim=1)


class DirectFNO(nn.Module):
    """Conditioned FNO baseline with optional canonical tau input features."""

    def __init__(
        self,
        width: int,
        modes: int,
        depth: int,
        *,
        include_tau: bool = False,
        tau_representation: str = "canonical",
    ) -> None:
        super().__init__()
        self.include_tau = include_tau
        self.tau_representation = tau_representation
        tau_channels = 0 if not include_tau else (3 if tau_representation == "periodic" else 2)
        in_channels = 2 + 1 + 1 + 5 + tau_channels
        self.core = FNOFeatures1d(in_channels, width, modes, depth)
        self.head = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 2, 1))

    def forward(
        self, q0: torch.Tensor, parameters: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        features = operator_inputs(
            q0,
            parameters,
            z,
            t,
            include_tau=self.include_tau,
            include_defects=True,
            tau_representation=self.tau_representation,
        )
        prediction = q0 + z[:, None, None] * self.head(self.core(features))
        return {"prediction": prediction, "integrable": prediction}


class DeepONet1d(nn.Module):
    """Sensor-branch DeepONet baseline for the complex solution operator."""

    def __init__(
        self,
        width: int,
        *,
        rank: int | None = None,
        sensors: int = 64,
    ) -> None:
        super().__init__()
        self.sensors = sensors
        self.rank = rank or width
        hidden = 4 * width
        self.branch = nn.Sequential(
            nn.Linear(2 * sensors + 5, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.rank),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.rank),
        )

    def forward(
        self,
        q0: torch.Tensor,
        parameters: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pooled = torch.nn.functional.adaptive_avg_pool1d(q0, self.sensors)
        scales = torch.as_tensor(
            [0.2, 0.05, *DEFECT_SCALES_TORCH], device=q0.device, dtype=q0.dtype
        )
        centers = torch.as_tensor(
            [0.5, 0.05, 0.0, 0.0, 0.0], device=q0.device, dtype=q0.dtype
        )
        normalized_parameters = (parameters - centers[None, :]) / scales[None, :]
        branch_input = torch.cat([pooled.flatten(1), normalized_parameters], dim=1)
        coefficients = self.branch(branch_input).reshape(q0.shape[0], 2, self.rank)

        t_scale = torch.clamp(torch.max(torch.abs(t)), min=1.0)
        t_normalized = (t / t_scale)[None, :].expand(q0.shape[0], -1)
        z_normalized = (z / 2.0)[:, None].expand(-1, t.shape[0])
        coordinates = torch.stack([t_normalized, z_normalized], dim=-1)
        basis = self.trunk(coordinates)
        correction = torch.einsum("bcr,bnr->bcn", coefficients, basis)
        prediction = q0 + z[:, None, None] * correction
        return {"prediction": prediction, "integrable": prediction}


class HirotaBridgeFNO(nn.Module):
    """Integrable anchor plus first-order defect and quadratic remainder branches."""

    def __init__(
        self,
        width: int,
        modes: int,
        depth: int,
        *,
        include_tau: bool = True,
        include_quadratic: bool = True,
        tau_representation: str = "canonical",
        source_consistent: bool = False,
    ) -> None:
        super().__init__()
        self.include_tau = include_tau
        self.include_quadratic = include_quadratic
        self.tau_representation = tau_representation
        self.source_consistent = source_consistent
        tau_channels = 0 if not include_tau else (3 if tau_representation == "periodic" else 2)
        integrable_in = 2 + 1 + 1 + 2 + tau_channels
        residual_in = 2 + 1 + 1 + 5 + tau_channels
        self.integrable_core = FNOFeatures1d(integrable_in, width, modes, depth)
        self.integrable_head = nn.Conv1d(width, 2, 1)
        self.tangent_head = nn.Conv1d(width, 6, 1)
        if include_quadratic:
            self.residual_core = FNOFeatures1d(residual_in, width, modes, max(2, depth - 1))
            self.residual_head = nn.Conv1d(width, 2, 1)

    def forward(
        self, q0: torch.Tensor, parameters: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        integrable_input = operator_inputs(
            q0,
            parameters,
            z,
            t,
            include_tau=self.include_tau,
            include_defects=False,
            tau_representation=self.tau_representation,
        )
        hidden = self.integrable_core(integrable_input)
        q_h = q0 + z[:, None, None] * self.integrable_head(hidden)
        tangent_correction = self.tangent_head(hidden).reshape(
            q0.shape[0], 3, 2, q0.shape[-1]
        )
        if self.source_consistent:
            dt = float((t[1] - t[0]).detach().cpu())
            source = normalized_defect_sources(q0, dt)
            tangent = (
                z[:, None, None, None] * source
                + z[:, None, None, None] ** 2 * tangent_correction
            )
        else:
            tangent = z[:, None, None, None] * tangent_correction
        scales = torch.as_tensor(DEFECT_SCALES_TORCH, device=q0.device, dtype=q0.dtype)
        normalized_defect = parameters[:, 2:] / scales[None, :]
        linear_correction = torch.einsum("bk,bkcn->bcn", normalized_defect, tangent)
        prediction = q_h + linear_correction
        quadratic = torch.zeros_like(q_h)
        if self.include_quadratic:
            residual_input = operator_inputs(
                q0,
                parameters,
                z,
                t,
                include_tau=self.include_tau,
                include_defects=True,
                tau_representation=self.tau_representation,
            )
            quadratic_raw = self.residual_head(self.residual_core(residual_input))
            defect_squared = torch.sum(normalized_defect**2, dim=1, keepdim=True)
            gate = defect_squared / (1.0 + defect_squared)
            quadratic = z[:, None, None] * gate[:, :, None] * quadratic_raw
            prediction = prediction + quadratic
        return {
            "prediction": prediction,
            "integrable": q_h,
            "tangent": tangent,
            "quadratic": quadratic,
        }


class SolverAnchoredHirotaBridge(nn.Module):
    """Coarse integrable solver plus source-consistent learned defect map."""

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
    ) -> None:
        super().__init__()
        self.include_tau = include_tau
        self.include_quadratic = include_quadratic
        self.include_support_gate = include_support_gate
        self.anchor_steps = int(anchor_steps)
        tau_channels = 3 if include_tau else 0
        in_channels = 2 + 1 + 1 + 5 + tau_channels
        self.core = FNOFeatures1d(in_channels, width, modes, depth)
        self.tangent_head = nn.Conv1d(width, 6, 1)
        if include_quadratic:
            self.quadratic_head = nn.Sequential(
                nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 2, 1)
            )
        self.register_buffer("support_lower", torch.zeros(6))
        self.register_buffer("support_upper", torch.ones(6))
        self.register_buffer("support_ready", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def support_features(
        q0: torch.Tensor, parameters: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Low-order integrable-coordinate features for train-support gating."""

        q = torch.complex(q0[:, 0], q0[:, 1])
        intensity = torch.abs(q) ** 2
        mass_density = torch.mean(intensity, dim=-1).clamp_min(1e-12)
        peak = torch.amax(intensity, dim=-1).clamp_min(1e-12)
        weights = intensity / torch.sum(intensity, dim=-1, keepdim=True).clamp_min(1e-12)
        center = torch.sum(weights * t[None, :], dim=-1)
        centered = t[None, :] - center[:, None]
        variance = torch.sum(weights * centered**2, dim=-1).clamp_min(1e-12)
        kurtosis = (
            torch.sum(weights * centered**4, dim=-1) / variance.square()
        ).clamp_min(1e-12)
        dt = float((t[1] - t[0]).detach().cpu())
        k = 2.0 * math.pi * torch.fft.fftfreq(q.shape[-1], d=dt).to(q0.device)
        spectrum = torch.abs(torch.fft.fft(q, dim=-1)) ** 2
        bandwidth = torch.sqrt(
            torch.sum(spectrum * k[None, :] ** 2, dim=-1)
            / torch.sum(spectrum, dim=-1).clamp_min(1e-12)
        )
        return torch.stack(
            [
                parameters[:, 0],
                parameters[:, 1],
                torch.log1p(peak),
                torch.log1p(mass_density),
                torch.log1p(bandwidth),
                torch.log1p(kurtosis),
            ],
            dim=1,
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
        """Calibrate a robust axis-aligned support box from training trajectories."""

        features = self.support_features(q0, parameters, t)
        lower = torch.quantile(features, quantile, dim=0)
        upper = torch.quantile(features, 1.0 - quantile, dim=0)
        span = (upper - lower).clamp_min(1e-6)
        self.support_lower.copy_(lower - padding_fraction * span)
        self.support_upper.copy_(upper + padding_fraction * span)
        self.support_ready.fill_(True)

    def support_gate(
        self, q0: torch.Tensor, parameters: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        if not self.include_support_gate or not bool(self.support_ready):
            return torch.ones(q0.shape[0], device=q0.device, dtype=q0.dtype)
        features = self.support_features(q0, parameters, t)
        span = (self.support_upper - self.support_lower).clamp_min(1e-6)
        softness = 0.10
        below = torch.relu(self.support_lower[None, :] - features)
        above = torch.relu(features - self.support_upper[None, :])
        distance_squared = torch.sum(((below + above) / (softness * span)) ** 2, dim=1)
        return torch.exp(-distance_squared.clamp_max(50.0)).to(q0.dtype)

    def forward(
        self,
        q0: torch.Tensor,
        parameters: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
        integrable_anchor: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # The anchor has no trainable parameters; disabling its graph avoids
        # retaining all internal spectral time steps during backpropagation.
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
            include_tau=self.include_tau,
            include_defects=True,
            tau_representation="periodic",
        )
        hidden = self.core(features)
        correction = self.tangent_head(hidden).reshape(
            q0.shape[0], 3, 2, q0.shape[-1]
        )
        dt = float((t[1] - t[0]).detach().cpu())
        source = normalized_defect_sources(q0, dt)
        tangent = (
            z[:, None, None, None] * source
            + z[:, None, None, None] ** 2 * correction
        )
        scales = torch.as_tensor(
            DEFECT_SCALES_TORCH, device=q0.device, dtype=q0.dtype
        )
        normalized_defect = parameters[:, 2:] / scales[None, :]
        raw_linear_correction = torch.einsum(
            "bk,bkcn->bcn", normalized_defect, tangent
        )
        support_gate = self.support_gate(q0, parameters, t)
        linear_correction = support_gate[:, None, None] * raw_linear_correction
        prediction = q_h + linear_correction
        quadratic = torch.zeros_like(q_h)
        if self.include_quadratic:
            defect_squared = torch.sum(normalized_defect**2, dim=1, keepdim=True)
            gate = defect_squared / (1.0 + defect_squared)
            quadratic = (
                z[:, None, None]
                * gate[:, :, None]
                * self.quadratic_head(hidden)
            )
            quadratic = support_gate[:, None, None] * quadratic
            prediction = prediction + quadratic
        return {
            "prediction": prediction,
            "integrable": q_h,
            "tangent": tangent,
            "quadratic": quadratic,
            "support_gate": support_gate,
        }


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
