"""Deterministic training and evaluation utilities."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .models import (
    coarse_integrable_anchor,
    DeepONet1d,
    DirectFNO,
    HirotaBridgeFNO,
    SolverAnchoredHirotaBridge,
    parameter_count,
)


class SnapshotDataset(Dataset):
    """Flatten snapshots while retaining trajectory-level source splits."""

    def __init__(self, path: str | Path, *, z_max: float | None = None) -> None:
        payload = np.load(path)
        self.t = payload["t"].astype(np.float32)
        self.z_grid = payload["z"].astype(np.float32)
        self.q_full = payload["q_full"]
        self.q_integrable = payload["q_integrable"]
        self.q_tangent = payload["q_tangent"] if "q_tangent" in payload.files else None
        self.parameters = payload["parameters"].astype(np.float32)
        self.pulse_codes = payload["pulse_codes"]
        target_indices = np.flatnonzero(self.z_grid > 0)
        if z_max is not None:
            target_indices = target_indices[self.z_grid[target_indices] <= z_max + 1e-7]
        self.indices = [
            (trajectory, int(snapshot))
            for trajectory in range(self.q_full.shape[0])
            for snapshot in target_indices
        ]

    def __len__(self) -> int:
        return len(self.indices)

    @staticmethod
    def _channels(values: np.ndarray) -> np.ndarray:
        return np.stack([values.real, values.imag], axis=0).astype(np.float32)

    def _make_item(self, trajectory: int, snapshot: int) -> dict[str, torch.Tensor]:
        item = {
            "q0": torch.from_numpy(self._channels(self.q_full[trajectory, 0])),
            "target": torch.from_numpy(self._channels(self.q_full[trajectory, snapshot])),
            "integrable_target": torch.from_numpy(
                self._channels(self.q_integrable[trajectory, snapshot])
            ),
            "parameters": torch.from_numpy(self.parameters[trajectory]),
            "z": torch.tensor(self.z_grid[snapshot], dtype=torch.float32),
            "trajectory": torch.tensor(trajectory, dtype=torch.int64),
            "pulse_code": torch.tensor(self.pulse_codes[trajectory], dtype=torch.int64),
        }
        if self.q_tangent is not None:
            tangent = self.q_tangent[trajectory, snapshot]
            item["tangent_target"] = torch.from_numpy(
                np.stack([tangent.real, tangent.imag], axis=1).astype(np.float32)
            )
        if hasattr(self, "anchor_cache") and snapshot in self.anchor_cache:
            item["integrable_anchor"] = torch.from_numpy(
                self.anchor_cache[snapshot][trajectory]
            )
        return item

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        trajectory, snapshot = self.indices[index]
        return self._make_item(trajectory, snapshot)


class TrajectorySnapshotDataset(SnapshotDataset):
    """Use one deterministic rotating snapshot per trajectory and epoch.

    The full trajectory set remains represented in every epoch, while the
    propagation snapshots are cycled without treating all correlated windows
    as separate optimization examples. Validation and evaluation continue to
    use every prespecified snapshot.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        z_max: float | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(path, z_max=z_max)
        self.seed = int(seed)
        self.epoch = 0
        self.target_indices = np.asarray(
            sorted({snapshot for _, snapshot in self.indices}), dtype=np.int64
        )
        self.n_trajectories = int(self.q_full.shape[0])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_trajectories

    def __getitem__(self, trajectory: int) -> dict[str, torch.Tensor]:
        offset = (self.seed + self.epoch + int(trajectory)) % len(self.target_indices)
        snapshot = int(self.target_indices[offset])
        return self._make_item(int(trajectory), snapshot)


def relative_field_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = torch.sum((prediction - target) ** 2, dim=(1, 2))
    denominator = torch.sum(target**2, dim=(1, 2)).clamp_min(1e-12)
    return torch.mean(numerator / denominator)


def mass_balance_mse(
    prediction: torch.Tensor,
    q0: torch.Tensor,
    parameters: torch.Tensor,
    z: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    predicted_mass = torch.sum(prediction[:, 0] ** 2 + prediction[:, 1] ** 2, dim=-1) * dt
    initial_mass = torch.sum(q0[:, 0] ** 2 + q0[:, 1] ** 2, dim=-1) * dt
    expected = initial_mass * torch.exp(-2.0 * parameters[:, 2] * z)
    return torch.mean(((predicted_mass - expected) / expected.clamp_min(1e-8)) ** 2)


def tangent_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    integrable_target: torch.Tensor,
) -> torch.Tensor:
    numerator = torch.sum((prediction - target) ** 2, dim=(1, 2, 3))
    denominator = torch.sum(integrable_target**2, dim=(1, 2)).clamp_min(1e-12)
    return torch.mean(numerator / denominator)


@torch.no_grad()
def attach_solver_anchor_cache(
    dataset: SnapshotDataset,
    model: SolverAnchoredHirotaBridge,
    t: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int,
) -> None:
    """Cache the fixed numerical anchor once per trajectory and snapshot."""

    snapshots = sorted({snapshot for _, snapshot in dataset.indices})
    q0_complex = dataset.q_full[:, 0]
    q0_all = np.stack([q0_complex.real, q0_complex.imag], axis=1).astype(np.float32)
    cache: dict[int, np.ndarray] = {}
    for snapshot in snapshots:
        chunks: list[np.ndarray] = []
        for left in range(0, q0_all.shape[0], batch_size):
            right = min(left + batch_size, q0_all.shape[0])
            q0 = torch.from_numpy(q0_all[left:right]).to(device)
            parameters = torch.from_numpy(dataset.parameters[left:right]).to(device)
            z = torch.full(
                (right - left,),
                float(dataset.z_grid[snapshot]),
                device=device,
                dtype=torch.float32,
            )
            anchor = coarse_integrable_anchor(
                q0, parameters, z, t, steps=model.anchor_steps
            )
            chunks.append(anchor.cpu().numpy())
        cache[snapshot] = np.concatenate(chunks, axis=0)
    dataset.anchor_cache = cache


def build_model(name: str, training_config: dict) -> nn.Module:
    kwargs = {
        "width": training_config["width"],
        "modes": training_config["modes"],
        "depth": training_config["depth"],
    }
    if name == "direct_fno":
        return DirectFNO(**kwargs, include_tau=False)
    if name == "tau_fno":
        return DirectFNO(**kwargs, include_tau=True)
    if name == "tau_fno_periodic":
        return DirectFNO(**kwargs, include_tau=True, tau_representation="periodic")
    if name in {"direct_fno_matched", "tau_fno_matched"}:
        matched = dict(kwargs)
        matched["width"] = int(round(kwargs["width"] * 1.32))
        return DirectFNO(**matched, include_tau=name.startswith("tau"))
    if name == "tau_fno_periodic_matched":
        matched = dict(kwargs)
        matched["width"] = int(round(kwargs["width"] * 1.32))
        return DirectFNO(
            **matched, include_tau=True, tau_representation="periodic"
        )
    if name == "deeponet":
        return DeepONet1d(
            width=kwargs["width"], sensors=int(training_config.get("deeponet_sensors", 64))
        )
    if name == "bridge_linear":
        return HirotaBridgeFNO(**kwargs, include_tau=True, include_quadratic=False)
    if name == "bridge_linear_no_tau":
        return HirotaBridgeFNO(**kwargs, include_tau=False, include_quadratic=False)
    if name == "bridge_linear_periodic":
        return HirotaBridgeFNO(
            **kwargs,
            include_tau=True,
            include_quadratic=False,
            tau_representation="periodic",
        )
    if name == "bridge_source_periodic":
        return HirotaBridgeFNO(
            **kwargs,
            include_tau=True,
            include_quadratic=False,
            tau_representation="periodic",
            source_consistent=True,
        )
    if name == "bridge_solver_source_periodic":
        return SolverAnchoredHirotaBridge(
            **kwargs,
            include_tau=True,
            include_quadratic=False,
            anchor_steps=int(training_config.get("anchor_steps", 64)),
        )
    if name == "bridge_solver_source_periodic_ungated":
        return SolverAnchoredHirotaBridge(
            **kwargs,
            include_tau=True,
            include_quadratic=False,
            include_support_gate=False,
            anchor_steps=int(training_config.get("anchor_steps", 64)),
        )
    if name == "bridge_solver_source_no_tau":
        return SolverAnchoredHirotaBridge(
            **kwargs,
            include_tau=False,
            include_quadratic=False,
            anchor_steps=int(training_config.get("anchor_steps", 64)),
        )
    if name == "bridge_solver_quadratic_periodic":
        return SolverAnchoredHirotaBridge(
            **kwargs,
            include_tau=True,
            include_quadratic=True,
            anchor_steps=int(training_config.get("anchor_steps", 64)),
        )
    if name == "bridge_no_tau":
        return HirotaBridgeFNO(**kwargs, include_tau=False, include_quadratic=True)
    if name == "hirota_bridge":
        return HirotaBridgeFNO(**kwargs, include_tau=True, include_quadratic=True)
    if name == "hirota_bridge_periodic":
        return HirotaBridgeFNO(
            **kwargs,
            include_tau=True,
            include_quadratic=True,
            tau_representation="periodic",
        )
    raise ValueError(f"Unknown model: {name}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class TrainingResult:
    model_name: str
    seed: int
    parameter_count: int
    best_validation_loss: float
    best_epoch: int
    training_seconds: float
    checkpoint: str


def _epoch(
    model: nn.Module,
    loader: DataLoader,
    t: torch.Tensor,
    device: torch.device,
    config: dict,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    dt = float((t[1] - t[0]).detach().cpu())
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            q0 = batch["q0"].to(device)
            target = batch["target"].to(device)
            integrable_target = batch["integrable_target"].to(device)
            parameters = batch["parameters"].to(device)
            z = batch["z"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if isinstance(model, SolverAnchoredHirotaBridge) and "integrable_anchor" in batch:
                output = model(
                    q0,
                    parameters,
                    z,
                    t,
                    integrable_anchor=batch["integrable_anchor"].to(device),
                )
            else:
                output = model(q0, parameters, z, t)
            loss = relative_field_mse(output["prediction"], target)
            if "tangent" in output:
                loss = loss + config["integrable_loss_weight"] * relative_field_mse(
                    output["integrable"], integrable_target
                )
                if "tangent_target" in batch and ("tangent_loss_weight" in config and config["tangent_loss_weight"] > 0):
                    loss = loss + config["tangent_loss_weight"] * tangent_mse(
                        output["tangent"], batch["tangent_target"].to(device), integrable_target
                    )
            loss = loss + config["mass_loss_weight"] * mass_balance_mse(
                output["prediction"], q0, parameters, z, dt
            )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += float(loss.detach()) * q0.shape[0]
            count += q0.shape[0]
    return total / max(count, 1)


def train_one(
    model_name: str,
    seed: int,
    data_dir: str | Path,
    output_dir: str | Path,
    config: dict,
    device: str | torch.device,
) -> TrainingResult:
    seed_everything(seed)
    device = torch.device(device)
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if "trajectory_snapshot_sampling" in config and config["trajectory_snapshot_sampling"]:
        train_data = TrajectorySnapshotDataset(
            data_dir / "train.npz", z_max=config["train_z_max"], seed=seed
        )
    else:
        train_data = SnapshotDataset(data_dir / "train.npz", z_max=config["train_z_max"])
    validation_data = SnapshotDataset(data_dir / "validation.npz", z_max=config["train_z_max"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=config["batch_size"], shuffle=False, num_workers=0
    )
    t = torch.from_numpy(train_data.t).to(device)
    model = build_model(model_name, config).to(device)
    if isinstance(model, SolverAnchoredHirotaBridge) and model.include_support_gate:
        q0_complex = train_data.q_full[:, 0]
        q0_calibration = torch.from_numpy(
            np.stack([q0_complex.real, q0_complex.imag], axis=1).astype(np.float32)
        ).to(device)
        parameters_calibration = torch.from_numpy(train_data.parameters).to(device)
        model.calibrate_support(q0_calibration, parameters_calibration, t)
    if isinstance(model, SolverAnchoredHirotaBridge):
        attach_solver_anchor_cache(
            train_data, model, t, device, batch_size=config["batch_size"]
        )
        attach_solver_anchor_cache(
            validation_data, model, t, device, batch_size=config["batch_size"]
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    best_loss = float("inf")
    best_epoch = -1
    checkpoint = output_dir / f"{model_name}_seed{seed}.pt"
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    epochs_without_improvement = 0
    for epoch in range(config["epochs"]):
        if isinstance(train_data, TrajectorySnapshotDataset):
            train_data.set_epoch(epoch)
        train_loss = _epoch(model, train_loader, t, device, config, optimizer)
        validation_loss = _epoch(model, validation_loader, t, device, config, None)
        scheduler.step()
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_name": model_name,
                    "seed": seed,
                    "training_config": config,
                    "t": train_data.t,
                },
                checkpoint,
            )
        else:
            epochs_without_improvement += 1
        if epoch % 10 == 0 or epoch == config["epochs"] - 1:
            print(
                f"{model_name} seed={seed} epoch={epoch:03d} "
                f"train={train_loss:.4e} val={validation_loss:.4e}"
            )
        patience = config.get("early_stopping_patience")
        minimum_epochs = int(config["minimum_epochs"]) if "minimum_epochs" in config else 0
        if (
            patience is not None
            and epoch + 1 >= minimum_epochs
            and epochs_without_improvement >= int(patience)
        ):
            print(
                f"{model_name} seed={seed} early_stop={epoch:03d} "
                f"best_epoch={best_epoch:03d}"
            )
            break
    elapsed = time.perf_counter() - started
    history_path = output_dir / f"{model_name}_seed{seed}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = TrainingResult(
        model_name=model_name,
        seed=seed,
        parameter_count=parameter_count(model),
        best_validation_loss=best_loss,
        best_epoch=best_epoch,
        training_seconds=elapsed,
        checkpoint=str(checkpoint),
    )
    (output_dir / f"{model_name}_seed{seed}_training.json").write_text(
        json.dumps(asdict(result), indent=2), encoding="utf-8"
    )
    return result
