from __future__ import annotations

import numpy as np

from hirotabridge.data import GenerationConfig, generate_split, solve_variable_batch
from hirotabridge.equations import HirotaParameters
from hirotabridge.solver import ETDRK4Solver, bright_soliton
from hirotabridge.training import TrajectorySnapshotDataset


def test_variable_batch_matches_single_solver() -> None:
    t = np.linspace(-20.0, 20.0, 256, endpoint=False)
    z = np.asarray([0.0, 0.1, 0.2])
    params = np.asarray([[0.5, 0.05, 0.01, 0.002, -0.0002]])
    q0 = bright_soliton(t, 0.0, eta=1.0, xi=0.2, alpha=0.5, beta=0.05)[None, :]
    batch = solve_variable_batch(q0, t, z, 0.005, params)
    single_params = HirotaParameters(
        alpha=0.5,
        beta=0.05,
        attenuation=0.01,
        raman=0.002,
        fourth_order_dispersion=-0.0002,
    )
    _, single, _ = ETDRK4Solver(t, 0.005, single_params).solve(q0[0], 0.2, save_every=20)
    assert np.max(np.abs(batch[0] - single)) < 2e-12


def test_variable_batch_accepts_float32_aligned_snapshots() -> None:
    """Reloaded dataset coordinates must retain integer-step semantics."""

    t = np.linspace(-10.0, 10.0, 64, endpoint=False)
    z = np.asarray([0.0, 0.2, 0.4], dtype=np.float32)
    params = np.asarray([[0.5, 0.05, 0.0, 0.0, 0.0]])
    q0 = np.exp(-0.5 * t**2)[None, :].astype(np.complex128)
    result = solve_variable_batch(q0, t, z.astype(np.float64), 0.005, params)
    assert result.shape == (1, 3, 64)
    assert np.isfinite(result).all()


def test_trajectory_snapshot_dataset_rotates_deterministically(tmp_path) -> None:
    path = tmp_path / "tiny.npz"
    generate_split(
        path,
        n_trajectories=3,
        seed=17,
        regime="id",
        families=("sech",),
        config=GenerationConfig(
            n_grid=32,
            t_min=-8.0,
            t_max=8.0,
            z_max=0.2,
            dz=0.02,
            n_snapshots=3,
            batch_size=3,
        ),
    )
    dataset = TrajectorySnapshotDataset(path, z_max=0.2, seed=5)
    first = [float(dataset[index]["z"]) for index in range(len(dataset))]
    dataset.set_epoch(1)
    second = [float(dataset[index]["z"]) for index in range(len(dataset))]
    replay = TrajectorySnapshotDataset(path, z_max=0.2, seed=5)
    replay.set_epoch(1)
    assert first != second
    assert second == [float(replay[index]["z"]) for index in range(len(replay))]
