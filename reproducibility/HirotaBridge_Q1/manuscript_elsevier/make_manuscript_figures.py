from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.pdf")
    fig.savefig(FIG / f"{stem}.png", dpi=400)
    plt.close(fig)


def endpoint_error() -> None:
    regimes = ["ID", "Defect", "Equation", "Family", "Compound", "Pulse"]
    x = np.arange(len(regimes))
    data = {
        "Proposed": [0.055800, 0.182840, 0.072876, 0.068675, 0.203769, 0.193625],
        "Integrable anchor": [0.065450, 0.218244, 0.073928, 0.071520, 0.202160, 0.193128],
        "Centered sensitivity": [0.008843, 0.057750, 0.008863, 0.024793, 0.113737, 0.111109],
    }
    styles = {
        "Proposed": ("#0B6E99", "o", "-"),
        "Integrable anchor": ("#C44900", "s", "--"),
        "Centered sensitivity": ("#3A7D44", "^", "-."),
    }
    fig, ax = plt.subplots(figsize=(7.05, 2.45))
    for label, values in data.items():
        color, marker, line = styles[label]
        ax.plot(x, values, label=label, color=color, marker=marker, linestyle=line)
    ax.set_xticks(x, regimes)
    ax.set_ylabel(r"Endpoint relative $L^2$ error")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.24, linewidth=0.55)
    ax.legend(ncol=3, loc="upper left", frameon=False)
    ax.set_xlim(-0.15, len(regimes) - 0.85)
    save(fig, "endpoint_error_by_regime")


def runtime_scaling() -> None:
    batch = np.asarray([1, 16, 64])
    per_sample_ms = np.asarray([75.4, 5.13, 1.35])
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.plot(batch, per_sample_ms, color="#0B6E99", marker="o")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batch, ["1", "16", "64"])
    ax.set_xlabel("Inference batch size")
    ax.set_ylabel("Milliseconds per sample")
    ax.grid(True, which="both", alpha=0.25, linewidth=0.55)
    ax.annotate("75.4 ms", (1, 75.4), xytext=(6, -11), textcoords="offset points")
    ax.annotate("1.35 ms", (64, 1.35), xytext=(-30, 8), textcoords="offset points")
    save(fig, "runtime_batch_scaling")


def solver_audit() -> None:
    raw = ROOT.parent / "results" / "raw"
    step = pd.read_csv(raw / "solver_step_convergence.csv")
    grid = pd.read_csv(raw / "solver_grid_convergence.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45))
    axes[0].loglog(step["dz"], step["relative_l2"], color="#0B6E99", marker="o")
    axes[0].invert_xaxis()
    axes[0].set_xlabel(r"Propagation step $\Delta z$")
    axes[0].set_ylabel(r"Relative $L^2$ error")
    axes[0].set_title("Step refinement")
    axes[1].loglog(grid["n"], grid["relative_l2"], color="#3A7D44", marker="s")
    axes[1].set_xlabel("Temporal grid points")
    axes[1].set_title("Grid refinement")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.24, linewidth=0.55)
    save(fig, "solver_convergence_audit")


def defect_scaling() -> None:
    raw = ROOT.parent / "results" / "raw" / "defect_expansion.csv"
    data = pd.read_csv(raw)
    selected = data[
        (data["boundary_condition"] == "smooth_periodic")
        & (data["defect"] == "fourth_order_dispersion")
    ]
    summary = selected.groupby("lambda", as_index=False)[
        ["odd_first_order_response", "even_second_order_response"]
    ].median()
    lam = summary["lambda"].to_numpy()
    first = summary["odd_first_order_response"].to_numpy()
    second = summary["even_second_order_response"].to_numpy()
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.loglog(lam, first, color="#0B6E99", marker="o", label="odd response")
    ax.loglog(lam, second, color="#C44900", marker="s", label="even remainder")
    ax.loglog(lam, first[0] * lam / lam[0], color="#0B6E99", alpha=0.35, linestyle=":", label=r"$O(\lambda)$")
    ax.loglog(lam, second[0] * (lam / lam[0]) ** 2, color="#C44900", alpha=0.35, linestyle="--", label=r"$O(\lambda^2)$")
    ax.set_xlabel(r"Normalized defect amplitude $\lambda$")
    ax.set_ylabel("Median relative response")
    ax.grid(True, which="both", alpha=0.24, linewidth=0.55)
    ax.legend(frameon=False, ncol=2)
    save(fig, "defect_expansion_scaling")


if __name__ == "__main__":
    endpoint_error()
    runtime_scaling()
    solver_audit()
    defect_scaling()
    print("Generated manuscript figures in", FIG)
