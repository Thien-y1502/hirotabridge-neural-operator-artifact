"""Build all 6 Okabe-Ito vector figures for 11_J14_HirotaBridge in figures_studio/."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

BASE = Path(r"<LOCAL_WORKSPACE_REDACTED>")
STUDIO = BASE / "figures_studio"

REQ_TXT = "matplotlib==3.11.2\nnumpy==2.2.6\npandas==3.1.0\npillow==12.3.0\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FIG1_SCRIPT = r'''"""Generate Figure 1: Hero Wave-to-Operator Architecture & Validity-Boundary Schematic."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"


def build_data() -> pd.DataFrame:
    d = np.load(T4 / "figure_data" / "surface_ID.npz")
    t = d["t"]
    z = d["z"]
    ref = np.abs(d["reference"]) ** 2
    rows = []
    for zi, zv in enumerate(z):
        for ti, tv in enumerate(t):
            rows.append({"z": float(zv), "t": float(tv), "intensity_ref": float(ref[zi, ti])})
    df = pd.DataFrame(rows)
    df.to_csv(DIR / "plot_data.csv", index=False)
    return df


def box(ax, x, y, w, h, text, fc, ec="#333333", lw=1.1, ls="-", fontsize=7.6):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(p)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center",
            fontsize=fontsize, color="#111111", zorder=4, linespacing=1.22)


def arrow(ax, x0, y0, x1, y1, color="#333333", ls="-", lw=1.25):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=color, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(arr)


def main() -> None:
    df = build_data()
    piv = df.pivot(index="z", columns="t", values="intensity_ref")
    t_vals = piv.columns.to_numpy()
    z_vals = piv.index.to_numpy()
    I_mat = piv.to_numpy()

    fig = plt.figure(figsize=(12.8, 5.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.90, 1.65], wspace=0.16)

    # Panel (a): Physical Wave Propagation Manifold & Horizon Boundary
    ax0 = fig.add_subplot(gs[0, 0])
    im = ax0.imshow(
        I_mat,
        extent=[t_vals.min(), t_vals.max(), z_vals.min(), z_vals.max()],
        origin="lower",
        aspect="auto",
        cmap="cividis",
    )
    ax0.axhline(1.0, color="#FFFFFF", linestyle="--", linewidth=1.6)
    ax0.text(-9.3, 0.45, "Training horizon\n(0 <= z <= 1.0)", color="#FFFFFF",
             fontsize=7.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.28", fc="#000000", alpha=0.55, ec="none"))
    ax0.text(-9.3, 1.50, "Extrapolation regime\n(1.0 < z <= 2.0)", color="#FFFFFF",
             fontsize=7.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.28", fc="#D55E00", alpha=0.80, ec="none"))
    ax0.set_xlim(-10.0, 10.0)
    ax0.set_xlabel("Retarded time t (dimensionless)", fontsize=9.0)
    ax0.set_ylabel("Propagation distance z", fontsize=9.0)
    ax0.set_title("(a) Soliton Propagation Manifold & Horizon Split", fontsize=9.6, pad=8)
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    cbar.set_label("|q(z, t)|^2", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    # Panel (b): Solver-Anchored Operator & Two-Axis Gate Flow
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.axis("off")
    ax1.set_title("(b) Solver-Anchored Operator Architecture & Support Boundary", fontsize=9.6, pad=8)

    c_in = "#DCEEF8"     # Sky-blue tint
    c_anc = "#D9F0E6"    # Green tint
    c_fno = "#FCE8CC"    # Orange tint
    c_gate = "#F3E1EE"   # Purple tint
    c_out = "#FADBD2"    # Vermilion tint
    c_train = "#EAEAEA"  # Neutral gray (training only)

    # Column 1: Inputs
    box(ax1, 0.015, 0.63, 0.165, 0.24, "Initial envelope\nq_0(t) & query\n(alpha, beta, z)", c_in, "#0072B2")
    box(ax1, 0.015, 0.28, 0.165, 0.22, "Defect coordinates\neps_k = delta_k / c_k\n(a, r, d_4)", c_in, "#0072B2")

    # Top track: Audited Integrable Anchor
    box(ax1, 0.23, 0.72, 0.26, 0.21, "Audited Integrable Anchor\nPhi_z^[m](q_0; alpha, beta)\nStrang-RK4 (m_N steps)", c_anc, "#009E73", lw=1.3)

    # Middle track: Tau + FNO + Source-consistent branches
    box(ax1, 0.23, 0.44, 0.17, 0.20, "Periodic tau\ndescriptor\n(mu, sigma, sigma_t)", c_fno, "#E69F00")
    box(ax1, 0.44, 0.44, 0.20, 0.20, "Fourier response\n4 blocks, 28 modes\nwidth 40", c_fno, "#E69F00")
    box(ax1, 0.68, 0.44, 0.295, 0.20, "Source-consistent branch\nrho_k = z c_k P_k(q_0)\n+ z^2 C_{theta,k}", c_fno, "#E69F00")

    # Bottom track: Support Gate & Training-only boundary (well separated!)
    box(ax1, 0.23, 0.06, 0.32, 0.26, "Base-State Support Gate\ngamma_base(x) = exp(-min(d_sup^2, 50))\nCompound OOD: 0.504 -> 0.343\nPure Defect OOD: gamma_base ~ 1", c_gate, "#CC79A7", fontsize=7.0)
    box(ax1, 0.59, 0.06, 0.385, 0.22, "Training-Only Targets (deploy-blocked):\nCentered tangents eta_k^[h] (h=0.05)\nLoss: L_q + 0.2 L_eta + 0.02 L_M\n(No endpoint gain from L_eta in ablation)", c_train, "#555555", ls="--", fontsize=7.0)

    # Output box
    box(ax1, 0.72, 0.72, 0.255, 0.21, "Final Prediction\nq_hat = Phi_z^[m](q_0)\n+ gamma * sum_k eps_k rho_k", c_out, "#D55E00", lw=1.3)

    # Arrows (clean non-overlapping routing)
    arrow(ax1, 0.188, 0.81, 0.222, 0.82, "#009E73")
    arrow(ax1, 0.498, 0.825, 0.712, 0.825, "#009E73")
    arrow(ax1, 0.188, 0.71, 0.222, 0.56, "#E69F00")
    arrow(ax1, 0.188, 0.39, 0.432, 0.49, "#0072B2")
    arrow(ax1, 0.408, 0.54, 0.432, 0.54, "#E69F00")
    arrow(ax1, 0.648, 0.54, 0.672, 0.54, "#E69F00")
    arrow(ax1, 0.84, 0.648, 0.84, 0.712, "#D55E00")
    arrow(ax1, 0.10, 0.622, 0.222, 0.22, "#CC79A7")
    arrow(ax1, 0.558, 0.25, 0.75, 0.712, "#CC79A7")
    arrow(ax1, 0.62, 0.288, 0.56, 0.432, "#555555", ls="--")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.11)
    fig.savefig(DIR / "fig1.pdf", bbox_inches="tight")
    fig.savefig(DIR / "fig1.svg", bbox_inches="tight")
    fig.savefig(DIR / "fig1.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


FIG2_SCRIPT = r'''"""Generate Figure 2: Numerical Solver Convergence & Semidiscrete Defect-Expansion Scaling."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
RAW = ROOT / "reproducibility" / "HirotaBridge_Q1" / "results" / "raw"


def build_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    step = pd.read_csv(RAW / "solver_step_convergence.csv")
    grid = pd.read_csv(RAW / "solver_grid_convergence.csv")
    defect = pd.read_csv(RAW / "defect_expansion.csv")
    def_sum = defect.groupby(["boundary_condition", "defect", "lambda"], as_index=False).agg(
        odd_mean=("odd_first_order_response", "mean"),
        even_mean=("even_second_order_response", "mean"),
    )
    step_out = step.assign(panel="step_convergence")
    grid_out = grid.assign(panel="grid_convergence")
    def_out = def_sum.assign(panel="defect_expansion")
    combined = pd.concat([step_out, grid_out, def_out], ignore_index=True)
    combined.to_csv(DIR / "plot_data.csv", index=False)
    return step, grid, def_sum


def format_log_ticks(ax, ticks, labels):
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def main() -> None:
    step, grid, def_sum = build_data()
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))

    # Panel (a): Step convergence
    ax = axes[0, 0]
    ax.loglog(step["dz"], step["relative_l2"], "o-", color="#0072B2", lw=1.8, ms=6, label="ETDRK4 (N = 2048)")
    ref = step["relative_l2"].iloc[0] * (step["dz"] / step["dz"].iloc[0]) ** 4
    ax.loglog(step["dz"], ref, "--", color="#D55E00", lw=1.5, label="Fourth-order slope (4.00)")
    format_log_ticks(ax, [0.0025, 0.005, 0.01, 0.02, 0.04], ["0.0025", "0.005", "0.01", "0.02", "0.04"])
    ax.set_xlabel("Propagation step dz", fontsize=9)
    ax.set_ylabel("Relative complex-field L2 error", fontsize=9)
    ax.set_title("(a) Reference Step Convergence (slope = 3.99)", fontsize=9.8)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")

    # Panel (b): Grid convergence
    ax = axes[0, 1]
    ax.semilogy(grid["n"], grid["relative_l2"], "s-", color="#009E73", lw=1.8, ms=6, label="ETDRK4 (dz = 0.005)")
    ax.axvline(256, color="#333333", ls=":", lw=1.3, label="Production grid N = 256")
    ax.set_xscale("log", base=2)
    format_log_ticks(ax, [128, 256, 512, 1024, 2048], ["128", "256", "512", "1024", "2048"])
    ax.set_xlabel("Temporal Fourier points N", fontsize=9)
    ax.set_ylabel("Relative complex-field L2 error", fontsize=9)
    ax.set_title("(b) Spectral Grid Resolution Check", fontsize=9.8)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel (c) & (d): Defect expansion scaling
    styles = {
        ("smooth_periodic", "raman"): ("#0072B2", "o-", "Raman, tapered (1.00 / 2.00)"),
        ("smooth_periodic", "fourth_order_dispersion"): ("#009E73", "s-", "q_tttt, tapered (1.00 / 1.97)"),
        ("untapered_negative_control", "raman"): ("#E69F00", "^--", "Raman, untapered (1.00 / 2.00)"),
        ("untapered_negative_control", "fourth_order_dispersion"): ("#D55E00", "D:", "q_tttt, untapered ctrl (1.00 / 0.59)"),
    }
    for (bc, dfname), grp in def_sum.groupby(["boundary_condition", "defect"]):
        col, fmt, lab = styles[(bc, dfname)]
        axes[1, 0].loglog(grp["lambda"], grp["odd_mean"], fmt, color=col, lw=1.6, ms=5.5, label=lab)
        axes[1, 1].loglog(grp["lambda"], grp["even_mean"], fmt, color=col, lw=1.6, ms=5.5, label=lab)

    lam_ref = np.array([0.025, 0.40])
    axes[1, 0].loglog(lam_ref, 0.14 * lam_ref, "--", color="#444444", lw=1.1, label="Slope 1 reference")
    axes[1, 1].loglog(lam_ref, 0.06 * lam_ref ** 2, "--", color="#444444", lw=1.1, label="Slope 2 reference")

    axes[1, 0].set_title("(c) Odd First-Order Response Scaling", fontsize=9.8)
    axes[1, 1].set_title("(d) Even Quadratic Remainder Scaling", fontsize=9.8)
    axes[1, 0].set_ylim(6e-5, 1.2e-1)
    axes[1, 1].set_ylim(8e-8, 8e-2)
    for ax in (axes[1, 0], axes[1, 1]):
        format_log_ticks(ax, [0.025, 0.05, 0.1, 0.2, 0.4], ["0.025", "0.05", "0.10", "0.20", "0.40"])
        ax.set_xlabel("Normalized defect amplitude lambda", fontsize=9)
        ax.set_ylabel("Relative complex-field L2", fontsize=9)
        ax.grid(alpha=0.25, which="both")
    axes[1, 0].legend(frameon=False, fontsize=7.4, loc="lower right")
    axes[1, 1].legend(frameon=False, fontsize=7.4, loc="upper left")

    fig.tight_layout(pad=1.5)
    fig.savefig(DIR / "fig2.pdf", bbox_inches="tight")
    fig.savefig(DIR / "fig2.svg", bbox_inches="tight")
    fig.savefig(DIR / "fig2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


FIG3_SCRIPT = r'''"""Generate Figure 3: Six-Regime Endpoint Errors & Paired Hierarchical Bootstrap Effects."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"


def build_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    ep = pd.read_csv(T4 / "statistics" / "endpoint_summary.csv")
    pe = pd.read_csv(T4 / "statistics" / "paired_effects.csv")
    ep_out = ep.assign(table="endpoint_summary")
    pe_out = pe.assign(table="paired_effects")
    pd.concat([ep_out, pe_out], ignore_index=True).to_csv(DIR / "plot_data.csv", index=False)
    return ep, pe


def main() -> None:
    ep, pe = build_data()
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    methods = [
        ("CenteredSensitivity", "Centered sensitivity (7 solves)", "#009E73", "D"),
        ("IntegrableAnchor", "Integrable anchor", "#E69F00", "^"),
        ("HirotaBridge", "HirotaBridge", "#0072B2", "o"),
        ("ResidualFNO", "Residual-FNO", "#D55E00", "s"),
        ("FNO", "FNO", "#56B4E9", "v"),
        ("DerivativeFNO", "Derivative-informed FNO", "#CC79A7", "P"),
        ("DeepONet", "DeepONet", "#333333", "X"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.7), gridspec_kw={"width_ratios": [1.05, 1.18]})

    # Panel (a): Endpoint error across 6 regimes (log scale)
    ax = axes[0]
    x_base = np.arange(len(regimes))
    offsets = np.linspace(-0.28, 0.28, len(methods))
    for off, (mkey, mlab, col, mk) in zip(offsets, methods):
        sub = ep[ep["method"] == mkey].set_index("regime").loc[regimes]
        y = sub["mean"].to_numpy()
        yerr = np.vstack([y - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - y])
        ax.errorbar(
            x_base + off, y, yerr=yerr, fmt=mk, color=col, ecolor=col,
            elinewidth=1.3, capsize=2.5, markersize=5.5, label=mlab
        )
    ax.set_yscale("log")
    ax.set_ylim(0.009, 5.5)
    ax.set_xticks(x_base)
    ax.set_xticklabels(regimes, fontsize=8.5, rotation=15)
    ax.set_ylabel("Endpoint relative complex-field L2 error (z = 2)", fontsize=9)
    ax.set_title("(a) Regime Endpoint Error (Mean & 95% Bootstrap CI)", fontsize=9.8)
    ax.grid(alpha=0.25, which="both", axis="y")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left", ncol=2)

    # Panel (b): Paired differences (HirotaBridge - Comparator)
    ax2 = axes[1]
    comps = [
        ("CenteredSensitivity", "vs Centered sensitivity", "#009E73", "D"),
        ("IntegrableAnchor", "vs Integrable anchor", "#E69F00", "^"),
        ("ResidualFNO", "vs Residual-FNO", "#D55E00", "s"),
        ("FNO", "vs FNO", "#56B4E9", "v"),
        ("DerivativeFNO", "vs Derivative-informed FNO", "#CC79A7", "P"),
    ]
    pe_main = pe[pe["comparison_group"] == "main"]
    y_pos = np.arange(len(regimes))[::-1]
    c_offs = np.linspace(0.24, -0.24, len(comps))
    for off, (ckey, clab, col, mk) in zip(c_offs, comps):
        sub = pe_main[pe_main["comparator"] == ckey].set_index("regime").loc[regimes]
        diff = sub["difference_HB_minus_comparator"].to_numpy()
        xerr = np.vstack([diff - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - diff])
        ax2.errorbar(
            diff, y_pos + off, xerr=xerr, fmt=mk, color=col, ecolor=col,
            elinewidth=1.4, capsize=2.5, markersize=5.5, label=clab
        )
    ax2.axvline(0.0, color="#111111", linestyle="--", linewidth=1.2)
    ax2.set_xscale("symlog", linthresh=0.12)
    ax2.set_xlim(-1.35, 0.72)
    ax2.set_ylim(-0.55, 6.25)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(regimes, fontsize=8.8)
    ax2.set_xlabel("Paired difference: HirotaBridge minus Comparator (< 0 favors HB)", fontsize=8.8)
    ax2.set_title("(b) Paired Hierarchical Bootstrap Contrasts (95% CI)", fontsize=9.8)
    ax2.annotate(
        "Defect OOD reversal:\nHB - ResFNO = +0.0523\n[0.0108, 0.0928]",
        xy=(0.0523, 1.0), xytext=(0.18, 2.05),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.1),
        fontsize=7.4, color="#D55E00",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec="#D55E00", lw=0.8)
    )
    ax2.grid(alpha=0.25, axis="x")
    ax2.legend(frameon=False, fontsize=7.4, loc="upper left", ncol=2)

    fig.tight_layout(pad=1.4)
    fig.savefig(DIR / "fig3.pdf", bbox_inches="tight")
    fig.savefig(DIR / "fig3.svg", bbox_inches="tight")
    fig.savefig(DIR / "fig3.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


FIG4_SCRIPT = r'''"""Generate Figure 4: ID and Defect-OOD Wave Intensity & Absolute Error Maps."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"


def build_data() -> tuple[dict, dict]:
    id_npz = np.load(T4 / "figure_data" / "surface_ID.npz")
    df_npz = np.load(T4 / "figure_data" / "surface_DEFECT.npz")
    rows = []
    for reg, d in [("ID", id_npz), ("DEFECT", df_npz)]:
        ref = d["reference"]
        for m in ["FNO", "ResidualFNO", "HirotaBridge"]:
            err = np.abs(d[m] - ref)
            rows.append({
                "regime": reg,
                "trajectory_id": int(d["trajectory_id"]),
                "method": m,
                "mean_abs_err": float(err.mean()),
                "endpoint_rel_l2": float(np.linalg.norm(d[m][-1] - ref[-1]) / np.linalg.norm(ref[-1])),
            })
    pd.DataFrame(rows).to_csv(DIR / "plot_data.csv", index=False)
    return dict(id_npz), dict(df_npz)


def main() -> None:
    id_d, df_d = build_data()
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.2), sharex=True, sharey=True)
    datasets = [("ID (traj #{})".format(int(id_d["trajectory_id"])), id_d),
                ("Defect OOD (traj #{})".format(int(df_d["trajectory_id"])), df_d)]

    for r_idx, (r_label, d) in enumerate(datasets):
        t = d["t"]
        z = d["z"]
        ext = [t.min(), t.max(), z.min(), z.max()]
        ref_int = np.abs(d["reference"]) ** 2
        err_hb = np.abs(d["HirotaBridge"] - d["reference"])
        err_rf = np.abs(d["ResidualFNO"] - d["reference"])
        err_fn = np.abs(d["FNO"] - d["reference"])
        vmax_err = max(float(err_hb.max()), float(err_rf.max()), float(err_fn.max()))

        im0 = axes[r_idx, 0].imshow(ref_int, extent=ext, origin="lower", aspect="auto", cmap="cividis")
        axes[r_idx, 0].set_title(f"{r_label}: Reference |q|^2", fontsize=9.0)
        axes[r_idx, 0].axhline(1.0, color="#FFFFFF", ls="--", lw=1.2)
        c0 = fig.colorbar(im0, ax=axes[r_idx, 0], fraction=0.046, pad=0.03)
        c0.ax.tick_params(labelsize=7.5)

        panels = [
            (1, err_hb, "HirotaBridge |error|", "HirotaBridge"),
            (2, err_rf, "Residual-FNO |error|", "ResidualFNO"),
            (3, err_fn, "FNO |error|", "FNO"),
        ]
        for c_idx, mat, title, key in panels:
            im = axes[r_idx, c_idx].imshow(
                mat, extent=ext, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=vmax_err
            )
            axes[r_idx, c_idx].axhline(1.0, color="#FFFFFF", ls="--", lw=1.2)
            ep_l2 = float(np.linalg.norm(d[key][-1] - d["reference"][-1]) / np.linalg.norm(d["reference"][-1]))
            axes[r_idx, c_idx].set_title(f"{title}\n(z=2 L2 = {ep_l2:.3f})", fontsize=8.8)
            if c_idx == 3:
                c1 = fig.colorbar(im, ax=axes[r_idx, 3], fraction=0.046, pad=0.03)
                c1.set_label("|q_hat - q|", fontsize=8)
                c1.ax.tick_params(labelsize=7.5)

    for ax in axes[:, 0]:
        ax.set_ylabel("Propagation distance z", fontsize=9)
    for ax in axes[1, :]:
        ax.set_xlabel("Retarded time t", fontsize=9)
    axes[0, 0].set_xlim(-10.0, 10.0)

    fig.tight_layout(pad=1.0)
    fig.savefig(DIR / "fig4.pdf", bbox_inches="tight")
    fig.savefig(DIR / "fig4.svg", bbox_inches="tight")
    fig.savefig(DIR / "fig4.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


FIG5_SCRIPT = r'''"""Generate Figure 5: Mechanism Ablations & Secondary Diagnostic Profile."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"
EXP = ROOT / "experiments" / "results"


def build_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    ab = pd.read_csv(T4 / "figure_data" / "ablation_effects.csv")
    sec = pd.read_csv(EXP / "secondary_diagnostics_summary.csv")
    ab_out = ab.assign(panel="ablation")
    sec_out = sec.assign(panel="secondary")
    pd.concat([ab_out, sec_out], ignore_index=True).to_csv(DIR / "plot_data.csv", index=False)
    return ab, sec


def main() -> None:
    ab, sec = build_data()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Paired ablation contrasts
    ax = axes[0]
    comps = [
        ("HB_NoGate", "No Support Gate"),
        ("HB_NoSourceJet", "No Source Jet"),
        ("HB_NoTau", "No Periodic Tau"),
        ("HB_NoTangent", "No Tangent Loss"),
    ]
    regs = [("ID", "#0072B2", "o", 0.20), ("DEFECT", "#D55E00", "s", 0.0), ("COMPOUND", "#009E73", "D", -0.20)]
    y_base = np.arange(len(comps))[::-1]
    for rname, col, mk, off in regs:
        sub = ab[ab["regime"] == rname].set_index("comparator").loc[[c[0] for c in comps]]
        diff = sub["difference_HB_minus_comparator"].to_numpy()
        xerr = np.vstack([diff - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - diff])
        ax.errorbar(
            diff, y_base + off, xerr=xerr, fmt=mk, color=col, ecolor=col,
            elinewidth=1.5, capsize=3, markersize=6, label=rname
        )
    ax.axvline(0.0, color="#111111", ls="--", lw=1.2)
    ax.set_yticks(y_base)
    ax.set_yticklabels([c[1] for c in comps], fontsize=8.8)
    ax.set_xlabel("Paired difference: Full HB minus Ablated (< 0 favors full HB)", fontsize=8.8)
    ax.set_title("(a) Mechanism Ablations (3-Seed Matched Contrasts)", fontsize=9.8)
    ax.annotate(
        "Compound OOD rescue:\n-0.1607 [-0.1966, -0.1332]",
        xy=(-0.1607, 2.80), xytext=(-0.195, 1.95),
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.1),
        fontsize=7.6, color="#009E73",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF9F4", ec="#009E73", lw=0.8)
    )
    ax.grid(alpha=0.25, axis="x")
    ax.legend(frameon=False, fontsize=8.2, loc="lower left")

    # Panel (b): Secondary diagnostics across key methods in ID and DEFECT
    ax2 = axes[1]
    metrics = [
        ("endpoint_relative_complex_L2_z2", "Complex L2"),
        ("endpoint_intensity_relative_L2", "Intensity L2"),
        ("endpoint_spectral_magnitude_relative_L2", "Spectrum L2"),
        ("endpoint_mass_balance_relative_error", "Mass Balance"),
        ("endpoint_relative_Linf", "L_inf"),
    ]
    m_list = [
        ("CenteredSensitivity", "Centered sens.", "#009E73", "D"),
        ("IntegrableAnchor", "Integrable anchor", "#E69F00", "^"),
        ("ResidualFNO", "Residual-FNO", "#D55E00", "s"),
        ("HirotaBridge", "HirotaBridge", "#0072B2", "o"),
    ]
    x_pos = np.arange(len(metrics))
    for mkey, mlab, col, mk in m_list:
        sub_def = sec[(sec["method"] == mkey) & (sec["regime"] == "DEFECT")].iloc[0]
        sub_id = sec[(sec["method"] == mkey) & (sec["regime"] == "ID")].iloc[0]
        y_def = [sub_def[k] for k, _ in metrics]
        y_id = [sub_id[k] for k, _ in metrics]
        ax2.plot(x_pos, y_def, linestyle="-", marker=mk, color=col, lw=1.6, ms=6, label=f"{mlab} (Defect)")
        ax2.plot(x_pos, y_id, linestyle="--", marker=mk, mfc="white", color=col, lw=1.2, ms=5.5, label=f"{mlab} (ID)")
    ax2.set_ylim(0.0, 0.48)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([m[1] for m in metrics], fontsize=8.5, rotation=12)
    ax2.set_ylabel("Mean normalized error at z = 2", fontsize=9)
    ax2.set_title("(b) Multi-Diagnostic Error Decomposition (ID vs Defect OOD)", fontsize=9.8)
    ax2.grid(alpha=0.25, axis="y")
    ax2.legend(frameon=False, fontsize=7.2, ncol=2, loc="upper left")

    fig.tight_layout(pad=1.4)
    fig.savefig(DIR / "fig5.pdf", bbox_inches="tight")
    fig.savefig(DIR / "fig5.svg", bbox_inches="tight")
    fig.savefig(DIR / "fig5.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


FIG6_SCRIPT = r'''"""Generate Figure 6: Batch-1 Accuracy-Cost Pareto Frontier & Batch Amortization."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "DejaVu Sans"

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"


def build_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rt = pd.read_csv(T4 / "cost" / "online_runtime.csv")
    ep = pd.read_csv(T4 / "statistics" / "endpoint_summary.csv")
    id_df = ep[ep["regime"] == "ID"][["method", "mean"]].rename(columns={"mean": "id_l2"})
    ood_df = ep[ep["regime"] != "ID"].groupby("method", as_index=False)["mean"].mean().rename(columns={"mean": "mean_ood_l2"})
    merged = rt.merge(id_df, on="method", how="left").merge(ood_df, on="method", how="left")
    merged.to_csv(DIR / "plot_data.csv", index=False)
    return rt, merged


def main() -> None:
    rt, merged = build_data()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9))

    # Panel (a): Batch-1 Pareto frontier (Mean OOD L2 vs T4 ms/traj)
    ax = axes[0]
    b1 = merged[merged["batch_size"] == 1].copy()
    styles = {
        "CenteredSensitivity": ("Centered sensitivity (7 solves)", "#009E73", "D", (-115, 42)),
        "IntegrableAnchor": ("Integrable anchor", "#E69F00", "^", (-128, -28)),
        "ResidualFNO": ("Residual-FNO", "#D55E00", "s", (-112, 22)),
        "HirotaBridge": ("HirotaBridge", "#0072B2", "o", (12, -20)),
        "FNO": ("FNO", "#56B4E9", "v", (10, -24)),
        "DerivativeFNO": ("Derivative-FNO", "#CC79A7", "P", (10, 12)),
        "DeepONet": ("DeepONet", "#333333", "X", (10, -6)),
    }
    for _, row in b1.iterrows():
        m = row["method"]
        lab, col, mk, (dx, dy) = styles[m]
        ax.scatter(row["ms_per_trajectory_all_saved_z"], row["mean_ood_l2"], color=col, marker=mk, s=70, zorder=4)
        arrow_kw = dict(arrowstyle="-", color=col, lw=0.8) if m in {"CenteredSensitivity", "ResidualFNO", "IntegrableAnchor", "HirotaBridge"} else None
        ax.annotate(
            f"{lab}\n({row['ms_per_trajectory_all_saved_z']:.1f} ms, {row['mean_ood_l2']:.3f})",
            xy=(row["ms_per_trajectory_all_saved_z"], row["mean_ood_l2"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color=col, arrowprops=arrow_kw
        )
    ax.set_xscale("log")
    ax.set_xlim(5.0, 14000.0)
    ax.set_ylim(0.0, 1.45)
    ax.set_xlabel("T4 Batch-1 time per trajectory over 11 saved distances (ms)", fontsize=8.8)
    ax.set_ylabel("Mean OOD endpoint relative L2 error (5 OOD regimes)", fontsize=8.8)
    ax.set_title("(a) Batch-1 Accuracy-Cost Operating Points", fontsize=9.8)
    ax.grid(alpha=0.25, which="both")

    # Panel (b): Batch-size amortization
    ax2 = axes[1]
    batched_methods = [
        ("HirotaBridge", "HirotaBridge (anchor + branch)", "#0072B2", "o-"),
        ("ResidualFNO", "Residual-FNO (anchor + residual)", "#D55E00", "s--"),
        ("FNO", "FNO (full-map)", "#56B4E9", "v-."),
        ("DerivativeFNO", "Derivative-FNO (full-map)", "#CC79A7", "P-."),
        ("DeepONet", "DeepONet (full-map)", "#333333", "X:"),
    ]
    for mkey, lab, col, fmt in batched_methods:
        sub = rt[rt["method"] == mkey].sort_values("batch_size")
        ax2.loglog(sub["batch_size"], sub["ms_per_trajectory_all_saved_z"], fmt, color=col, lw=1.7, ms=6, label=lab)
    cs_ms = float(rt[rt["method"] == "CenteredSensitivity"]["ms_per_trajectory_all_saved_z"].iloc[0])
    anc_ms = float(rt[rt["method"] == "IntegrableAnchor"]["ms_per_trajectory_all_saved_z"].iloc[0])
    ax2.axhline(cs_ms, color="#009E73", ls="--", lw=1.4, label=f"Centered sensitivity (b=1: {cs_ms:.0f} ms)")
    ax2.axhline(anc_ms, color="#E69F00", ls=":", lw=1.4, label=f"Integrable anchor (b=1: {anc_ms:.0f} ms)")
    ax2.set_xticks([1, 16, 64])
    ax2.set_xticklabels(["1", "16", "64"], fontsize=8.5)
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_ylim(0.008, 14000.0)
    ax2.set_xlabel("Inference batch size", fontsize=8.8)
    ax2.set_ylabel("Measured T4 time per trajectory (ms)", fontsize=8.8)
    ax2.set_title("(b) Batch Amortization Scaling on T4 GPU", fontsize=9.8)
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(frameon=False, fontsize=7.3, loc="lower left")

    fig.tight_layout(pad=1.4)
    fig.savefig(DIR / "fig6.pdf", bbox_inches="tight")
    fig.savefig(DIR / "fig6.svg", bbox_inches="tight")
    fig.savefig(DIR / "fig6.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
'''


SPECS = [
    (
        "fig1",
        "Solver-anchored HirotaBridge soliton propagation manifold and two-layer operator architecture",
        "RQ0 (Architecture, Information Boundary & Support Contraction)",
        FIG1_SCRIPT,
        "Soliton propagation manifold and solver-anchored operator architecture. Panel (a) displays the intensity evolution |q(z,t)|^2 for a representative in-distribution trajectory across retarded time t and propagation distance z, separating the training horizon (z <= 1.0) from the extrapolation evaluation window (1.0 < z <= 2.0). Panel (b) maps the deployment-time information boundary: the audited Strang-RK4 integrable anchor advances the zero-defect flow independently while the four-block Fourier branch uses normalized defects and periodic tau descriptors to form source-consistent directional responses, modulated by the training-calibrated support gate gamma_base(x); centered tangents are restricted strictly to training.",
        "T4_v1_RESULTS/figure_data/surface_ID.npz (trajectory_id=80)"
    ),
    (
        "fig2",
        "Reference ETDRK4 convergence and semidiscrete first- and second-order defect expansion scaling",
        "RQ0 (Numerical Foundation & Theorem thm:defect-expansion Verification)",
        FIG2_SCRIPT,
        "Numerical solver convergence and semidiscrete defect-expansion scaling. Panel (a) confirms fourth-order propagation-step convergence (measured slope 3.99) for the ETDRK4 reference solver against an exact one-soliton solution at N = 2048. Panel (b) reports spectral grid convergence at dz = 0.005 relative to N = 256. Panels (c) and (d) verify linear odd-response scaling (slopes 1.00) and quadratic even-remainder scaling (slopes 2.00 for Raman and 1.97 for fourth-order dispersion) under smooth periodic tapering, contrasted against quadratic-remainder degradation (slope 0.59) on the untapered fourth-order negative control.",
        "HirotaBridge_Q1/results/raw/{solver_step_convergence,solver_grid_convergence,defect_expansion}.csv"
    ),
    (
        "fig3",
        "Six-regime endpoint errors and paired hierarchical bootstrap contrasts across comparators",
        "RQ1-RQ4 (Confirmation Accuracy & Defect-OOD Reversal)",
        FIG3_SCRIPT,
        "Six-regime confirmation endpoint errors at z = 2 and paired hierarchical bootstrap contrasts. Panel (a) reports regime means and 95% hierarchical bootstrap intervals (10,000 draws over 5 matched training seeds and 200 independent trajectories per regime; 1 seed for deterministic numerical references) on a logarithmic scale. Panel (b) shows paired endpoint differences (HirotaBridge minus comparator, negative values favor HirotaBridge) with 95% bootstrap intervals; intrusive centered sensitivities retain lower error in all six regimes, whereas Residual-FNO outperforms HirotaBridge under Defect OOD (+0.0523, [0.0108, 0.0928]).",
        "T4_v1_RESULTS/statistics/{endpoint_summary,paired_effects}.csv"
    ),
    (
        "fig4",
        "In-distribution and Defect-OOD wave intensity and absolute field error maps",
        "RQ4 (Spatial-Propagation Error Structure & Defect-OOD Diagnosis)",
        FIG4_SCRIPT,
        "Space-propagation wave intensity and absolute complex-field error maps for the predeclared median-reference-peak trajectories in ID (trajectory #80, top row) and Defect OOD (trajectory #107, bottom row). The dashed horizontal line marks the end of the training horizon at z = 1.0, and error panels within each row share a common color scale. On ID trajectory #80, HirotaBridge achieves z = 2 relative L2 = 0.100 vs 0.148 for Residual-FNO and 0.190 for FNO; on Defect OOD trajectory #107 (0.280 vs 0.434 vs 0.072), single-trajectory variance contrasts with the 200-trajectory Defect OOD regime means (0.3198 HirotaBridge vs 0.2673 Residual-FNO vs 0.3555 FNO).",
        "T4_v1_RESULTS/figure_data/{surface_ID,surface_DEFECT}.npz"
    ),
    (
        "fig5",
        "Mechanism ablation contrasts and multi-diagnostic error profile",
        "RQ2-RQ3 (Component Attribution & Multi-Metric Consistency)",
        FIG5_SCRIPT,
        "Mechanism attribution and secondary diagnostic profile at z = 2. Panel (a) shows 3-seed paired ablation differences (full HirotaBridge minus ablated variant) with 95% hierarchical bootstrap intervals: removing the support gate increases Compound OOD error from 0.3431 to 0.5036 (difference -0.1607, [-0.1966, -0.1332]), removing the source jet degrades ID accuracy (-0.0296), whereas tau and tangent-loss intervals either cross zero or slightly favor removing tangent supervision in ID (+0.0059). Panel (b) compares complex L2, intensity L2, spectral-magnitude L2, mass-balance, and L_inf errors across ID and Defect OOD.",
        "T4_v1_RESULTS/figure_data/ablation_effects.csv & experiments/results/secondary_diagnostics_summary.csv"
    ),
    (
        "fig6",
        "Repeated-query T4 accuracy-cost operating points and batch amortization scaling",
        "RQ5 (Operational Trade-Off & Amortization)",
        FIG6_SCRIPT,
        "Repeated-query accuracy-cost operating points and batch amortization on the T4 GPU profile. Panel (a) plots batch-1 per-trajectory execution time across all 11 saved distances against mean OOD endpoint error across the five shifted regimes, separating high-cost intrusive centered sensitivities (6042.78 ms) from solver-anchored models (492.27-544.87 ms) and low-cost unanchored operators (8.95-35.38 ms). Panel (b) illustrates batch amortization for learned predictors, reducing HirotaBridge per-trajectory latency from 544.87 ms (batch 1) to 32.67 ms (batch 16) and 8.37 ms (batch 64).",
        "T4_v1_RESULTS/cost/online_runtime.csv & statistics/endpoint_summary.csv"
    ),
]


def main() -> None:
    STUDIO.mkdir(parents=True, exist_ok=True)
    for fid, title, rq, code, caption, upstream in SPECS:
        fdir = STUDIO / fid
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "script.py").write_text(code, encoding="utf-8")
        (fdir / "plot.py").write_text(code, encoding="utf-8")
        (fdir / "requirements.figure.txt").write_text(REQ_TXT, encoding="utf-8")
        (fdir / "caption_en.md").write_text(caption + "\n", encoding="utf-8")

        subprocess.run([sys.executable, str(fdir / "script.py")], check=True)

        csv_path = fdir / "plot_data.csv"
        csv_sha = sha256(csv_path)
        n_rows = sum(1 for _ in csv_path.open(encoding="utf-8")) - 1

        spec = {
            "figure_id": fid,
            "title": title,
            "research_question": rq,
            "source_csv": str(csv_path.resolve()),
            "source_sha256": csv_sha,
            "palette": "Okabe-Ito",
            "formats": ["pdf", "svg", "png"],
        }
        prov = {
            "figure_id": fid,
            "source_csv": str(csv_path.resolve()),
            "source_sha256": csv_sha,
            "upstream_sources": upstream,
            "rows": n_rows,
            "outputs": {
                f"{fid}.pdf": sha256(fdir / f"{fid}.pdf"),
                f"{fid}.svg": sha256(fdir / f"{fid}.svg"),
                f"{fid}.png": sha256(fdir / f"{fid}.png"),
            },
            "qa_human_visual": "PENDING_INSPECTION",
        }
        (fdir / "figure_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        (fdir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
        cap_prov = (
            f"# {fid}: {title}\n\n"
            f"**Research Question:** {rq}\n\n"
            f"**Upstream Sources:** {upstream}\n\n"
            f"**Plot Data CSV:** `{csv_path}` (SHA-256: `{csv_sha}`, rows: {n_rows})\n\n"
            f"## Publication Caption\n{caption}\n"
        )
        (fdir / "caption_and_provenance.md").write_text(cap_prov, encoding="utf-8")
        print(f"Generated {fid} ({n_rows} rows) successfully.", flush=True)


if __name__ == "__main__":
    main()
