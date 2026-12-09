"""Generate Figure 2: Numerical Solver Convergence & Semidiscrete Defect-Expansion Scaling."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, place_panel_top_legend, style_axes, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
RAW = ROOT / "reproducibility" / "HirotaBridge_Q1" / "results" / "raw"
OV_PDF = ROOT / "overleaf_package" / "fig2.pdf"


def build_data():
    step = pd.read_csv(RAW / "solver_step_convergence.csv")
    grid = pd.read_csv(RAW / "solver_grid_convergence.csv")
    defect = pd.read_csv(RAW / "defect_expansion.csv")
    def_sum = defect.groupby(["boundary_condition", "defect", "lambda"], as_index=False).agg(
        odd_mean=("odd_first_order_response", "mean"),
        even_mean=("even_second_order_response", "mean"),
    )
    pd.concat([
        step.assign(panel="step_convergence"),
        grid.assign(panel="grid_convergence"),
        def_sum.assign(panel="defect_expansion"),
    ], ignore_index=True).to_csv(DIR / "plot_data.csv", index=False)
    return step, grid, def_sum


def format_log_ticks(ax, ticks, labels):
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def main():
    apply_style(preset="elsevier_cassc", base_font=10.0, title_font=10.6, tick_font=9.3, legend_font=8.8)
    step, grid, def_sum = build_data()
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.85))
    fig.subplots_adjust(hspace=0.78, wspace=0.28, top=0.90, bottom=0.08, left=0.10, right=0.98)

    # (a) Step convergence
    ax = axes[0, 0]
    ax.loglog(step["dz"], step["relative_l2"], "o-", color=OI["blue"], ms=5.5, label=r"ETDRK4 ($N = 2048$)")
    ref = step["relative_l2"].iloc[0] * (step["dz"] / step["dz"].iloc[0]) ** 4
    ax.loglog(step["dz"], ref, "--", color=OI["orange"], label=r"Order-4 ref.")
    format_log_ticks(ax, [0.0025, 0.005, 0.01, 0.02, 0.04], ["0.0025", "0.005", "0.01", "0.02", "0.04"])
    ax.set_xlabel(r"Propagation step $\Delta z$")
    ax.set_ylabel(r"Relative complex-field $L^2$ error")
    ax.set_title(r"(a) Step Convergence ($\mathrm{slope}=3.99$)")
    style_axes(ax, grid="both")
    place_panel_top_legend(ax, ncol=2, fontsize=8.6, pad=5.0)

    # (b) Grid convergence
    ax = axes[0, 1]
    ax.semilogy(grid["n"], grid["relative_l2"], "s-", color=OI["green"], ms=5.5, label=r"ETDRK4 ($\Delta z=0.005$)")
    ax.axvline(256, color=OI["slate"], ls=":", lw=1.4, label=r"Prod. grid $N=256$")
    ax.set_xscale("log", base=2)
    format_log_ticks(ax, [128, 256, 512, 1024, 2048], ["128", "256", "512", "1024", "2048"])
    ax.set_xlabel(r"Temporal Fourier points $N$")
    ax.set_ylabel(r"Relative complex-field $L^2$ error")
    ax.set_title(r"(b) Spectral Grid Resolution Check")
    style_axes(ax, grid="both")
    place_panel_top_legend(ax, ncol=2, fontsize=8.6, pad=5.0)

    # (c) & (d) Defect scaling
    styles = {
        ("smooth_periodic", "raman"): (OI["blue"], "o-", r"Raman, tap. ($1.00/2.00$)"),
        ("smooth_periodic", "fourth_order_dispersion"): (OI["green"], "s-", r"$q_{tttt}$, tap. ($1.00/1.97$)"),
        ("untapered_negative_control", "raman"): (OI["gold"], "^--", r"Raman, untap. ($1.00/2.00$)"),
        ("untapered_negative_control", "fourth_order_dispersion"): (OI["orange"], "D:", r"$q_{tttt}$, untap. ($1.00/0.59$)"),
    }
    for (bc, dfname), grp in def_sum.groupby(["boundary_condition", "defect"]):
        col, fmt, lab = styles[(bc, dfname)]
        axes[1, 0].loglog(grp["lambda"], grp["odd_mean"], fmt, color=col, ms=5.0, label=lab)
        axes[1, 1].loglog(grp["lambda"], grp["even_mean"], fmt, color=col, ms=5.0, label=lab)

    lam_ref = np.array([0.025, 0.40])
    axes[1, 0].loglog(lam_ref, 0.14 * lam_ref, "--", color=OI["slate"], lw=1.2, label=r"Slope $1$ ref.")
    axes[1, 1].loglog(lam_ref, 0.06 * lam_ref ** 2, "--", color=OI["slate"], lw=1.2, label=r"Slope $2$ ref.")

    axes[1, 0].set_title(r"(c) Odd First-Order Scaling")
    axes[1, 1].set_title(r"(d) Even Quadratic Remainder")
    axes[1, 0].set_ylim(5e-5, 1.5e-1)
    axes[1, 1].set_ylim(7e-8, 1.2e-1)
    for ax in (axes[1, 0], axes[1, 1]):
        format_log_ticks(ax, [0.025, 0.05, 0.1, 0.2, 0.4], ["0.025", "0.05", "0.10", "0.20", "0.40"])
        ax.set_xlabel(r"Normalized defect amplitude $\lambda$")
        ax.set_ylabel(r"Relative complex-field $L^2$ norm")
        style_axes(ax, grid="both")
    # Lift the 4 shared perturbation curves into a compact 1-row shared legend between (c) and (d),
    # keeping only slope refs locally above each panel
    hc_all, lc_all = axes[1, 0].get_legend_handles_labels()
    hd_all, ld_all = axes[1, 1].get_legend_handles_labels()
    place_panel_top_legend(axes[1, 0], handles=[hc_all[-1]], labels=[lc_all[-1]], ncol=1, fontsize=8.6, pad=5.0)
    place_panel_top_legend(axes[1, 1], handles=[hd_all[-1]], labels=[ld_all[-1]], ncol=1, fontsize=8.6, pad=5.0)
    fig.legend(
        hc_all[:-1], lc_all[:-1],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.455),
        ncol=2,
        fontsize=8.5,
        columnspacing=0.9,
        handlelength=1.8,
        frameon=True,
    )

    export_figure(fig, DIR, "fig2", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Numerical foundation and defect expansion scaling with external top legends.")


if __name__ == "__main__":
    main()
