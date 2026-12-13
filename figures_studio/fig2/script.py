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


def _read_csv_strict(path: Path, required_cols) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required data file missing: {path}")
    df = pd.read_csv(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"{path.name} missing required columns: {missing}")
    if df.empty or df[list(required_cols)].isna().any().any():
        raise ValueError(f"{path.name} is empty or contains NaNs in required columns.")
    return df


def build_data():
    step = _read_csv_strict(RAW / "solver_step_convergence.csv", ["dz", "relative_l2"])
    grid = _read_csv_strict(RAW / "solver_grid_convergence.csv", ["n", "relative_l2"])
    defect = _read_csv_strict(
        RAW / "defect_expansion.csv",
        ["boundary_condition", "defect", "lambda", "odd_first_order_response", "even_second_order_response"],
    )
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
    apply_style(preset="elsevier_cassc", base_font=10.6, title_font=11.2, tick_font=10.2, legend_font=9.5)
    step, grid, def_sum = build_data()
    # Taller canvas + airy hspace so Row 1 x-labels, shared 2-row legend, and Row 2 titles have wide breathing room!
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 6.72))
    fig.subplots_adjust(hspace=0.72, wspace=0.32, top=0.905, bottom=0.075, left=0.115, right=0.98)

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
    place_panel_top_legend(ax, ncol=2, fontsize=9.4, pad=5.5, columnspacing=0.8, handlelength=1.6)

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
    place_panel_top_legend(ax, ncol=2, fontsize=9.4, pad=5.5, columnspacing=0.8, handlelength=1.6)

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
    axes[1, 0].set_ylim(5e-5, 2.6e-1)
    axes[1, 1].set_ylim(7e-8, 1.5e-1)
    for ax in (axes[1, 0], axes[1, 1]):
        format_log_ticks(ax, [0.025, 0.05, 0.1, 0.2, 0.4], ["0.025", "0.05", "0.10", "0.20", "0.40"])
        ax.set_xlabel(r"Normalized defect amplitude $\lambda$")
        ax.set_ylabel(r"Relative complex-field $L^2$ norm")
        style_axes(ax, grid="both")

    hc_all, lc_all = axes[1, 0].get_legend_handles_labels()
    hd_all, ld_all = axes[1, 1].get_legend_handles_labels()
    # Fold Slope 1 / Slope 2 refs neatly into the empty interior upper-left of (c)/(d) -> eliminates double-stacked legends!
    axes[1, 0].legend(
        [hc_all[-1]], [lc_all[-1]],
        loc="upper left",
        fontsize=9.3,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CBD5E1",
        borderpad=0.36,
        handlelength=1.8,
    )
    axes[1, 1].legend(
        [hd_all[-1]], [ld_all[-1]],
        loc="upper left",
        fontsize=9.3,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#CBD5E1",
        borderpad=0.36,
        handlelength=1.8,
    )
    fig.legend(
        hc_all[:-1], lc_all[:-1],
        loc="center",
        bbox_to_anchor=(0.545, 0.478),
        ncol=2,
        fontsize=9.4,
        columnspacing=1.05,
        handlelength=1.8,
        borderpad=0.44,
        labelspacing=0.42,
        frameon=True,
    )

    export_figure(fig, DIR, "fig2", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="V5 Collision-free spacious numerical foundation & defect expansion scaling with interior slope-ref legends (PrMed >= 9.2 pt, Pr25 >= 8.0 pt).")
    print("Generated V5 11_J14 fig2 cleanly.")


if __name__ == "__main__":
    main()
