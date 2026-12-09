"""Generate Figure 3: Six-Regime Endpoint Errors & Paired Hierarchical Bootstrap Effects (T4_v1)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, style_axes, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"
OV_PDF = ROOT / "overleaf_package" / "fig3.pdf"


def build_data():
    ep = pd.read_csv(T4 / "statistics" / "endpoint_summary.csv")
    pe = pd.read_csv(T4 / "statistics" / "paired_effects.csv")
    pd.concat([ep.assign(table="endpoint_summary"), pe.assign(table="paired_effects")], ignore_index=True).to_csv(
        DIR / "plot_data.csv", index=False
    )
    return ep, pe


def main():
    apply_style(preset="elsevier_cassc", base_font=10.0, title_font=10.6, tick_font=9.3, legend_font=8.8)
    ep, pe = build_data()
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    methods = [
        ("CenteredSensitivity", "Centered sens.", OI["green"], "D"),
        ("IntegrableAnchor", "Anchor", OI["gold"], "^"),
        ("HirotaBridge", "HirotaBridge", OI["blue"], "o"),
        ("ResidualFNO", "Residual-FNO", OI["orange"], "s"),
        ("FNO", "FNO", OI["sky"], "v"),
        ("DerivativeFNO", "Deriv.-FNO", OI["purple"], "P"),
        ("DeepONet", "DeepONet", OI["slate"], "X"),
    ]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.95), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(wspace=0.33, top=0.70, bottom=0.16, left=0.075, right=0.985)

    x_base = np.arange(len(regimes))
    offsets = np.linspace(-0.28, 0.28, len(methods))
    for off, (mkey, mlab, col, mk) in zip(offsets, methods):
        sub = ep[ep["method"] == mkey].set_index("regime").loc[regimes]
        y = sub["mean"].to_numpy()
        yerr = np.vstack([y - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - y])
        ax.errorbar(x_base + off, y, yerr=yerr, fmt=mk, color=col, ecolor=col, elinewidth=1.25, capsize=2.2, ms=4.8, label=mlab)

    ax.set_yscale("log")
    ax.set_ylim(0.008, 4.0)
    ax.set_xticks(x_base)
    ax.set_xticklabels(regimes, rotation=18, ha="right")
    ax.set_ylabel(r"Endpoint relative $L^2$ error ($z = 2$)")
    ax.set_title(r"(a) Regime Endpoint Error (95% CI)", pad=52)
    style_axes(ax, grid="major")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.6, columnspacing=0.65, handletextpad=0.30, frameon=True)

    comps = [
        ("CenteredSensitivity", "vs Centered sens.", OI["green"], "D"),
        ("IntegrableAnchor", "vs Anchor", OI["gold"], "^"),
        ("ResidualFNO", "vs Residual-FNO", OI["orange"], "s"),
        ("FNO", "vs FNO", OI["sky"], "v"),
        ("DerivativeFNO", "vs Deriv.-FNO", OI["purple"], "P"),
    ]
    pe_main = pe[pe["comparison_group"] == "main"]
    y_pos = np.arange(len(regimes))[::-1]
    c_offs = np.linspace(0.24, -0.24, len(comps))
    for off, (ckey, clab, col, mk) in zip(c_offs, comps):
        sub = pe_main[pe_main["comparator"] == ckey].set_index("regime").loc[regimes]
        diff = sub["difference_HB_minus_comparator"].to_numpy()
        xerr = np.vstack([diff - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - diff])
        ax2.errorbar(diff, y_pos + off, xerr=xerr, fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.2, ms=4.8, label=clab)

    ax2.axvline(0.0, color=OI["black"], ls="--", lw=1.15)
    ax2.set_xscale("symlog", linthresh=0.12)
    ax2.set_xlim(-1.55, 2.80)
    ax2.set_ylim(-0.60, 5.65)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(regimes)
    ax2.set_xlabel(r"Paired diff.: HB $-$ Comp. ($< 0$ favors HB)")
    ax2.set_title(r"(b) Paired Bootstrap Contrasts (95% CI)", pad=52)
    style_axes(ax2, grid="major")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.6, columnspacing=0.65, handletextpad=0.30, frameon=True)

    add_clean_lateral_callout(
        ax2,
        xy=(0.0523, 1.0),
        xytext=(0.58, 2.35),
        text=r"Defect OOD reversal:" + "\n" + r"$+0.0523\;[0.0108,\,0.0928]$",
        color=OI["orange"],
        side="right",
        shrinkB=5.5,
        fontsize=8.8,
        bold=False,
    )

    export_figure(fig, DIR, "fig3", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="T4_v1 six-regime endpoint errors and paired bootstrap contrasts with external top legends.")


if __name__ == "__main__":
    main()
