"""Generate Figure 7: 5-Seed GPU Confirmation (T4_v2 Hirota-NLS & KdV_v2 Perturbed KdV)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, place_top_legend, style_axes, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
EXP = ROOT / "experiments" / "results"
OV_PDF = ROOT / "overleaf_package" / "fig7.pdf"


def build_data():
    nls = pd.read_csv(EXP / "t4_v2" / "t4_v2_endpoint_summary.csv").assign(system="T4_v2_Hirota_NLS")
    kdv = pd.read_csv(EXP / "kdv_v2" / "kdv_endpoint_summary.csv").assign(system="KdV_v2_Perturbed_KdV")
    comb = pd.concat([nls, kdv], ignore_index=True)
    comb.to_csv(DIR / "plot_data.csv", index=False)
    return nls, kdv


def plot_panel(ax, df, methods, regimes, title, ylab):
    x_base = np.arange(len(regimes))
    offsets = np.linspace(-0.24, 0.24, len(methods))
    handles, labels = [], []
    for off, (mkey, mlab, col, mk) in zip(offsets, methods):
        sub = df[df["method"] == mkey].set_index("regime").loc[regimes]
        y = sub["mean"].to_numpy()
        yerr = np.vstack([y - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - y])
        h = ax.errorbar(x_base + off, y, yerr=yerr, fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.3, ms=5.0, label=mlab)
        handles.append(h)
        labels.append(mlab)
    ax.set_xticks(x_base)
    ax.set_xticklabels(regimes, rotation=18, ha="right")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    style_axes(ax, grid="major")
    return handles, labels


def main():
    apply_style(preset="elsevier_cassc", base_font=10.0, title_font=10.6, tick_font=9.3, legend_font=8.9)
    nls, kdv = build_data()
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.38, 3.95))
    fig.subplots_adjust(wspace=0.27, top=0.79, bottom=0.19, left=0.105, right=0.985)

    nls_methods = [
        ("IntegrableAnchor", "Anchor", OI["gold"], "^"),
        ("ResidualFNO_Anchor", "Residual-FNO", OI["orange"], "s"),
        ("HirotaBridge_AdaptiveGate", "Adaptive gate", OI["green"], "D"),
        ("HirotaBridge_BaseGate", "Base gate", OI["blue"], "o"),
        ("HB_NoGate", "No gate", OI["purple"], "v"),
    ]
    h1, l1 = plot_panel(ax1, nls, nls_methods, regimes, r"(a) Hirota-NLS Confirmation ($N=256$, 5 seeds)", r"Endpoint relative $L^2$ error ($z = 2$)")
    ax1.set_ylim(0.0, 1.32)
    add_clean_lateral_callout(
        ax1,
        xy=(4.0, 0.3137),
        xytext=(3.75, 0.68),
        text=r"Defect rescue:" + "\n" + r"$0.562 \to 0.314$ ($-0.249$)",
        color=OI["green"],
        side="left",
        shrinkB=5.5,
        fontsize=7.6,
        bold=False,
    )
    add_clean_lateral_callout(
        ax1,
        xy=(-0.12, 0.1412),
        xytext=(-0.38, 0.96),
        text=r"ID: ResFNO $0.141$" + "\n" + r"vs Adapt $0.180$",
        color=OI["orange"],
        side="right",
        shrinkB=6.5,
        fontsize=8.5,
        bold=False,
        arrowprops=dict(arrowstyle="-|>", color=OI["orange"], lw=1.15, shrinkA=2.0, shrinkB=6.5, relpos=(0.20, 0.0)),
    )

    kdv_methods = [
        ("IntegrableAnchor", "Anchor", OI["gold"], "^"),
        ("ResidualFNO_Anchor", "Residual-FNO", OI["orange"], "s"),
        ("KdVBridge_AdaptiveGate", "Adaptive gate", OI["green"], "D"),
        ("KdVBridge_BaseGate", "Base gate", OI["blue"], "o"),
        ("KdVBridge_NoGate", "No gate", OI["purple"], "v"),
    ]
    plot_panel(ax2, kdv, kdv_methods, regimes, r"(b) Perturbed KdV 2-Soliton ($N=256$, 5 seeds)", r"Endpoint relative $L^2$ error ($t = 2$)")
    ax2.set_ylim(0.0, 1.92)
    add_clean_lateral_callout(
        ax2,
        xy=(4.0, 0.5424),
        xytext=(3.85, 1.62),
        text=r"Defect rescue:" + "\n" + r"$1.147 \to 0.542$ ($-0.605$)",
        color=OI["green"],
        side="left",
        ha="center",
        shrinkB=5.5,
        fontsize=7.6,
        bold=False,
    )
    add_clean_lateral_callout(
        ax2,
        xy=(-0.12, 0.2080),
        xytext=(-0.45, 1.24),
        text=r"ResFNO wins ID ($0.208$)," + "\n" + r"Fam. ($0.282$), Def. ($0.495$)",
        color=OI["orange"],
        side="right",
        ha="left",
        shrinkB=6.5,
        fontsize=7.6,
        bold=False,
        arrowprops=dict(arrowstyle="-|>", color=OI["orange"], lw=1.15, shrinkA=2.0, shrinkB=6.5, relpos=(0.14, 0.0)),
    )
    place_top_legend(fig, handles=h1, labels=l1, ncol=5, fontsize=8.2, columnspacing=0.6, handletextpad=0.3)

    export_figure(fig, DIR, "fig7", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="5-seed N=256 GPU confirmation on T4_v2 Hirota-NLS and KdV_v2 Perturbed KdV with shared external top legend.")


if __name__ == "__main__":
    main()
