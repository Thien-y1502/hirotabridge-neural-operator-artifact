"""Generate Figure 7: 5-Seed GPU Confirmation (T4_v2 Hirota-NLS & KdV_v2 Perturbed KdV)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, export_figure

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
    for off, (mkey, mlab, col, mk) in zip(offsets, methods):
        sub = df[df["method"] == mkey].set_index("regime").loc[regimes]
        y = sub["mean"].to_numpy()
        yerr = np.vstack([y - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - y])
        ax.errorbar(x_base + off, y, yerr=yerr, fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.3, ms=5.0, label=mlab)
    ax.set_xticks(x_base)
    ax.set_xticklabels(regimes, rotation=18, ha="right")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    style_axes(ax, grid="major")
    ax.legend(loc="upper left", ncol=2, fontsize=9.0, columnspacing=0.70, handletextpad=0.35)

def main():
    apply_style(preset="elsevier_cassc", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    nls, kdv = build_data()
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 4.30), constrained_layout=True)

    nls_methods = [
        ("IntegrableAnchor", "Anchor", OI["gold"], "^"),
        ("ResidualFNO_Anchor", "Residual-FNO", OI["orange"], "s"),
        ("HirotaBridge_AdaptiveGate", "AdaptiveGate", OI["green"], "D"),
        ("HirotaBridge_BaseGate", "BaseGate", OI["blue"], "o"),
        ("HB_NoGate", "NoGate", OI["purple"], "v"),
    ]
    plot_panel(ax1, nls, nls_methods, regimes, r"(a) Hirota-NLS Confirmation ($N=256$, 5 seeds)", r"Endpoint relative $L^2$ error ($z = 2$)")
    ax1.set_ylim(0.0, 1.48)
    ortho_callout(
        ax1,
        r"Defect rescue:" + "\n" + r"$0.562 \to 0.314$ ($-0.249$)",
        xy=(4.0, 0.3137),
        xytext=(3.25, 1.12),
        color=OI["green"],
        mode="hv",
        fontsize=9.0,
    )
    ortho_callout(
        ax1,
        r"ID: ResFNO $0.141$" + "\n" + r"vs Adapt $0.180$",
        xy=(0.0, 0.1412),
        xytext=(0.78, 0.66),
        color=OI["orange"],
        mode="vh",
        fontsize=9.0,
    )

    kdv_methods = [
        ("IntegrableAnchor", "Anchor", OI["gold"], "^"),
        ("ResidualFNO_Anchor", "Residual-FNO", OI["orange"], "s"),
        ("KdVBridge_AdaptiveGate", "AdaptiveGate", OI["green"], "D"),
        ("KdVBridge_BaseGate", "BaseGate", OI["blue"], "o"),
        ("KdVBridge_NoGate", "NoGate", OI["purple"], "v"),
    ]
    plot_panel(ax2, kdv, kdv_methods, regimes, r"(b) Perturbed KdV 2-Soliton ($N=256$, 5 seeds)", r"Endpoint relative $L^2$ error ($t = 2$)")
    ax2.set_ylim(0.0, 1.72)
    ortho_callout(
        ax2,
        r"Defect rescue:" + "\n" + r"$1.147 \to 0.542$ ($-0.605$)",
        xy=(4.0, 0.5424),
        xytext=(4.35, 1.44),
        color=OI["green"],
        mode="vh",
        fontsize=9.0,
    )
    ortho_callout(
        ax2,
        r"ResFNO wins ID ($0.208$)," + "\n" + r"Fam. ($0.282$), Def. ($0.495$)",
        xy=(0.0, 0.2080),
        xytext=(0.82, 0.98),
        color=OI["orange"],
        mode="vh",
        fontsize=9.0,
    )

    export_figure(fig, DIR, "fig7", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="5-seed N=256 GPU confirmation on T4_v2 Hirota-NLS and KdV_v2 Perturbed KdV")

if __name__ == "__main__":
    main()
