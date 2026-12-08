"""Generate Figure 5: Mechanism Ablations & Secondary Diagnostic Profile."""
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
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"
EXP = ROOT / "experiments" / "results"
OV_PDF = ROOT / "overleaf_package" / "fig5.pdf"

def build_data():
    ab = pd.read_csv(T4 / "figure_data" / "ablation_effects.csv")
    sec = pd.read_csv(EXP / "secondary_diagnostics_summary.csv")
    pd.concat([ab.assign(panel="ablation"), sec.assign(panel="secondary")], ignore_index=True).to_csv(
        DIR / "plot_data.csv", index=False
    )
    return ab, sec

def main():
    apply_style(preset="elsevier_cassc", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    ab, sec = build_data()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.9, 4.05), gridspec_kw={"width_ratios": [1.0, 1.15]}, constrained_layout=True)

    comps = [
        ("HB_NoGate", "No Support Gate"),
        ("HB_NoSourceJet", "No Source Jet"),
        ("HB_NoTau", "No Periodic Tau"),
        ("HB_NoTangent", "No Tangent Loss"),
    ]
    regs = [("ID", OI["blue"], "o", 0.20), ("DEFECT", OI["orange"], "s", 0.0), ("COMPOUND", OI["green"], "D", -0.20)]
    y_base = np.arange(len(comps))[::-1]
    for rname, col, mk, off in regs:
        sub = ab[ab["regime"] == rname].set_index("comparator").loc[[c[0] for c in comps]]
        diff = sub["difference_HB_minus_comparator"].to_numpy()
        xerr = np.vstack([diff - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - diff])
        ax.errorbar(diff, y_base + off, xerr=xerr, fmt=mk, color=col, ecolor=col, elinewidth=1.35, capsize=2.6, ms=5.2, label=rname)

    ax.axvline(0.0, color=OI["black"], ls="--", lw=1.15)
    ax.set_yticks(y_base)
    ax.set_yticklabels([c[1] for c in comps])
    ax.set_xlim(-0.215, 0.035)
    ax.set_xlabel(r"Paired diff.: Full HB $-$ Ablated ($<0$ favors HB)")
    ax.set_title(r"(a) Mechanism Ablations (3 Seeds)")
    style_axes(ax, grid="major")
    ax.legend(loc="lower left", fontsize=9.0)

    ortho_callout(
        ax,
        r"Compound rescue:" + "\n" + r"$-0.1607\;[-0.1966,\,-0.1332]$",
        xy=(-0.1607, 2.80),
        xytext=(-0.122, 1.85),
        color=OI["green"],
        mode="vh",
        fontsize=9.0,
    )

    metrics = [
        ("endpoint_relative_complex_L2_z2", r"Complex $L^2$"),
        ("endpoint_intensity_relative_L2", r"Intensity $L^2$"),
        ("endpoint_spectral_magnitude_relative_L2", r"Spectrum $L^2$"),
        ("endpoint_mass_balance_relative_error", r"Mass Bal."),
        ("endpoint_relative_Linf", r"$L^\infty$"),
    ]
    m_list = [
        ("CenteredSensitivity", "Centered sens.", OI["green"], "D"),
        ("IntegrableAnchor", "Anchor", OI["gold"], "^"),
        ("ResidualFNO", "Residual-FNO", OI["orange"], "s"),
        ("HirotaBridge", "HirotaBridge", OI["blue"], "o"),
    ]
    x_pos = np.arange(len(metrics))
    for mkey, mlab, col, mk in m_list:
        sub_def = sec[(sec["method"] == mkey) & (sec["regime"] == "DEFECT")].iloc[0]
        sub_id = sec[(sec["method"] == mkey) & (sec["regime"] == "ID")].iloc[0]
        y_def = [sub_def[k] for k, _ in metrics]
        y_id = [sub_id[k] for k, _ in metrics]
        ax2.plot(x_pos, y_def, ls="-", marker=mk, color=col, lw=1.6, ms=5.2, label=f"{mlab} (Def.)")
        ax2.plot(x_pos, y_id, ls="--", marker=mk, mfc="white", color=col, lw=1.25, ms=4.8, label=f"{mlab} (ID)")

    ax2.set_ylim(0.0, 0.56)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([m[1] for m in metrics], rotation=15, ha="right")
    ax2.set_ylabel(r"Mean normalized error at $z = 2$")
    ax2.set_title("(b) Multi-Diagnostic Error (ID vs. Defect)")
    style_axes(ax2, grid="major")
    ax2.legend(loc="upper left", ncol=2, fontsize=9.0, columnspacing=0.60, handletextpad=0.30)

    export_figure(fig, DIR, "fig5", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Mechanism ablations and multi-diagnostic profile")

if __name__ == "__main__":
    main()
