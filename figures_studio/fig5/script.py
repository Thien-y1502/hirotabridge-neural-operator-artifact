"""Generate Figure 5: Mechanism Ablations & Secondary Diagnostic Profile."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, place_panel_top_legend, style_axes, export_figure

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
    apply_style(preset="elsevier_cassc", base_font=10.0, title_font=10.6, tick_font=9.3, legend_font=8.8)
    ab, sec = build_data()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.38, 4.10), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(wspace=0.39, top=0.70, bottom=0.21, left=0.195, right=0.985)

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
    ax.set_xlabel("Paired diff.: Full HB $-$ Ablated\n(<0 favors HB)")
    ax.set_title(r"(a) Mechanism Ablations (3 Seeds)")
    style_axes(ax, grid="major")
    place_panel_top_legend(ax, ncol=3, fontsize=8.0, pad=5.0, columnspacing=0.4, handletextpad=0.25)

    add_clean_lateral_callout(
        ax,
        xy=(-0.1607, 2.80),
        xytext=(-0.205, 1.38),
        text=r"Compound rescue:" + "\n" + r"$-0.1607\;$" + r"$[-0.1966,$ $-0.1332]$",
        color=OI["green"],
        side="right",
        shrinkB=5.5,
        fontsize=7.6,
        bold=False,
    )

    metrics = [
        ("endpoint_relative_complex_L2_z2", r"Complex $L^2$"),
        ("endpoint_intensity_relative_L2", r"Intensity $L^2$"),
        ("endpoint_spectral_magnitude_relative_L2", r"Spectrum $L^2$"),
        ("endpoint_mass_balance_relative_error", r"Mass Bal."),
        ("endpoint_relative_Linf", r"$L^\infty$"),
    ]
    m_list = [
        ("CenteredSensitivity", "Sens.", OI["green"], "D"),
        ("IntegrableAnchor", "Anch.", OI["gold"], "^"),
        ("ResidualFNO", "ResFNO", OI["orange"], "s"),
        ("HirotaBridge", "HB", OI["blue"], "o"),
    ]
    x_pos = np.arange(len(metrics))
    for mkey, mlab, col, mk in m_list:
        sub_def = sec[(sec["method"] == mkey) & (sec["regime"] == "DEFECT")].iloc[0]
        y_def = [sub_def[k] for k, _ in metrics]
        ax2.plot(x_pos, y_def, ls="-", marker=mk, color=col, lw=1.6, ms=5.0, label=f"{mlab} (Def.)")
    for mkey, mlab, col, mk in m_list:
        sub_id = sec[(sec["method"] == mkey) & (sec["regime"] == "ID")].iloc[0]
        y_id = [sub_id[k] for k, _ in metrics]
        ax2.plot(x_pos, y_id, ls="--", marker=mk, mfc="white", color=col, lw=1.25, ms=4.8, label=f"{mlab} (ID)")

    ax2.set_ylim(0.0, 0.42)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([m[1] for m in metrics], rotation=15, ha="right")
    ax2.set_ylabel(r"Mean normalized error at $z = 2$")
    ax2.set_title("(b) Multi-Diagnostic Error (ID vs. Defect)")
    style_axes(ax2, grid="major")
    place_panel_top_legend(ax2, ncol=2, fontsize=7.8, pad=5.0, columnspacing=0.45, handlelength=1.35, handletextpad=0.22)

    export_figure(fig, DIR, "fig5", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Mechanism ablations and multi-diagnostic profile with external top legends.")


if __name__ == "__main__":
    main()
