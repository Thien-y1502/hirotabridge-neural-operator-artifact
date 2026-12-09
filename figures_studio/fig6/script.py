"""Generate Figure 6: Batch-1 Accuracy-Cost Pareto Frontier & Batch Amortization."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"
OV_PDF = ROOT / "overleaf_package" / "fig6.pdf"


def build_data():
    rt = pd.read_csv(T4 / "cost" / "online_runtime.csv")
    ep = pd.read_csv(T4 / "statistics" / "endpoint_summary.csv")
    id_df = ep[ep["regime"] == "ID"][["method", "mean"]].rename(columns={"mean": "id_l2"})
    ood_df = ep.loc[~ep["regime"].eq("ID")].groupby("method", as_index=False)["mean"].mean().rename(columns={"mean": "mean_ood_l2"})
    merged = rt.merge(id_df, on="method", how="left").merge(ood_df, on="method", how="left")
    merged.to_csv(DIR / "plot_data.csv", index=False)
    return rt, merged


def main():
    apply_style(preset="elsevier_cassc", base_font=10.0, title_font=10.6, tick_font=9.3, legend_font=8.8)
    rt, merged = build_data()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.90))
    fig.subplots_adjust(wspace=0.28, top=0.69, bottom=0.14, left=0.075, right=0.985)

    b1 = merged[merged["batch_size"] == 1].copy()
    styles = {
        "CenteredSensitivity": ("Centered sens. (7 solves)", OI["green"], "D", (2800.0, 0.56), "vh"),
        "IntegrableAnchor": ("Integrable anchor", OI["gold"], "^", (40.0, 0.14), "hv"),
        "ResidualFNO": ("Residual-FNO", OI["orange"], "s", (40.0, 0.42), "hv"),
        "HirotaBridge": ("HirotaBridge", OI["blue"], "o", (2800.0, 0.30), "vh"),
        "FNO": ("FNO", OI["sky"], "v", (115.0, 0.77), "hv"),
        "DerivativeFNO": ("Derivative-FNO", OI["purple"], "P", (150.0, 1.03), "hv"),
        "DeepONet": ("DeepONet", OI["slate"], "X", (95.0, 1.28), "hv"),
    }
    for _, row in b1.iterrows():
        m = row["method"]
        lab, col, mk, tx_pt, mode = styles[m]
        x_val = float(row["ms_per_trajectory_all_saved_z"])
        y_val = float(row["mean_ood_l2"])
        ax.scatter(x_val, y_val, color=col, marker=mk, s=52, zorder=5)
        ortho_callout(
            ax,
            f"{lab}\n({x_val:.1f} ms, {y_val:.3f})",
            xy=(x_val, y_val),
            xytext=tx_pt,
            color=col,
            mode=mode,
            fontsize=8.8,
            bold=(m in {"CenteredSensitivity", "HirotaBridge", "ResidualFNO"}),
        )

    ax.set_xscale("log")
    ax.set_xlim(5.0, 26000.0)
    ax.set_ylim(0.0, 1.48)
    ax.set_xlabel(r"T4 Batch-1 time / traj. (ms, 11 saved $z$)")
    ax.set_ylabel(r"Mean OOD $L^2$ error (5 shifted regimes)")
    ax.set_title(r"(a) Batch-1 Accuracy--Cost Pareto", pad=52)
    style_axes(ax, grid="both")

    batched_methods = [
        ("HirotaBridge", "HirotaBridge", OI["blue"], "o-"),
        ("ResidualFNO", "Residual-FNO", OI["orange"], "s--"),
        ("FNO", "FNO", OI["sky"], "v-."),
        ("DerivativeFNO", "Deriv.-FNO", OI["purple"], "P-."),
        ("DeepONet", "DeepONet", OI["slate"], "X:"),
    ]
    for mkey, lab, col, fmt in batched_methods:
        sub = rt[rt["method"] == mkey].sort_values("batch_size")
        ax2.loglog(sub["batch_size"], sub["ms_per_trajectory_all_saved_z"], fmt, color=col, lw=1.65, ms=5.2, label=lab)
    cs_ms = float(rt[rt["method"] == "CenteredSensitivity"]["ms_per_trajectory_all_saved_z"].iloc[0])
    anc_ms = float(rt[rt["method"] == "IntegrableAnchor"]["ms_per_trajectory_all_saved_z"].iloc[0])
    ax2.axhline(cs_ms, color=OI["green"], ls="--", lw=1.4, label=rf"Sens. ($b=1$: {cs_ms:.0f} ms)")
    ax2.axhline(anc_ms, color=OI["gold"], ls=":", lw=1.4, label=rf"Anchor ($b=1$: {anc_ms:.0f} ms)")
    ax2.set_xticks([1, 16, 64])
    ax2.set_xticklabels(["1", "16", "64"])
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_ylim(0.005, 16000.0)
    ax2.set_xlabel(r"Inference batch size")
    ax2.set_ylabel(r"Measured T4 time / traj. (ms)")
    ax2.set_title(r"(b) Batch Amortization Scaling (T4)", pad=52)
    style_axes(ax2, grid="both")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.5, columnspacing=0.6, handletextpad=0.3, frameon=True)

    export_figure(fig, DIR, "fig6", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Accuracy-cost Pareto and batch amortization on T4 profile with external legend.")


if __name__ == "__main__":
    main()
