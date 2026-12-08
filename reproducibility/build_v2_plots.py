"""Build V2 publication figures fig2..fig7 for 11_J14_HirotaBridge using q1_figure_kit.py."""

from __future__ import annotations

import sys
from pathlib import Path
import subprocess

ROOT = Path(r"<LOCAL_WORKSPACE_REDACTED>")
STUDIO = ROOT / "figures_studio"
PY_EXE = sys.executable

FIG2_CODE = r'''"""Generate Figure 2: Numerical Solver Convergence & Semidiscrete Defect-Expansion Scaling."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import OI, apply_style, style_axes, export_figure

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
    apply_style(preset="elsevier_cassc", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    step, grid, def_sum = build_data()
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6), constrained_layout=True)

    # (a) Step convergence
    ax = axes[0, 0]
    ax.loglog(step["dz"], step["relative_l2"], "o-", color=OI["blue"], ms=5.5, label=r"ETDRK4 ($N = 2048$)")
    ref = step["relative_l2"].iloc[0] * (step["dz"] / step["dz"].iloc[0]) ** 4
    ax.loglog(step["dz"], ref, "--", color=OI["orange"], label=r"Fourth-order slope ($4.00$)")
    format_log_ticks(ax, [0.0025, 0.005, 0.01, 0.02, 0.04], ["0.0025", "0.005", "0.01", "0.02", "0.04"])
    ax.set_xlabel(r"Propagation step $\Delta z$")
    ax.set_ylabel(r"Relative complex-field $L^2$ error")
    ax.set_title(r"(a) Step Convergence (slope $= 3.99$)")
    style_axes(ax, grid="both")
    ax.legend(loc="upper left", fontsize=9.0)

    # (b) Grid convergence
    ax = axes[0, 1]
    ax.semilogy(grid["n"], grid["relative_l2"], "s-", color=OI["green"], ms=5.5, label=r"ETDRK4 ($\Delta z = 0.005$)")
    ax.axvline(256, color=OI["slate"], ls=":", lw=1.4, label=r"Production grid $N = 256$")
    ax.set_xscale("log", base=2)
    format_log_ticks(ax, [128, 256, 512, 1024, 2048], ["128", "256", "512", "1024", "2048"])
    ax.set_xlabel(r"Temporal Fourier points $N$")
    ax.set_ylabel(r"Relative complex-field $L^2$ error")
    ax.set_title(r"(b) Spectral Grid Resolution Check")
    style_axes(ax, grid="both")
    ax.legend(loc="upper right", fontsize=9.0)

    # (c) & (d) Defect scaling
    styles = {
        ("smooth_periodic", "raman"): (OI["blue"], "o-", r"Raman, tapered ($1.00 / 2.00$)"),
        ("smooth_periodic", "fourth_order_dispersion"): (OI["green"], "s-", r"$q_{tttt}$, tapered ($1.00 / 1.97$)"),
        ("untapered_negative_control", "raman"): (OI["gold"], "^--", r"Raman, untapered ($1.00 / 2.00$)"),
        ("untapered_negative_control", "fourth_order_dispersion"): (OI["orange"], "D:", r"$q_{tttt}$, untapered ($1.00 / 0.59$)"),
    }
    for (bc, dfname), grp in def_sum.groupby(["boundary_condition", "defect"]):
        col, fmt, lab = styles[(bc, dfname)]
        axes[1, 0].loglog(grp["lambda"], grp["odd_mean"], fmt, color=col, ms=5.0, label=lab)
        axes[1, 1].loglog(grp["lambda"], grp["even_mean"], fmt, color=col, ms=5.0, label=lab)

    lam_ref = np.array([0.025, 0.40])
    axes[1, 0].loglog(lam_ref, 0.14 * lam_ref, "--", color=OI["slate"], lw=1.2, label=r"Slope $1$ reference")
    axes[1, 1].loglog(lam_ref, 0.06 * lam_ref ** 2, "--", color=OI["slate"], lw=1.2, label=r"Slope $2$ reference")

    axes[1, 0].set_title(r"(c) Odd First-Order Scaling")
    axes[1, 1].set_title(r"(d) Even Quadratic Remainder")
    axes[1, 0].set_ylim(5e-5, 1.5e-1)
    axes[1, 1].set_ylim(7e-8, 1.2e-1)
    for ax in (axes[1, 0], axes[1, 1]):
        format_log_ticks(ax, [0.025, 0.05, 0.1, 0.2, 0.4], ["0.025", "0.05", "0.10", "0.20", "0.40"])
        ax.set_xlabel(r"Normalized defect amplitude $\lambda$")
        ax.set_ylabel(r"Relative complex-field $L^2$")
        style_axes(ax, grid="both")
    axes[1, 0].legend(loc="lower right", fontsize=9.0)
    axes[1, 1].legend(loc="upper left", fontsize=9.0)

    export_figure(fig, DIR, "fig2", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Numerical foundation and defect expansion scaling")

if __name__ == "__main__":
    main()
'''

FIG3_CODE = r'''"""Generate Figure 3: Six-Regime Endpoint Errors & Paired Hierarchical Bootstrap Effects (T4_v1)."""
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
OV_PDF = ROOT / "overleaf_package" / "fig3.pdf"

def build_data():
    ep = pd.read_csv(T4 / "statistics" / "endpoint_summary.csv")
    pe = pd.read_csv(T4 / "statistics" / "paired_effects.csv")
    pd.concat([ep.assign(table="endpoint_summary"), pe.assign(table="paired_effects")], ignore_index=True).to_csv(
        DIR / "plot_data.csv", index=False
    )
    return ep, pe

def main():
    apply_style(preset="elsevier_cassc", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    ep, pe = build_data()
    regimes = ["ID", "FAMILY", "PULSE", "EQUATION", "DEFECT", "COMPOUND"]
    methods = [
        ("CenteredSensitivity", "Centered sens. (7 solves)", OI["green"], "D"),
        ("IntegrableAnchor", "Integrable anchor", OI["gold"], "^"),
        ("HirotaBridge", "HirotaBridge", OI["blue"], "o"),
        ("ResidualFNO", "Residual-FNO", OI["orange"], "s"),
        ("FNO", "FNO", OI["sky"], "v"),
        ("DerivativeFNO", "Derivative-FNO", OI["purple"], "P"),
        ("DeepONet", "DeepONet", OI["slate"], "X"),
    ]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.9, 4.30), gridspec_kw={"width_ratios": [1.0, 1.18]}, constrained_layout=True)

    x_base = np.arange(len(regimes))
    offsets = np.linspace(-0.28, 0.28, len(methods))
    for off, (mkey, mlab, col, mk) in zip(offsets, methods):
        sub = ep[ep["method"] == mkey].set_index("regime").loc[regimes]
        y = sub["mean"].to_numpy()
        yerr = np.vstack([y - sub["ci_lo"].to_numpy(), sub["ci_hi"].to_numpy() - y])
        ax.errorbar(x_base + off, y, yerr=yerr, fmt=mk, color=col, ecolor=col, elinewidth=1.25, capsize=2.2, ms=4.8, label=mlab)

    ax.set_yscale("log")
    ax.set_ylim(0.008, 12.0)
    ax.set_xticks(x_base)
    ax.set_xticklabels(regimes, rotation=18, ha="right")
    ax.set_ylabel(r"Endpoint relative $L^2$ error ($z = 2$)")
    ax.set_title(r"(a) Regime Endpoint Error (95% CI)")
    style_axes(ax, grid="major")
    ax.legend(loc="upper left", ncol=2, fontsize=9.0, columnspacing=0.65, handletextpad=0.30)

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
    ax2.set_ylim(-0.60, 7.15)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(regimes)
    ax2.set_xlabel(r"Paired diff.: HB $-$ Comp. ($< 0$ favors HB)")
    ax2.set_title(r"(b) Paired Bootstrap Contrasts (95% CI)")
    style_axes(ax2, grid="major")
    ax2.legend(loc="upper left", ncol=2, fontsize=9.0, columnspacing=0.65, handletextpad=0.30)

    ortho_callout(
        ax2,
        r"Defect OOD reversal:" + "\n" + r"$+0.0523\;[0.0108,\,0.0928]$",
        xy=(0.0523, 1.0),
        xytext=(0.72, 2.55),
        color=OI["orange"],
        mode="vh",
        fontsize=9.0,
    )

    export_figure(fig, DIR, "fig3", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="T4_v1 six-regime endpoint errors and paired bootstrap contrasts")

if __name__ == "__main__":
    main()
'''

FIG4_CODE = r'''"""Generate Figure 4: ID and Defect-OOD Wave Intensity & Absolute Error Maps."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "_SHARED_Q1_STUDIO_V2"))
from q1_figure_kit import apply_style, export_figure

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
T4 = ROOT / "reproducibility" / "T4_v1_RESULTS"
OV_PDF = ROOT / "overleaf_package" / "fig4.pdf"

def build_data():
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

def main():
    apply_style(preset="elsevier_cassc", base_font=10.0, title_font=10.2, tick_font=9.2, legend_font=9.0)
    id_d, df_d = build_data()
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.35), sharex=True, sharey=True, constrained_layout=True)
    datasets = [
        (rf"ID ($\#{int(id_d['trajectory_id'])}$)", id_d),
        (rf"Defect OOD ($\#{int(df_d['trajectory_id'])}$)", df_d),
    ]

    for r_idx, (r_label, d) in enumerate(datasets):
        t, z = d["t"], d["z"]
        ext = [t.min(), t.max(), z.min(), z.max()]
        ref_int = np.abs(d["reference"]) ** 2
        err_hb = np.abs(d["HirotaBridge"] - d["reference"])
        err_rf = np.abs(d["ResidualFNO"] - d["reference"])
        err_fn = np.abs(d["FNO"] - d["reference"])
        vmax_err = max(float(err_hb.max()), float(err_rf.max()), float(err_fn.max()))

        im0 = axes[r_idx, 0].imshow(ref_int, extent=ext, origin="lower", aspect="auto", cmap="cividis")
        axes[r_idx, 0].set_title(rf"{r_label}" + "\n" + r"Reference $|q|^2$")
        axes[r_idx, 0].axhline(1.0, color="#FFFFFF", ls="--", lw=1.15)
        c0 = fig.colorbar(im0, ax=axes[r_idx, 0], fraction=0.055, pad=0.03)
        c0.ax.tick_params(labelsize=9.0)

        panels = [
            (1, err_hb, "HirotaBridge", "HirotaBridge"),
            (2, err_rf, "Residual-FNO", "ResidualFNO"),
            (3, err_fn, "FNO", "FNO"),
        ]
        for c_idx, mat, title, key in panels:
            im = axes[r_idx, c_idx].imshow(mat, extent=ext, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=vmax_err)
            axes[r_idx, c_idx].axhline(1.0, color="#FFFFFF", ls="--", lw=1.15)
            ep_l2 = float(np.linalg.norm(d[key][-1] - d["reference"][-1]) / np.linalg.norm(d["reference"][-1]))
            axes[r_idx, c_idx].set_title(rf"{title}" + "\n" + rf"($L^2 = {ep_l2:.3f}$)")
            if c_idx == 3:
                c1 = fig.colorbar(im, ax=axes[r_idx, 3], fraction=0.055, pad=0.03)
                c1.set_label(r"$|\widehat{q} - q|$", fontsize=9.5)
                c1.ax.tick_params(labelsize=9.0)

    for ax in axes[:, 0]:
        ax.set_ylabel(r"Distance $z$")
    for ax in axes[1, :]:
        ax.set_xlabel(r"Retarded time $t$")
    axes[0, 0].set_xlim(-10.0, 10.0)

    export_figure(fig, DIR, "fig4", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Space-propagation intensity and error maps")

if __name__ == "__main__":
    main()
'''

FIG5_CODE = r'''"""Generate Figure 5: Mechanism Ablations & Secondary Diagnostic Profile."""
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
'''

FIG6_CODE = r'''"""Generate Figure 6: Batch-1 Accuracy-Cost Pareto Frontier & Batch Amortization."""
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
    apply_style(preset="elsevier_cassc", base_font=10.2, title_font=10.8, tick_font=9.5, legend_font=9.0)
    rt, merged = build_data()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.9, 4.00), constrained_layout=True)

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
            fontsize=9.0,
            bold=(m in {"CenteredSensitivity", "HirotaBridge", "ResidualFNO"}),
        )

    ax.set_xscale("log")
    ax.set_xlim(5.0, 26000.0)
    ax.set_ylim(0.0, 1.50)
    ax.set_xlabel(r"T4 Batch-1 time / traj. (ms, 11 saved $z$)")
    ax.set_ylabel(r"Mean OOD $L^2$ error (5 shifted regimes)")
    ax.set_title(r"(a) Batch-1 Accuracy--Cost Pareto")
    style_axes(ax, grid="both")

    batched_methods = [
        ("HirotaBridge", "HirotaBridge (anchor + branch)", OI["blue"], "o-"),
        ("ResidualFNO", "Residual-FNO (anchor + res.)", OI["orange"], "s--"),
        ("FNO", "FNO (full-map)", OI["sky"], "v-."),
        ("DerivativeFNO", "Derivative-FNO (full-map)", OI["purple"], "P-."),
        ("DeepONet", "DeepONet (full-map)", OI["slate"], "X:"),
    ]
    for mkey, lab, col, fmt in batched_methods:
        sub = rt[rt["method"] == mkey].sort_values("batch_size")
        ax2.loglog(sub["batch_size"], sub["ms_per_trajectory_all_saved_z"], fmt, color=col, lw=1.65, ms=5.2, label=lab)
    cs_ms = float(rt[rt["method"] == "CenteredSensitivity"]["ms_per_trajectory_all_saved_z"].iloc[0])
    anc_ms = float(rt[rt["method"] == "IntegrableAnchor"]["ms_per_trajectory_all_saved_z"].iloc[0])
    ax2.axhline(cs_ms, color=OI["green"], ls="--", lw=1.4, label=rf"Centered sens. ($b=1$: {cs_ms:.0f} ms)")
    ax2.axhline(anc_ms, color=OI["gold"], ls=":", lw=1.4, label=rf"Anchor ($b=1$: {anc_ms:.0f} ms)")
    ax2.set_xticks([1, 16, 64])
    ax2.set_xticklabels(["1", "16", "64"])
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_ylim(0.005, 16000.0)
    ax2.set_xlabel(r"Inference batch size")
    ax2.set_ylabel(r"Measured T4 time / traj. (ms)")
    ax2.set_title(r"(b) Batch Amortization Scaling (T4)")
    style_axes(ax2, grid="both")
    ax2.legend(loc="lower left", fontsize=9.0)

    export_figure(fig, DIR, "fig6", overleaf_pdf=OV_PDF,
                  source_csvs=[DIR / "plot_data.csv"], preset="elsevier_cassc", dpi=600,
                  notes="Accuracy-cost Pareto and batch amortization on T4 profile")

if __name__ == "__main__":
    main()
'''

FIG7_CODE = r'''"""Generate Figure 7: 5-Seed GPU Confirmation (T4_v2 Hirota-NLS & KdV_v2 Perturbed KdV)."""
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
'''

SPECS = [
    ("fig2", FIG2_CODE),
    ("fig3", FIG3_CODE),
    ("fig4", FIG4_CODE),
    ("fig5", FIG5_CODE),
    ("fig6", FIG6_CODE),
    ("fig7", FIG7_CODE),
]

def main():
    for fid, code in SPECS:
        fdir = STUDIO / fid
        fdir.mkdir(parents=True, exist_ok=True)
        for old_name in ("plot.py", "requirements.figure.txt", "figure_spec.json", "caption_and_provenance.md", "caption_en.md"):
            old_p = fdir / old_name
            if old_p.exists():
                old_p.unlink()
        sp = fdir / "script.py"
        sp.write_text(code, encoding="utf-8")
        subprocess.run([PY_EXE, str(sp)], check=True)
        print(f"Built V2 {fid} successfully.", flush=True)

if __name__ == "__main__":
    main()
