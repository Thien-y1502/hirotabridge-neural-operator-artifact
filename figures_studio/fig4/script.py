"""Generate Figure 4: ID and Defect-OOD Wave Intensity & Absolute Error Maps."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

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
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.25), sharex=True, sharey=True, constrained_layout=True)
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
        if r_idx == 0:
            axes[r_idx, 0].set_title(r"Reference $|q|^2$")
        axes[r_idx, 0].axhline(1.0, color="#FFFFFF", ls="--", lw=1.15)
        axes[r_idx, 0].text(-9.2, 1.07, r"$z=1$", color="#FFFFFF", fontsize=8.5, fontweight="bold")
        axes[r_idx, 0].text(
            -0.38, 0.50, r_label,
            transform=axes[r_idx, 0].transAxes,
            rotation=90, va="center", ha="center",
            fontsize=9.8, fontweight="bold", color="#111827",
        )
        c0 = fig.colorbar(im0, ax=axes[r_idx, 0], fraction=0.055, pad=0.03)
        c0.set_label(r"$|q|^2$", fontsize=9.2)
        c0.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        c0.ax.tick_params(labelsize=8.8)

        panels = [
            (1, err_hb, "HirotaBridge", "HirotaBridge"),
            (2, err_rf, "Residual-FNO", "ResidualFNO"),
            (3, err_fn, "FNO", "FNO"),
        ]
        for c_idx, mat, title, key in panels:
            im = axes[r_idx, c_idx].imshow(mat, extent=ext, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=vmax_err)
            axes[r_idx, c_idx].axhline(1.0, color="#FFFFFF", ls="--", lw=1.15)
            ep_l2 = float(np.linalg.norm(d[key][-1] - d["reference"][-1]) / np.linalg.norm(d["reference"][-1]))
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(rf"{title}" + "\n" + rf"($L^2 = {ep_l2:.3f}$)")
            else:
                axes[r_idx, c_idx].set_title(rf"($L^2 = {ep_l2:.3f}$)")
            if c_idx == 3:
                c1 = fig.colorbar(im, ax=axes[r_idx, 3], fraction=0.055, pad=0.03)
                c1.set_label(r"$|\widehat{q} - q|$", fontsize=9.2)
                c1.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
                c1.ax.tick_params(labelsize=8.8)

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
