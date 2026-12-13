"""Generate Top-Journal Graphic-Rich Figure 1 for 11_J14_HirotaBridge.

Three-layer solver-anchored architecture with two-peak soliton waveform,
Hirota bilinear tau lift node, Strang-RK4 integrable anchor, FFT spectral FNO branch,
comparison residual bar glyph, and plotted adaptive defect-gate contraction curve.
Zero silent fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import OI, apply_style, export_figure


def rbox(ax, x, y, w, h, fc="white", ec=OI["slate"], lw=1.25, r=0.11, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=OI["slate"], lw=1.65, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=6.4,head_width=3.7",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1.0,
            zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def main() -> None:
    apply_style(preset="elsevier_cassc", base_font=12.8, title_font=13.8, tick_font=12.2, legend_font=12.2)

    # Expanded canvas (12.20 x 9.04 in) with wider corridors & vertical breathing room (PrMed >= 8.6 pt, Pr25 >= 8.1 pt at 469 pt)
    fig, ax = plt.subplots(figsize=(12.20, 9.04))
    ax.set_xlim(0.0, 12.20)
    ax.set_ylim(0.0, 9.04)
    ax.axis("off")

    # =========================================================================
    # LAYER 1 (LEFT COLUMN): NEAR-INTEGRABLE PROBLEM & BILINEAR TAU LIFT
    # =========================================================================
    rbox(ax, 0.10, 0.14, 3.62, 8.74, fc="#F8FAFC", ec=OI["blue"], lw=1.35, ls="--", r=0.14, zorder=1)
    rbox(ax, 0.22, 8.28, 3.38, 0.44, fc=OI["blue"], ec="none", r=0.07, zorder=3)
    ax.text(1.91, 8.50, "Layer 1: Problem & Lift", ha="center", va="center", fontsize=13.6, color="white", fontweight="bold", zorder=4)

    # 1A: Query State + Two-Peak Soliton Waveform Glyph
    rbox(ax, 0.22, 5.88, 3.38, 2.22, fc="white", ec=OI["blue"], lw=1.15, r=0.10, zorder=3)
    ax.text(1.91, 7.84, r"1a. Query & Horizon", ha="center", va="center", fontsize=13.4, fontweight="bold", color=OI["blue"], zorder=5)
    ts = np.linspace(-6.0, 6.0, 120)
    sol = 0.72 / np.cosh(1.15 * (ts + 2.2)) + 0.50 / np.cosh(1.3 * (ts - 2.2))
    sx0, sy0, sw, sh = 0.40, 6.74, 3.02, 0.76
    ax.plot([sx0, sx0 + sw], [sy0, sy0], color=OI["slate"], lw=0.95, zorder=4)
    tx_m = sx0 + (ts + 6.0) / 12.0 * sw
    ax.fill_between(tx_m, sy0, sy0 + sol * sh, color=OI["blue_bg"], zorder=4.2)
    ax.plot(tx_m, sy0 + sol * sh, color=OI["blue"], lw=1.60, zorder=5)
    ax.text(sx0 + sw * 0.56, sy0 + sh * 0.96, r"$|q_0(t)|$ / $u_0(x)$", ha="center", va="center", fontsize=12.8, color=OI["blue"], fontweight="bold", zorder=6)
    ax.text(1.91, 6.44, r"Train $0{\leq}z{\leq}1$ | Eval $1{<}z{\leq}2$", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)
    ax.text(1.91, 6.09, r"Fixed params $(\alpha,\beta)$", ha="center", va="center", fontsize=12.6, color=OI["grey"], zorder=5)

    # 1B: Normalized Defect Coordinates (taller h=2.62 with wide breathing room above \sum_{k=1}^3!)
    rbox(ax, 0.22, 2.96, 3.38, 2.62, fc="white", ec=OI["slate"], lw=1.15, r=0.10, zorder=3)
    ax.text(1.91, 5.32, "1b. Normalized Defects", ha="center", va="center", fontsize=13.4, fontweight="bold", color=OI["slate"], zorder=5)
    dchips = [
        (r"$a$ (Att)", 0.30, OI["blue_bg"], OI["blue"]),
        (r"$r$ (Ram)", 1.39, OI["orange_bg"], OI["orange"]),
        (r"$d_4$ (4th)", 2.48, OI["purple_bg"], OI["purple"]),
    ]
    for lbl, cx_d, fc_d, ec_d in dchips:
        rbox(ax, cx_d, 4.56, 1.03, 0.46, fc=fc_d, ec=ec_d, lw=0.95, r=0.06, zorder=4)
        ax.text(cx_d + 0.515, 4.79, lbl, ha="center", va="center", fontsize=12.4, color=ec_d, fontweight="bold", zorder=5)
    ax.text(1.91, 4.18, r"$\varepsilon_k = \delta_k/c_k$ (KdV: 3 defects)", ha="center", va="center", fontsize=12.7, color=OI["slate"], zorder=5)
    ax.text(1.91, 3.40, r"$q_z = \mathcal{H}(q) + \sum_{k=1}^3 \delta_k \mathcal{P}_k(q)$", ha="center", va="center", fontsize=12.8, color=OI["slate"], fontweight="bold", zorder=5)

    # 1C: Periodic Bilinear Tau Lift (with tensor/bilinear lift node)
    rbox(ax, 0.22, 0.30, 3.38, 2.42, fc="white", ec=OI["gold"], lw=1.20, r=0.10, zorder=3)
    ax.text(1.91, 2.46, r"1c. Bilinear $\tau$ & Jet", ha="center", va="center", fontsize=13.4, fontweight="bold", color=OI["gold"], zorder=5)
    ax.add_patch(Circle((0.60, 1.82), 0.22, fc=OI["gold_bg"], ec=OI["gold"], lw=1.30, zorder=5))
    ax.text(0.60, 1.82, r"$\otimes$", ha="center", va="center", fontsize=15.2, color=OI["gold"], fontweight="bold", zorder=6)
    ax.text(2.20, 2.00, r"$q=g/f,\;\sigma_{tt}=|q|^2-\mu$", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)
    ax.text(2.20, 1.60, r"$\int\sigma\,\mathrm{d}t=0$ (0-mean FFT)", ha="center", va="center", fontsize=12.4, color=OI["grey"], zorder=5)
    ax.text(1.91, 1.10, r"$(\tanh\mu,\;\tanh\frac{\sigma}{4},\;\tanh\frac{\sigma_t}{2})$", ha="center", va="center", fontsize=12.6, color=OI["gold"], fontweight="bold", zorder=5)
    ax.text(1.91, 0.60, r"Jet: $\partial_z \eta_k(0)=c_k\mathcal{P}_k(q_0)$", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)

    ortho_arrow(ax, [(1.91, 5.88), (1.91, 5.58)], color=OI["blue"], lw=1.55)

    # =========================================================================
    # LAYER 2 (TOP RIGHT): AUDITED ANCHOR & SOURCE-CONSISTENT FNO
    # Wide 0.66 horizontal corridor [3.72..4.38] & wide 0.84 vertical gap [3.72..4.56]!
    # =========================================================================
    dx = 0.36
    dy2 = 0.28
    rbox(ax, 4.38, 4.56, 7.72, 4.32, fc="#F7FCFB", ec=OI["green"], lw=1.35, ls="--", r=0.14, zorder=1)
    rbox(ax, 4.18 + dx, 8.00 + dy2, 7.40, 0.44, fc=OI["green"], ec="none", r=0.07, zorder=3)
    ax.text(7.88 + dx, 8.22 + dy2, "Layer 2: Audited Integrable Anchor & Source-Consistent FNO", ha="center", va="center", fontsize=13.4, color="white", fontweight="bold", zorder=4)

    # 2A: Audited Integrable Anchor
    rbox(ax, 4.18 + dx, 6.28 + dy2, 3.16, 1.52, fc="white", ec=OI["green"], lw=1.20, r=0.10, zorder=3)
    ax.text(5.76 + dx, 7.52 + dy2, "2a. Audited Anchor", ha="center", va="center", fontsize=13.3, fontweight="bold", color=OI["green"], zorder=5)
    wx = np.linspace(-3, 3, 60)
    wy = 0.46 / np.cosh(1.6 * wx)
    ax.plot(4.30 + dx + (wx + 3) / 6 * 0.68, 6.48 + dy2 + wy, color=OI["green"], lw=1.60, zorder=5)
    ax.text(6.14 + dx, 7.04 + dy2, r"Strang–RK4 ($m{\geq}64$)", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)
    ax.text(6.14 + dx, 6.58 + dy2, "Step-doubling (0 drift)", ha="center", va="center", fontsize=12.6, color=OI["grey"], zorder=5)

    # 2B: Source-Consistent Spectral Branch (FFT Bars Glyph)
    rbox(ax, 4.18 + dx, 4.52 + dy2, 3.16, 1.54, fc="white", ec=OI["blue"], lw=1.20, r=0.10, zorder=3)
    ax.text(5.76 + dx, 5.80 + dy2, "2b. Spectral FNO Branch", ha="center", va="center", fontsize=13.3, fontweight="bold", color=OI["blue"], zorder=5)
    fft_x0, fft_y0 = 4.30 + dx, 4.74 + dy2
    ax.plot([fft_x0, fft_x0 + 0.68], [fft_y0, fft_y0], color=OI["slate"], lw=0.95, zorder=4)
    modes = [0.68, 0.54, 0.42, 0.30, 0.20, 0.11]
    for mi, mv in enumerate(modes):
        rbox(ax, fft_x0 + 0.03 + mi * 0.104, fft_y0, 0.072, mv, fc=OI["blue"], ec="none", r=0.012, zorder=5)
    ax.text(6.14 + dx, 5.34 + dy2, "4-block (28 modes)", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)
    ax.text(6.14 + dx, 4.86 + dy2, r"$z c_k \mathcal{P}_k(q_0) + z^2 \mathcal{C}_{\theta,k}$", ha="center", va="center", fontsize=12.7, color=OI["blue"], fontweight="bold", zorder=5)

    # Summation Node +
    plus_x, plus_y = 7.72 + dx, 6.16 + dy2
    ax.add_patch(Circle((plus_x, plus_y), 0.22, fc=OI["orange_bg"], ec=OI["orange"], lw=1.45, zorder=5))
    ax.text(plus_x, plus_y, r"$+$", ha="center", va="center", fontsize=15.5, color=OI["orange"], fontweight="bold", zorder=6)
    ortho_arrow(ax, [(7.34 + dx, 7.04 + dy2), (plus_x, 7.04 + dy2), (plus_x, plus_y + 0.22)], color=OI["green"], lw=1.55)
    ortho_arrow(ax, [(7.34 + dx, 5.29 + dy2), (plus_x, 5.29 + dy2), (plus_x, plus_y - 0.22)], color=OI["blue"], lw=1.55)

    # 2C: Gated Operator Output + Mini Error Comparison Bar Glyph
    rbox(ax, 8.12 + dx, 4.52 + dy2, 3.46, 3.28, fc="white", ec=OI["orange"], lw=1.25, r=0.10, zorder=3)
    ax.text(9.85 + dx, 7.52 + dy2, "2c. Gated Operator Output", ha="center", va="center", fontsize=13.3, fontweight="bold", color=OI["orange"], zorder=5)
    ax.text(9.85 + dx, 6.98 + dy2, r"$\widehat{q}_{\varepsilon}(z)=\Phi_z^{[m]}(q_0)+\gamma\,\sum_k\,\varepsilon_k\widehat{\rho}_{\theta,k}$", ha="center", va="center", fontsize=12.4, color=OI["slate"], zorder=5)

    # Mini horizontal endpoint error comparison bars (z=2 ID: HirotaBridge 0.107 vs FNO 0.368 vs DeepONet 0.527)
    bx0, by0 = 8.24 + dx, 5.26 + dy2
    bars_data = [("HirotaBridge", 0.107, OI["green"]), ("Full FNO", 0.368, OI["blue"]), ("DeepONet", 0.527, OI["grey"])]
    for bi, (blbl, bval, bcol) in enumerate(bars_data):
        yy = by0 + (2 - bi) * 0.46
        bar_len = (bval / 0.55) * 1.12
        rbox(ax, bx0 + 1.48, yy, bar_len, 0.26, fc=bcol, ec="none", r=0.025, zorder=5)
        ax.text(bx0 + 1.40, yy + 0.13, blbl, ha="right", va="center", fontsize=12.4, color=OI["slate"], zorder=5)
        ax.text(bx0 + 1.54 + bar_len, yy + 0.13, f"{bval:.3f}", ha="left", va="center", fontsize=12.4, color=bcol, fontweight="bold", zorder=5)
    ax.text(9.85 + dx, 4.82 + dy2, r"$z=2$ ID err. | $11.1\times$ speedup", ha="center", va="center", fontsize=12.4, color=OI["grey"], zorder=5)

    ortho_arrow(ax, [(plus_x + 0.22, plus_y), (8.12 + dx, plus_y)], color=OI["orange"], lw=1.65)

    # =========================================================================
    # LAYER 3 (BOTTOM RIGHT): SUPPORT CONTRACTION & VALIDITY LIMIT
    # =========================================================================
    rbox(ax, 4.38, 0.14, 7.72, 3.58, fc="#FAF5FA", ec=OI["purple"], lw=1.35, ls="--", r=0.14, zorder=1)
    # Compact left-aligned banner [4.54..8.98] so vertical green arrow rises cleanly RIGHT of banner at x=9.34!
    rbox(ax, 4.18 + dx, 3.14, 4.44, 0.44, fc=OI["purple"], ec="none", r=0.07, zorder=3)
    ax.text(6.40 + dx, 3.36, "Layer 3: Contraction & Limit", ha="center", va="center", fontsize=13.4, color="white", fontweight="bold", zorder=4)

    # 3A: Base-State Gate
    rbox(ax, 4.18 + dx, 0.32, 2.22, 2.64, fc="white", ec=OI["purple"], lw=1.15, r=0.10, zorder=3)
    ax.text(5.29 + dx, 2.70, "3a. Base-State Gate", ha="center", va="center", fontsize=13.1, fontweight="bold", color=OI["purple"], zorder=5)
    ax.text(5.29 + dx, 2.20, "6 base features", ha="center", va="center", fontsize=12.5, color=OI["slate"], zorder=5)
    ax.text(5.29 + dx, 1.70, r"Compound OOD:", ha="center", va="center", fontsize=12.5, color=OI["grey"], zorder=5)
    ax.text(5.29 + dx, 1.24, r"$0.504 \rightarrow 0.343$", ha="center", va="center", fontsize=13.0, color=OI["purple"], fontweight="bold", zorder=5)
    ax.text(5.29 + dx, 0.72, "Blind to defects", ha="center", va="center", fontsize=12.5, color=OI["orange"], fontweight="bold", zorder=5)

    # 3B: Two-Factor Adaptive Gate + Plotted Gate Attenuation Curve
    rbox(ax, 6.54 + dx, 0.32, 2.88, 2.64, fc="white", ec=OI["green"], lw=1.20, r=0.10, zorder=3)
    ax.text(7.98 + dx, 2.70, "3b. Adaptive Gate", ha="center", va="center", fontsize=13.1, fontweight="bold", color=OI["green"], zorder=5)
    gx0, gy0, gw, gh = 6.74 + dx, 1.38, 2.48, 0.96
    ax.plot([gx0, gx0 + gw], [gy0, gy0], color=OI["slate"], lw=0.95, zorder=4)
    ax.plot([gx0, gx0], [gy0, gy0 + gh], color=OI["slate"], lw=0.95, zorder=4)
    r_vals = np.linspace(0.0, 2.5, 80)
    gam = np.where(r_vals <= 1.0, 1.0, np.exp(-1.1 * (r_vals - 1.0) ** 2) / (1.0 + ((r_vals - 1.0) / 0.6) ** 2))
    ax.add_patch(plt.Rectangle((gx0, gy0), gw * (1.0 / 2.5), gh * 0.88, fc=OI["green_bg"], ec="none", zorder=3.5))
    ax.plot(gx0 + (r_vals / 2.5) * gw, gy0 + gam * gh * 0.85, color=OI["green"], lw=1.80, zorder=5)
    ax.text(gx0 + gw * 0.20, gy0 + gh * 0.44, "ID\n" + r"$\gamma{=}1$", ha="center", va="center", fontsize=12.2, color=OI["green"], fontweight="bold", zorder=6)
    ax.text(gx0 + gw * 0.75, gy0 + gh * 0.68, r"OOD $\gamma{\downarrow}$", ha="center", va="center", fontsize=12.4, color=OI["orange"], fontweight="bold", zorder=6)
    ax.text(7.98 + dx, 1.00, r"Hirota: $0.562{\to}0.314$", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)
    ax.text(7.98 + dx, 0.60, r"KdV: $1.147{\to}0.542$", ha="center", va="center", fontsize=12.6, color=OI["green"], fontweight="bold", zorder=5)

    # 3C: Training-Only & Validity Limit (dashed)
    rbox(ax, 9.56 + dx, 0.32, 2.02, 2.64, fc="white", ec=OI["slate"], lw=1.15, ls="--", r=0.10, zorder=3)
    ax.text(10.57 + dx, 2.70, "3c. Offline/Limit", ha="center", va="center", fontsize=13.0, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(10.57 + dx, 2.18, r"$\eta_k^{[h]}$ ($h{=}0.05$)", ha="center", va="center", fontsize=12.6, color=OI["slate"], zorder=5)
    ax.text(10.57 + dx, 1.70, "Deploy-blocked", ha="center", va="center", fontsize=12.5, color=OI["orange"], fontweight="bold", zorder=5)
    ax.text(10.57 + dx, 1.18, r"$\mathcal{L}_q+0.2\mathcal{L}_\eta$", ha="center", va="center", fontsize=12.7, color=OI["slate"], zorder=5)
    ax.text(10.57 + dx, 0.66, r"$O(\|\mathbf{\delta}\|^2)$ (Thm. 1)", ha="center", va="center", fontsize=12.4, color=OI["grey"], zorder=5)

    # ---- STRICTLY ORTHOGONAL INTER-LAYER CONNECTORS ----
    # Corridor [3.72..4.38]: equal 0.22 clearance -> dark-gray/purple at x=3.94, ochre at x=4.16!
    ortho_arrow(ax, [(3.60, 7.32), (4.18 + dx, 7.32)], color=OI["blue"], lw=1.55)
    ortho_arrow(ax, [(3.60, 4.28), (3.94, 4.28), (3.94, 5.58 + dy2), (4.18 + dx, 5.58 + dy2)], color=OI["slate"], lw=1.55)
    ortho_arrow(ax, [(3.60, 1.98), (4.16, 1.98), (4.16, 4.98 + dy2), (4.18 + dx, 4.98 + dy2)], color=OI["gold"], lw=1.55)
    ortho_arrow(ax, [(3.60, 1.14), (3.94, 1.14), (3.94, 1.64), (4.18 + dx, 1.64)], color=OI["purple"], lw=1.55)

    # Straight clean vertical green arrow from 3b (x=9.34, strictly RIGHT of purple banner ending at 8.98!) straight into 2c!
    # Centered pill at y=4.14 (midpoint of Layer 3 top 3.72 and Layer 2 bottom 4.56) with generous vertical padding!
    ortho_arrow(ax, [(8.98 + dx, 2.96), (8.98 + dx, 4.52 + dy2)], color=OI["green"], lw=1.65)
    ax.text(
        8.98 + dx,
        4.14,
        r"$\gamma\in(0,1]$",
        ha="center",
        va="center",
        fontsize=12.6,
        color=OI["green"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.34,rounding_size=0.10", fc="white", ec=OI["green"], lw=0.90),
        zorder=8,
    )

    # Training-only dashed vertical link
    ortho_arrow(ax, [(10.57 + dx, 2.96), (10.57 + dx, 4.52 + dy2)], color=OI["slate"], lw=1.45, ls="--")
    ax.text(10.57 + dx, 4.14, "offline only", ha="center", va="center", fontsize=12.4, color=OI["slate"], fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.8), zorder=8)

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig1",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig1.pdf",
        preset="elsevier_cassc",
        dpi=300,
        notes="V6 Collision-free typography & routing upgrade of 11_J14 fig1 (PrMed >= 8.6 pt, Pr25 >= 8.1 pt at 469 pt Elsevier width; expanded Box 1b, wide corridor, generously padded gamma pill).",
    )
    print("Generated V6 11_J14 fig1 cleanly.")


if __name__ == "__main__":
    main()
