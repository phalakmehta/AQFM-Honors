#!/usr/bin/env python3
"""Generate publication-grade vector architecture figure (paper/figures/fig_model.pdf).

Visual style follows top-tier ML / atmospheric foundation model conventions
(PatchTST, AirFormer, Aurora): clean modular containers, visual tensor/patch
icons, orthogonal routing, minimal crisp typography, and exact alignment with
aqfm/model.py, aqfm/layers.py, and aqfm/config.py (v2-M / v2-M-S).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
import numpy as np

os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "."), "mpl")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe academic palette (muted, high-contrast)
C_NAVY   = "#1E3A5F"
C_BLUE   = "#2B6CB0"
C_BLUE_L = "#EBF4FF"
C_TEAL   = "#0F766E"
C_TEAL_L = "#E6FFFA"
C_PURP   = "#5B21B6"
C_PURP_L = "#F3E8FF"
C_AMBER  = "#B45309"
C_AMB_L  = "#FEF3C7"
C_CORAL  = "#C2410C"
C_COR_L  = "#FFF7ED"
C_SLATE  = "#334155"
C_MUTED  = "#64748B"
C_BORDER = "#CBD5E1"
C_BG     = "#F8FAFC"


def box(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=1.0, r=0.9, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=1.2, style="-|>", rad=0.0, z=4, ls="-"):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=9.5,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=z,
    )
    ax.add_patch(a)
    return a


def elbow_arrow(ax, pts, color=C_SLATE, lw=1.3, z=4):
    """Draw clean orthogonal polyline ending with an arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="round", zorder=z)
    arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, z=z)


def draw_panel_a(ax):
    # Outer container
    box(ax, 1.0, 44.0, 98.0, 40.0, fc="#FFFFFF", ec=C_BORDER, lw=1.1, r=1.2, z=1)
    ax.text(2.4, 82.0, "(a) End-to-End AQFM v2-M / v2-M-S Architecture",
            fontsize=9.5, fontweight="bold", color=C_NAVY, va="center", zorder=5)
    ax.text(97.5, 82.0, "4.57M params  |  $d=256$, 8 heads, $d_{\\mathrm{ff}}=512$",
            fontsize=7.3, color=C_MUTED, ha="right", va="center", zorder=5)

    # ---- TOP ROW: ENCODER TRACK (y = 63.5 .. 79.0) ----
    y0, h = 64.0, 15.2

    # 1. Multi-station context
    box(ax, 2.3, y0, 15.2, h, fc=C_BG, ec=C_BORDER, r=0.8)
    ax.text(9.9, y0 + h - 1.6, "Multi-Station Context", fontsize=7.8, fontweight="bold", color=C_NAVY, ha="center")
    # Mini 3D tensor schematic
    for k, dx in enumerate([0.6, 0.3, 0.0]):
        rect = Rectangle((6.2 + dx, y0 + 8.0 + dx * 0.8), 6.8, 3.8,
                         facecolor=C_BLUE_L if k == 2 else "#DBEAFE", edgecolor=C_BLUE, lw=0.7, zorder=3 + k)
        ax.add_patch(rect)
    ax.text(9.6, y0 + 9.9, "$(S, C, T)$", fontsize=7.0, color=C_NAVY, ha="center", va="center", zorder=7)
    ax.text(9.9, y0 + 5.7, "$S\\leq 12$ stations ($\\leq 100$ km)", fontsize=6.4, color=C_SLATE, ha="center")
    ax.text(9.9, y0 + 3.9, "$C=20$ ch, $T=512$ (128 h)", fontsize=6.4, color=C_SLATE, ha="center")
    ax.text(9.9, y0 + 1.9, "Mask $M \\in \\{0,1\\}$", fontsize=6.4, color=C_CORAL, fontweight="bold", ha="center")

    arrow(ax, 17.5, y0 + h / 2, 19.8, y0 + h / 2, color=C_BLUE)

    # 2. MaskedRevIN
    box(ax, 19.8, y0, 16.4, h, fc=C_BLUE_L, ec=C_BLUE, lw=1.0, r=0.8)
    ax.text(28.0, y0 + h - 1.6, "MaskedRevIN", fontsize=7.8, fontweight="bold", color=C_NAVY, ha="center")
    ax.text(28.0, y0 + 11.1, "$\\log(1+x)$ on right-skewed ch.", fontsize=6.3, color=C_SLATE, ha="center")
    ax.text(28.0, y0 + 8.9, "Visible-only $(\\mu_{s,c},\\, \\sigma_{s,c})$", fontsize=6.7, color=C_NAVY, ha="center")
    box(ax, 20.9, y0 + 3.6, 14.2, 4.1, fc="#FFFFFF", ec=C_BLUE, lw=0.6, r=0.4, z=3)
    ax.text(28.0, y0 + 6.1, "If $N_{\\mathrm{obs}}<16$: global $(\\mu,\\sigma)$", fontsize=6.1, color=C_CORAL, ha="center", zorder=4)
    ax.text(28.0, y0 + 4.3, "Floor $\\sigma \\geq 0.1\\sigma_{\\mathrm{global}}$", fontsize=6.1, color=C_SLATE, ha="center", zorder=4)
    ax.text(28.0, y0 + 1.5, "$\\tilde{x} = m\\cdot(x-\\mu)/\\sigma$", fontsize=6.6, color=C_BLUE, fontweight="bold", ha="center")

    arrow(ax, 36.2, y0 + h / 2, 38.5, y0 + h / 2, color=C_BLUE)

    # 3. Patch Tokenizer (PatchTST style bars)
    box(ax, 38.5, y0, 19.5, h, fc=C_TEAL_L, ec=C_TEAL, lw=1.0, r=0.8)
    ax.text(48.25, y0 + h - 1.6, "Patch Tokenizer", fontsize=7.8, fontweight="bold", color=C_TEAL, ha="center")
    # Mini patch blocks icon
    px0 = 40.3
    for i in range(6):
        fc = "#99F6E4" if i != 2 else "#FDE68A"
        ec = C_TEAL if i != 2 else C_AMBER
        r = Rectangle((px0 + i * 2.65, y0 + 10.1), 2.3, 2.2, facecolor=fc, edgecolor=ec, lw=0.7, zorder=3)
        ax.add_patch(r)
    ax.text(48.25, y0 + 8.5, "$P=16$ steps (4 h) $\\rightarrow N_p=32$", fontsize=6.4, color=C_SLATE, ha="center")
    ax.text(48.25, y0 + 6.4, "$W_p[\\tilde{x}_p \\,|\\, m_p] + e_{\\mathrm{chan}} + e_{\\mathrm{pos}}$", fontsize=6.4, color=C_NAVY, ha="center")
    ax.text(48.25, y0 + 4.4, "$+\\,e_{\\mathrm{time}}(t_p) + e_{\\mathrm{gap}}(\\Delta\\tau)$", fontsize=6.4, color=C_NAVY, ha="center")
    box(ax, 39.8, y0 + 1.1, 16.9, 2.3, fc=C_AMB_L, ec=C_AMBER, lw=0.6, r=0.35, z=3)
    ax.text(48.25, y0 + 2.25, "$+\\,e_{\\mathrm{season}}(s_{\\mathrm{regime}})$  [v2-M-S, 4 regimes]", fontsize=6.0, color=C_AMBER, fontweight="bold", ha="center", va="center", zorder=4)

    arrow(ax, 58.0, y0 + h / 2, 60.3, y0 + h / 2, color=C_TEAL)

    # 4. Axial Encoder x2
    box(ax, 60.3, y0, 18.2, h, fc=C_PURP_L, ec=C_PURP, lw=1.0, r=0.8)
    ax.text(69.4, y0 + h - 1.6, "Axial Encoder ($\\times 2$)", fontsize=7.8, fontweight="bold", color=C_PURP, ha="center")
    pills = [
        ("Temporal MHA ($N_p$)", C_BLUE_L, C_BLUE),
        ("Channel MHA ($C$)", C_TEAL_L, C_TEAL),
        ("Spatial MHA ($S$) + $B_{ij}$", C_COR_L, C_CORAL),
    ]
    for idx, (lbl, fc, ec) in enumerate(pills):
        py = y0 + 9.9 - idx * 2.7
        box(ax, 61.6, py, 15.6, 2.2, fc=fc, ec=ec, lw=0.7, r=0.4, z=3)
        ax.text(69.4, py + 1.1, lbl, fontsize=6.3, fontweight="bold", color=ec, ha="center", va="center", zorder=4)
    ax.text(69.4, y0 + 2.5, "Pre-LN + FFN ($d_{\\mathrm{ff}}=512$)", fontsize=6.2, color=C_SLATE, ha="center")
    ax.text(69.4, y0 + 0.9, "$\\mathcal{O}(SCN_p(S+C+N_p))$", fontsize=6.0, color=C_MUTED, ha="center")

    arrow(ax, 78.5, y0 + h / 2, 80.8, y0 + h / 2, color=C_PURP)

    # 5. Perceiver Station Pooler
    box(ax, 80.8, y0, 16.9, h, fc=C_AMB_L, ec=C_AMBER, lw=1.0, r=0.8)
    ax.text(89.25, y0 + h - 1.6, "Station Pooler", fontsize=7.8, fontweight="bold", color=C_AMBER, ha="center")
    ax.text(89.25, y0 + 11.0, "Perceiver CrossMHA + FFN", fontsize=6.3, color=C_SLATE, ha="center")
    # Latent dots row
    for i in range(8):
        c = Circle((83.1 + i * 1.75, y0 + 8.3), 0.55, facecolor=C_AMBER, edgecolor="#FFFFFF", lw=0.6, zorder=4)
        ax.add_patch(c)
    ax.text(89.25, y0 + 6.2, "$K_{\\mathrm{lat}}=8$ latents / station", fontsize=6.5, fontweight="bold", color=C_NAVY, ha="center")
    ax.text(89.25, y0 + 4.3, "$C\\times N_p=640 \\rightarrow 8$ vectors", fontsize=6.2, color=C_SLATE, ha="center")
    ax.text(89.25, y0 + 1.8, "$\\mathbf{Z}_{\\mathrm{lat}} \\in \\mathbb{R}^{B \\times 8S \\times d}$", fontsize=6.8, fontweight="bold", color=C_AMBER, ha="center")

    # ---- BOTTOM ROW: QUERY -> DECODER -> HEAD (y = 45.6 .. 60.4) ----
    y1, h1 = 45.6, 14.8

    # 6. Query Generator
    box(ax, 2.3, y1, 31.2, h1, fc=C_COR_L, ec=C_CORAL, lw=1.0, r=0.8)
    ax.text(17.9, y1 + h1 - 1.6, "Query Generator (Forecast $h>0$ & Impute $h<0$)",
            fontsize=7.6, fontweight="bold", color=C_CORAL, ha="center")
    ax.text(17.9, y1 + 10.8, "$\\mathbf{q} = q_{\\mathrm{chan}}(c) + q_{\\mathrm{task}} + q_{\\mathrm{pos}}(s) + \\mathrm{LeadEmb}(h) + q_{\\mathrm{time}}(t_0+h)$",
            fontsize=6.4, color=C_NAVY, ha="center")
    ax.text(17.9, y1 + 8.3, "$+\\,W_{\\mathrm{met}}\\mathbf{w}_{\\mathrm{ERA5}}(h)$  (optional future weather)",
            fontsize=6.3, color=C_SLATE, ha="center")
    ax.text(17.9, y1 + 6.0, "$+\\,W_{\\mathrm{last}}[\\tilde{x}_{\\mathrm{last}},\\, \\log(1+\\tau_{\\mathrm{age}}),\\, \\mathbb{I}_{\\mathrm{valid}}]$  (latest anchor obs.)",
            fontsize=6.3, color=C_BLUE, fontweight="bold", ha="center")
    box(ax, 3.1, y1 + 1.2, 29.6, 3.3, fc=C_AMB_L, ec=C_AMBER, lw=0.6, r=0.4, z=3)
    ax.text(17.9, y1 + 2.85, "$+\\,q_{\\mathrm{season}}(s_{\\mathrm{regime}})$ [v2-M-S]  |  5 pollutants, 15-min steps",
            fontsize=5.8, color=C_AMBER, fontweight="bold", ha="center", va="center", zorder=4)

    arrow(ax, 33.5, y1 + h1 / 2, 36.8, y1 + h1 / 2, color=C_CORAL)

    # 7. Query-Based Decoder x2
    box(ax, 36.8, y1, 26.8, h1, fc=C_PURP_L, ec=C_PURP, lw=1.0, r=0.8)
    ax.text(50.2, y1 + h1 - 1.6, "Query-Based Decoder ($\\times 2$)", fontsize=7.8, fontweight="bold", color=C_PURP, ha="center")
    box(ax, 38.4, y1 + 9.3, 23.6, 3.0, fc="#FFFFFF", ec=C_BLUE, lw=0.7, r=0.4, z=3)
    ax.text(50.2, y1 + 10.8, "1. Query Self-MHA (cross-target coupling)", fontsize=6.4, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=4)
    box(ax, 38.4, y1 + 5.6, 23.6, 3.0, fc=C_AMB_L, ec=C_AMBER, lw=0.8, r=0.4, z=3)
    ax.text(50.2, y1 + 7.1, "2. Cross-MHA (Keys/Values: $\\mathbf{Z}_{\\mathrm{lat}}$)", fontsize=6.4, fontweight="bold", color=C_AMBER, ha="center", va="center", zorder=4)
    box(ax, 38.4, y1 + 1.9, 23.6, 3.0, fc="#FFFFFF", ec=C_SLATE, lw=0.7, r=0.4, z=3)
    ax.text(50.2, y1 + 3.4, "3. Pre-LN + FFN ($d_{\\mathrm{ff}}=512$) $\\rightarrow \\mathbf{h}$", fontsize=6.4, color=C_SLATE, ha="center", va="center", zorder=4)

    # Clean orthogonal routing from Pooler (x=89.25, y=64.0) to Decoder Cross-MHA (x=50.2, y=60.4)
    elbow_arrow(ax, [(89.25, 64.0), (89.25, 62.2), (50.2, 62.2), (50.2, 60.4)], color=C_AMBER, lw=1.5, z=5)
    ax.text(70.0, 62.9, "Station summary latents $\\mathbf{Z}_{\\mathrm{lat}}$ ($8S$ tokens)",
            fontsize=6.4, fontweight="bold", color=C_AMBER, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none"), zorder=6)

    arrow(ax, 63.6, y1 + h1 / 2, 66.8, y1 + h1 / 2, color=C_PURP)

    # 8. Mixture Head & Residual Anchor Gate
    box(ax, 66.8, y1, 30.9, h1, fc=C_BLUE_L, ec=C_BLUE, lw=1.0, r=0.8)
    ax.text(82.25, y1 + h1 - 1.6, "Mixture Head & Anchor Gate", fontsize=7.8, fontweight="bold", color=C_NAVY, ha="center")
    # Mini 3-GMM curve graphic on right side
    gx = np.linspace(-2.2, 2.2, 120)
    gy = (0.45 * np.exp(-0.5 * ((gx + 0.8) / 0.45) ** 2)
          + 0.75 * np.exp(-0.5 * ((gx - 0.1) / 0.4) ** 2)
          + 0.35 * np.exp(-0.5 * ((gx - 1.0) / 0.5) ** 2))
    gx_p = 88.5 + (gx + 2.2) / 4.4 * 7.8
    gy_p = y1 + 8.0 + gy * 4.0
    ax.fill_between(gx_p, y1 + 8.0, gy_p, color=C_BLUE, alpha=0.22, zorder=3)
    ax.plot(gx_p, gy_p, color=C_NAVY, lw=1.1, zorder=4)
    ax.text(92.4, y1 + 6.9, "3-GMM", fontsize=6.0, fontweight="bold", color=C_NAVY, ha="center")

    ax.text(77.3, y1 + 10.6, "Linear anchor gate (zero-init):", fontsize=6.3, fontweight="bold", color=C_CORAL, ha="center")
    ax.text(77.3, y1 + 8.7, "$\\hat{\\mu}_k = \\mu_k + (W_g \\mathbf{h}+b_g)\\cdot\\tilde{x}_{\\mathrm{anchor}}$", fontsize=6.4, color=C_NAVY, ha="center")
    ax.text(77.3, y1 + 6.7, "$\\log\\sigma_k \\in [-7, 3]$; $\\exp(z\\sigma+\\mu)-1$", fontsize=6.2, color=C_SLATE, ha="center")
    ax.text(82.25, y1 + 4.3, "Physical bound: $\\widehat{\\mathrm{PM}}_{2.5} = \\widehat{\\mathrm{PM}}_{10}\\cdot\\sigma(\\mathrm{frac})$; direct $\\mathrm{NO}_2$",
            fontsize=6.2, fontweight="bold", color=C_TEAL, ha="center")
    ax.text(82.25, y1 + 1.8, "Loss: $\\mathcal{L}_{\\mathrm{NLL}} + 0.5\\,\\mathcal{L}_{\\mathrm{CRPS}} + 0.25\\,\\mathcal{L}_{\\mathrm{CRPS, rebuilt}}$",
            fontsize=6.4, fontweight="bold", color=C_CORAL, ha="center")


def draw_panel_b(ax):
    box(ax, 1.0, 1.5, 48.5, 41.2, fc="#FFFFFF", ec=C_BORDER, lw=1.1, r=1.2, z=1)
    ax.text(2.4, 40.7, "(b) Axial Attention & Wind-Advection Spatial Bias ($B_{ij}$)",
            fontsize=9.2, fontweight="bold", color=C_NAVY, va="center", zorder=5)

    # Left subpanel: 3 Axial Steps visually
    box(ax, 2.3, 3.0, 18.2, 35.8, fc=C_BG, ec=C_BORDER, lw=0.9, r=0.8)
    ax.text(11.4, 37.0, "Axial Block ($\\mathbf{H} \\in \\mathbb{R}^{S\\times C\\times N_p\\times d}$)",
            fontsize=7.2, fontweight="bold", color=C_PURP, ha="center")

    # 1. Temporal
    box(ax, 3.4, 28.0, 16.0, 7.2, fc=C_BLUE_L, ec=C_BLUE, lw=0.8, r=0.5)
    ax.text(11.4, 33.6, "1. Temporal Self-MHA", fontsize=6.9, fontweight="bold", color=C_NAVY, ha="center")
    for k in range(5):
        ax.add_patch(Rectangle((5.0 + k * 2.6, 30.2), 2.0, 1.7, fc="#93C5FD", ec=C_BLUE, lw=0.6, zorder=4))
    arrow(ax, 6.0, 31.9, 13.8, 31.9, color=C_NAVY, lw=0.8, rad=-0.35, z=5)
    ax.text(11.4, 28.8, "Across $N_p=32$ patches (4 h)", fontsize=5.9, color=C_SLATE, ha="center")

    arrow(ax, 11.4, 28.0, 11.4, 26.2, color=C_SLATE, lw=1.0)

    # 2. Channel
    box(ax, 3.4, 19.0, 16.0, 7.2, fc=C_TEAL_L, ec=C_TEAL, lw=0.8, r=0.5)
    ax.text(11.4, 24.6, "2. Channel Self-MHA", fontsize=6.9, fontweight="bold", color=C_TEAL, ha="center")
    for k, ch in enumerate(["PM", "O$_3$", "NO$_x$", "Met"]):
        ax.add_patch(Rectangle((4.4 + k * 3.55, 21.1), 3.1, 1.8, fc="#99F6E4", ec=C_TEAL, lw=0.6, zorder=4))
        ax.text(5.95 + k * 3.55, 22.0, ch, fontsize=5.4, color=C_NAVY, ha="center", va="center", zorder=5)
    ax.text(11.4, 19.8, "Photochemical & met. coupling ($C=20$)", fontsize=5.8, color=C_SLATE, ha="center")

    arrow(ax, 11.4, 19.0, 11.4, 17.2, color=C_SLATE, lw=1.0)

    # 3. Spatial + Lag
    box(ax, 3.4, 9.6, 16.0, 7.6, fc=C_COR_L, ec=C_CORAL, lw=0.9, r=0.5)
    ax.text(11.4, 15.6, "3. Spatial MHA + $B_{ij}$", fontsize=6.9, fontweight="bold", color=C_CORAL, ha="center")
    ax.text(11.4, 13.5, "Keys: $S$ current + $S$ lagged ($t-1$)", fontsize=6.0, color=C_NAVY, ha="center")
    ax.text(11.4, 11.8, "+ learnable Spatial Sink token", fontsize=6.0, color=C_SLATE, ha="center")
    ax.text(11.4, 10.2, "($2S+1$ keys; 30% neighbor drop)", fontsize=5.7, color=C_MUTED, ha="center")

    arrow(ax, 11.4, 9.6, 11.4, 7.9, color=C_SLATE, lw=1.0)

    # 4. FFN
    box(ax, 3.4, 3.8, 16.0, 4.1, fc="#FFFFFF", ec=C_SLATE, lw=0.8, r=0.5)
    ax.text(11.4, 6.2, "4. Pre-LN FFN", fontsize=6.7, fontweight="bold", color=C_SLATE, ha="center")
    ax.text(11.4, 4.5, "GELU, $d_{\\mathrm{ff}}=512$, Dropout 0.3", fontsize=5.9, color=C_MUTED, ha="center")

    arrow(ax, 19.4, 13.4, 21.8, 13.4, color=C_CORAL, lw=1.3)

    # Right subpanel: Atmospheric Geometry & Bias B_ij
    box(ax, 21.8, 3.0, 26.4, 35.8, fc=C_COR_L, ec=C_CORAL, lw=0.9, r=0.8)
    ax.text(35.0, 37.0, "Physics-Guided Wind Bias ($B_{ij}$)", fontsize=7.6, fontweight="bold", color=C_CORAL, ha="center")

    # Geometry diagram box
    box(ax, 23.0, 21.6, 24.0, 14.0, fc="#FFFFFF", ec=C_BORDER, lw=0.8, r=0.6, z=3)
    # Nodes: anchor i, upwind j_up, crosswind j_side, sink
    xi, yi = 33.8, 26.8
    xj, yj = 26.6, 31.2
    xk, yk = 41.8, 30.8
    xs, ys = 42.5, 24.0

    # Edges with transport weight
    arrow(ax, xj + 1.1, yj - 0.65, xi - 1.2, yi + 0.7, color=C_CORAL, lw=2.4, z=4)
    arrow(ax, xk - 1.1, yk - 0.55, xi + 1.2, yi + 0.6, color=C_MUTED, lw=0.9, ls="--", z=4)
    arrow(ax, xs - 1.1, ys + 0.35, xi + 1.2, yi - 0.4, color=C_MUTED, lw=0.9, ls=":", z=4)

    # Wind vector (blowing from NW -> SE, so j is directly upwind!)
    arrow(ax, 23.8, 33.8, 28.0, 31.3, color=C_TEAL, lw=2.0, z=6)
    ax.text(25.3, 34.3, "Wind $\\mathbf{v}_w$", fontsize=6.4, fontweight="bold", color=C_TEAL, ha="center", zorder=7)

    # Station circles
    ax.add_patch(Circle((xi, yi), 1.35, fc=C_BLUE, ec=C_NAVY, lw=1.0, zorder=6))
    ax.text(xi, yi, "$i$", color="#FFFFFF", fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=7)
    ax.text(xi, yi - 2.3, "Anchor ($q$)", fontsize=5.8, fontweight="bold", color=C_NAVY, ha="center", zorder=7)

    ax.add_patch(Circle((xj, yj), 1.2, fc=C_CORAL, ec="#7C2D12", lw=0.9, zorder=6))
    ax.text(xj, yj, "$j$", color="#FFFFFF", fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=7)
    ax.text(xj - 0.6, yj - 2.6, "Upwind\n($\\cos\\Delta\\theta\\approx 1$)", fontsize=5.6, color=C_CORAL, ha="center", va="top", zorder=7)

    ax.add_patch(Circle((xk, yk), 1.05, fc="#E2E8F0", ec=C_SLATE, lw=0.8, zorder=6))
    ax.text(xk, yk, "$k$", color=C_SLATE, fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=7)
    ax.text(xk, yk + 1.7, "Downwind", fontsize=5.6, color=C_MUTED, ha="center", zorder=7)

    ax.add_patch(Circle((xs, ys), 1.0, fc="#F1F5F9", ec=C_SLATE, lw=0.8, ls="--", zorder=6))
    ax.text(xs, ys, "$\\varnothing$", color=C_SLATE, fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=7)
    ax.text(xs, ys - 1.8, "Spatial Sink", fontsize=5.6, color=C_MUTED, ha="center", zorder=7)

    ax.text(31.2, 30.7, "$d_{ij}\\leq 100$ km", fontsize=5.9, color=C_NAVY, ha="center", zorder=7)

    # 11 Bias features cleanly grouped
    box(ax, 23.0, 10.6, 24.0, 10.1, fc="#FFFFFF", ec=C_CORAL, lw=0.7, r=0.6, z=3)
    ax.text(35.0, 19.2, "11 Transport Invariants $\\mathbf{f}_{ij}^{(l)}$ ($l \\in \\{0, 1\\}$):",
            fontsize=6.5, fontweight="bold", color=C_NAVY, ha="center", zorder=4)
    ax.text(35.0, 17.1, "$\\bullet$ Distance & kernels: $\\log(1+d_{ij}),\\; e^{-d_{ij}/\\lambda_m}$ (3, 10, 40 km)",
            fontsize=5.9, color=C_SLATE, ha="center", zorder=4)
    ax.text(35.0, 15.1, "$\\bullet$ Wind bearing: $\\cos\\Delta\\theta_{ij},\\; \\sin\\Delta\\theta_{ij},\\; v_w,\\; v_w\\cos\\Delta\\theta_{ij}$",
            fontsize=5.9, color=C_SLATE, ha="center", zorder=4)
    ax.text(35.0, 13.1, "$\\bullet$ Advection delay: $\\tau_{\\mathrm{adv}} = \\frac{d_{ij}\\cos\\Delta\\theta}{3.6\\max(v_w,0.5)},\\; \\tanh(\\tau_{\\mathrm{adv}}/24)$",
            fontsize=5.9, color=C_TEAL, fontweight="bold", ha="center", zorder=4)
    ax.text(35.0, 11.2, "$\\bullet$ Lag match ($l=1$): $l,\\; \\exp\\!(-\\frac{1}{2}((\\tau_{\\mathrm{adv}}-4l)/4)^2)$",
            fontsize=5.9, color=C_CORAL, ha="center", zorder=4)

    box(ax, 23.0, 4.0, 24.0, 5.7, fc=C_AMB_L, ec=C_AMBER, lw=0.8, r=0.6, z=3)
    ax.text(35.0, 7.9, "$\\mathrm{MLP}_{\\mathrm{bias}}(\\mathbf{f}_{ij}^{(l)}) \\rightarrow B_{ij}^{(l)} \\in \\mathbb{R}^{N_p\\times h\\times S\\times (2S)}$",
            fontsize=6.4, fontweight="bold", color=C_NAVY, ha="center", zorder=4)
    ax.text(35.0, 5.3, "$\\alpha_{ij} = \\mathrm{softmax}(\\mathbf{q}_i\\mathbf{k}_j^T/\\sqrt{d_k} + B_{ij})$   (+ sink logit $\\beta_{\\mathrm{sink}}$)",
            fontsize=6.2, color=C_AMBER, fontweight="bold", ha="center", zorder=4)


def draw_panel_c(ax):
    box(ax, 50.5, 1.5, 48.5, 41.2, fc="#FFFFFF", ec=C_BORDER, lw=1.1, r=1.2, z=1)
    ax.text(51.9, 40.7, "(c) Dual Forecast/Impute Timeline, Anchor Gate & Calibration",
            fontsize=9.2, fontweight="bold", color=C_NAVY, va="center", zorder=5)

    # Top schematic: Timeline (-128h -> t0 -> +72h)
    box(ax, 51.9, 17.5, 45.7, 21.3, fc=C_BG, ec=C_BORDER, lw=0.9, r=0.8)
    ax.text(74.75, 37.0, "Unified Context-Imputation & Probabilistic Forecasting Horizon",
            fontsize=7.3, fontweight="bold", color=C_NAVY, ha="center")

    # Axis inside timeline box: x from 54.0 to 95.5, y baseline 22.0
    x_left, x_t0, x_right = 54.0, 78.0, 95.5
    y_base = 21.2
    # Outage shaded span (-64h to -40h)
    ax.add_patch(Rectangle((63.0, y_base), 5.2, 13.5, facecolor="#FEF08A", alpha=0.55, zorder=2))
    ax.text(65.6, 33.6, "Masked outage\n($h < 0$ impute)", fontsize=5.8, color=C_AMBER, fontweight="bold", ha="center", va="top", zorder=5)

    # Forecast shaded span (t0 to +72h)
    ax.add_patch(Rectangle((x_t0, y_base), x_right - x_t0, 13.5, facecolor="#DBEAFE", alpha=0.45, zorder=2))
    ax.text((x_t0 + x_right) / 2, 33.6, "Forecast horizon ($h \\in [1, 72\\,\\mathrm{h}]$)\n3-GMM fan + median", fontsize=5.8, color=C_BLUE, fontweight="bold", ha="center", va="top", zorder=5)

    # Synthetic clean air-quality curve
    t_hist = np.linspace(x_left, x_t0, 180)
    y_hist = 27.0 + 2.4 * np.sin((t_hist - x_left) * 0.65) + 0.7 * np.cos((t_hist - x_left) * 1.4)
    vis = (t_hist < 63.0) | (t_hist > 68.2)
    ax.plot(t_hist[t_hist <= 63.0], y_hist[t_hist <= 63.0], color=C_NAVY, lw=1.3, zorder=4)
    ax.plot(t_hist[(t_hist >= 63.0) & (t_hist <= 68.2)], y_hist[(t_hist >= 63.0) & (t_hist <= 68.2)],
            color=C_AMBER, lw=1.2, ls=":", zorder=4)
    ax.plot(t_hist[t_hist >= 68.2], y_hist[t_hist >= 68.2], color=C_NAVY, lw=1.3, zorder=4)

    # Anchor dot at t0
    y_anc = y_hist[-1]
    ax.plot([x_t0, x_t0], [y_base, 34.7], color=C_CORAL, lw=1.0, ls="--", zorder=3)
    ax.add_patch(Circle((x_t0, y_anc), 0.55, fc=C_CORAL, ec="#FFFFFF", lw=0.8, zorder=6))
    ax.text(x_t0 - 1.1, 31.6, "Anchor $\\tilde{x}_{\\mathrm{last}}$", fontsize=6.1, fontweight="bold", color=C_CORAL, ha="right", zorder=6)
    arrow(ax, x_t0 - 1.0, 31.2, x_t0 - 0.3, y_anc + 0.45, color=C_CORAL, lw=0.9, z=6)

    # Forecast median + 50% / 90% uncertainty fan
    t_fut = np.linspace(x_t0, x_right, 100)
    dt = (t_fut - x_t0) / (x_right - x_t0)
    y_med = y_anc * np.exp(-1.5 * dt) + (27.4 + 2.0 * np.sin((t_fut - x_left) * 0.65)) * (1 - np.exp(-1.5 * dt))
    spread = 0.5 + 3.2 * (dt ** 0.65)
    ax.fill_between(t_fut, y_med - spread, y_med + spread, color=C_BLUE, alpha=0.18, zorder=3)
    ax.fill_between(t_fut, y_med - 0.5 * spread, y_med + 0.5 * spread, color=C_BLUE, alpha=0.30, zorder=3)
    ax.plot(t_fut, y_med, color=C_BLUE, lw=1.5, zorder=5)

    # Timeline axis & ticks
    ax.plot([x_left, x_right], [y_base, y_base], color=C_SLATE, lw=0.9, zorder=4)
    for tx, lbl in [(x_left, "-128 h"), (66.0, "-64 h"), (x_t0, "$t_0$"), (83.8, "+24 h"), (x_right, "+72 h")]:
        ax.plot([tx, tx], [y_base - 0.4, y_base], color=C_SLATE, lw=0.8, zorder=4)
        ax.text(tx, y_base - 1.6, lbl, fontsize=6.0, color=C_SLATE, ha="center", va="center")

    # Bottom two clean mechanism cards
    # Card 1: Residual Anchor Gating
    box(ax, 51.9, 3.0, 22.3, 13.3, fc=C_COR_L, ec=C_CORAL, lw=0.9, r=0.8)
    ax.text(63.05, 14.5, "Residual Anchor Gate", fontsize=7.3, fontweight="bold", color=C_CORAL, ha="center")
    ax.text(63.05, 12.1, "$\\hat{\\mu}_{k,p,s}(h) = \\mu_{k,p,s}(h) + g_s(\\mathbf{h})\\cdot\\tilde{x}_{\\mathrm{anchor}}$",
            fontsize=6.2, color=C_NAVY, ha="center")
    ax.text(63.05, 9.5, "$g(\\mathbf{h}) = W_g \\mathbf{h} + b_g \\in \\mathbb{R}^{P}$ ($P=16$)",
            fontsize=6.3, fontweight="bold", color=C_CORAL, ha="center")
    ax.text(63.05, 7.1, "Zero-initialized ($W_g=0, b_g=0$);", fontsize=5.9, color=C_SLATE, ha="center")
    ax.text(63.05, 5.2, "linearly learned per 15-min step", fontsize=5.9, color=C_SLATE, ha="center")
    ax.text(63.05, 3.6, "(halves 1 h error vs no-anchor)", fontsize=5.7, color=C_MUTED, ha="center")

    # Card 2: Exact Closed-Form CRPS & Calibration
    box(ax, 75.3, 3.0, 22.3, 13.3, fc=C_BLUE_L, ec=C_BLUE, lw=0.9, r=0.8)
    ax.text(86.45, 14.5, "Strictly Proper Mixture Loss", fontsize=7.3, fontweight="bold", color=C_NAVY, ha="center")
    ax.text(86.45, 12.1, "$\\mathcal{L} = \\mathcal{L}_{\\mathrm{NLL}} + 0.5\\,\\mathcal{L}_{\\mathrm{CRPS}} + 0.25\\,\\mathcal{L}_{\\mathrm{rebuilt}}$",
            fontsize=6.2, fontweight="bold", color=C_NAVY, ha="center")
    ax.text(86.45, 9.6, "Exact closed-form 3-GMM CRPS", fontsize=6.0, color=C_BLUE, ha="center")
    ax.text(86.45, 7.3, "Inference: 201 MC draws (67$\\times$3)", fontsize=5.9, color=C_SLATE, ha="center")
    ax.text(86.45, 5.3, "90% PI coverage: 87.4–93.8%", fontsize=6.0, fontweight="bold", color=C_TEAL, ha="center")
    ax.text(86.45, 3.6, "Latency: 3.1 ms / window (GPU)", fontsize=5.8, color=C_MUTED, ha="center")


def create_model_architecture_figure(out_pdf, out_png=None):
    fig = plt.figure(figsize=(10.5, 8.8), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 85)
    ax.axis("off")

    draw_panel_a(ax)
    draw_panel_b(ax)
    draw_panel_c(ax)

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
    if out_png:
        fig.savefig(out_png, format="png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_pdf}" + (f" and {out_png}" if out_png else ""))


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    create_model_architecture_figure(
        os.path.join(root, "paper", "figures", "fig_model.pdf"),
        os.path.join(root, "paper", "figures", "fig_model_new_preview.png"),
    )
