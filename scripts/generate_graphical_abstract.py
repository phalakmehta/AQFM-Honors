#!/usr/bin/env python3
"""Generate Elsevier Environmental Modelling & Software Graphical Abstract (5:2 landscape, >=300 dpi)."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "."), "mpl")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
})

C_NAVY   = "#1E3A5F"
C_BLUE   = "#2B6CB0"
C_BLUE_L = "#EBF4FF"
C_TEAL   = "#0F766E"
C_TEAL_L = "#E6FFFA"
C_AMBER  = "#B45309"
C_AMB_L  = "#FEF3C7"
C_CORAL  = "#C2410C"
C_COR_L  = "#FFF7ED"
C_PURP   = "#5B21B6"
C_PURP_L = "#F3E8FF"
C_SLATE  = "#334155"
C_BORDER = "#CBD5E1"


def box(ax, x, y, w, h, fc, ec, lw=1.4, r=1.0, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))


def arrow(ax, x1, y1, x2, y2, color=C_NAVY, lw=2.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
        color=color, linewidth=lw, zorder=4,
    ))


def main():
    # 5:2 landscape (10.0 x 4.0 inches @ 300 dpi -> 3000 x 1200 px, well above 1328 x 531 min)
    fig = plt.figure(figsize=(10.0, 4.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    # Background tint
    box(ax, 0.8, 0.8, 98.4, 38.4, "#FFFFFF", C_BORDER, lw=1.2, r=1.4, z=0)

    # Column 1: Leakage-Free Multi-City Data & Audit
    box(ax, 2.5, 4.0, 26.5, 32.0, C_COR_L, C_CORAL, lw=1.4, r=1.2, z=1)
    ax.text(15.75, 33.4, "1. Audited Telemetry", fontsize=11.5, fontweight="bold", color=C_CORAL, ha="center")
    ax.text(15.75, 29.6, "Delhi (37 sites, 2018–2025)\nMumbai (28 sites, 2023–2024)", fontsize=8.8, color=C_NAVY, ha="center", va="center")
    box(ax, 4.0, 12.2, 23.5, 13.4, "#FFFFFF", C_CORAL, lw=0.9, r=0.8, z=2)
    ax.text(15.75, 23.5, "6 Benchmark Bugs Resolved:", fontsize=8.6, fontweight="bold", color=C_CORAL, ha="center", zorder=3)
    ax.text(15.75, 17.6, "1. ERA5 multi-year gaps   2. 5h30m IST shift\n3. hPa/mmHg units   4. Target PM$_{10}$ leak\n5. Future-naive leak   6. Stale XGBoost lags",
            fontsize=7.6, color=C_SLATE, ha="center", va="center", zorder=3)
    ax.text(15.75, 7.6, "5 Pollutants + ERA5 Met\n(15-min steps up to 72 h)", fontsize=8.6, fontweight="bold", color=C_NAVY, ha="center", va="center")

    arrow(ax, 29.0, 20.0, 32.5, 20.0, C_NAVY)

    # Column 2: Compact Probabilistic Architecture
    box(ax, 32.5, 4.0, 32.5, 32.0, C_PURP_L, C_PURP, lw=1.4, r=1.2, z=1)
    ax.text(48.75, 33.4, "2. AQFM v2-M-S (4.57M)", fontsize=11.5, fontweight="bold", color=C_PURP, ha="center")

    steps = [
        ("MaskedRevIN + 4h Patching", "Outage-safe + 4-season prior", C_BLUE_L, C_BLUE, 26.0),
        ("Axial Attention + Wind Bias", "Upwind advection & spatial sink", C_TEAL_L, C_TEAL, 19.3),
        ("Query Decoder + Anchor Gate", "Cross-target & 96 station latents", "#FFFFFF", C_PURP, 12.6),
        ("3-Gaussian Mixture (CRPS)", "$\\mathrm{PM}_{2.5}\\leq\\mathrm{PM}_{10}$ & direct $\\mathrm{NO}_2$", C_AMB_L, C_AMBER, 5.9),
    ]
    for title, sub, fc, ec, yy in steps:
        box(ax, 34.4, yy, 28.7, 5.4, fc, ec, lw=1.0, r=0.7, z=2)
        ax.text(48.75, yy + 3.6, title, fontsize=8.8, fontweight="bold", color=ec, ha="center", va="center", zorder=3)
        ax.text(48.75, yy + 1.4, sub, fontsize=7.6, color=C_SLATE, ha="center", va="center", zorder=3)

    arrow(ax, 65.0, 20.0, 68.5, 20.0, C_NAVY)

    # Column 3: Verified Outcomes & Transfer
    box(ax, 68.5, 4.0, 29.0, 32.0, C_BLUE_L, C_BLUE, lw=1.4, r=1.2, z=1)
    ax.text(83.0, 33.4, "3. Calibrated Forecasts", fontsize=11.5, fontweight="bold", color=C_NAVY, ha="center")

    # Fan-chart icon
    t = np.linspace(0, 1, 60)
    tx = 71.2 + t * 23.6
    ym = 24.5 + 1.4 * np.sin(t * 7.5)
    sp = 0.4 + 2.1 * (t ** 0.7)
    ax.fill_between(tx, ym - sp, ym + sp, color=C_BLUE, alpha=0.20, zorder=2)
    ax.fill_between(tx, ym - 0.5 * sp, ym + 0.5 * sp, color=C_BLUE, alpha=0.35, zorder=2)
    ax.plot(tx, ym, color=C_NAVY, lw=1.8, zorder=3)
    ax.text(83.0, 29.4, "90% PI coverage: 87.4–93.8%", fontsize=8.4, fontweight="bold", color=C_TEAL, ha="center")

    box(ax, 70.3, 5.6, 25.4, 14.5, "#FFFFFF", C_BLUE, lw=0.9, r=0.8, z=2)
    ax.text(83.0, 17.8, "Beats fair XGBoost (14/40; 11 FDR)\n& Deep Baselines (12/24 no-met)",
            fontsize=8.2, fontweight="bold", color=C_NAVY, ha="center", va="center", zorder=3)
    ax.text(83.0, 12.6, "Seasonal v2-M-S: $-2.35\\,\\mu\\mathrm{g/m}^3$ Nov\n& $-2.93\\,\\mu\\mathrm{g/m}^3$ Severe (no-met)",
            fontsize=8.0, color=C_CORAL, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(83.0, 7.6, "Mumbai transfer: 18/24 wins (1–3 m)\non $\\mathrm{PM}_{10}$, $\\mathrm{O}_3$, $\\mathrm{NO}_x$  |  3.1 ms/window",
            fontsize=7.9, color=C_TEAL, ha="center", va="center", zorder=3)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_png = os.path.join(root, "paper", "figures", "graphical_abstract.png")
    out_pdf = os.path.join(root, "paper", "figures", "graphical_abstract.pdf")
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    main()
