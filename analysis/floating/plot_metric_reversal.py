#!/usr/bin/env python3
"""Plot Day-5 metric reversal (PEA200 vs PEA50 vs SST) from summary_metrics.csv (<1 s)."""
import os
import sys

import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_COLORS, read_csv
from utils.io import ensure_dir


def plot_metric_reversal(csv_path: str = "sweeps/floating_uniform/summary_metrics.csv") -> str:
    rows = [r for r in read_csv(csv_path) if r["foundation"] != "wakeref"]
    store = {(r["foundation"], r["temp_zt_m"], r["temp_dT_C"], r["U0_ms"]): r for r in rows}
    zt_vals = sorted({r["temp_zt_m"] for r in rows})
    u0_vals = sorted({r["U0_ms"] for r in rows})
    u_styles = {0.15: ("--", "o", "U0=0.15 m/s"), 0.25: ("-", "s", "U0=0.25 m/s")}

    ensure_dir(FIG_DIR)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), constrained_layout=True)
    for fnd in ["spar", "semisub"]:
        for u0 in u0_vals:
            ls, mk, ulbl = u_styles[u0]
            lbl = f"{fnd.capitalize()} ({ulbl})"
            axes[0].plot(zt_vals, [store[(fnd, zt, 6.0, u0)]["dPEA_5d_Jm3"] for zt in zt_vals],
                         color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)
            axes[1].plot(zt_vals, [store[(fnd, zt, 6.0, u0)]["dPEA50_5d_Jm3"] for zt in zt_vals],
                         color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)
            axes[2].plot(zt_vals, [-store[(fnd, zt, 6.0, u0)]["dSST_5d_C"] for zt in zt_vals],
                         color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)

    titles_m = [
        r"(a) Whole-Column $\Delta\mathrm{PEA}_{0\mathrm{-}200}$ (J m$^{-3}$)",
        r"(b) Upper-Ocean $\Delta\mathrm{PEA}_{0\mathrm{-}50}$ (pea50, J m$^{-3}$)",
        r"(c) Surface Cooling $-\Delta\mathrm{SST}$ ($^\circ$C)",
    ]
    ylabels_m = [
        r"5-day $\Delta\mathrm{PEA}_{0\mathrm{-}200}$ (J m$^{-3}$)",
        r"5-day $\Delta\mathrm{PEA}_{0\mathrm{-}50}$ (J m$^{-3}$)",
        r"5-day Surface Cooling $-\Delta T_{\mathrm{surf}}$ ($^\circ$C)",
    ]
    for j, ax in enumerate(axes):
        ax.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2, alpha=0.8)
        if j == 1:
            ax.axvline(50.0, color="gray", ls="--", lw=0.9, alpha=0.5)
        ax.set_title(titles_m[j], fontsize=10.5, fontweight="bold")
        ax.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=ylabels_m[j])
        ax.grid(True, alpha=0.28)
    axes[0].legend(fontsize=8.0, loc="upper right")

    fig.suptitle(r"Metric Reversal Across Integration Depth ($\Delta\rho = 1.05$ kg m$^{-3}$, Day 5): "
                 r"Whole-Column PEA Favors Spar, Upper-Ocean PEA50 & SST Favor Semisub When $z_t \leq 25$ m",
                 fontsize=11.0, fontweight="bold")
    out_path = os.path.join(FIG_DIR, "floating_pea50_vs_pea200_metric_reversal.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved metric reversal figure -> {out_path}")
    return out_path


if __name__ == "__main__":
    plot_metric_reversal()
