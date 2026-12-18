#!/usr/bin/env python3
"""Plot 5-day uniform-flow PEA regimes from summary_metrics.csv (<1 s)."""
import os
import sys

import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_COLORS, read_csv
from utils.io import ensure_dir


def plot_uniform_regimes(csv_path: str = "sweeps/floating_uniform/summary_metrics.csv") -> str:
    rows = [r for r in read_csv(csv_path) if r["foundation"] != "wakeref"]
    store = {(r["foundation"], r["temp_zt_m"], r["temp_dT_C"], r["U0_ms"]): r for r in rows}
    zt_vals = sorted({r["temp_zt_m"] for r in rows})
    dT_vals = sorted({r["temp_dT_C"] for r in rows})
    u0_vals = sorted({r["U0_ms"] for r in rows})
    u_styles = {0.15: ("--", "o", "U0=0.15 m/s"), 0.25: ("-", "s", "U0=0.25 m/s")}

    ensure_dir(FIG_DIR)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), sharex=True, constrained_layout=True)
    for col_j, dT in enumerate(dT_vals):
        drho = store[("spar", zt_vals[0], dT, u0_vals[0])]["delta_rho_kgm3"]
        ax_pct, ax_abs = axes[0, col_j], axes[1, col_j]
        for fnd in ["spar", "semisub"]:
            for u0 in u0_vals:
                ls, mk, ulbl = u_styles[u0]
                lbl = f"{fnd.capitalize()} ({ulbl})"
                ax_pct.plot(zt_vals, [store[(fnd, zt, dT, u0)]["loss_5d_pct"] for zt in zt_vals],
                            color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, ms=5.5, label=lbl)
                ax_abs.plot(zt_vals, [store[(fnd, zt, dT, u0)]["dPEA_5d_Jm3"] for zt in zt_vals],
                            color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, ms=5.5, label=lbl)
        for ax in (ax_pct, ax_abs):
            ax.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2, alpha=0.8)
            ax.grid(True, alpha=0.28)
        ax_pct.axhline(10.0, color="gray", ls="--", lw=0.9, alpha=0.7)
        ax_pct.set_title(rf"$\Delta\rho = {drho:.2f}$ kg m$^{{-3}}$ ($\Delta T = {dT:g}^\circ$C)", fontsize=10.5, fontweight="bold")
        if col_j == 0:
            ax_pct.set_ylabel("5-day PEA reduction (%)")
            ax_abs.set_ylabel(r"5-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$)")
            ax_pct.legend(fontsize=8.0, loc="upper right")
        ax_abs.set_xlabel(r"Pycnocline depth $z_t$ (m)")

    fig.suptitle("Uniform-Flow 5-Day Stratification Erosion: Spar (d=130 m) vs. Semisubmersible (d=25 m, dotted line)",
                 fontsize=12, fontweight="bold")
    out_path = os.path.join(FIG_DIR, "floating_uniform_5d_pea_regimes.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved uniform regimes figure -> {out_path}")
    return out_path


if __name__ == "__main__":
    plot_uniform_regimes()
