#!/usr/bin/env python3
"""Plot Day-5 sheared-flow comparison and efficiency/h_s figures from summary_metrics.csv (<1 s)."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_COLORS, ROOT_DIR, read_csv
from utils.io import ensure_dir


def plot_shear(csv_path: str = "sweeps/floating_shear/summary_metrics.csv") -> list:
    rows = read_csv(csv_path)
    store = {(r["subset"], r["foundation"], r["profile_tag"], r["temp_zt_m"], r["temp_dT_C"]): r for r in rows}

    ensure_dir(FIG_DIR)
    r_colors = {1.0: "#333333", 1.4: "#2b83ba", 2.0: "#d7191c"}
    r_ls = {1.0: ":", 1.4: "--", 2.0: "-"}
    main_tags = [("r1p0_hs35", 1.0), ("r1p4_hs35", 1.4), ("r2p0_hs35", 2.0)]
    zt_main = [12.0, 25.0, 40.0, 70.0]

    # Figure 5: Shear profiles + 5-day structure anomaly + Semisub/Spar ratio
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0), constrained_layout=True)

    ax0 = axes[0]
    for tag, r_val in main_tags:
        pdata = np.loadtxt(os.path.join(ROOT_DIR, f"profiles/floating_shear_{tag}.txt"), comments="#")
        ax0.plot(pdata[:, 1], pdata[:, 0], color=r_colors[r_val], lw=2.2, label=f"r = {r_val:.1f} (hs=35 m)")
    ax0.axhspan(0.0, 25.0, facecolor=FOUNDATION_COLORS["semisub"], alpha=0.12, label="Semisub (0–25 m)")
    ax0.axhline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2)
    ax0.axhline(130.0, color=FOUNDATION_COLORS["spar"], ls=":", lw=1.2, label="Spar draft (130 m)")
    ax0.invert_yaxis()
    ax0.set(ylim=(200.0, 0.0), xlabel=r"Target current speed $u(z)$ (m s$^{-1}$)", ylabel="Depth (m)")
    ax0.set_title(r"(a) Matched-Transport Profiles ($\bar{U}=0.20$ m s$^{-1}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=8.0, loc="lower right")

    ax1 = axes[1]
    for fnd in ["spar", "semisub"]:
        for tag, r_val in main_tags:
            ys = [store[("main", fnd, tag, zt, 6.0)]["dPEA_str_5d_Jm3"] for zt in zt_main]
            ax1.plot(zt_main, ys, color=FOUNDATION_COLORS[fnd], ls=r_ls[r_val],
                     marker="o" if fnd == "spar" else "s", lw=2.0, label=f"{fnd.capitalize()}, r={r_val:.1f}")
    ax1.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.7)
    ax1.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=r"5-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$, vs. wakeref)")
    ax1.set_title(r"(b) Shear Boost ($\Delta\rho = 1.05$ kg m$^{-3}$, Day 5)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=7.8, ncol=2, loc="upper right")

    ax2 = axes[2]
    dT_styles = {2.0: ("^", 0.55), 6.0: ("o", 1.0), 17.2: ("s", 0.8)}
    for tag, r_val in main_tags:
        for dT, (mk, alph) in dT_styles.items():
            drho = store[("main", "spar", tag, 12.0, dT)]["delta_rho_kgm3"]
            ratios = [
                store[("main", "semisub", tag, zt, dT)]["dPEA_str_5d_Jm3"] / v_spar
                if (v_spar := store[("main", "spar", tag, zt, dT)]["dPEA_str_5d_Jm3"]) > 1e-5 else np.nan
                for zt in zt_main
            ]
            lbl = f"r={r_val:.1f}, Δρ={drho:.2f}" if dT in (6.0, 17.2) else None
            ax2.plot(zt_main, ratios, color=r_colors[r_val], marker=mk, alpha=alph, lw=1.8 if dT == 6.0 else 1.2, label=lbl)
    ax2.axhline(1.0, color="black", ls="--", lw=1.3, label="Equal impact (Semisub = Spar)")
    ax2.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.7)
    ax2.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=r"5-day ratio $\Delta\mathrm{PEA}_{\mathrm{semisub}} / \Delta\mathrm{PEA}_{\mathrm{spar}}$")
    ax2.set_title("(c) Semisub-to-Spar Crossover Ratio (Day 5)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=7.6, loc="upper right")

    fig5_path = os.path.join(FIG_DIR, "floating_shear_comparison.png")
    fig.savefig(fig5_path, dpi=180)
    plt.close(fig)

    # Figure 6: Power-normalized efficiency under shear + h_s sensitivity (Day 5)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), constrained_layout=True)

    ax0 = axes[0]
    for fnd in ["spar", "semisub"]:
        for tag, r_val in main_tags:
            ys = [store[("main", fnd, tag, zt, 6.0)]["gamma_eff_5d"] for zt in zt_main]
            ax0.plot(zt_main, ys, color=FOUNDATION_COLORS[fnd], ls=r_ls[r_val],
                     marker="o" if fnd == "spar" else "s", lw=1.9, label=f"{fnd.capitalize()}, r={r_val:.1f}")
    ax0.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1)
    ax0.set(xlabel=r"Pycnocline depth $z_t$ (m)",
            ylabel=r"5-day Efficiency $\Gamma_{\mathrm{eff}} = (\Delta\phi_{\mathrm{str}} / \Delta t) / P_{\mathrm{str,diag}}$")
    ax0.set_title(r"(a) Power-Normalized Efficiency ($\Delta\rho = 1.05$ kg m$^{-3}$, Day 5)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=8.0, ncol=2, loc="upper right")

    ax1 = axes[1]
    zt_hs = [12.0, 25.0, 40.0]
    hs_specs = [("hs_sens", "r1p4_hs20", 20.0, ":"), ("main", "r1p4_hs35", 35.0, "-"), ("hs_sens", "r1p4_hs50", 50.0, "--")]
    for fnd in ["spar", "semisub"]:
        for sub, tag, hs_val, ls in hs_specs:
            ys = [store[(sub, fnd, tag, zt, 6.0)]["dPEA_str_5d_Jm3"] for zt in zt_hs]
            ax1.plot(zt_hs, ys, color=FOUNDATION_COLORS[fnd], ls=ls,
                     marker="o" if fnd == "spar" else "s", lw=1.9, label=f"{fnd.capitalize()}, h_s={hs_val:.0f} m")
    ax1.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1)
    ax1.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=r"5-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$)")
    ax1.set_title(r"(b) Shear Decay-Scale Sensitivity ($r = 1.4$, $\Delta\rho = 1.05$ kg m$^{-3}$, Day 5)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8.0, ncol=2, loc="upper right")

    fig6_path = os.path.join(FIG_DIR, "floating_shear_efficiency_and_hs.png")
    fig.savefig(fig6_path, dpi=180)
    plt.close(fig)

    print(f"Saved shear figures -> {fig5_path}, {fig6_path}")
    return [fig5_path, fig6_path]


if __name__ == "__main__":
    plot_shear()
