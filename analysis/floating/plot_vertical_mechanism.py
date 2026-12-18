#!/usr/bin/env python3
"""Plot Day-5 vertical mechanism profiles (rho, S^2, N^2, TKE, AKt) for z_t=20 m vs 50 m (~2 s)."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_COLORS, FOUNDATION_LABELS, ROOT_DIR
from utils.io import ensure_dir, load_yaml, open_roms_dataset, resolve_repo_path
from utils.constants import G, RHO0


def plot_vertical_mechanism(manifest_path: str = "sweeps/floating_uniform/manifest.yaml") -> str:
    manifest = load_yaml(resolve_repo_path(manifest_path, ROOT_DIR))["runs"]
    cfg_by_key = {}
    for r in manifest:
        m = r["params"]
        if float(m["initial.temp_dT"]) == 6.0 and float(m["bodyforce.U0"]) == 0.25 and float(m["initial.temp_zt"]) in (20.0, 50.0):
            cfg = resolve_repo_path(r["resolved_config"], ROOT_DIR)
            if os.path.isfile(cfg):
                cfg_by_key[(m["foundation"], float(m["initial.temp_zt"]))] = cfg

    ensure_dir(FIG_DIR)
    fig, axes = plt.subplots(2, 5, figsize=(19.0, 7.6), sharey=True, constrained_layout=True)

    for row_i, zt in enumerate([20.0, 50.0]):
        plotted_init = False
        for fnd in ["wakeref", "spar", "semisub"]:
            cfg = cfg_by_key.get((fnd, zt))
            if not cfg:
                continue
            ds, grid, params = open_roms_dataset(cfg)
            try:
                n_t = ds.sizes["ocean_time"]
                t_idx = min(n_t - 1, int(round(5.0 * 24)))
                z_r = -ds["z_rho"].mean(dim=("eta_rho", "xi_rho")).values
                z_w = -ds["z_w"].mean(dim=("eta_rho", "xi_rho")).values
                rho_5 = ds["rho"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values
                rho_0 = ds["rho"].isel(ocean_time=0).mean(dim=("eta_rho", "xi_rho")).values
                tke_5 = ds["tke"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values
                akt_5 = ds["AKt"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values

                u_r = grid.interp(ds["u"].isel(ocean_time=t_idx), "X")
                v_r = grid.interp(ds["v"].isel(ocean_time=t_idx), "Y")
                dz_rho_w = grid.diff(ds["z_rho"], "Z", padding="extend")
                du_w = grid.diff(u_r, "Z", padding="extend")
                dv_w = grid.diff(v_r, "Z", padding="extend")
                s2_5 = ((du_w / dz_rho_w) ** 2 + (dv_w / dz_rho_w) ** 2).mean(dim=("eta_rho", "xi_rho")).values
                drho_w = grid.diff(ds["rho"].isel(ocean_time=t_idx), "Z", padding="extend")
                n2_5 = (-G / RHO0 * drho_w / dz_rho_w).mean(dim=("eta_rho", "xi_rho")).values
            finally:
                ds.close()

            col = FOUNDATION_COLORS[fnd]
            ls, lw = ("--", 1.5) if fnd == "wakeref" else ("-", 2.1)
            if not plotted_init:
                axes[row_i, 0].plot(rho_0, z_r, color="black", ls=":", lw=1.2, label="Initial (day 0)")
                plotted_init = True
            for c_i, (prof, z_ax) in enumerate([
                (rho_5, z_r), (s2_5[1:-1], z_w[1:-1]), (n2_5[1:-1], z_w[1:-1]), (tke_5, z_w), (akt_5, z_w),
            ]):
                axes[row_i, c_i].plot(prof, z_ax, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])

        for col_j in range(5):
            ax = axes[row_i, col_j]
            ax.axhline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.75)
            ax.axhline(130.0, color=FOUNDATION_COLORS["spar"], ls=":", lw=1.1, alpha=0.75)
            ax.axhline(zt, color="gray", ls="-.", lw=0.9, alpha=0.5)
            ax.grid(True, alpha=0.28)
            if col_j == 0:
                ax.set_ylabel("Depth (m)")

        titles = [
            f"Density Anomaly at Day 5 ($z_t = {zt:.0f}$ m)",
            f"Vertical Shear $S^2$ at Day 5 ($z_t = {zt:.0f}$ m)",
            f"Buoyancy Frequency $N^2$ at Day 5 ($z_t = {zt:.0f}$ m)",
            f"TKE Profile at Day 5 ($z_t = {zt:.0f}$ m)",
            f"Eddy Diffusivity $AK_t$ at Day 5 ($z_t = {zt:.0f}$ m)",
        ]
        for col_j, title in enumerate(titles):
            axes[row_i, col_j].set_title(title, fontsize=10, fontweight="bold")
        axes[row_i, 1].ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        axes[row_i, 2].axvline(0.0, color="k", lw=0.8, alpha=0.5)
        axes[row_i, 3].set(xscale="log", xlim=(5e-9, 2e-3))
        axes[row_i, 4].set(xscale="log", xlim=(5e-7, 2e-1))

    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylim(160.0, 0.0)
    axes[0, 0].legend(fontsize=8.0, loc="lower left")
    for col_j, xl in enumerate([r"$\rho - 1000$ (kg m$^{-3}$)", r"$S^2$ (s$^{-2}$)", r"$N^2$ (s$^{-2}$)",
                                r"TKE $k$ (m$^2$ s$^{-2}$)", r"$AK_t$ (m$^2$ s$^{-1}$)"]):
        axes[1, col_j].set_xlabel(xl)

    fig.suptitle(r"Vertical Mechanism Comparison at Day 5 ($\Delta\rho = 1.05$ kg m$^{-3}$, $U_0 = 0.25$ m s$^{-1}$; dotted lines = 25 m & 130 m drafts)",
                 fontsize=11.5, fontweight="bold")
    out_path = os.path.join(FIG_DIR, "floating_profiles_vertical_mechanism.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved vertical mechanism figure -> {out_path}")
    return out_path


if __name__ == "__main__":
    plot_vertical_mechanism()
