#!/usr/bin/env python3
# analysis/plot_setup_schematic.py
"""
Schematic figure of the idealized 1D model setup: the initial velocity
profile (plus, where it differs, the UV_BODYFORCE target) and the initial
density/temperature profile, with the main geometry/stratification
parameters (H0, z_t, Delta_rho, h_t) annotated directly on the axes.

Uses the same resolution functions as tools/make_ini.py (u_initial,
v_initial, temp_initial) on a single water column, so the figure always
matches what ROMS is actually initialized with -- it is not a separate
reimplementation of the profile formulas.

Usage:
    # Baseline config (no run needs to be prepared first):
    python analysis/plot_setup_schematic.py

    # Any resolved/unresolved config:
    python analysis/plot_setup_schematic.py configs/baseline.yaml [configs/variants/x.yaml]
    python analysis/plot_setup_schematic.py runs/<name>/resolved_config.yaml
"""
import os
import sys

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from utils.io import load_yaml, repo_root_from_cfg
from utils.grid import compute_depths
from utils.profiles import resolve_velocity_profile
from utils.constants import R0, TCOEF

from tools.make_ini import u_initial, v_initial, temp_initial


def _load_cfg(config_path: str, override_path: str = None) -> dict:
    """Load either a resolved_config.yaml, or baseline(+variant) config
    files the way prep_experiment.resolve_config does."""
    from tools.prep_experiment import resolve_config
    cfg = load_yaml(config_path)
    if "run" in cfg and "grid" in cfg and override_path is None and "_meta" in cfg:
        return cfg  # already-resolved config
    return resolve_config(config_path, override_path)


def plot_setup_schematic(cfg: dict, out_path: str = "figures/model_setup_schematic.png"):
    """
    Build the two-panel setup schematic (velocity profile; density/
    temperature profile) for a single water column defined by cfg, and
    save it to out_path.
    """
    import matplotlib.pyplot as plt

    H0 = float(cfg["grid"]["H0"])
    N = int(cfg["grid"]["N"])
    HC = float(cfg["vertical"]["HC"])
    THETA_S = float(cfg["vertical"]["THETA_S"])
    THETA_B = float(cfg["vertical"]["THETA_B"])

    z_r_3d, _ = compute_depths(np.array([[H0]]), HC, THETA_S, THETA_B, N)
    z_r = z_r_3d[:, 0, 0]  # negative down, index 0 = bed, index -1 = surface
    z_col = z_r[:, np.newaxis, np.newaxis]

    # --- Velocity: initial condition, and (if different) the UV_BODYFORCE target ---
    u_init = u_initial(z_col, z_col, cfg)[:, 0, 0]
    v_init = v_initial(z_col, z_col, cfg)[:, 0, 0]
    speed_init = np.hypot(u_init, v_init)

    bf_section = cfg.get("bodyforce", {})
    u_tgt, v_tgt = resolve_velocity_profile(bf_section, z_col, z_col, repo_root=repo_root_from_cfg(cfg))
    speed_target = np.hypot(u_tgt[:, 0, 0], v_tgt[:, 0, 0])

    show_target = not np.allclose(speed_target, speed_init)

    # --- Temperature / density ---
    temp = temp_initial(z_col, cfg)[:, 0, 0]
    rho_anom = -R0 * TCOEF * (temp - float(cfg["initial"]["temp_T0"]))  # kg/m3, 0 at the surface value

    fig, axes = plt.subplots(1, 2, figsize=(7, 5), sharey=True)

    # Panel 1: velocity
    ax = axes[0]
    ax.plot(speed_init, z_r, color="tab:blue", lw=2, label="Initial velocity profile")
    if show_target:
        ax.plot(speed_target, z_r, color="tab:blue", lw=1.5, ls="--", label="UV_BODYFORCE target")
    ax.set_xlabel("Speed (m s$^{-1}$)")
    ax.set_ylabel("Depth (m)")
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # Panel 2: temperature / density anomaly
    ax = axes[1]
    ax.plot(temp, z_r, color="tab:red", lw=2)
    ax.set_xlabel(r"Temperature ($^\circ$C)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twiny()
    ax2.plot((0,0), (0,0), color="tab:red", lw=2, label="Initial temperature") # dummy plot for correct legend
    ax2.plot(rho_anom, z_r, color="tab:red", lw=1.2, ls="--", alpha=0.6, label="Initial density anomaly")
    ax2.set_xlabel(r"Density anomaly (kg m$^{-3}$)")
    ax2.legend(fontsize=8, loc="best")


    # --- Annotations: H0, z_t, Delta_rho ---
    if cfg.get("initial", {}).get("temp_mode", "tanh") == "tanh":
        temp_zt = float(cfg["initial"]["temp_zt"])
        temp_ht = float(cfg["initial"]["temp_ht"])
        temp_dT = float(cfg["initial"]["temp_dT"])
        delta_rho = R0 * TCOEF * temp_dT

        for a in axes:
            a.axhline(-temp_zt, color="gray", ls=":", lw=1.2)
        axes[1].annotate(
            r"$z_t$" + f" = {temp_zt:.0f} m",
            xy=(0.02, -temp_zt), xycoords=("axes fraction", "data"),
            va="bottom", ha="left", fontsize=9, color="gray",
        )
        # axes[1].axhspan(-(temp_zt + temp_ht), -(temp_zt - temp_ht), color="gray", alpha=0.12)
        # axes[1].annotate(
        #     r"$h_t$" + f" = {temp_ht:.0f} m (thermocline half-thickness)",
        #     xy=(0.98, -(temp_zt + temp_ht)), xycoords=("axes fraction", "data"),
        #     va="top", ha="right", fontsize=8, color="gray",
        # )
        axes[1].annotate(
            r"$\Delta\rho$" + f" = {delta_rho:.2f} kg m$^{{-3}}$",
            xy=(0.98, -H0*0.98), xycoords=("axes fraction", "data"),
            va="bottom", ha="right", fontsize=9, color="tab:red",
        )

    for a in axes:
        a.axhline(-H0, color="k", lw=1.5)
        a.set_ylim(-H0 * 1.05, H0 * 0.05)
    axes[0].annotate(
        r"$H_0$" + f" = {H0:.0f} m",
        xy=(0.02, -H0*0.98), xycoords=("axes fraction", "data"),
        va="bottom", ha="left", fontsize=9,
    )

    run_name = cfg.get("run", {}).get("name", "baseline")
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved setup schematic -> {out_path}")
    return out_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default="configs/baseline.yaml",
                         help="Baseline config, resolved_config.yaml, or baseline to merge with --variant")
    parser.add_argument("variant", nargs="?", default=None, help="Optional variant override (merged onto config)")
    parser.add_argument("--out", default="figures/model_setup_schematic.png")
    args = parser.parse_args()

    cfg = _load_cfg(args.config, args.variant)
    plot_setup_schematic(cfg, out_path=args.out)


if __name__ == "__main__":
    main()
