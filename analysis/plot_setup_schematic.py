#!/usr/bin/env python3
"""Plot a 2-panel schematic of the idealized 1D setup (velocity and temperature/density profiles)
using the same resolution functions as tools/make_ini.py.

Usage:
    python analysis/plot_setup_schematic.py [config.yaml] [variant.yaml] [--out path.png]
"""
import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import load_yaml, repo_root_from_cfg
from utils.grid import compute_depths
from utils.profiles import resolve_velocity_profile
from utils.constants import R0, TCOEF
from tools.make_ini import temp_initial
from tools.prep_experiment import resolve_config


def _load_cfg(config_path: str, override_path: str = None) -> dict:
    cfg = load_yaml(config_path)
    if override_path is None and "_meta" in cfg and "grid" in cfg:
        return cfg  # already resolved
    return resolve_config(config_path, override_path)


def plot_setup_schematic(cfg: dict, out_path: str = "figures/model_setup_schematic.png") -> str:
    """Build and save the 2-panel setup schematic (velocity; temperature/density anomaly).

    Parameters: cfg (dict), out_path (str).
    Returns: out_path (str).
    """
    import matplotlib.pyplot as plt

    H0, N = float(cfg["grid"]["H0"]), int(cfg["grid"]["N"])
    v = cfg["vertical"]
    z_r = compute_depths(np.array([[H0]]), float(v["HC"]), float(v["THETA_S"]), float(v["THETA_B"]), N)[0][:, 0, 0]
    z_col = z_r[:, np.newaxis, np.newaxis]

    root = repo_root_from_cfg(cfg)
    u_init, v_init = resolve_velocity_profile(cfg.get("initial", {}), z_col, z_col, repo_root=root)
    speed_init = np.hypot(u_init[:, 0, 0], v_init[:, 0, 0])

    u_tgt, v_tgt = resolve_velocity_profile(cfg.get("bodyforce", {}), z_col, z_col, repo_root=root)
    speed_target = np.hypot(u_tgt[:, 0, 0], v_tgt[:, 0, 0])

    temp = temp_initial(z_col, cfg)[:, 0, 0]
    rho_anom = -R0 * TCOEF * (temp - float(cfg["initial"]["temp_T0"]))  # 0 at surface T0

    fig, axes = plt.subplots(1, 2, figsize=(7, 5), sharey=True)

    # Panel 1: velocity
    ax = axes[0]
    ax.plot(speed_init, z_r, color="tab:blue", lw=2, label="Initial velocity profile")
    if not np.allclose(speed_target, speed_init):
        ax.plot(speed_target, z_r, color="tab:blue", lw=1.5, ls="--", label="UV_BODYFORCE target")
    ax.set(xlabel="Speed (m s$^{-1}$)", ylabel="Depth (m)")
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # Panel 2: temperature & density anomaly
    ax = axes[1]
    ax.plot(temp, z_r, color="tab:red", lw=2)
    ax.set_xlabel(r"Temperature ($^\circ$C)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twiny()
    ax2.plot((0, 0), (0, 0), color="tab:red", lw=2, label="Initial temperature")  # legend entry on twin axis
    ax2.plot(rho_anom, z_r, color="tab:red", lw=1.2, ls="--", alpha=0.6, label="Initial density anomaly")
    ax2.set_xlabel(r"Density anomaly (kg m$^{-3}$)")
    ax2.legend(fontsize=8, loc="best")

    if cfg.get("initial", {}).get("temp_mode", "tanh") == "tanh":
        temp_zt = float(cfg["initial"]["temp_zt"])
        delta_rho = R0 * TCOEF * float(cfg["initial"]["temp_dT"])
        for a in axes:
            a.axhline(-temp_zt, color="gray", ls=":", lw=1.2)
        axes[1].annotate(r"$z_t$" + f" = {temp_zt:.0f} m", xy=(0.02, -temp_zt),
                         xycoords=("axes fraction", "data"), va="bottom", ha="left", fontsize=9, color="gray")
        axes[1].annotate(r"$\Delta\rho$" + f" = {delta_rho:.2f} kg m$^{{-3}}$", xy=(0.98, -H0 * 0.98),
                         xycoords=("axes fraction", "data"), va="bottom", ha="right", fontsize=9, color="tab:red")

    for a in axes:
        a.axhline(-H0, color="k", lw=1.5)
        a.set_ylim(-H0 * 1.05, H0 * 0.05)
    axes[0].annotate(r"$H_0$" + f" = {H0:.0f} m", xy=(0.02, -H0 * 0.98),
                     xycoords=("axes fraction", "data"), va="bottom", ha="left", fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved setup schematic -> {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default="configs/baseline.yaml")
    parser.add_argument("variant", nargs="?", default=None)
    parser.add_argument("--out", default="figures/model_setup_schematic.png")
    args = parser.parse_args()
    plot_setup_schematic(_load_cfg(args.config, args.variant), out_path=args.out)


if __name__ == "__main__":
    main()
