#!/usr/bin/env python3
"""Create a ROMS initial-conditions NetCDF from a resolved config dict.

Usage: python tools/make_ini.py path/to/config.yaml
"""
import os
import sys
import numpy as np
import netCDF4 as nc

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.grid import compute_z_r
from utils.profiles import resolve_velocity_profile, resolve_scalar_profile
from utils.io import load_yaml, repo_root_from_cfg


def u_initial(z_r_u, z_r_v, cfg):
    """Initial 3D u-velocity field resolved from cfg['initial']."""
    u_target, _ = resolve_velocity_profile(cfg.get("initial", {}), z_r_u, z_r_v, repo_root=repo_root_from_cfg(cfg))
    return u_target


def v_initial(z_r_u, z_r_v, cfg):
    """Initial 3D v-velocity field resolved from cfg['initial']."""
    _, v_target = resolve_velocity_profile(cfg.get("initial", {}), z_r_u, z_r_v, repo_root=repo_root_from_cfg(cfg))
    return v_target


def temp_initial(z_r, cfg):
    """Initial temperature profile [degC] from cfg['initial']['temp_mode'] ('tanh' or 'profile').

    Parameters: z_r (ndarray, negative down), cfg (dict).
    Returns: temp (ndarray) matching z_r shape.
    """
    sec = cfg.get("initial", {})
    mode = sec.get("temp_mode", "tanh")
    if mode == "tanh":
        T0, dT, zt, ht = sec["temp_T0"], sec["temp_dT"], sec["temp_zt"], sec["temp_ht"]
        return (T0 - dT) + 0.5 * dT * (1.0 + np.tanh((z_r + zt) / ht))
    elif mode == "profile":
        return resolve_scalar_profile(sec["temp_profile_file"], z_r, repo_root=repo_root_from_cfg(cfg))
    raise ValueError(f"Unknown temp_mode: {mode!r}")


def make_ini_from_config(cfg: dict) -> str:
    """Create the ROMS initial-conditions NetCDF from a resolved config dict.

    Parameters: cfg (dict).
    Returns: path to the written initial-conditions NetCDF file.
    """
    input_dir = cfg["io"]["input_dir"]
    grd_path = os.path.join(input_dir, cfg["files"]["grd"])
    ini_path = os.path.join(input_dir, cfg["files"]["ini"])
    os.makedirs(os.path.dirname(ini_path) or ".", exist_ok=True)

    N = int(cfg["grid"]["N"])
    v = cfg["vertical"]
    THETA_S, THETA_B, HC = float(v["THETA_S"]), float(v["THETA_B"]), float(v["HC"])
    ocean_time_seconds = float(cfg["initial"]["ocean_time_seconds"])

    with nc.Dataset(grd_path, "r") as grd:
        h = grd.variables["h"][:]
        x_rho = grd.variables["x_rho"][:]
        xi_rho = len(grd.dimensions["xi_rho"])
        eta_rho = len(grd.dimensions["eta_rho"])

    xi_u, eta_u = xi_rho - 1, eta_rho
    xi_v, eta_v = xi_rho, eta_rho - 1

    z_r = compute_z_r(h, HC, THETA_S, THETA_B, N)
    z_r_u = 0.5 * (z_r[:, :, :-1] + z_r[:, :, 1:])
    z_r_v = 0.5 * (z_r[:, :-1, :] + z_r[:, 1:, :])

    zeta = np.zeros_like(x_rho, dtype=np.float64)
    u_3d, v_3d = resolve_velocity_profile(cfg.get("initial", {}), z_r_u, z_r_v, repo_root=repo_root_from_cfg(cfg))
    ubar = np.mean(u_3d, axis=0)
    vbar = np.mean(v_3d, axis=0)
    temp = temp_initial(z_r, cfg)
    salt = np.full_like(z_r, cfg["initial"]["salt_S0"], dtype=np.float64)

    with nc.Dataset(ini_path, "w", format="NETCDF4") as f:
        f.title = "ROMS Initial Conditions (parameterized)"
        f.history = "Created by tools/make_ini.py"

        for name, size in [
            ("xi_rho", xi_rho), ("eta_rho", eta_rho),
            ("xi_u", xi_u), ("eta_u", eta_u),
            ("xi_v", xi_v), ("eta_v", eta_v),
            ("s_rho", N), ("ocean_time", None),
        ]:
            f.createDimension(name, size)

        ot = f.createVariable("ocean_time", "f8", ("ocean_time",))
        ot.long_name = "time since simulation start"
        ot.units = "seconds since 0001-01-01 00:00:00"
        ot.calendar = "360.0 days in every year"
        ot[0] = ocean_time_seconds

        f.createVariable("zeta", "f8", ("ocean_time", "eta_rho", "xi_rho"))[0, :, :] = zeta
        f.createVariable("ubar", "f8", ("ocean_time", "eta_u", "xi_u"))[0, :, :] = ubar
        f.createVariable("vbar", "f8", ("ocean_time", "eta_v", "xi_v"))[0, :, :] = vbar
        f.createVariable("u", "f8", ("ocean_time", "s_rho", "eta_u", "xi_u"))[0, :, :, :] = u_3d
        f.createVariable("v", "f8", ("ocean_time", "s_rho", "eta_v", "xi_v"))[0, :, :, :] = v_3d
        f.createVariable("temp", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[0, :, :, :] = temp
        f.createVariable("salt", "f8", ("ocean_time", "s_rho", "eta_rho", "xi_rho"))[0, :, :, :] = salt

    return ini_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tools/make_ini.py path/to/config.yaml", file=sys.stderr)
        sys.exit(1)
    make_ini_from_config(load_yaml(sys.argv[1]))
