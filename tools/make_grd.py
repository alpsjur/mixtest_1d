#!/usr/bin/env python3
"""Create a ROMS grid NetCDF (including str_a and UV_BODYFORCE fields) from a resolved config.

Usage: python tools/make_grd.py path/to/config.yaml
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
from utils.profiles import resolve_velocity_profile
from utils.io import load_yaml, repo_root_from_cfg


def build_str_a(z_r, str_a_value, depth_zero_below, eta_limits=None, xi_limits=None):
    """Build 3D structure area density str_a [m-1], zeroed below depth_zero_below and outside limits.

    Parameters: z_r (ndarray), str_a_value (float), depth_zero_below (float),
                eta_limits/xi_limits (optional [min, max] index pairs).
    Returns: str_a (ndarray) matching z_r shape.
    """
    str_a = np.full_like(z_r, str_a_value, dtype=np.float64)
    str_a[(-z_r) > depth_zero_below] = 0.0  # -z_r is depth below surface (positive down)

    if eta_limits:
        str_a[:, :eta_limits[0], :] = 0.0
        str_a[:, eta_limits[1] + 1:, :] = 0.0
    if xi_limits:
        str_a[:, :, :xi_limits[0]] = 0.0
        str_a[:, :, xi_limits[1] + 1:] = 0.0
    return str_a


def build_bfrc(z_r, cfg, bfrc_cd):
    """Build UV_BODYFORCE acceleration fields bfrc_u, bfrc_v [m s-2] at U/V-points.

    Parameters: z_r (ndarray, rho-points), cfg (dict), bfrc_cd (float, linear damping rate [s-1]).
    Returns: (bfrc_u, bfrc_v) -- ndarrays at U- and V-points.
    """
    z_r_u = 0.5 * (z_r[:, :, :-1] + z_r[:, :, 1:])
    z_r_v = 0.5 * (z_r[:, :-1, :] + z_r[:, 1:, :])
    bf = cfg["bodyforce"]

    if bf.get("mode") == "force":
        # Direct prescribed acceleration (bypasses velocity-target damping relation).
        bfrc_u = np.full_like(z_r_u, float(bf.get("F_U", 0.0)), dtype=np.float64)
        bfrc_v = np.full_like(z_r_v, float(bf.get("F_V", 0.0)), dtype=np.float64)
        return bfrc_u, bfrc_v

    u_target, v_target = resolve_velocity_profile(bf, z_r_u, z_r_v, repo_root=repo_root_from_cfg(cfg))
    return bfrc_cd * u_target, bfrc_cd * v_target


def make_grid_from_config(cfg: dict) -> str:
    """Create the ROMS grid NetCDF from a resolved config dict.

    Parameters: cfg (dict).
    Returns: path to the written grid NetCDF file.
    """
    output = os.path.join(cfg["io"]["input_dir"], cfg["files"]["grd"])
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)

    g = cfg["grid"]
    Lm, Mm, N = int(g["Lm"]), int(g["Mm"]), int(g["N"])
    H0, DX, DY = float(g["H0"]), float(g["DX"]), float(g["DY"])
    v = cfg["vertical"]
    THETA_S, THETA_B, HC = float(v["THETA_S"]), float(v["THETA_B"]), float(v["HC"])
    F0 = float(cfg["phys"]["F0"])

    # ROMS staggered C-grid dimensions
    xi_rho, eta_rho = Lm + 2, Mm + 2
    xi_psi, eta_psi = Lm + 1, Mm + 1
    xi_u, eta_u = Lm + 1, eta_rho
    xi_v, eta_v = xi_rho, Mm + 1

    # Uniform Cartesian coordinates
    x_rho = (np.arange(xi_rho, dtype=float)[np.newaxis, :] + 0.5) * DX
    y_rho = (np.arange(eta_rho, dtype=float)[:, np.newaxis] + 0.5) * DY
    x_psi, y_psi = np.meshgrid(np.arange(1, xi_rho, dtype=float) * DX, np.arange(1, eta_rho, dtype=float) * DY)
    x_u = np.tile(np.arange(1, xi_rho, dtype=float) * DX, (eta_u, 1))
    y_u = y_rho[:, :xi_u].copy()
    x_v = x_rho[:eta_v, :].copy()
    y_v = np.tile((np.arange(1, eta_rho, dtype=float) * DY)[:, np.newaxis], (1, xi_v))

    h = np.full((eta_rho, xi_rho), H0, dtype=np.float64)
    f = np.full((eta_rho, xi_rho), F0, dtype=np.float64)
    pm = np.full((eta_rho, xi_rho), 1.0 / DX, dtype=np.float64)
    pn = np.full((eta_rho, xi_rho), 1.0 / DY, dtype=np.float64)

    z_r = compute_z_r(h, HC, THETA_S, THETA_B, N)
    s = cfg["structure"]
    str_a = build_str_a(
        z_r, float(s["str_a"]), float(s["depth_zero_below"]),
        eta_limits=s.get("eta_limits"), xi_limits=s.get("xi_limits"),
    )
    bfrc_u, bfrc_v = build_bfrc(z_r, cfg, float(cfg["bodyforce"]["BFRC_CD"]))

    with nc.Dataset(output, "w", format="NETCDF4") as ds:
        ds.title = "ROMS grid file (config-driven)"
        ds.type = "ROMS grid file"
        ds.Conventions = "CF-1.6"

        for name, size in [
            ("xi_rho", xi_rho), ("eta_rho", eta_rho),
            ("xi_psi", xi_psi), ("eta_psi", eta_psi),
            ("xi_u", xi_u), ("eta_u", eta_u),
            ("xi_v", xi_v), ("eta_v", eta_v),
            ("s_rho", N), ("one", 1),
        ]:
            ds.createDimension(name, size)

        def write_var(name, dims, data, long_name, units, dtype="f8", fill_value=None):
            kw = {"fill_value": fill_value} if fill_value is not None else {}
            var = ds.createVariable(name, dtype, dims, **kw)
            var.long_name = long_name
            var.units = units
            var[:] = data
            return var

        write_var("xl", ("one",), float(Lm * DX), "domain length in the XI-direction", "meter")
        write_var("el", ("one",), float(Mm * DY), "domain length in the ETA-direction", "meter")

        vs = ds.createVariable("spherical", "i4", ("one",))
        vs.long_name = "grid type logical switch"
        vs.flag_values = [0, 1]
        vs.flag_meanings = "Cartesian spherical"
        vs[:] = 0

        for name, dims, data, lname, units in [
            ("h", ("eta_rho", "xi_rho"), h, "bathymetry at RHO-points", "meter"),
            ("f", ("eta_rho", "xi_rho"), f, "Coriolis parameter at RHO-points", "second-1"),
            ("pm", ("eta_rho", "xi_rho"), pm, "metric in XI", "meter-1"),
            ("pn", ("eta_rho", "xi_rho"), pn, "metric in ETA", "meter-1"),
            ("x_rho", ("eta_rho", "xi_rho"), x_rho, "x-locations of RHO-points", "meter"),
            ("y_rho", ("eta_rho", "xi_rho"), y_rho, "y-locations of RHO-points", "meter"),
            ("x_psi", ("eta_psi", "xi_psi"), x_psi, "x-locations of PSI-points", "meter"),
            ("y_psi", ("eta_psi", "xi_psi"), y_psi, "y-locations of PSI-points", "meter"),
            ("x_u", ("eta_u", "xi_u"), x_u, "x-locations of U-points", "meter"),
            ("y_u", ("eta_u", "xi_u"), y_u, "y-locations of U-points", "meter"),
            ("x_v", ("eta_v", "xi_v"), x_v, "x-locations of V-points", "meter"),
            ("y_v", ("eta_v", "xi_v"), y_v, "y-locations of V-points", "meter"),
        ]:
            write_var(name, dims, data, lname, units)

        v_str = write_var("str_a", ("s_rho", "eta_rho", "xi_rho"), str_a,
                          "structure area density", "meter-1", fill_value=9.99e36)
        v_str.valid_min = np.float64(0.0)
        write_var("bfrc_u", ("s_rho", "eta_u", "xi_u"), bfrc_u,
                  "UV_BODYFORCE body-force acceleration, x-direction", "meter second-2", fill_value=9.99e36)
        write_var("bfrc_v", ("s_rho", "eta_v", "xi_v"), bfrc_v,
                  "UV_BODYFORCE body-force acceleration, y-direction", "meter second-2", fill_value=9.99e36)

    return output


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tools/make_grd.py path/to/config.yaml", file=sys.stderr)
        sys.exit(1)
    make_grid_from_config(load_yaml(sys.argv[1]))
