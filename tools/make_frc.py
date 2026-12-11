#!/usr/bin/env python3
"""Create a ROMS surface wind-stress forcing NetCDF (kinematic sustr/svstr [m2 s-2]).

Usage: python tools/make_frc.py path/to/resolved_config.yaml
"""
import os
import sys
import numpy as np
import netCDF4 as nc

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import load_yaml


def make_frc_from_config(cfg: dict) -> str:
    """Create the surface forcing NetCDF from a resolved config dict.

    Always written (defaulting to zero stress) because ANA_SMFLUX is undefined in
    mixtest_1d.h, so ROMS reads FRCNAME unconditionally.

    Parameters: cfg (dict).
    Returns: path to the written forcing NetCDF file.
    """
    input_dir = cfg["io"]["input_dir"]
    grd_path = os.path.join(input_dir, cfg["files"]["grd"])
    frc_path = os.path.join(input_dir, cfg["files"].get("frc", "mixtest_1d_frc.nc"))
    os.makedirs(os.path.dirname(frc_path) or ".", exist_ok=True)

    t_end = int(cfg["time_stepping"]["NTIMES"]) * float(cfg["time_stepping"]["DT"])
    frc_cfg = cfg.get("forcing", {})
    dt_frc = float(frc_cfg.get("dt_frc", t_end))  # constant stress only needs start & end snapshots
    frc_time = np.arange(0.0, t_end + dt_frc, dt_frc)

    with nc.Dataset(grd_path, "r") as grd:
        xi_rho = len(grd.dimensions["xi_rho"])
        eta_rho = len(grd.dimensions["eta_rho"])

    xi_u, eta_u = xi_rho - 1, eta_rho
    xi_v, eta_v = xi_rho, eta_rho - 1

    # ROMS expects kinematic stress (tau / rho0) in m2 s-2.
    sustr = np.full((len(frc_time), eta_u, xi_u), frc_cfg.get("sustr_tau0", 0.0), dtype=np.float64)
    svstr = np.full((len(frc_time), eta_v, xi_v), frc_cfg.get("svstr_tau0", 0.0), dtype=np.float64)

    with nc.Dataset(frc_path, "w", format="NETCDF4") as f:
        f.title = "ROMS Surface Forcing (mixtest_1d)"
        f.history = "Created by tools/make_frc.py"

        for name, size in [
            ("xi_rho", xi_rho), ("eta_rho", eta_rho),
            ("xi_u", xi_u), ("eta_u", eta_u),
            ("xi_v", xi_v), ("eta_v", eta_v),
            ("sms_time", None),
        ]:
            f.createDimension(name, size)

        ot = f.createVariable("sms_time", "f8", ("sms_time",))
        ot.long_name = "time since simulation start"
        ot.units = "seconds since 0001-01-01 00:00:00"
        ot.calendar = "360.0 days in every year"
        ot[:] = frc_time

        su = f.createVariable("sustr", "f8", ("sms_time", "eta_u", "xi_u"))
        su.long_name = "surface u-momentum stress"
        su.units = "meter2 second-2"
        su[:] = sustr

        sv = f.createVariable("svstr", "f8", ("sms_time", "eta_v", "xi_v"))
        sv.long_name = "surface v-momentum stress"
        sv.units = "meter2 second-2"
        sv[:] = svstr

    return frc_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tools/make_frc.py path/to/resolved_config.yaml", file=sys.stderr)
        sys.exit(1)
    print(make_frc_from_config(load_yaml(sys.argv[1])))
