"""Diagnostics computed from ROMS history files: PEA (phi), TKE dissipation,
structure-drag production, and time axes."""
import os
import numpy as np
import xarray as xr

from utils.constants import G, RHO0


def compute_phi(ds, grid, params):
    """Stratification potential energy anomaly phi(t) [J m-2]; Carpenter et al. (2016), Eq. 7.

        phi(t) = int_0^H g * z * (rho_mix - rho(z, t)) dz   (z upward from seabed)

    Parameters: ds (xarray.Dataset), grid (xgcm.Grid), params (dict).
    Returns: (phi, rho_mix0) -- time series [J m-2] and scalar initial volume-mean density.
    """
    H0 = float(params["grid"]["H0"])

    # Closed column (no surface/bottom buoyancy fluxes), so initial volume-mean density is conserved.
    rho_mix0 = grid.average(ds["rho"].isel(ocean_time=0), axis=("X", "Y", "Z"))

    # z upward from seabed (opposite to ROMS' z_rho, which is 0 at surface and negative downward).
    z_from_bed = ds["z_rho"] + H0
    integrand = G * (rho_mix0 - ds["rho"]) * z_from_bed

    # Integrate in Z first to match metric dims, then average horizontally.
    phi = grid.average(grid.integrate(integrand, "Z"), axis=("X", "Y")).squeeze()
    phi.name = "phi"
    phi.attrs = {"long_name": "stratification potential energy anomaly", "units": "J m-2"}
    return phi, rho_mix0


def compute_epsilon(ds, params):
    """TKE dissipation rate epsilon(z, t) [m2 s-3] from GLS (tke, gls); Umlauf & Burchard (2003).

    Parameters: ds (xarray.Dataset with 'tke', 'gls'), params (dict with GLS.{CMU0,P,M,N}).
    Returns: epsilon (xarray.DataArray) [m2 s-3].
    """
    gls = params["GLS"]
    CMU0, P, M, N = float(gls["CMU0"]), float(gls["P"]), float(gls["M"]), float(gls["N"])

    # Eliminate length scale l from psi = CMU0^P * k^M * l^N and eps = CMU0^3 * k^(3/2) / l.
    epsilon = CMU0 ** (3.0 + P / N) * ds["tke"] ** (1.5 + M / N) * ds["gls"] ** (-1.0 / N)
    epsilon.name = "epsilon"
    epsilon.attrs = {"long_name": "TKE dissipation rate (derived from tke, gls)", "units": "m2 s-3"}
    return epsilon


def resolve_str_a_field(ds, params):
    """Resolve 3D structure area density str_a [m-1] matching ROMS' grid input.

    Checks ds['str_a'], then the run's grid NetCDF on disk, and falls back to params['structure'].

    Parameters: ds (xarray.Dataset), params (dict).
    Returns: str_a (xarray.DataArray) with dims (s_rho, eta_rho, xi_rho).
    """
    if "str_a" in ds:
        return ds["str_a"]

    # Prefer the discrete str_a from the grid file so partial-depth/masked structures match ROMS exactly.
    input_dir = params.get("io", {}).get("input_dir")
    grd_name = params.get("files", {}).get("grd")
    if input_dir and grd_name:
        grd_path = os.path.join(input_dir, grd_name)
        if os.path.isfile(grd_path):
            with xr.open_dataset(grd_path) as gds:
                if "str_a" in gds:
                    return xr.DataArray(gds["str_a"].values, dims=("s_rho", "eta_rho", "xi_rho"))

    str_a_val = float(params["structure"]["str_a"])
    depth_zero_below = float(params["structure"].get("depth_zero_below", 1.0e9))
    return xr.where((-ds["z_rho"]) <= depth_zero_below, str_a_val, 0.0)


def compute_Pd(ds, grid, params):
    """Structure-drag TKE production rate P_d = 0.5 * CD * str_a * |u|^3 [m2 s-3];
    Rennau, Schimmels & Burchard (2012).

    Parameters: ds (xarray.Dataset), grid (xgcm.Grid), params (dict).
    Returns: Pd (xarray.DataArray) at rho-points [m2 s-3].
    """
    CD = float(params["structure"]["CD"])
    str_a = resolve_str_a_field(ds, params)

    u_r = grid.interp(ds["u"], "X")
    v_r = grid.interp(ds["v"], "Y")
    spd2 = u_r ** 2 + v_r ** 2

    Pd = 0.5 * CD * str_a * spd2 * np.sqrt(spd2)
    Pd.name = "Pd"
    Pd.attrs = {"long_name": "structure-drag turbulence production", "units": "m2 s-3"}
    return Pd


def compute_Pstr(ds, grid, params):
    """Depth-integrated structure-drag power extraction P_str(t) = rho0 * int_0^H P_d dz [W m-2].

    Parameters: ds (xarray.Dataset), grid (xgcm.Grid), params (dict).
    Returns: Pstr (xarray.DataArray), dims (ocean_time,) [W m-2].
    """
    Pd = compute_Pd(ds, grid, params)
    Pstr = grid.average(grid.integrate(RHO0 * Pd, "Z"), axis=("X", "Y")).squeeze()
    Pstr.name = "Pstr"
    Pstr.attrs = {"long_name": "depth-integrated structure-drag power extraction", "units": "W m-2"}
    return Pstr


def compute_time_vector(params: dict) -> np.ndarray:
    """Build output time axis [days] from time_stepping.{DT, NHIS, NTIMES}.

    Parameters: params (dict).
    Returns: 1D ndarray of output times in days.
    """
    ts = params["time_stepping"]
    dt_out = ts["DT"] * ts["NHIS"]
    n_out = ts["NTIMES"] // ts["NHIS"]
    return np.arange(n_out + 1, dtype=np.float64) * dt_out / 86400.0
