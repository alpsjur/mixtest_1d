# python
"""Diagnostics computed from simulation output (history files): PEA
(phi), TKE dissipation, structure-drag production, and derived time axes."""
import os
import numpy as np
import xarray as xr

from utils.constants import G, RHO0


def compute_phi(ds, grid, params):
    """
    Time evolution of the stratification potential energy anomaly phi(t),
    following Carpenter et al. (2016), Eq. 7:

        phi(t) = integral_0^H  g * z * (rho_mix - rho(z,t))  dz

    with z measured *upward from the seabed* (z=0 at the bed, z=H at the
    surface) -- the opposite convention to ROMS' z_rho (0 at the surface,
    negative downward). rho_mix is the density the water column would have
    if instantaneously and completely mixed; since this idealised setup has
    no surface/bottom buoyancy fluxes and no tracer sources or nudging
    (LtracerSrc/LtracerCLM == F in the .in template), the volume-averaged
    density is conserved and rho_mix is just the (constant-in-time)
    volume average of the initial density field.

    phi > 0 for stable stratification and phi -> 0 as the water column
    is mixed. Throughout this function "rho" refers to whatever density
    field is stored in the history file (ROMS' idDano "density anomaly");
    since phi only involves differences, the constant offset used by that
    convention is irrelevant.

    Parameters
    ----------
    ds : xarray.Dataset
        Prepared history dataset (see open_roms_dataset / prep_ds).
    grid : xgcm.Grid
        Grid with metrics attached (see prep_ds).
    params : dict
        Resolved run config (used for grid.H0).

    Returns
    -------
    phi : xarray.DataArray
        Time series of phi(t), dims (ocean_time,), units J m-2 (per unit
        horizontal area).
    rho_mix0 : xarray.DataArray
        Scalar volume-averaged initial density (the "rho_mix" datum).
    """
    if "rho" not in ds:
        raise KeyError(
            "Variable 'rho' (density anomaly, idDano) not found in dataset. "
            "Enable Hout(idDano) in the ROMS input file."
        )

    H0 = float(params["grid"]["H0"])

    # rho_mix: volume-averaged density at t=0 (conserved for all t in this
    # closed-column setup -- see docstring). Kept as a DataArray so it
    # broadcasts cleanly against the full field below.
    rho_mix0 = grid.average(ds["rho"].isel(ocean_time=0), axis=("X", "Y", "Z"))

    # z measured upward from the seabed (Carpenter et al. convention).
    z_from_bed = ds["z_rho"] + H0

    integrand = G * (rho_mix0 - ds["rho"]) * z_from_bed

    # Integrate vertically first (matches metric dims exactly), then average
    # horizontally -- equivalent to averaging first since the domain is
    # horizontally homogeneous, but avoids metric/dim mismatches.
    phi_xy = grid.integrate(integrand, "Z")
    phi = grid.average(phi_xy, axis=("X", "Y")).squeeze()
    phi.name = "phi"
    phi.attrs["long_name"] = "stratification potential energy anomaly"
    phi.attrs["units"] = "J m-2"

    return phi, rho_mix0


def compute_epsilon(ds, params):
    """
    TKE dissipation rate epsilon(z,t), derived from the two GLS prognostic
    fields ROMS actually outputs -- tke (=k) and gls (=the generic variable
    psi) -- via the standard generic-length-scale relation (Umlauf &
    Burchard 2003; Warner et al. 2005, Table 1/Eq. 12):

        psi = CMU0^P * k^M * l^N
        epsilon = CMU0^3 * k^(3/2) / l

    Eliminating the turbulent length scale l gives a single closure-agnostic
    formula in terms of the two prognostic fields:

        epsilon = CMU0^(3 + P/N) * k^(3/2 + M/N) * psi^(-1/N)

    which holds for *any* (P, M, N) choice, i.e. any GLS closure variant.
    Sanity checks (all with the exponents from `configs/variants/*.yaml`):
      - k-epsilon (P=3, M=1.5, N=-1): collapses to epsilon = psi exactly,
        i.e. ROMS' "gls" field *is* epsilon for this closure.
      - gen (P=2, M=1, N=-2/3): collapses to epsilon = psi^(3/2).
      - k-omega (P=-1, M=0.5, N=-1): gives epsilon = CMU0^4 * k * psi,
        consistent with the standard epsilon = Cmu*k*omega relation
        (CMU0^4 ~= 0.090 ~= the usual Cmu=0.09, once psi is identified
        with omega).

    Parameters
    ----------
    ds : xarray.Dataset
        Prepared history dataset with 'tke' and 'gls' fields (see
        open_roms_dataset/prep_ds).
    params : dict
        Resolved run config (used for GLS.CMU0/P/M/N).

    Returns
    -------
    epsilon : xarray.DataArray
        epsilon(z,t), same dims as ds['tke'], units m2 s-3.
    """
    CMU0 = float(params["GLS"]["CMU0"])
    P = float(params["GLS"]["P"])
    M = float(params["GLS"]["M"])
    N = float(params["GLS"]["N"])

    k = ds["tke"]
    psi = ds["gls"]

    epsilon = CMU0 ** (3.0 + P / N) * k ** (1.5 + M / N) * psi ** (-1.0 / N)
    epsilon.name = "epsilon"
    epsilon.attrs["long_name"] = "TKE dissipation rate (derived from tke, gls)"
    epsilon.attrs["units"] = "m2 s-3"
    return epsilon


def resolve_str_a_field(ds, params):
    """
    Resolve the 3D structure area density field str_a (dims s_rho, eta_rho,
    xi_rho, units m-1) matching ROMS' grid input:
      1. If 'str_a' is already present on ds, return it directly.
      2. If the run's grid NetCDF file exists on disk (params['io']['input_dir']
         / params['files']['grd']), read 'str_a' from it so partial-depth or
         horizontally masked structures match ROMS' discrete field exactly.
      3. Otherwise construct str_a from params['structure'] ({str_a,
         depth_zero_below}) using ds['z_rho'].
    """
    if "str_a" in ds:
        return ds["str_a"]

    io_cfg = params.get("io", {}) or {}
    files_cfg = params.get("files", {}) or {}
    input_dir = io_cfg.get("input_dir")
    grd_name = files_cfg.get("grd")
    if input_dir and grd_name:
        grd_path = os.path.join(input_dir, grd_name)
        if os.path.isfile(grd_path):
            with xr.open_dataset(grd_path) as gds:
                if "str_a" in gds:
                    return xr.DataArray(
                        gds["str_a"].values,
                        dims=("s_rho", "eta_rho", "xi_rho"),
                    )

    str_a_val = float(params["structure"]["str_a"])
    depth_zero_below = float(params["structure"].get("depth_zero_below", 1.0e9))
    return xr.where((-ds["z_rho"]) <= depth_zero_below, str_a_val, 0.0)


def compute_Pd(ds, grid, params):
    """
    Structure-drag turbulence production rate P_d(z,t), following the
    STRUCTURE_MIXING parametrization (Rennau, Schimmels & Burchard 2012):

        P_d = 0.5 * CD * str_a(z,y,x) * (u^2 + v^2)^(3/2)     [m2 s-3]

    str_a is resolved from the run's grid NetCDF file (via
    resolve_str_a_field) so both full-depth and partial-depth (floating)
    structures are handled accurately.

    Returns
    -------
    Pd : xarray.DataArray
        P_d(z,t) at rho-points, dims (ocean_time, s_rho, eta_rho, xi_rho).
    """
    CD = float(params["structure"]["CD"])
    str_a = resolve_str_a_field(ds, params)

    u_r = grid.interp(ds["u"], "X")
    v_r = grid.interp(ds["v"], "Y")
    spd2 = u_r ** 2 + v_r ** 2

    Pd = 0.5 * CD * str_a * spd2 * np.sqrt(spd2)
    Pd.name = "Pd"
    Pd.attrs["long_name"] = "structure-drag turbulence production"
    Pd.attrs["units"] = "m2 s-3"
    return Pd


def compute_Pstr(ds, grid, params):
    """
    Time series of P_str(t), the depth-integrated (per unit horizontal area)
    power extracted from the mean flow by structure drag:

        P_str(t) = rho0 * integral_0^H  P_d(z,t)  dz     [W m-2]

    This is the diagnostic (model-derived) counterpart to the analytic
    P_str used in analytic_mixing_timescale, and is meant to be evaluated
    from actual u,v time series (accounts for spin-up transients etc.).

    Returns
    -------
    Pstr : xarray.DataArray
        Time series, dims (ocean_time,), units W m-2.
    """
    Pd = compute_Pd(ds, grid, params)
    Pstr_xy = grid.integrate(RHO0 * Pd, "Z")
    Pstr = grid.average(Pstr_xy, axis=("X", "Y")).squeeze()
    Pstr.name = "Pstr"
    Pstr.attrs["long_name"] = "depth-integrated structure-drag power extraction"
    Pstr.attrs["units"] = "W m-2"
    return Pstr


def compute_time_vector(params: dict) -> np.ndarray:
    """
    Build a time axis in days from run config parameters.

    Uses DT (timestep in seconds), NHIS (output interval in timesteps),
    and NTIMES (total timesteps) to produce one value per output record.
    """
    DT = params["time_stepping"]["DT"]
    NHIS = params["time_stepping"]["NHIS"]
    NTIMES = params["time_stepping"]["NTIMES"]
    N = NTIMES // NHIS
    dt = DT * NHIS  # seconds per output record
    t_seconds = np.arange(N+1, dtype=np.float64) * dt
    return t_seconds / (60 * 60 * 24)  # convert to days
