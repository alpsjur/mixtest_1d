"""ROMS vertical/horizontal grid math: S-coordinate stretching, depths, and xgcm metrics."""
import numpy as np
import xarray as xr
import xgcm


def compute_stretching(theta_s, theta_b, N):
    """Vertical stretching curves for Vstretching=5 (Souza et al., 2015).

    Parameters: theta_s (float), theta_b (float), N (int, >= 2).
    Returns: (s_rho, Cs_r, s_w, Cs_w) -- 1D ndarrays at rho- (N,) and w-points (N+1,).
    """
    if N < 2:
        raise ValueError("N must be >= 2 for Vstretching=5.")

    rN = float(N)
    k_w = np.arange(0, N + 1, dtype=float)
    k_r = np.arange(1, N + 1, dtype=float) - 0.5

    s_w = -(k_w**2 - 2.0 * k_w * rN + k_w + rN**2 - rN) / (rN**2 - rN) \
          - 0.01 * (k_w**2 - k_w * rN) / (1.0 - rN)
    s_rho = -(k_r**2 - 2.0 * k_r * rN + k_r + rN**2 - rN) / (rN**2 - rN) \
            - 0.01 * (k_r**2 - k_r * rN) / (1.0 - rN)

    if theta_s > 0.0:
        Csur_rho = (1.0 - np.cosh(theta_s * s_rho)) / (np.cosh(theta_s) - 1.0)
        Csur_w   = (1.0 - np.cosh(theta_s * s_w))   / (np.cosh(theta_s) - 1.0)
    else:
        Csur_rho = -(s_rho ** 2)
        Csur_w   = -(s_w ** 2)

    if theta_b > 0.0:
        denom = 1.0 - np.exp(-theta_b)
        Cs_r = (np.exp(theta_b * Csur_rho) - 1.0) / denom
        Cs_w = (np.exp(theta_b * Csur_w)   - 1.0) / denom
    else:
        Cs_r, Cs_w = Csur_rho, Csur_w

    return s_rho, Cs_r, s_w, Cs_w


def _vtransform2_depths(h, hc, s, Cs):
    """Vtransform=2 depths (zeta=0): z = h * (hc*s + h*Cs) / (hc + h), negative downward."""
    h3d = h[np.newaxis, :, :]
    return h3d * (hc * s[:, np.newaxis, np.newaxis] + h3d * Cs[:, np.newaxis, np.newaxis]) / (hc + h3d)


def compute_depths(h, hc, theta_s, theta_b, N):
    """Depths (z_r, z_w) for Vtransform=2, zeta=0 (bottom index 0, surface index -1).

    Parameters: h (2D ndarray, positive down [m]), hc, theta_s, theta_b, N.
    Returns: (z_r, z_w) -- 3D ndarrays (N/N+1, eta_rho, xi_rho), negative downward.
    """
    s_rho, Cs_r, s_w, Cs_w = compute_stretching(theta_s, theta_b, N)
    return _vtransform2_depths(h, hc, s_rho, Cs_r), _vtransform2_depths(h, hc, s_w, Cs_w)


def compute_z_r(h, hc, theta_s, theta_b, N):
    """Rho-level depths z_r (see compute_depths)."""
    return compute_depths(h, hc, theta_s, theta_b, N)[0]


def compute_z_w(h, hc, theta_s, theta_b, N):
    """W-level depths z_w (see compute_depths)."""
    return compute_depths(h, hc, theta_s, theta_b, N)[1]


def prep_ds(ds, params):
    """Attach z_rho/z_w and staggered dx/dy/dz/dA/dV metrics, and build the xgcm Grid.

    Parameters: ds (xarray.Dataset), params (dict).
    Returns: (ds, grid) -- enriched Dataset and xgcm.Grid.
    """
    rename_map = {"eta_u": "eta_rho", "xi_v": "xi_rho", "xi_psi": "xi_u", "eta_psi": "eta_v"}
    ds = ds.rename({k: v for k, v in rename_map.items() if k in ds.dims})

    coords = {
        "X": {"center": "xi_rho", "inner": "xi_u"},
        "Y": {"center": "eta_rho", "inner": "eta_v"},
        "Z": {"center": "s_rho", "outer": "s_w"},
    }
    grid = xgcm.Grid(ds, coords=coords, autoparse_metadata=False, padding="periodic")

    z_r, z_w = compute_depths(
        ds.isel(ocean_time=0).h.squeeze().values,
        params["vertical"]["HC"],
        params["vertical"]["THETA_S"],
        params["vertical"]["THETA_B"],
        params["grid"]["N"],
    )
    ds = ds.assign_coords(
        z_w=(("s_w", "eta_rho", "xi_rho"), z_w),
        z_rho=(("s_rho", "eta_rho", "xi_rho"), z_r),
    )

    # Horizontal metrics at staggered points
    ds["pm_v"]   = grid.interp(ds.pm, "Y")
    ds["pn_u"]   = grid.interp(ds.pn, "X")
    ds["pm_u"]   = grid.interp(ds.pm, "X")
    ds["pn_v"]   = grid.interp(ds.pn, "Y")
    ds["pm_psi"] = grid.interp(grid.interp(ds.pm, "Y"), "X")
    ds["pn_psi"] = grid.interp(grid.interp(ds.pn, "X"), "Y")

    ds["dx"], ds["dx_u"], ds["dx_v"], ds["dx_psi"] = 1.0 / ds.pm, 1.0 / ds.pm_u, 1.0 / ds.pm_v, 1.0 / ds.pm_psi
    ds["dy"], ds["dy_u"], ds["dy_v"], ds["dy_psi"] = 1.0 / ds.pn, 1.0 / ds.pn_u, 1.0 / ds.pn_v, 1.0 / ds.pn_psi

    # Vertical metrics: layer thickness at rho, dual thickness at w (half-weights at bed/surface)
    ds["dz"] = abs(grid.diff(ds.z_w, "Z"))
    dz_w = grid.interp(ds["dz"], "Z", padding="extend")
    w_s = xr.DataArray(np.ones(dz_w.sizes["s_w"]), dims=["s_w"])
    w_s[0], w_s[-1] = 0.5, 0.5
    ds["dz_w"] = dz_w * w_s

    ds["dz_u"]   = grid.interp(ds["dz"], "X")
    ds["dz_v"]   = grid.interp(ds["dz"], "Y")
    ds["dz_w_u"] = grid.interp(ds["dz_w"], "X")
    ds["dz_w_v"] = grid.interp(ds["dz_w"], "Y")

    # 2D areas and 3D volumes
    ds["dA"]     = ds["dx"]     * ds["dy"]
    ds["dA_u"]   = ds["dx_u"]   * ds["dy_u"]
    ds["dA_v"]   = ds["dx_v"]   * ds["dy_v"]
    ds["dA_psi"] = ds["dx_psi"] * ds["dy_psi"]

    ds["dV"]   = ds["dA"]   * ds["dz"]
    ds["dV_u"] = ds["dA_u"] * ds["dz_u"]
    ds["dV_v"] = ds["dA_v"] * ds["dz_v"]
    ds["dV_w"] = ds["dA"]   * ds["dz_w"]

    metrics = {
        ("X",): ["dx", "dx_u", "dx_v", "dx_psi"],
        ("Y",): ["dy", "dy_u", "dy_v", "dy_psi"],
        ("Z",): ["dz", "dz_u", "dz_v", "dz_w", "dz_w_u", "dz_w_v"],
        ("X", "Y"): ["dA", "dA_u", "dA_v", "dA_psi"],
    }
    grid = xgcm.Grid(ds, coords=coords, metrics=metrics, padding="periodic", autoparse_metadata=False)
    return ds, grid
