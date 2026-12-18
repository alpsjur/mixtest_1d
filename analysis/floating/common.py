"""Shared helpers, constants, and NetCDF/CSV loaders for floating-foundation analysis."""
import csv
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(__file__)
ANALYSIS_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(ANALYSIS_DIR, ".."))
for p in (ROOT_DIR, ANALYSIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import open_roms_dataset, load_yaml, ensure_dir, resolve_repo_path
from utils.diagnostics import compute_time_vector, compute_phi, compute_Pstr
from utils.theory import partial_depth_power_estimate
from utils.constants import G

FIG_DIR = os.path.join(ROOT_DIR, "figures")
FOUNDATION_COLORS = {"spar": "#1b6ca8", "semisub": "#d95f02", "wakeref": "#666666"}
FOUNDATION_LABELS = {
    "spar": "Spar (d = 130 m, W = 20 m)",
    "semisub": "Semisub (d = 25 m, W = 49.5 m)",
    "wakeref": "Wakeref (str_a = 0)",
}


def interp_at_day(days: np.ndarray, vals: np.ndarray, target_day: float) -> float:
    """Linearly interpolate a time series at target_day (or NaN if out of bounds)."""
    return float(np.interp(target_day, days, vals)) if days[0] <= target_day <= days[-1] else np.nan


def crossing_time(days: np.ndarray, frac_loss: np.ndarray, threshold: float = 0.10) -> float:
    """First time [days] where frac_loss >= threshold (linearly interpolated)."""
    idx = np.where(frac_loss >= threshold)[0]
    if not len(idx):
        return np.nan
    i1 = int(idx[0])
    if i1 == 0:
        return float(days[0])
    y0, y1 = float(frac_loss[i1 - 1]), float(frac_loss[i1])
    t0, t1 = float(days[i1 - 1]), float(days[i1])
    w = (threshold - y0) / (y1 - y0) if y1 != y0 else 0.0
    return t0 + w * (t1 - t0)


def compute_pea_slab_series(rho_tz: np.ndarray, zw_1d: np.ndarray, zmin: float = None) -> np.ndarray:
    """Norkyst-compatible slab PEA [J m-3] over [zmin, 0] using clipped z_w layer thicknesses."""
    zw = zw_1d - zw_1d[-1]
    lo = np.maximum(zw[:-1], zmin) if zmin is not None else zw[:-1]
    hi = zw[1:]
    dz = np.clip(hi - lo, 0.0, None)
    zc = 0.5 * (lo + hi)
    H = float(dz.sum())
    if H <= 0.0:
        return np.full(rho_tz.shape[0], np.nan)
    rho_mean = np.sum(rho_tz * dz[None, :], axis=1) / H
    return np.sum(G * (rho_mean[:, None] - rho_tz) * zc[None, :] * dz[None, :], axis=1) / H


def compute_mld_threshold(ds, delta_sigma: float = 0.03) -> np.ndarray:
    """D3 mixed-layer depth [m, positive down]: shallowest depth where rho(z) >= rho_surf + delta_sigma."""
    z_r = -ds["z_rho"].mean(dim=("eta_rho", "xi_rho")).values
    rho_tz = ds["rho"].mean(dim=("eta_rho", "xi_rho")).values
    z_desc = z_r[::-1]
    mld = np.empty(rho_tz.shape[0], dtype=float)
    for ti in range(rho_tz.shape[0]):
        r_desc = rho_tz[ti, ::-1]
        mld[ti] = float(np.interp(r_desc[0] + delta_sigma, r_desc, z_desc))
    return mld


def extract_run_timeseries(resolved_config_path: str, plateau_frac: float = 0.8) -> dict:
    """Extract phi(t), Pstr(t), slab PEA50/PEA150, SST, conservation error, velocity step,
    and pre-run power-balance estimates for one completed run.
    """
    ds, grid, params = open_roms_dataset(resolved_config_path)
    try:
        phi_da, rho_mix0_da = compute_phi(ds, grid, params)
        Pstr_da = compute_Pstr(ds, grid, params)
        days = compute_time_vector(params)

        phi = np.asarray(phi_da.values, dtype=float)
        Pstr = np.asarray(Pstr_da.values, dtype=float)

        rho_tz = ds["rho"].mean(dim=("eta_rho", "xi_rho")).values
        zw_1d = ds["z_w"].mean(dim=("eta_rho", "xi_rho")).values
        pea50 = compute_pea_slab_series(rho_tz, zw_1d, zmin=-50.0)
        pea150 = compute_pea_slab_series(rho_tz, zw_1d, zmin=-150.0)
        sst = ds["temp"].isel(s_rho=-1).mean(dim=("eta_rho", "xi_rho")).values.astype(float)

        rho_end = float(grid.average(ds["rho"].isel(ocean_time=-1), axis=("X", "Y", "Z")).values)
        rho0 = float(rho_mix0_da.values)
        rho_rel_err = abs(rho_end - rho0) / max(abs(rho0), 1e-12)

        i0 = max(1, int(np.floor(len(Pstr) * (1.0 - plateau_frac))))
        Pstr_diag = float(np.mean(Pstr[i0:]))

        u_r = grid.interp(ds["u"], "X").isel(ocean_time=-1).mean(dim=("eta_rho", "xi_rho")).values
        v_r = grid.interp(ds["v"], "Y").isel(ocean_time=-1).mean(dim=("eta_rho", "xi_rho")).values
        spd_z = np.hypot(u_r, v_r)
        depth_pos = -ds["z_rho"].mean(dim=("eta_rho", "xi_rho")).values
        dz = ds["dz"].mean(dim=("eta_rho", "xi_rho")).values

        m_0_25 = depth_pos <= 25.0
        m_25_130 = (depth_pos > 25.0) & (depth_pos <= 130.0)
        u_0_25_end = float(np.sum(spd_z[m_0_25] * dz[m_0_25]) / np.sum(dz[m_0_25]))
        u_25_130_end = float(np.sum(spd_z[m_25_130] * dz[m_25_130]) / np.sum(dz[m_25_130]))

        draft = float(params["structure"].get("depth_zero_below", 200.0))
        above, below = np.where(depth_pos <= draft)[0], np.where(depth_pos > draft)[0]
        du_draft_step = float(spd_z[int(below[-1])] - spd_z[int(above[0])]) if (len(above) and len(below)) else 0.0

        est = partial_depth_power_estimate(params)
    finally:
        ds.close()

    return {
        "days": days, "phi": phi, "phi0": float(phi[0]),
        "pea50": pea50, "pea150": pea150, "sst": sst,
        "Pstr": Pstr, "Pstr_diag": Pstr_diag, "Pstr_theory": est["Pstr"],
        "draft_eff": est["draft_eff"], "delta_rho": est["delta_rho"], "L_pyc": est["L_pyc"],
        "H0": float(params["grid"]["H0"]), "rho_rel_err": rho_rel_err,
        "u_0_25_end": u_0_25_end, "u_25_130_end": u_25_130_end,
        "du_draft_step": du_draft_step, "params": params,
    }


def load_done_runs(manifest_path: str, skip_wakeref: bool = False):
    """Load timeseries and metadata for completed ('done') runs in a sweep manifest."""
    runs = load_yaml(resolve_repo_path(manifest_path, ROOT_DIR))["runs"]
    data_by_name, meta_by_name, cfg_by_name = {}, {}, {}
    for r in runs:
        if r.get("status") != "done":
            continue
        if skip_wakeref and r["params"].get("foundation") == "wakeref":
            continue
        name = r["run_name"]
        cfg_path = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(cfg_path):
            continue
        meta_by_name[name] = r["params"]
        cfg_by_name[name] = cfg_path
        data_by_name[name] = extract_run_timeseries(cfg_path)
    return data_by_name, meta_by_name, cfg_by_name


def write_csv(path: str, rows: list) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str) -> list:
    """Read summary_metrics.csv into a list of dicts with numeric fields parsed."""
    with open(resolve_repo_path(path, ROOT_DIR), "r", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if v in ("", "nan", "NaN", "None"):
                    parsed[k] = np.nan if v in ("nan", "NaN") else v
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
        return rows
