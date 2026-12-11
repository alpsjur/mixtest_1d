#!/usr/bin/env python3
"""
analysis/floating_foundation_analysis.py

Post-processing, dimensional-scaling analysis, and figure generation for the
floating-foundation (spar vs. semisubmersible) sweeps:
  - sweeps/floating_pilot_stra/manifest.yaml   (Sweep 0: str_a scaling pilot)
  - sweeps/floating_uniform/manifest.yaml      (Sweep 1: uniform-flow factorial)
  - sweeps/floating_shear/manifest.yaml        (Sweep 2: surface-intensified shear)

Usage:
    python analysis/floating_foundation_analysis.py --pilot
    python analysis/floating_foundation_analysis.py --uniform
    python analysis/floating_foundation_analysis.py --shear
    python analysis/floating_foundation_analysis.py --all
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from utils.io import open_roms_dataset, load_yaml, ensure_dir, resolve_repo_path
from utils.diagnostics import compute_time_vector, compute_phi, compute_Pstr
from utils.theory import partial_depth_power_estimate
from utils.constants import G, RHO0
from predict_pea import (
    A_c4_model,
    shape_function,
    DEFAULT_A_C4_PARAMS,
    DEFAULT_SHAPE_PARAMS,
)

FIG_DIR = os.path.join(ROOT_DIR, "figures")

FOUNDATION_COLORS = {
    "spar": "#1b6ca8",
    "semisub": "#d95f02",
    "wakeref": "#666666",
}
FOUNDATION_LABELS = {
    "spar": "Spar (d = 130 m, W = 20 m)",
    "semisub": "Semisub (d = 25 m, W = 49.5 m)",
    "wakeref": "Wakeref (str_a = 0)",
}


def _interp_at_day(days: np.ndarray, vals: np.ndarray, target_day: float) -> float:
    if target_day < days[0] or target_day > days[-1]:
        return np.nan
    return float(np.interp(target_day, days, vals))


def _crossing_time(days: np.ndarray, frac_loss: np.ndarray, threshold: float = 0.10) -> float:
    """First time (days) at which fractional PEA loss >= threshold (linearly interpolated)."""
    idx = np.where(frac_loss >= threshold)[0]
    if len(idx) == 0:
        return np.nan
    i1 = int(idx[0])
    if i1 == 0:
        return float(days[0])
    i0 = i1 - 1
    y0, y1 = float(frac_loss[i0]), float(frac_loss[i1])
    t0, t1 = float(days[i0]), float(days[i1])
    w = (threshold - y0) / (y1 - y0) if y1 != y0 else 0.0
    return t0 + w * (t1 - t0)


def _compute_pea_slab_series(rho_tz: np.ndarray, zw_1d: np.ndarray, zmin: float = None) -> np.ndarray:
    """
    Exact 1D counterpart to ../structure-mixing-norkyst-analysis/analysis/pea.py:
    computes PEA (J m^-3) over [zmin, 0] (with zmin < 0, e.g. -50.0 for pea50)
    using clipped z_w layer thicknesses.
    """
    zw = zw_1d - zw_1d[-1]  # relative to surface (0 at top, negative down)
    lo = zw[:-1].copy()
    hi = zw[1:].copy()
    if zmin is not None:
        lo = np.maximum(lo, zmin)
    dz = np.clip(hi - lo, 0.0, None)
    zc = 0.5 * (lo + hi)
    H = float(dz.sum())
    if H <= 0.0:
        return np.full(rho_tz.shape[0], np.nan)
    rho_mean = np.sum(rho_tz * dz[None, :], axis=1) / H
    return np.sum(G * (rho_mean[:, None] - rho_tz) * zc[None, :] * dz[None, :], axis=1) / H


def extract_run_timeseries(resolved_config_path: str, plateau_frac: float = 0.8) -> dict:
    """
    Load a completed ROMS run and compute phi(t), Pstr(t), Norkyst-compatible
    slab PEA50(t)/PEA150(t), surface temperature SST(t), rho conservation
    check, velocity step across the structure draft base, and theoretical
    power-balance quantities.
    """
    ds, grid, params = open_roms_dataset(resolved_config_path)
    try:
        phi_da, rho_mix0_da = compute_phi(ds, grid, params)
        Pstr_da = compute_Pstr(ds, grid, params)
        days = compute_time_vector(params)

        phi = np.asarray(phi_da.values, dtype=float)
        Pstr = np.asarray(Pstr_da.values, dtype=float)
        phi0 = float(phi[0])

        # Slab PEA50 / PEA150 (J m^-3, exact Norkyst definition) and surface temp
        rho_tz = ds["rho"].mean(dim=("eta_rho", "xi_rho")).values  # (t, s_rho)
        zw_1d = ds["z_w"].mean(dim=("eta_rho", "xi_rho")).values   # (s_w,)
        pea50 = _compute_pea_slab_series(rho_tz, zw_1d, zmin=-50.0)
        pea150 = _compute_pea_slab_series(rho_tz, zw_1d, zmin=-150.0)
        sst = ds["temp"].isel(s_rho=-1).mean(dim=("eta_rho", "xi_rho")).values.astype(float)

        # Volume-averaged rho conservation check (t=0 vs t=end)
        rho_end = float(grid.average(ds["rho"].isel(ocean_time=-1), axis=("X", "Y", "Z")).values)
        rho0 = float(rho_mix0_da.values)
        rho_rel_err = abs(rho_end - rho0) / max(abs(rho0), 1e-12)

        # Quasi-steady Pstr_diag (exclude initial spin-up transient)
        i0 = max(1, int(np.floor(len(Pstr) * (1.0 - plateau_frac))))
        Pstr_diag = float(np.mean(Pstr[i0:]))

        # Velocity profile diagnostics at final snapshot
        u_r = grid.interp(ds["u"], "X").isel(ocean_time=-1).mean(dim=("eta_rho", "xi_rho")).values
        v_r = grid.interp(ds["v"], "Y").isel(ocean_time=-1).mean(dim=("eta_rho", "xi_rho")).values
        spd_z = np.hypot(u_r, v_r)
        z_r = ds["z_rho"].mean(dim=("eta_rho", "xi_rho")).values  # negative down
        dz = ds["dz"].mean(dim=("eta_rho", "xi_rho")).values

        depth_pos = -z_r
        m_0_25 = depth_pos <= 25.0
        m_25_130 = (depth_pos > 25.0) & (depth_pos <= 130.0)
        u_0_25_end = float(np.sum(spd_z[m_0_25] * dz[m_0_25]) / np.sum(dz[m_0_25]))
        u_25_130_end = float(np.sum(spd_z[m_25_130] * dz[m_25_130]) / np.sum(dz[m_25_130]))

        # Draft-base velocity jump (layer just above vs just below draft)
        draft = float(params["structure"].get("depth_zero_below", 200.0))
        above = np.where(depth_pos <= draft)[0]
        below = np.where(depth_pos > draft)[0]
        if len(above) > 0 and len(below) > 0:
            # depth_pos decreases with k (k=0 bottom, k=N-1 surface)
            k_above = int(above[0])
            k_below = int(below[-1])
            du_draft_step = float(spd_z[k_below] - spd_z[k_above])
        else:
            du_draft_step = 0.0

        est = partial_depth_power_estimate(params)
    finally:
        ds.close()

    return {
        "days": days,
        "phi": phi,
        "phi0": phi0,
        "pea50": pea50,
        "pea150": pea150,
        "sst": sst,
        "Pstr": Pstr,
        "Pstr_diag": Pstr_diag,
        "Pstr_theory": est["Pstr"],
        "draft_eff": est["draft_eff"],
        "delta_rho": est["delta_rho"],
        "L_pyc": est["L_pyc"],
        "H0": float(params["grid"]["H0"]),
        "rho_rel_err": rho_rel_err,
        "u_0_25_end": u_0_25_end,
        "u_25_130_end": u_25_130_end,
        "du_draft_step": du_draft_step,
        "params": params,
    }


def _write_csv(path: str, rows: list) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ===========================================================================
# SWEEP 0: Partial-depth str_a scaling pilot
# ===========================================================================

def analyze_pilot(manifest_path: str = "sweeps/floating_pilot_stra/manifest.yaml") -> list:
    manifest = load_yaml(os.path.join(ROOT_DIR, manifest_path))
    runs = manifest["runs"]

    data_by_name = {}
    meta_by_name = {}
    for r in runs:
        if r.get("status") != "done":
            continue
        name = r["run_name"]
        meta_by_name[name] = r["params"]
        data_by_name[name] = extract_run_timeseries(resolve_repo_path(r["resolved_config"], ROOT_DIR))

    # Index wakeref controls by (zt, label) -> (days, phi)
    wakeref_map = {}
    for name, meta in meta_by_name.items():
        if meta["foundation"] == "wakeref":
            zt = float(meta["initial.temp_zt"])
            wakeref_map[(zt, meta["scale_label"])] = data_by_name[name]

    # Universal full-depth curve S(t*_pyc / A(0.45)) for reference
    A_045 = float(A_c4_model(0.45, **DEFAULT_A_C4_PARAMS))

    summary_rows = []
    curves = defaultdict(dict)  # (zt, foundation) -> scale_label -> dict

    for name, meta in meta_by_name.items():
        zt = float(meta["initial.temp_zt"])
        fnd = meta["foundation"]
        sc_label = meta["scale_label"]
        d = data_by_name[name]

        if fnd == "wakeref":
            raw_loss_end = (d["phi0"] - d["phi"][-1]) / d["phi0"]
            summary_rows.append({
                "run_name": name,
                "foundation": fnd,
                "scale_label": sc_label,
                "scale_factor": 0.0,
                "temp_zt_m": zt,
                "duration_days": round(float(d["days"][-1]), 3),
                "Pstr_theory_Wm2": 0.0,
                "Pstr_diag_Wm2": 0.0,
                "du_draft_step_ms": 0.0,
                "raw_loss_end_pct": round(100.0 * raw_loss_end, 4),
                "corr_loss_end_pct": 0.0,
                "t_star_pyc_end": 0.0,
                "rho_rel_err": d["rho_rel_err"],
            })
            continue

        # Pick longest wakeref covering this run's duration for background subtraction
        w_ref = wakeref_map.get((zt, "214d")) or wakeref_map.get((zt, "30d"))
        phi_wake_interp = np.interp(d["days"], w_ref["days"], w_ref["phi"])
        dphi_str = phi_wake_interp - d["phi"]
        phi_star_raw = d["phi"] / d["phi0"]
        phi_star_corr = 1.0 - (dphi_str / d["phi0"])

        t_sec = d["days"] * 86400.0
        denom_pyc = G * d["delta_rho"] * (d["L_pyc"] ** 2)
        t_star_pyc = t_sec * d["Pstr_diag"] / denom_pyc

        # Local-production full-column-equivalent dimensionless time:
        # Pstr_equiv = Pstr_diag * (H0 / draft_eff) = rho0 * H0 * Pd_active
        Pstr_equiv = d["Pstr_diag"] * (d["H0"] / d["draft_eff"])
        t_star_local = t_sec * Pstr_equiv / denom_pyc

        curves[(zt, fnd)][sc_label] = {
            "days": d["days"],
            "t_star_pyc": t_star_pyc,
            "t_star_local": t_star_local,
            "phi_star_raw": phi_star_raw,
            "phi_star_corr": phi_star_corr,
            "factor": float(meta["scale_factor"]),
            "du_step": d["du_draft_step"],
        }

        summary_rows.append({
            "run_name": name,
            "foundation": fnd,
            "scale_label": sc_label,
            "scale_factor": float(meta["scale_factor"]),
            "temp_zt_m": zt,
            "duration_days": round(float(d["days"][-1]), 3),
            "Pstr_theory_Wm2": d["Pstr_theory"],
            "Pstr_diag_Wm2": d["Pstr_diag"],
            "du_draft_step_ms": round(d["du_draft_step"], 6),
            "raw_loss_end_pct": round(100.0 * (1.0 - phi_star_raw[-1]), 4),
            "corr_loss_end_pct": round(100.0 * (1.0 - phi_star_corr[-1]), 4),
            "t_star_pyc_end": round(float(t_star_pyc[-1]), 4),
            "rho_rel_err": d["rho_rel_err"],
        })

    # Compute pairwise RMSE against 1turb on overlapping t_star_pyc grid
    for r in summary_rows:
        fnd = r["foundation"]
        if fnd == "wakeref":
            r["rmse_vs_1turb_corr"] = 0.0
            r["rmse_vs_1turb_raw"] = 0.0
            continue
        zt = r["temp_zt_m"]
        sc = r["scale_label"]
        ref_c = curves[(zt, fnd)].get("1turb")
        cur_c = curves[(zt, fnd)].get(sc)
        if ref_c and cur_c:
            tmax = min(ref_c["t_star_pyc"][-1], cur_c["t_star_pyc"][-1])
            grid_ts = np.linspace(0.0, tmax, 200)
            y_ref_corr = np.interp(grid_ts, ref_c["t_star_pyc"], ref_c["phi_star_corr"])
            y_cur_corr = np.interp(grid_ts, cur_c["t_star_pyc"], cur_c["phi_star_corr"])
            y_ref_raw = np.interp(grid_ts, ref_c["t_star_pyc"], ref_c["phi_star_raw"])
            y_cur_raw = np.interp(grid_ts, cur_c["t_star_pyc"], cur_c["phi_star_raw"])
            r["rmse_vs_1turb_corr"] = round(float(np.sqrt(np.mean((y_cur_corr - y_ref_corr) ** 2))), 5)
            r["rmse_vs_1turb_raw"] = round(float(np.sqrt(np.mean((y_cur_raw - y_ref_raw) ** 2))), 5)

    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_pilot_stra/summary_metrics.csv")
    _write_csv(out_csv, summary_rows)

    # Plot Figure 1: 2x2 collapse across str_a scales
    ensure_dir(FIG_DIR)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True)
    scale_styles = {
        "farm_avg": ("#2b83ba", "-", 2.2, "Farm-avg (0.14×, 214 d)"),
        "1turb": ("#111111", "--", 2.0, "1-turbine (1×, 30 d)"),
        "10x": ("#fdae61", "-.", 1.9, "10× scaled (3 d)"),
        "100x": ("#d7191c", ":", 2.1, "100× scaled (0.5 d)"),
    }

    for row_i, zt in enumerate([20.0, 50.0]):
        for col_j, fnd in enumerate(["spar", "semisub"]):
            ax = axes[row_i, col_j]
            cdict = curves.get((zt, fnd), {})
            tmax_plot = 0.0
            for sc_key in ["farm_avg", "1turb", "10x", "100x"]:
                if sc_key not in cdict:
                    continue
                c = cdict[sc_key]
                col, ls, lw, lbl = scale_styles[sc_key]
                ax.plot(c["t_star_pyc"], c["phi_star_corr"], color=col, ls=ls, lw=lw, label=lbl)
                # Also show raw (uncorrected) farm_avg as thin dotted line to illustrate AKT_BAK drift
                if sc_key == "farm_avg":
                    ax.plot(
                        c["t_star_pyc"], c["phi_star_raw"],
                        color=col, ls=":", lw=1.1, alpha=0.55,
                        label="Farm-avg raw (incl. AKT_BAK)",
                    )
                tmax_plot = max(tmax_plot, float(c["t_star_pyc"][-1]))

            if tmax_plot > 0:
                ts_grid = np.linspace(0.0, tmax_plot, 250)
                univ = shape_function(ts_grid / A_045, **DEFAULT_SHAPE_PARAMS)
                ax.plot(
                    ts_grid, univ, color="#7b3294", ls="--", lw=1.3, alpha=0.75,
                    label="Full-depth S(t*/A(c4))",
                )
                ax.set_xlim(0.0, tmax_plot * 1.03)

            ax.axhline(0.90, color="gray", ls=":", lw=1.0, alpha=0.8)
            draft_val = 130 if fnd == "spar" else 25
            regime = r"$z_t < d$, direct" if zt < draft_val else r"$z_t > d$, sub-draft"
            fnd_short = FOUNDATION_LABELS[fnd].split(" (")[0]
            ax.set_title(
                rf"{fnd_short} ($d={draft_val}$ m), $z_t={zt:.0f}$ m ({regime})",
                fontsize=10, fontweight="bold",
            )
            ax.set_xlabel(r"$t^*_{\mathrm{pyc}} = t\,P_{\mathrm{str,diag}} / (g\,\Delta\rho\,L_{\mathrm{pyc}}^2)$")
            ax.set_ylabel(r"$\phi^*_{\mathrm{corr}}(t) = 1 - \Delta\phi_{\mathrm{str}}/\phi_0$")
            ax.grid(True, alpha=0.28)
            if row_i == 0 and col_j == 0:
                ax.legend(fontsize=8.0, loc="lower left")

    fig.suptitle(
        r"Partial-depth $\mathrm{str\_a}$ scaling pilot ($H_0=200$ m, $\Delta\rho=1.05$ kg m$^{-3}$, $U_0=0.20$ m s$^{-1}$)",
        fontsize=12, fontweight="bold",
    )
    out_fig = os.path.join(FIG_DIR, "floating_pilot_stra_collapse.png")
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved pilot summary ({len(summary_rows)} rows) -> {out_csv}")
    print(f"Saved pilot figure -> {out_fig}")
    return summary_rows


# ===========================================================================
# SWEEP 1: Uniform-flow factorial sweep
# ===========================================================================

def analyze_uniform(manifest_path: str = "sweeps/floating_uniform/manifest.yaml") -> list:
    manifest = load_yaml(os.path.join(ROOT_DIR, manifest_path))
    runs = manifest["runs"]

    raw_data = {}
    meta_map = {}
    for r in runs:
        if r.get("status") != "done":
            continue
        name = r["run_name"]
        meta_map[name] = r["params"]
        raw_data[name] = extract_run_timeseries(resolve_repo_path(r["resolved_config"], ROOT_DIR))

    # Index wakeref by (zt, dT, U0)
    wakeref_by_state = {}
    for name, meta in meta_map.items():
        if meta["foundation"] == "wakeref":
            key = (float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"]), float(meta["bodyforce.U0"]))
            wakeref_by_state[key] = raw_data[name]

    A_045 = float(A_c4_model(0.45, **DEFAULT_A_C4_PARAMS))
    summary_rows = []
    ts_store = {}  # (fnd, zt, dT, U0) -> dict

    for name, meta in meta_map.items():
        fnd = meta["foundation"]
        zt = float(meta["initial.temp_zt"])
        dT = float(meta["initial.temp_dT"])
        u0 = float(meta["bodyforce.U0"])
        d = raw_data[name]
        w = wakeref_by_state[(zt, dT, u0)]

        dphi_str = w["phi"] - d["phi"]  # J/m2 structure-induced PEA reduction
        frac_loss = dphi_str / d["phi0"]
        phi_star_corr = 1.0 - frac_loss

        dpea50_str = w["pea50"] - d["pea50"]
        dpea150_str = w["pea150"] - d["pea150"]
        dsst_str = d["sst"] - w["sst"]  # negative = surface cooling from upward mixing
        pea50_0 = float(w["pea50"][0])

        H0 = d["H0"]
        dpea_3d = _interp_at_day(d["days"], dphi_str / H0, 3.0)
        dpea_15d = _interp_at_day(d["days"], dphi_str / H0, 15.0)
        dpea_30d = _interp_at_day(d["days"], dphi_str / H0, 30.0)
        dpea50_15d = _interp_at_day(d["days"], dpea50_str, 15.0)
        loss50_15d_pct = 100.0 * dpea50_15d / pea50_0 if pea50_0 > 1.0 else np.nan
        dpea150_15d = _interp_at_day(d["days"], dpea150_str, 15.0)
        dsst_15d = _interp_at_day(d["days"], dsst_str, 15.0)
        pct_3d = 100.0 * _interp_at_day(d["days"], frac_loss, 3.0)
        pct_15d = 100.0 * _interp_at_day(d["days"], frac_loss, 15.0)
        pct_30d = 100.0 * _interp_at_day(d["days"], frac_loss, 30.0)

        t10_days = _crossing_time(d["days"], frac_loss, threshold=0.10)
        denom_pyc = G * d["delta_rho"] * (d["L_pyc"] ** 2)

        if d["Pstr_diag"] > 0:
            t_star_pyc = (d["days"] * 86400.0) * d["Pstr_diag"] / denom_pyc
            Pstr_equiv = d["Pstr_diag"] * (H0 / d["draft_eff"])
            t_star_local = (d["days"] * 86400.0) * Pstr_equiv / denom_pyc
            t10_star_pyc = (t10_days * 86400.0) * d["Pstr_diag"] / denom_pyc if np.isfinite(t10_days) else np.nan
            t10_star_local = (t10_days * 86400.0) * Pstr_equiv / denom_pyc if np.isfinite(t10_days) else np.nan
            # Early-time pre-saturation mixing efficiency Gamma_eff over days 0.5 -> 2.5:
            phi_0p5d = _interp_at_day(d["days"], dphi_str, 0.5)
            phi_2p5d = _interp_at_day(d["days"], dphi_str, 2.5)
            gamma_eff_early = ((phi_2p5d - phi_0p5d) / (2.0 * 86400.0)) / d["Pstr_diag"]
            gamma_eff_15d = (_interp_at_day(d["days"], dphi_str, 15.0) / (15.0 * 86400.0)) / d["Pstr_diag"]
        else:
            t_star_pyc = np.zeros_like(d["days"])
            t_star_local = np.zeros_like(d["days"])
            t10_star_pyc = np.nan
            t10_star_local = np.nan
            gamma_eff_early = 0.0
            gamma_eff_15d = 0.0

        wakeref_loss_30d_pct = 100.0 * (w["phi0"] - w["phi"][-1]) / w["phi0"]

        row = {
            "run_name": name,
            "foundation": fnd,
            "draft_nominal_m": float(meta["structure.depth_zero_below"]),
            "draft_eff_m": round(d["draft_eff"], 3),
            "temp_zt_m": zt,
            "zt_over_draft": round(zt / d["draft_eff"], 4) if d["draft_eff"] > 0 else np.nan,
            "temp_dT_C": dT,
            "delta_rho_kgm3": round(d["delta_rho"], 4),
            "U0_ms": u0,
            "phi0_Jm2": round(d["phi0"], 2),
            "PEA0_Jm3": round(d["phi0"] / H0, 3),
            "Pstr_theory_Wm2": d["Pstr_theory"],
            "Pstr_diag_Wm2": d["Pstr_diag"],
            "dPEA_3d_Jm3": round(dpea_3d, 4),
            "dPEA_15d_Jm3": round(dpea_15d, 4),
            "dPEA_30d_Jm3": round(dpea_30d, 4),
            "dPEA150_15d_Jm3": round(dpea150_15d, 4),
            "dPEA50_15d_Jm3": round(dpea50_15d, 4),
            "loss50_15d_pct": round(loss50_15d_pct, 3) if np.isfinite(loss50_15d_pct) else np.nan,
            "dSST_15d_C": round(dsst_15d, 4),
            "loss_3d_pct": round(pct_3d, 3),
            "loss_15d_pct": round(pct_15d, 3),
            "loss_30d_pct": round(pct_30d, 3),
            "t10_days": round(t10_days, 3) if np.isfinite(t10_days) else np.nan,
            "t10_star_pyc": round(t10_star_pyc, 4) if np.isfinite(t10_star_pyc) else np.nan,
            "t10_star_local": round(t10_star_local, 4) if np.isfinite(t10_star_local) else np.nan,
            "gamma_eff_early": round(gamma_eff_early, 4),
            "gamma_eff_15d": round(gamma_eff_15d, 4),
            "wakeref_loss_30d_pct": round(wakeref_loss_30d_pct, 4),
            "rho_rel_err": d["rho_rel_err"],
        }
        summary_rows.append(row)
        ts_store[(fnd, zt, dT, u0)] = {
            **row,
            "days": d["days"],
            "phi_star_corr": phi_star_corr,
            "t_star_pyc": t_star_pyc,
            "t_star_local": t_star_local,
            "resolved_config": resolve_repo_path(
                next(x["resolved_config"] for x in runs if x["run_name"] == name), ROOT_DIR
            ),
        }

    summary_rows.sort(key=lambda r: (r["foundation"], r["U0_ms"], r["temp_dT_C"], r["temp_zt_m"]))
    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_uniform/summary_metrics.csv")
    _write_csv(out_csv, summary_rows)

    ensure_dir(FIG_DIR)
    zt_vals = sorted({r["temp_zt_m"] for r in summary_rows})
    dT_vals = sorted({r["temp_dT_C"] for r in summary_rows})
    u0_vals = sorted({r["U0_ms"] for r in summary_rows})

    # -----------------------------------------------------------------------
    # Figure 2: 15-day PEA reduction (fractional % and absolute J/m3) vs z_t
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), sharex=True, constrained_layout=True)
    u_styles = {0.15: ("--", "o", "U0=0.15 m/s"), 0.25: ("-", "s", "U0=0.25 m/s")}

    for col_j, dT in enumerate(dT_vals):
        drho = ts_store[("spar", zt_vals[0], dT, u0_vals[0])]["delta_rho_kgm3"]
        ax_pct = axes[0, col_j]
        ax_abs = axes[1, col_j]

        for fnd in ["spar", "semisub"]:
            for u0 in u0_vals:
                ls, mk, ulbl = u_styles[u0]
                ys_pct = [ts_store[(fnd, zt, dT, u0)]["loss_15d_pct"] for zt in zt_vals]
                ys_abs = [ts_store[(fnd, zt, dT, u0)]["dPEA_15d_Jm3"] for zt in zt_vals]
                lbl = f"{fnd.capitalize()} ({ulbl})"
                ax_pct.plot(zt_vals, ys_pct, color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, ms=5.5, label=lbl)
                ax_abs.plot(zt_vals, ys_abs, color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, ms=5.5, label=lbl)

        for ax in (ax_pct, ax_abs):
            ax.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2, alpha=0.8)
            ax.grid(True, alpha=0.28)

        ax_pct.axhline(10.0, color="gray", ls="--", lw=0.9, alpha=0.7)
        ax_pct.set_title(rf"$\Delta\rho = {drho:.2f}$ kg m$^{{-3}}$ ($\Delta T = {dT:g}^\circ$C)", fontsize=10.5, fontweight="bold")
        if col_j == 0:
            ax_pct.set_ylabel("15-day PEA reduction (%)")
            ax_abs.set_ylabel(r"15-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$)")
            ax_pct.legend(fontsize=8.0, loc="upper right")
        ax_abs.set_xlabel(r"Pycnocline depth $z_t$ (m)")

    fig.suptitle(
        "Uniform-Flow 15-Day Stratification Erosion: Spar (d=130 m) vs. Semisubmersible (d=25 m, dotted line)",
        fontsize=12, fontweight="bold",
    )
    fig2_path = os.path.join(FIG_DIR, "floating_uniform_15d_pea_regimes.png")
    fig.savefig(fig2_path, dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: t_10%, Mixing efficiency vs z_t/d, and Dimensional Collapse
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)

    # Panel A: t_10% vs z_t at U0 = 0.25 m/s across all 3 delta_rho
    ax0 = axes[0]
    dT_markers = {dT_vals[0]: "^", dT_vals[1]: "o", dT_vals[2]: "s"}
    dT_lws = {dT_vals[0]: 1.4, dT_vals[1]: 1.9, dT_vals[2]: 2.3}
    for fnd in ["spar", "semisub"]:
        for dT in dT_vals:
            drho = ts_store[(fnd, zt_vals[0], dT, 0.25)]["delta_rho_kgm3"]
            t10s = [ts_store[(fnd, zt, dT, 0.25)]["t10_days"] for zt in zt_vals]
            plot_y = [v if np.isfinite(v) else 32.0 for v in t10s]
            ax0.plot(
                zt_vals, plot_y, color=FOUNDATION_COLORS[fnd], marker=dT_markers[dT],
                lw=dT_lws[dT], ls="-" if fnd == "spar" else "--",
                label=f"{fnd.capitalize()}, Δρ={drho:.2f}",
            )
            # Mark censored (>30 d) points with open X
            for zt, raw_v in zip(zt_vals, t10s):
                if not np.isfinite(raw_v):
                    ax0.plot(zt, 32.0, marker="x", ms=8, mew=1.8, color=FOUNDATION_COLORS[fnd])

    ax0.axhline(30.0, color="gray", ls=":", lw=1.1)
    ax0.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.8)
    ax0.set_ylim(0, 34.5)
    ax0.set_xlabel(r"Pycnocline depth $z_t$ (m)")
    ax0.set_ylabel(r"Time to 10% PEA loss $t_{10\%}$ (days; $\times$ = $>30$ d)")
    ax0.set_title(r"(a) $t_{10\%}$ Benchmark ($U_0 = 0.25$ m s$^{-1}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=7.3, ncol=2, loc="upper left")

    # Panel B: Early pre-saturation mixing efficiency Gamma_eff vs z_t / draft_eff
    from scipy.optimize import curve_fit
    ax1 = axes[1]
    fit_x_g, fit_y_g = [], []
    for fnd in ["spar", "semisub"]:
        by_ratio = defaultdict(list)
        for zt in zt_vals:
            for dT in dT_vals:
                for u0 in u0_vals:
                    rec = ts_store[(fnd, zt, dT, u0)]
                    # Exclude only runs already heavily saturated (>25% mixed) by day 3
                    if rec["loss_3d_pct"] < 25.0:
                        by_ratio[rec["zt_over_draft"]].append(rec["gamma_eff_early"])
                        fit_x_g.append(rec["zt_over_draft"])
                        fit_y_g.append(rec["gamma_eff_early"])
        xs = sorted(by_ratio.keys())
        means = [np.mean(by_ratio[x]) for x in xs]
        stds = [np.std(by_ratio[x]) for x in xs]
        ax1.errorbar(
            xs, means, yerr=stds, color=FOUNDATION_COLORS[fnd],
            marker="o" if fnd == "spar" else "s", lw=1.8, capsize=3, ls="none",
            label=FOUNDATION_LABELS[fnd],
        )

    def _gamma_hill(x, g0, x0, p):
        return g0 / (1.0 + (x / x0) ** p)

    popt_g, _ = curve_fit(_gamma_hill, np.array(fit_x_g), np.array(fit_y_g), p0=[0.30, 1.3, 2.2])
    pred_g = _gamma_hill(np.array(fit_x_g), *popt_g)
    r2_g = 1.0 - np.sum((np.array(fit_y_g) - pred_g) ** 2) / np.sum((np.array(fit_y_g) - np.mean(fit_y_g)) ** 2)
    xg_smooth = np.geomspace(0.08, 3.4, 200)
    ax1.plot(
        xg_smooth, _gamma_hill(xg_smooth, *popt_g), color="black", lw=1.8, ls="-",
        label=rf"Fit ($R^2={r2_g:.3f}$): $\Gamma_0={popt_g[0]:.2f}, \xi_0={popt_g[1]:.2f}$",
    )
    ax1.axvline(1.0, color="gray", ls="--", lw=1.0, label=r"$z_t / d_{\mathrm{eff}} = 1$")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$")
    ax1.set_ylabel(r"Initial efficiency $\Gamma_{\mathrm{eff}} = (-\Delta\phi_{\mathrm{str}}/\Delta t)/P_{\mathrm{str}}$")
    ax1.set_title(r"(b) Master Efficiency Curve (Days 0.5–2.5)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=7.6, loc="lower left")

    # Panel C: Dimensionless t*_{10%,pyc} master collapse vs z_t / draft_eff
    ax2 = axes[2]
    fit_x_t, fit_y_t = [], []
    for fnd in ["spar", "semisub"]:
        xs_f, ys_f = [], []
        for zt in zt_vals:
            for dT in dT_vals:
                for u0 in u0_vals:
                    rec = ts_store[(fnd, zt, dT, u0)]
                    if np.isfinite(rec["t10_star_pyc"]):
                        xs_f.append(rec["zt_over_draft"])
                        ys_f.append(rec["t10_star_pyc"])
                        fit_x_t.append(rec["zt_over_draft"])
                        fit_y_t.append(rec["t10_star_pyc"])
        ax2.scatter(
            xs_f, ys_f, color=FOUNDATION_COLORS[fnd],
            marker="o" if fnd == "spar" else "s", s=38, alpha=0.82,
            label=FOUNDATION_LABELS[fnd],
        )

    def _t10_law(x, t0, x0, q):
        return t0 * (1.0 + (x / x0) ** q)

    popt_t, _ = curve_fit(_t10_law, np.array(fit_x_t), np.array(fit_y_t), p0=[0.17, 0.95, 1.8])
    pred_t = _t10_law(np.array(fit_x_t), *popt_t)
    r2_t = 1.0 - np.sum((np.array(fit_y_t) - pred_t) ** 2) / np.sum((np.array(fit_y_t) - np.mean(fit_y_t)) ** 2)
    xt_smooth = np.geomspace(0.08, 2.2, 200)
    ax2.plot(
        xt_smooth, _t10_law(xt_smooth, *popt_t), color="black", lw=1.9,
        label=rf"Master fit ($R^2={r2_t:.3f}$): $t^*_0={popt_t[0]:.3f}[1+(z_t/({popt_t[1]:.2f}d))^{{{popt_t[2]:.2f}}}]$",
    )
    # Full-depth S(t*/A(0.45)) = 0.90 reference
    x_grid_s = np.linspace(0.0, 1.0, 2000)
    s_vals = shape_function(x_grid_s, **DEFAULT_SHAPE_PARAMS)
    x10_univ = float(np.interp(0.90, s_vals[::-1], x_grid_s[::-1]))
    t10_univ = x10_univ * A_045
    ax2.axhline(t10_univ, color="#7b3294", ls=":", lw=1.4, label=rf"Full-depth $S(t^*/A)$ ($t^*_{{10\%}}={t10_univ:.3f}$)")
    ax2.axvline(1.0, color="gray", ls="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$")
    ax2.set_ylabel(r"Dimensionless 10%-loss time $t^*_{10\%,\mathrm{pyc}}$")
    ax2.set_title(r"(c) Universal $t^*_{10\%,\mathrm{pyc}}$ Collapse ($N=40$)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=7.3, loc="upper left")

    fig3_path = os.path.join(FIG_DIR, "floating_uniform_t10_and_efficiency.png")
    fig.savefig(fig3_path, dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 4: Vertical profile mechanism (z_t = 20 m vs z_t = 50 m)
    # -----------------------------------------------------------------------
    _plot_vertical_mechanism(ts_store)

    # -----------------------------------------------------------------------
    # Figure 4b: Metric Reversal -- Whole-Column PEA200 vs Upper-Ocean PEA50 & SST
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), constrained_layout=True)
    for fnd in ["spar", "semisub"]:
        for u0 in u0_vals:
            ls, mk, ulbl = u_styles[u0]
            lbl = f"{fnd.capitalize()} ({ulbl})"
            y_pea200 = [ts_store[(fnd, zt, 6.0, u0)]["dPEA_15d_Jm3"] for zt in zt_vals]
            y_pea50 = [ts_store[(fnd, zt, 6.0, u0)]["dPEA50_15d_Jm3"] for zt in zt_vals]
            y_sst = [-ts_store[(fnd, zt, 6.0, u0)]["dSST_15d_C"] for zt in zt_vals]
            axes[0].plot(zt_vals, y_pea200, color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)
            axes[1].plot(zt_vals, y_pea50, color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)
            axes[2].plot(zt_vals, y_sst, color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)

    titles_m = [
        r"(a) Whole-Column $\Delta\mathrm{PEA}_{0\mathrm{-}200}$ (J m$^{-3}$)",
        r"(b) Upper-Ocean $\Delta\mathrm{PEA}_{0\mathrm{-}50}$ (pea50, J m$^{-3}$)",
        r"(c) Surface Cooling $-\Delta\mathrm{SST}$ ($^\circ$C)",
    ]
    ylabels_m = [
        r"15-day $\Delta\mathrm{PEA}_{0\mathrm{-}200}$ (J m$^{-3}$)",
        r"15-day $\Delta\mathrm{PEA}_{0\mathrm{-}50}$ (J m$^{-3}$)",
        r"15-day Surface Cooling $-\Delta T_{\mathrm{surf}}$ ($^\circ$C)",
    ]
    for j, ax in enumerate(axes):
        ax.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2, alpha=0.8)
        ax.axvline(50.0, color="gray", ls="--", lw=0.9, alpha=0.5 if j == 1 else 0.0)
        ax.set_title(titles_m[j], fontsize=10.5, fontweight="bold")
        ax.set_xlabel(r"Pycnocline depth $z_t$ (m)")
        ax.set_ylabel(ylabels_m[j])
        ax.grid(True, alpha=0.28)
    axes[0].legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        r"Metric Reversal Across Integration Depth ($\Delta\rho = 1.05$ kg m$^{-3}$, Day 15): Whole-Column PEA Favors Spar, Upper-Ocean PEA50 & SST Favor Semisub When $z_t \leq 25$ m",
        fontsize=11.0, fontweight="bold",
    )
    fig4b_path = os.path.join(FIG_DIR, "floating_pea50_vs_pea200_metric_reversal.png")
    fig.savefig(fig4b_path, dpi=180)
    plt.close(fig)

    print(f"Saved uniform sweep summary ({len(summary_rows)} rows) -> {out_csv}")
    print(f"Saved uniform figures -> {fig2_path}, {fig3_path}, {fig4b_path}")
    return summary_rows


def _plot_vertical_mechanism(ts_store: dict) -> None:
    """Plot vertical profiles of density anomaly, velocity speed, buoyancy
    frequency N^2, TKE, and AKt at day 15 for zt=20m vs zt=50m."""
    dT_sel, u0_sel = 6.0, 0.25
    fig, axes = plt.subplots(2, 5, figsize=(19.0, 7.6), sharey=True, constrained_layout=True)

    for row_i, zt in enumerate([20.0, 50.0]):
        for fnd in ["wakeref", "spar", "semisub"]:
            rec = ts_store.get((fnd, zt, dT_sel, u0_sel))
            if not rec:
                continue
            ds, grid, _ = open_roms_dataset(rec["resolved_config"])
            try:
                # Find snapshot closest to day 15
                t_idx = min(len(rec["days"]) - 1, int(round(15.0 * 24)))
                z_r = -ds["z_rho"].mean(dim=("eta_rho", "xi_rho")).values
                z_w = -ds["z_w"].mean(dim=("eta_rho", "xi_rho")).values
                rho_15 = ds["rho"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values
                rho_0 = ds["rho"].isel(ocean_time=0).mean(dim=("eta_rho", "xi_rho")).values
                tke_15 = ds["tke"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values
                akt_15 = ds["AKt"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values

                # Velocity speed at rho points (u, v interpolated from their
                # native staggered points), day 15.
                u_r = grid.interp(ds["u"].isel(ocean_time=t_idx), "X")
                v_r = grid.interp(ds["v"].isel(ocean_time=t_idx), "Y")
                speed_15 = np.hypot(u_r, v_r).mean(dim=("eta_rho", "xi_rho")).values

                # Buoyancy frequency N^2 = -(g/rho0) * d(rho)/dz, on w-points
                # (same convention as the Richardson-number definition used
                # for the Norkyst analysis, see structure-mixing-norkyst-
                # analysis's metrics skill): negative rho gradient (density
                # increasing downward) -> N^2 > 0 (stable stratification).
                rho_z15 = ds["rho"].isel(ocean_time=t_idx)
                dz_rho_w = grid.diff(ds["z_rho"], "Z", padding="extend")
                drho_w = grid.diff(rho_z15, "Z", padding="extend")
                n2_15 = (-G / RHO0 * drho_w / dz_rho_w).mean(dim=("eta_rho", "xi_rho")).values
            finally:
                ds.close()

            col = FOUNDATION_COLORS[fnd]
            ls = "--" if fnd == "wakeref" else "-"
            lw = 1.5 if fnd == "wakeref" else 2.1
            if fnd == "wakeref":
                axes[row_i, 0].plot(rho_0, z_r, color="black", ls=":", lw=1.2, label="Initial (day 0)")
            axes[row_i, 0].plot(rho_15, z_r, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])
            axes[row_i, 1].plot(speed_15, z_r, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])
            axes[row_i, 2].plot(n2_15, z_w, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])
            axes[row_i, 3].plot(tke_15, z_w, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])
            axes[row_i, 4].plot(akt_15, z_w, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])

        for col_j in range(5):
            ax = axes[row_i, col_j]
            ax.axhline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.75)
            ax.axhline(130.0, color=FOUNDATION_COLORS["spar"], ls=":", lw=1.1, alpha=0.75)
            ax.axhline(zt, color="gray", ls="-.", lw=0.9, alpha=0.5)
            ax.grid(True, alpha=0.28)
            if col_j == 0:
                ax.set_ylabel("Depth (m)")

        axes[row_i, 0].set_title(f"Density Anomaly at Day 15 ($z_t = {zt:.0f}$ m)", fontsize=10, fontweight="bold")
        axes[row_i, 1].set_title(f"Velocity (Speed/Shear) at Day 15 ($z_t = {zt:.0f}$ m)", fontsize=10, fontweight="bold")
        axes[row_i, 2].set_title(f"Buoyancy Frequency $N^2$ at Day 15 ($z_t = {zt:.0f}$ m)", fontsize=10, fontweight="bold")
        axes[row_i, 3].set_title(f"TKE Profile at Day 15 ($z_t = {zt:.0f}$ m)", fontsize=10, fontweight="bold")
        axes[row_i, 4].set_title(f"Eddy Diffusivity $AK_t$ at Day 15 ($z_t = {zt:.0f}$ m)", fontsize=10, fontweight="bold")
        axes[row_i, 3].set_xscale("log")
        axes[row_i, 4].set_xscale("log")
        axes[row_i, 3].set_xlim(5e-9, 2e-3)
        axes[row_i, 4].set_xlim(5e-7, 2e-1)
        axes[row_i, 2].axvline(0.0, color="k", lw=0.8, alpha=0.5)

    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylim(160.0, 0.0)
    axes[0, 0].legend(fontsize=8.0, loc="lower left")
    axes[1, 0].set_xlabel(r"$\rho - 1000$ (kg m$^{-3}$)")
    axes[1, 1].set_xlabel(r"Speed (m s$^{-1}$)")
    axes[1, 2].set_xlabel(r"$N^2$ (s$^{-2}$)")
    axes[1, 3].set_xlabel(r"TKE $k$ (m$^2$ s$^{-2}$)")
    axes[1, 4].set_xlabel(r"$AK_t$ (m$^2$ s$^{-1}$)")

    fig.suptitle(
        r"Vertical Mechanism Comparison at Day 15 ($\Delta\rho = 1.05$ kg m$^{-3}$, $U_0 = 0.25$ m s$^{-1}$; dotted lines = 25 m & 130 m drafts)",
        fontsize=11.5, fontweight="bold",
    )
    out_path = os.path.join(FIG_DIR, "floating_profiles_vertical_mechanism.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved vertical mechanism figure -> {out_path}")


# ===========================================================================
# SWEEP 2: Surface-intensified vertical shear sweep
# ===========================================================================

def analyze_shear(manifest_path: str = "sweeps/floating_shear/manifest.yaml") -> list:
    manifest = load_yaml(os.path.join(ROOT_DIR, manifest_path))
    runs = manifest["runs"]

    raw_data = {}
    meta_map = {}
    for r in runs:
        if r.get("status") != "done":
            continue
        name = r["run_name"]
        meta_map[name] = r["params"]
        raw_data[name] = extract_run_timeseries(resolve_repo_path(r["resolved_config"], ROOT_DIR))

    # Index wakeref by (profile_tag, zt, dT)
    wakeref_map = {}
    for name, meta in meta_map.items():
        if meta["foundation"] == "wakeref":
            key = (meta["profile_tag"], float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"]))
            wakeref_map[key] = raw_data[name]

    summary_rows = []
    store = {}  # (subset, fnd, profile_tag, zt, dT) -> dict

    for name, meta in meta_map.items():
        subset = meta["subset"]
        fnd = meta["foundation"]
        tag = meta["profile_tag"]
        r_shear = float(meta["shear_ratio"])
        hs = float(meta["hs_m"])
        zt = float(meta["initial.temp_zt"])
        dT = float(meta["initial.temp_dT"])
        d = raw_data[name]
        w = wakeref_map[(tag, zt, dT)]
        H0 = d["H0"]

        # Ambient shear mixing in wakeref itself
        wakeref_loss_15d_pct = 100.0 * (w["phi0"] - _interp_at_day(w["days"], w["phi"], 15.0)) / w["phi0"]
        wakeref_loss_30d_pct = 100.0 * (w["phi0"] - w["phi"][-1]) / w["phi0"]

        # Structure-induced anomaly relative to matched wakeref
        dphi_str = w["phi"] - d["phi"]
        frac_str = dphi_str / d["phi0"]
        total_frac = (d["phi0"] - d["phi"]) / d["phi0"]

        dpea50_str = w["pea50"] - d["pea50"]
        dsst_str = d["sst"] - w["sst"]
        dpea50_str_15d = _interp_at_day(d["days"], dpea50_str, 15.0)
        dsst_str_15d = _interp_at_day(d["days"], dsst_str, 15.0)

        dpea_str_15d = _interp_at_day(d["days"], dphi_str / H0, 15.0)
        dpea_str_30d = _interp_at_day(d["days"], dphi_str / H0, 30.0)
        pct_str_15d = 100.0 * _interp_at_day(d["days"], frac_str, 15.0)
        pct_str_30d = 100.0 * _interp_at_day(d["days"], frac_str, 30.0)
        pct_tot_15d = 100.0 * _interp_at_day(d["days"], total_frac, 15.0)
        t10_str_days = _crossing_time(d["days"], frac_str, threshold=0.10)

        if d["Pstr_diag"] > 0:
            gamma_15d = (_interp_at_day(d["days"], dphi_str, 15.0) / (15.0 * 86400.0)) / d["Pstr_diag"]
            phi_1d = _interp_at_day(d["days"], dphi_str, 1.0)
            phi_5d = _interp_at_day(d["days"], dphi_str, 5.0)
            gamma_1_5d = ((phi_5d - phi_1d) / (4.0 * 86400.0)) / d["Pstr_diag"]
        else:
            gamma_15d = 0.0
            gamma_1_5d = 0.0

        row = {
            "run_name": name,
            "subset": subset,
            "foundation": fnd,
            "profile_tag": tag,
            "shear_ratio": r_shear,
            "hs_m": hs,
            "u_surf_ms": meta["u_surf"],
            "u_deep_ms": meta["u_deep"],
            "temp_zt_m": zt,
            "temp_dT_C": dT,
            "delta_rho_kgm3": round(d["delta_rho"], 4),
            "Pstr_theory_Wm2": d["Pstr_theory"],
            "Pstr_diag_Wm2": d["Pstr_diag"],
            "wakeref_loss_15d_pct": round(wakeref_loss_15d_pct, 3),
            "wakeref_loss_30d_pct": round(wakeref_loss_30d_pct, 3),
            "dPEA_str_15d_Jm3": round(dpea_str_15d, 4),
            "dPEA_str_30d_Jm3": round(dpea_str_30d, 4),
            "dPEA50_str_15d_Jm3": round(dpea50_str_15d, 4),
            "dSST_str_15d_C": round(dsst_str_15d, 4),
            "loss_str_15d_pct": round(pct_str_15d, 3),
            "loss_str_30d_pct": round(pct_str_30d, 3),
            "loss_total_15d_pct": round(pct_tot_15d, 3),
            "t10_str_days": round(t10_str_days, 3) if np.isfinite(t10_str_days) else np.nan,
            "gamma_eff_1_5d": round(gamma_1_5d, 4),
            "gamma_eff_15d": round(gamma_15d, 4),
            "rho_rel_err": d["rho_rel_err"],
        }
        summary_rows.append(row)
        store[(subset, fnd, tag, zt, dT)] = row

    summary_rows.sort(key=lambda r: (r["subset"], r["foundation"], r["shear_ratio"], r["hs_m"], r["temp_dT_C"], r["temp_zt_m"]))
    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_shear/summary_metrics.csv")
    _write_csv(out_csv, summary_rows)

    ensure_dir(FIG_DIR)

    # -----------------------------------------------------------------------
    # Figure 5: Shear profiles + 15-day structure anomaly + Semisub/Spar ratio
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0), constrained_layout=True)

    # Panel A: Velocity profiles for r = 1.0, 1.4, 2.0 (hs = 35 m)
    ax0 = axes[0]
    r_colors = {1.0: "#333333", 1.4: "#2b83ba", 2.0: "#d7191c"}
    for tag, r_val in [("r1p0_hs35", 1.0), ("r1p4_hs35", 1.4), ("r2p0_hs35", 2.0)]:
        pfile = os.path.join(ROOT_DIR, f"profiles/floating_shear_{tag}.txt")
        pdata = np.loadtxt(pfile, comments="#")
        ax0.plot(pdata[:, 1], pdata[:, 0], color=r_colors[r_val], lw=2.2, label=f"r = {r_val:.1f} (hs=35 m)")
    ax0.axhspan(0.0, 25.0, facecolor=FOUNDATION_COLORS["semisub"], alpha=0.12, label="Semisub (0–25 m)")
    ax0.axhline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2)
    ax0.axhline(130.0, color=FOUNDATION_COLORS["spar"], ls=":", lw=1.2, label="Spar draft (130 m)")
    ax0.invert_yaxis()
    ax0.set_ylim(200.0, 0.0)
    ax0.set_xlabel(r"Target current speed $u(z)$ (m s$^{-1}$)")
    ax0.set_ylabel("Depth (m)")
    ax0.set_title(r"(a) Matched-Transport Profiles ($\bar{U}=0.20$ m s$^{-1}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=8.0, loc="lower right")

    # Panel B: 15-day structure-induced dPEA (J/m3) vs z_t at moderate stratification (dT=6.0, drho=1.05)
    ax1 = axes[1]
    zt_main = [12.0, 25.0, 40.0, 70.0]
    r_ls = {1.0: ":", 1.4: "--", 2.0: "-"}
    for fnd in ["spar", "semisub"]:
        for tag, r_val in [("r1p0_hs35", 1.0), ("r1p4_hs35", 1.4), ("r2p0_hs35", 2.0)]:
            ys = [store[("main", fnd, tag, zt, 6.0)]["dPEA_str_15d_Jm3"] for zt in zt_main]
            ax1.plot(
                zt_main, ys, color=FOUNDATION_COLORS[fnd], ls=r_ls[r_val],
                marker="o" if fnd == "spar" else "s", lw=2.0,
                label=f"{fnd.capitalize()}, r={r_val:.1f}",
            )
    ax1.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.7)
    ax1.set_xlabel(r"Pycnocline depth $z_t$ (m)")
    ax1.set_ylabel(r"15-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$, vs. wakeref)")
    ax1.set_title(r"(b) Shear Boost ($\Delta\rho = 1.05$ kg m$^{-3}$)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=7.8, ncol=2, loc="upper right")

    # Panel C: Semisub / Spar 15-day structure PEA-reduction ratio across z_t and r
    ax2 = axes[2]
    dT_styles = {2.0: ("^", 0.55), 6.0: ("o", 1.0), 17.2: ("s", 0.8)}
    for tag, r_val in [("r1p0_hs35", 1.0), ("r1p4_hs35", 1.4), ("r2p0_hs35", 2.0)]:
        for dT in [2.0, 6.0, 17.2]:
            mk, alph = dT_styles[dT]
            drho = store[("main", "spar", tag, 12.0, dT)]["delta_rho_kgm3"]
            ratios = []
            for zt in zt_main:
                v_semi = store[("main", "semisub", tag, zt, dT)]["dPEA_str_15d_Jm3"]
                v_spar = store[("main", "spar", tag, zt, dT)]["dPEA_str_15d_Jm3"]
                ratios.append(v_semi / v_spar if v_spar > 1e-5 else np.nan)
            lbl = f"r={r_val:.1f}, Δρ={drho:.2f}" if dT in (6.0, 17.2) else None
            ax2.plot(zt_main, ratios, color=r_colors[r_val], marker=mk, alpha=alph, lw=1.8 if dT == 6.0 else 1.2, label=lbl)

    ax2.axhline(1.0, color="black", ls="--", lw=1.3, label="Equal impact (Semisub = Spar)")
    ax2.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.7)
    ax2.set_xlabel(r"Pycnocline depth $z_t$ (m)")
    ax2.set_ylabel(r"15-day ratio $\Delta\mathrm{PEA}_{\mathrm{semisub}} / \Delta\mathrm{PEA}_{\mathrm{spar}}$")
    ax2.set_title("(c) Semisub-to-Spar Crossover Ratio", fontsize=10.5, fontweight="bold")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=7.6, loc="upper right")

    fig5_path = os.path.join(FIG_DIR, "floating_shear_comparison.png")
    fig.savefig(fig5_path, dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 6: Power-normalized efficiency under shear + h_s sensitivity
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), constrained_layout=True)

    # Panel A: Power-normalized efficiency Gamma_eff(15d) vs z_t across shear r (dT = 6.0)
    ax0 = axes[0]
    for fnd in ["spar", "semisub"]:
        for tag, r_val in [("r1p0_hs35", 1.0), ("r1p4_hs35", 1.4), ("r2p0_hs35", 2.0)]:
            ys = [store[("main", fnd, tag, zt, 6.0)]["gamma_eff_15d"] for zt in zt_main]
            ax0.plot(
                zt_main, ys, color=FOUNDATION_COLORS[fnd], ls=r_ls[r_val],
                marker="o" if fnd == "spar" else "s", lw=1.9,
                label=f"{fnd.capitalize()}, r={r_val:.1f}",
            )
    ax0.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1)
    ax0.set_xlabel(r"Pycnocline depth $z_t$ (m)")
    ax0.set_ylabel(r"15-day Efficiency $\Gamma_{\mathrm{eff}} = (\Delta\phi_{\mathrm{str}} / \Delta t) / P_{\mathrm{str,diag}}$")
    ax0.set_title(r"(a) Power-Normalized Efficiency ($\Delta\rho = 1.05$ kg m$^{-3}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=8.0, ncol=2, loc="upper right")

    # Panel B: Sensitivity to shear decay scale h_s in {20, 35, 50} m at r = 1.4, dT = 6.0
    ax1 = axes[1]
    zt_hs = [12.0, 25.0, 40.0]
    hs_specs = [
        ("hs_sens", "r1p4_hs20", 20.0, ":"),
        ("main", "r1p4_hs35", 35.0, "-"),
        ("hs_sens", "r1p4_hs50", 50.0, "--"),
    ]
    for fnd in ["spar", "semisub"]:
        for sub, tag, hs_val, ls in hs_specs:
            ys = [store[(sub, fnd, tag, zt, 6.0)]["dPEA_str_15d_Jm3"] for zt in zt_hs]
            ax1.plot(
                zt_hs, ys, color=FOUNDATION_COLORS[fnd], ls=ls,
                marker="o" if fnd == "spar" else "s", lw=1.9,
                label=f"{fnd.capitalize()}, h_s={hs_val:.0f} m",
            )
    ax1.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1)
    ax1.set_xlabel(r"Pycnocline depth $z_t$ (m)")
    ax1.set_ylabel(r"15-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$)")
    ax1.set_title(r"(b) Shear Decay-Scale Sensitivity ($r = 1.4$, $\Delta\rho = 1.05$ kg m$^{-3}$)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8.0, ncol=2, loc="upper right")

    fig6_path = os.path.join(FIG_DIR, "floating_shear_efficiency_and_hs.png")
    fig.savefig(fig6_path, dpi=180)
    plt.close(fig)

    print(f"Saved shear sweep summary ({len(summary_rows)} rows) -> {out_csv}")
    print(f"Saved shear figures -> {fig5_path}, {fig6_path}")
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Analyze Sweep 0 (pilot str_a)")
    parser.add_argument("--uniform", action="store_true", help="Analyze Sweep 1 (uniform flow)")
    parser.add_argument("--shear", action="store_true", help="Analyze Sweep 2 (sheared flow)")
    parser.add_argument("--all", action="store_true", help="Analyze all completed sweeps")
    args = parser.parse_args()

    run_all = args.all or not (args.pilot or args.uniform or args.shear)
    if args.pilot or run_all:
        analyze_pilot()
    if args.uniform or run_all:
        analyze_uniform()
    if args.shear or run_all:
        analyze_shear()


if __name__ == "__main__":
    main()
