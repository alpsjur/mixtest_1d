#!/usr/bin/env python3
"""Post-processing, dimensional-scaling analysis, and figures for the
floating-foundation (spar vs. semisubmersible) sweeps.

Usage:
    python analysis/floating_foundation_analysis.py [--pilot] [--uniform] [--shear] [--all]
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import open_roms_dataset, load_yaml, ensure_dir, resolve_repo_path
from utils.diagnostics import compute_time_vector, compute_phi, compute_Pstr
from utils.theory import partial_depth_power_estimate
from utils.constants import G, RHO0
from predict_pea import A_c4_model, shape_function, DEFAULT_A_C4_PARAMS

FIG_DIR = os.path.join(ROOT_DIR, "figures")
FOUNDATION_COLORS = {"spar": "#1b6ca8", "semisub": "#d95f02", "wakeref": "#666666"}
FOUNDATION_LABELS = {
    "spar": "Spar (d = 130 m, W = 20 m)",
    "semisub": "Semisub (d = 25 m, W = 49.5 m)",
    "wakeref": "Wakeref (str_a = 0)",
}


def _interp_at_day(days: np.ndarray, vals: np.ndarray, target_day: float) -> float:
    return float(np.interp(target_day, days, vals)) if days[0] <= target_day <= days[-1] else np.nan


def _crossing_time(days: np.ndarray, frac_loss: np.ndarray, threshold: float = 0.10) -> float:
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


def _compute_pea_slab_series(rho_tz: np.ndarray, zw_1d: np.ndarray, zmin: float = None) -> np.ndarray:
    """Norkyst-compatible slab PEA [J m-3] over [zmin, 0] using clipped z_w layer thicknesses."""
    zw = zw_1d - zw_1d[-1]  # 0 at surface, negative down
    lo = np.maximum(zw[:-1], zmin) if zmin is not None else zw[:-1]
    hi = zw[1:]
    dz = np.clip(hi - lo, 0.0, None)
    zc = 0.5 * (lo + hi)
    H = float(dz.sum())
    if H <= 0.0:
        return np.full(rho_tz.shape[0], np.nan)
    rho_mean = np.sum(rho_tz * dz[None, :], axis=1) / H
    return np.sum(G * (rho_mean[:, None] - rho_tz) * zc[None, :] * dz[None, :], axis=1) / H


def extract_run_timeseries(resolved_config_path: str, plateau_frac: float = 0.8) -> dict:
    """Extract phi(t), Pstr(t), slab PEA50/PEA150, SST, conservation error, velocity step,
    and pre-run power-balance estimates for one completed run.

    Parameters: resolved_config_path (str), plateau_frac (float).
    Returns: dict of time series and scalar summary diagnostics.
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
        pea50 = _compute_pea_slab_series(rho_tz, zw_1d, zmin=-50.0)
        pea150 = _compute_pea_slab_series(rho_tz, zw_1d, zmin=-150.0)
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

        # Velocity step across the structure draft base (k=0 is bed, k=N-1 is surface).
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


def _load_done_runs(manifest_path: str):
    """Load timeseries and metadata for all completed ('done') runs in a sweep manifest."""
    runs = load_yaml(os.path.join(ROOT_DIR, manifest_path))["runs"]
    data_by_name, meta_by_name, cfg_by_name = {}, {}, {}
    for r in runs:
        if r.get("status") != "done":
            continue
        name = r["run_name"]
        cfg_path = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        meta_by_name[name] = r["params"]
        cfg_by_name[name] = cfg_path
        data_by_name[name] = extract_run_timeseries(cfg_path)
    return data_by_name, meta_by_name, cfg_by_name


def _write_csv(path: str, rows: list) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def analyze_pilot(manifest_path: str = "sweeps/floating_pilot_stra/manifest.yaml") -> list:
    """Analyze Sweep 0 (partial-depth str_a scaling pilot) and save summary CSV + collapse figure."""
    data_by_name, meta_by_name, _ = _load_done_runs(manifest_path)

    wakeref_map = {
        (float(meta["initial.temp_zt"]), meta["scale_label"]): data_by_name[name]
        for name, meta in meta_by_name.items() if meta["foundation"] == "wakeref"
    }
    A_045 = float(A_c4_model(0.45, **DEFAULT_A_C4_PARAMS))

    summary_rows = []
    curves = defaultdict(dict)

    for name, meta in meta_by_name.items():
        zt, fnd, sc_label = float(meta["initial.temp_zt"]), meta["foundation"], meta["scale_label"]
        d = data_by_name[name]

        if fnd == "wakeref":
            raw_loss = (d["phi0"] - d["phi"][-1]) / d["phi0"]
            summary_rows.append({
                "run_name": name, "foundation": fnd, "scale_label": sc_label, "scale_factor": 0.0,
                "temp_zt_m": zt, "duration_days": round(float(d["days"][-1]), 3),
                "Pstr_theory_Wm2": 0.0, "Pstr_diag_Wm2": 0.0, "du_draft_step_ms": 0.0,
                "raw_loss_end_pct": round(100.0 * raw_loss, 4), "corr_loss_end_pct": 0.0,
                "t_star_pyc_end": 0.0, "rho_rel_err": d["rho_rel_err"],
            })
            continue

        # Subtract background (AKT_BAK) drift using the longest matching wakeref run.
        w_ref = wakeref_map.get((zt, "214d")) or wakeref_map.get((zt, "30d"))
        dphi_str = np.interp(d["days"], w_ref["days"], w_ref["phi"]) - d["phi"]
        phi_star_raw = d["phi"] / d["phi0"]
        phi_star_corr = 1.0 - dphi_str / d["phi0"]

        t_sec = d["days"] * 86400.0
        denom_pyc = G * d["delta_rho"] * (d["L_pyc"] ** 2)
        t_star_pyc = t_sec * d["Pstr_diag"] / denom_pyc
        t_star_local = t_sec * (d["Pstr_diag"] * d["H0"] / d["draft_eff"]) / denom_pyc

        curves[(zt, fnd)][sc_label] = {
            "days": d["days"], "t_star_pyc": t_star_pyc, "t_star_local": t_star_local,
            "phi_star_raw": phi_star_raw, "phi_star_corr": phi_star_corr,
            "factor": float(meta["scale_factor"]), "du_step": d["du_draft_step"],
        }
        summary_rows.append({
            "run_name": name, "foundation": fnd, "scale_label": sc_label,
            "scale_factor": float(meta["scale_factor"]), "temp_zt_m": zt,
            "duration_days": round(float(d["days"][-1]), 3),
            "Pstr_theory_Wm2": d["Pstr_theory"], "Pstr_diag_Wm2": d["Pstr_diag"],
            "du_draft_step_ms": round(d["du_draft_step"], 6),
            "raw_loss_end_pct": round(100.0 * (1.0 - phi_star_raw[-1]), 4),
            "corr_loss_end_pct": round(100.0 * (1.0 - phi_star_corr[-1]), 4),
            "t_star_pyc_end": round(float(t_star_pyc[-1]), 4), "rho_rel_err": d["rho_rel_err"],
        })

    # Pairwise RMSE against 1-turbine reference on overlapping t*_pyc grid.
    for r in summary_rows:
        if r["foundation"] == "wakeref":
            r["rmse_vs_1turb_corr"] = r["rmse_vs_1turb_raw"] = 0.0
            continue
        ref_c = curves[(r["temp_zt_m"], r["foundation"])].get("1turb")
        cur_c = curves[(r["temp_zt_m"], r["foundation"])].get(r["scale_label"])
        if ref_c and cur_c:
            ts = np.linspace(0.0, min(ref_c["t_star_pyc"][-1], cur_c["t_star_pyc"][-1]), 200)
            r["rmse_vs_1turb_corr"] = round(float(np.sqrt(np.mean(
                (np.interp(ts, cur_c["t_star_pyc"], cur_c["phi_star_corr"])
                 - np.interp(ts, ref_c["t_star_pyc"], ref_c["phi_star_corr"])) ** 2))), 5)
            r["rmse_vs_1turb_raw"] = round(float(np.sqrt(np.mean(
                (np.interp(ts, cur_c["t_star_pyc"], cur_c["phi_star_raw"])
                 - np.interp(ts, ref_c["t_star_pyc"], ref_c["phi_star_raw"])) ** 2))), 5)

    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_pilot_stra/summary_metrics.csv")
    _write_csv(out_csv, summary_rows)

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
            for sc_key, (col, ls, lw, lbl) in scale_styles.items():
                if sc_key not in cdict:
                    continue
                c = cdict[sc_key]
                ax.plot(c["t_star_pyc"], c["phi_star_corr"], color=col, ls=ls, lw=lw, label=lbl)
                if sc_key == "farm_avg":
                    ax.plot(c["t_star_pyc"], c["phi_star_raw"], color=col, ls=":", lw=1.1, alpha=0.55,
                            label="Farm-avg raw (incl. AKT_BAK)")
                tmax_plot = max(tmax_plot, float(c["t_star_pyc"][-1]))

            if tmax_plot > 0:
                ts_grid = np.linspace(0.0, tmax_plot, 250)
                ax.plot(ts_grid, shape_function(ts_grid / A_045), color="#7b3294", ls="--", lw=1.3, alpha=0.75,
                        label="Full-depth S(t*/A(c4))")
                ax.set_xlim(0.0, tmax_plot * 1.03)

            ax.axhline(0.90, color="gray", ls=":", lw=1.0, alpha=0.8)
            draft_val = 130 if fnd == "spar" else 25
            regime = r"$z_t < d$, direct" if zt < draft_val else r"$z_t > d$, sub-draft"
            fnd_short = FOUNDATION_LABELS[fnd].split(" (")[0]
            ax.set_title(rf"{fnd_short} ($d={draft_val}$ m), $z_t={zt:.0f}$ m ({regime})", fontsize=10, fontweight="bold")
            ax.set(xlabel=r"$t^*_{\mathrm{pyc}} = t\,P_{\mathrm{str,diag}} / (g\,\Delta\rho\,L_{\mathrm{pyc}}^2)$",
                   ylabel=r"$\phi^*_{\mathrm{corr}}(t) = 1 - \Delta\phi_{\mathrm{str}}/\phi_0$")
            ax.grid(True, alpha=0.28)
            if row_i == 0 and col_j == 0:
                ax.legend(fontsize=8.0, loc="lower left")

    fig.suptitle(r"Partial-depth $\mathrm{str\_a}$ scaling pilot ($H_0=200$ m, $\Delta\rho=1.05$ kg m$^{-3}$, $U_0=0.20$ m s$^{-1}$)",
                 fontsize=12, fontweight="bold")
    out_fig = os.path.join(FIG_DIR, "floating_pilot_stra_collapse.png")
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved pilot summary ({len(summary_rows)} rows) -> {out_csv}")
    print(f"Saved pilot figure -> {out_fig}")
    return summary_rows


def analyze_uniform(manifest_path: str = "sweeps/floating_uniform/manifest.yaml") -> list:
    """Analyze Sweep 1 (uniform-flow factorial) and save summary CSV + regime/efficiency/mechanism figures."""
    raw_data, meta_map, cfg_map = _load_done_runs(manifest_path)

    wakeref_by_state = {
        (float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"]), float(meta["bodyforce.U0"])): raw_data[name]
        for name, meta in meta_map.items() if meta["foundation"] == "wakeref"
    }
    A_045 = float(A_c4_model(0.45, **DEFAULT_A_C4_PARAMS))
    summary_rows, ts_store = [], {}

    for name, meta in meta_map.items():
        fnd = meta["foundation"]
        zt, dT, u0 = float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"]), float(meta["bodyforce.U0"])
        d, w = raw_data[name], wakeref_by_state[(zt, dT, u0)]
        H0 = d["H0"]

        dphi_str = w["phi"] - d["phi"]
        frac_loss = dphi_str / d["phi0"]
        dpea50_str = w["pea50"] - d["pea50"]
        dpea150_str = w["pea150"] - d["pea150"]
        dsst_str = d["sst"] - w["sst"]
        pea50_0 = float(w["pea50"][0])

        dpea50_15d = _interp_at_day(d["days"], dpea50_str, 15.0)
        loss50_15d_pct = 100.0 * dpea50_15d / pea50_0 if pea50_0 > 1.0 else np.nan
        t10_days = _crossing_time(d["days"], frac_loss, threshold=0.10)
        denom_pyc = G * d["delta_rho"] * (d["L_pyc"] ** 2)

        if d["Pstr_diag"] > 0:
            t_star_pyc = (d["days"] * 86400.0) * d["Pstr_diag"] / denom_pyc
            Pstr_equiv = d["Pstr_diag"] * (H0 / d["draft_eff"])
            t_star_local = (d["days"] * 86400.0) * Pstr_equiv / denom_pyc
            t10_star_pyc = (t10_days * 86400.0) * d["Pstr_diag"] / denom_pyc if np.isfinite(t10_days) else np.nan
            t10_star_local = (t10_days * 86400.0) * Pstr_equiv / denom_pyc if np.isfinite(t10_days) else np.nan
            gamma_eff_early = ((_interp_at_day(d["days"], dphi_str, 2.5) - _interp_at_day(d["days"], dphi_str, 0.5))
                               / (2.0 * 86400.0)) / d["Pstr_diag"]
            gamma_eff_15d = (_interp_at_day(d["days"], dphi_str, 15.0) / (15.0 * 86400.0)) / d["Pstr_diag"]
        else:
            t_star_pyc = t_star_local = np.zeros_like(d["days"])
            t10_star_pyc = t10_star_local = np.nan
            gamma_eff_early = gamma_eff_15d = 0.0

        row = {
            "run_name": name, "foundation": fnd,
            "draft_nominal_m": float(meta["structure.depth_zero_below"]),
            "draft_eff_m": round(d["draft_eff"], 3), "temp_zt_m": zt,
            "zt_over_draft": round(zt / d["draft_eff"], 4) if d["draft_eff"] > 0 else np.nan,
            "temp_dT_C": dT, "delta_rho_kgm3": round(d["delta_rho"], 4), "U0_ms": u0,
            "phi0_Jm2": round(d["phi0"], 2), "PEA0_Jm3": round(d["phi0"] / H0, 3),
            "Pstr_theory_Wm2": d["Pstr_theory"], "Pstr_diag_Wm2": d["Pstr_diag"],
            "dPEA_3d_Jm3": round(_interp_at_day(d["days"], dphi_str / H0, 3.0), 4),
            "dPEA_15d_Jm3": round(_interp_at_day(d["days"], dphi_str / H0, 15.0), 4),
            "dPEA_30d_Jm3": round(_interp_at_day(d["days"], dphi_str / H0, 30.0), 4),
            "dPEA150_15d_Jm3": round(_interp_at_day(d["days"], dpea150_str, 15.0), 4),
            "dPEA50_15d_Jm3": round(dpea50_15d, 4),
            "loss50_15d_pct": round(loss50_15d_pct, 3) if np.isfinite(loss50_15d_pct) else np.nan,
            "dSST_15d_C": round(_interp_at_day(d["days"], dsst_str, 15.0), 4),
            "loss_3d_pct": round(100.0 * _interp_at_day(d["days"], frac_loss, 3.0), 3),
            "loss_15d_pct": round(100.0 * _interp_at_day(d["days"], frac_loss, 15.0), 3),
            "loss_30d_pct": round(100.0 * _interp_at_day(d["days"], frac_loss, 30.0), 3),
            "t10_days": round(t10_days, 3) if np.isfinite(t10_days) else np.nan,
            "t10_star_pyc": round(t10_star_pyc, 4) if np.isfinite(t10_star_pyc) else np.nan,
            "t10_star_local": round(t10_star_local, 4) if np.isfinite(t10_star_local) else np.nan,
            "gamma_eff_early": round(gamma_eff_early, 4), "gamma_eff_15d": round(gamma_eff_15d, 4),
            "wakeref_loss_30d_pct": round(100.0 * (w["phi0"] - w["phi"][-1]) / w["phi0"], 4),
            "rho_rel_err": d["rho_rel_err"],
        }
        summary_rows.append(row)
        ts_store[(fnd, zt, dT, u0)] = {
            **row, "days": d["days"], "phi_star_corr": 1.0 - frac_loss,
            "t_star_pyc": t_star_pyc, "t_star_local": t_star_local, "resolved_config": cfg_map[name],
        }

    summary_rows.sort(key=lambda r: (r["foundation"], r["U0_ms"], r["temp_dT_C"], r["temp_zt_m"]))
    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_uniform/summary_metrics.csv")
    _write_csv(out_csv, summary_rows)

    ensure_dir(FIG_DIR)
    zt_vals = sorted({r["temp_zt_m"] for r in summary_rows})
    dT_vals = sorted({r["temp_dT_C"] for r in summary_rows})
    u0_vals = sorted({r["U0_ms"] for r in summary_rows})
    u_styles = {0.15: ("--", "o", "U0=0.15 m/s"), 0.25: ("-", "s", "U0=0.25 m/s")}

    # Figure 2: 15-day PEA reduction vs z_t
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), sharex=True, constrained_layout=True)
    for col_j, dT in enumerate(dT_vals):
        drho = ts_store[("spar", zt_vals[0], dT, u0_vals[0])]["delta_rho_kgm3"]
        ax_pct, ax_abs = axes[0, col_j], axes[1, col_j]
        for fnd in ["spar", "semisub"]:
            for u0 in u0_vals:
                ls, mk, ulbl = u_styles[u0]
                lbl = f"{fnd.capitalize()} ({ulbl})"
                ax_pct.plot(zt_vals, [ts_store[(fnd, zt, dT, u0)]["loss_15d_pct"] for zt in zt_vals],
                            color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, ms=5.5, label=lbl)
                ax_abs.plot(zt_vals, [ts_store[(fnd, zt, dT, u0)]["dPEA_15d_Jm3"] for zt in zt_vals],
                            color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, ms=5.5, label=lbl)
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

    fig.suptitle("Uniform-Flow 15-Day Stratification Erosion: Spar (d=130 m) vs. Semisubmersible (d=25 m, dotted line)",
                 fontsize=12, fontweight="bold")
    fig2_path = os.path.join(FIG_DIR, "floating_uniform_15d_pea_regimes.png")
    fig.savefig(fig2_path, dpi=180)
    plt.close(fig)

    # Figure 3: t_10%, mixing efficiency vs z_t/d, and dimensional collapse
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)

    ax0 = axes[0]
    dT_markers = dict(zip(dT_vals, ["^", "o", "s"]))
    dT_lws = dict(zip(dT_vals, [1.4, 1.9, 2.3]))
    for fnd in ["spar", "semisub"]:
        for dT in dT_vals:
            drho = ts_store[(fnd, zt_vals[0], dT, 0.25)]["delta_rho_kgm3"]
            t10s = [ts_store[(fnd, zt, dT, 0.25)]["t10_days"] for zt in zt_vals]
            ax0.plot(zt_vals, [v if np.isfinite(v) else 32.0 for v in t10s],
                     color=FOUNDATION_COLORS[fnd], marker=dT_markers[dT], lw=dT_lws[dT],
                     ls="-" if fnd == "spar" else "--", label=f"{fnd.capitalize()}, Δρ={drho:.2f}")
            for zt, raw_v in zip(zt_vals, t10s):
                if not np.isfinite(raw_v):
                    ax0.plot(zt, 32.0, marker="x", ms=8, mew=1.8, color=FOUNDATION_COLORS[fnd])
    ax0.axhline(30.0, color="gray", ls=":", lw=1.1)
    ax0.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.8)
    ax0.set(ylim=(0, 34.5), xlabel=r"Pycnocline depth $z_t$ (m)",
            ylabel=r"Time to 10% PEA loss $t_{10\%}$ (days; $\times$ = $>30$ d)")
    ax0.set_title(r"(a) $t_{10\%}$ Benchmark ($U_0 = 0.25$ m s$^{-1}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=7.3, ncol=2, loc="upper left")

    ax1 = axes[1]
    fit_x_g, fit_y_g = [], []
    for fnd in ["spar", "semisub"]:
        by_ratio = defaultdict(list)
        for zt in zt_vals:
            for dT in dT_vals:
                for u0 in u0_vals:
                    rec = ts_store[(fnd, zt, dT, u0)]
                    if rec["loss_3d_pct"] < 25.0:  # exclude runs already >25% mixed by day 3
                        by_ratio[rec["zt_over_draft"]].append(rec["gamma_eff_early"])
                        fit_x_g.append(rec["zt_over_draft"])
                        fit_y_g.append(rec["gamma_eff_early"])
        xs = sorted(by_ratio)
        ax1.errorbar(xs, [np.mean(by_ratio[x]) for x in xs], yerr=[np.std(by_ratio[x]) for x in xs],
                     color=FOUNDATION_COLORS[fnd], marker="o" if fnd == "spar" else "s",
                     lw=1.8, capsize=3, ls="none", label=FOUNDATION_LABELS[fnd])

    gamma_hill = lambda x, g0, x0, p: g0 / (1.0 + (x / x0) ** p)
    popt_g, _ = curve_fit(gamma_hill, np.array(fit_x_g), np.array(fit_y_g), p0=[0.30, 1.3, 2.2])
    r2_g = 1.0 - np.sum((np.array(fit_y_g) - gamma_hill(np.array(fit_x_g), *popt_g)) ** 2) / np.sum((np.array(fit_y_g) - np.mean(fit_y_g)) ** 2)
    xg = np.geomspace(0.08, 3.4, 200)
    ax1.plot(xg, gamma_hill(xg, *popt_g), color="black", lw=1.8,
             label=rf"Fit ($R^2={r2_g:.3f}$): $\Gamma_0={popt_g[0]:.2f}, \xi_0={popt_g[1]:.2f}$")
    ax1.axvline(1.0, color="gray", ls="--", lw=1.0, label=r"$z_t / d_{\mathrm{eff}} = 1$")
    ax1.set(xscale="log", xlabel=r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$",
            ylabel=r"Initial efficiency $\Gamma_{\mathrm{eff}} = (-\Delta\phi_{\mathrm{str}}/\Delta t)/P_{\mathrm{str}}$")
    ax1.set_title(r"(b) Master Efficiency Curve (Days 0.5–2.5)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=7.6, loc="lower left")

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
        fit_x_t.extend(xs_f)
        fit_y_t.extend(ys_f)
        ax2.scatter(xs_f, ys_f, color=FOUNDATION_COLORS[fnd], marker="o" if fnd == "spar" else "s",
                    s=38, alpha=0.82, label=FOUNDATION_LABELS[fnd])

    t10_law = lambda x, t0, x0, q: t0 * (1.0 + (x / x0) ** q)
    popt_t, _ = curve_fit(t10_law, np.array(fit_x_t), np.array(fit_y_t), p0=[0.17, 0.95, 1.8])
    r2_t = 1.0 - np.sum((np.array(fit_y_t) - t10_law(np.array(fit_x_t), *popt_t)) ** 2) / np.sum((np.array(fit_y_t) - np.mean(fit_y_t)) ** 2)
    xt = np.geomspace(0.08, 2.2, 200)
    ax2.plot(xt, t10_law(xt, *popt_t), color="black", lw=1.9,
             label=rf"Master fit ($R^2={r2_t:.3f}$): $t^*_0={popt_t[0]:.3f}[1+(z_t/({popt_t[1]:.2f}d))^{{{popt_t[2]:.2f}}}]$")
    x_grid_s = np.linspace(0.0, 1.0, 2000)
    t10_univ = float(np.interp(0.90, shape_function(x_grid_s)[::-1], x_grid_s[::-1])) * A_045
    ax2.axhline(t10_univ, color="#7b3294", ls=":", lw=1.4, label=rf"Full-depth $S(t^*/A)$ ($t^*_{{10\%}}={t10_univ:.3f}$)")
    ax2.axvline(1.0, color="gray", ls="--", lw=1.0)
    ax2.set(xscale="log", xlabel=r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$",
            ylabel=r"Dimensionless 10%-loss time $t^*_{10\%,\mathrm{pyc}}$")
    ax2.set_title(r"(c) Universal $t^*_{10\%,\mathrm{pyc}}$ Collapse ($N=40$)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=7.3, loc="upper left")

    fig3_path = os.path.join(FIG_DIR, "floating_uniform_t10_and_efficiency.png")
    fig.savefig(fig3_path, dpi=180)
    plt.close(fig)

    _plot_vertical_mechanism(ts_store)

    # Figure 4b: Whole-column PEA200 vs upper-ocean PEA50 & SST
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), constrained_layout=True)
    for fnd in ["spar", "semisub"]:
        for u0 in u0_vals:
            ls, mk, ulbl = u_styles[u0]
            lbl = f"{fnd.capitalize()} ({ulbl})"
            axes[0].plot(zt_vals, [ts_store[(fnd, zt, 6.0, u0)]["dPEA_15d_Jm3"] for zt in zt_vals],
                         color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)
            axes[1].plot(zt_vals, [ts_store[(fnd, zt, 6.0, u0)]["dPEA50_15d_Jm3"] for zt in zt_vals],
                         color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)
            axes[2].plot(zt_vals, [-ts_store[(fnd, zt, 6.0, u0)]["dSST_15d_C"] for zt in zt_vals],
                         color=FOUNDATION_COLORS[fnd], ls=ls, marker=mk, lw=1.9, label=lbl)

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
        if j == 1:
            ax.axvline(50.0, color="gray", ls="--", lw=0.9, alpha=0.5)
        ax.set_title(titles_m[j], fontsize=10.5, fontweight="bold")
        ax.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=ylabels_m[j])
        ax.grid(True, alpha=0.28)
    axes[0].legend(fontsize=8.0, loc="upper right")

    fig.suptitle(r"Metric Reversal Across Integration Depth ($\Delta\rho = 1.05$ kg m$^{-3}$, Day 15): "
                 r"Whole-Column PEA Favors Spar, Upper-Ocean PEA50 & SST Favor Semisub When $z_t \leq 25$ m",
                 fontsize=11.0, fontweight="bold")
    fig4b_path = os.path.join(FIG_DIR, "floating_pea50_vs_pea200_metric_reversal.png")
    fig.savefig(fig4b_path, dpi=180)
    plt.close(fig)

    print(f"Saved uniform sweep summary ({len(summary_rows)} rows) -> {out_csv}")
    print(f"Saved uniform figures -> {fig2_path}, {fig3_path}, {fig4b_path}")
    return summary_rows


def _plot_vertical_mechanism(ts_store: dict) -> None:
    """Plot day-15 vertical profiles of rho, speed, N^2, TKE, and AKt for zt=20 m vs 50 m."""
    dT_sel, u0_sel = 6.0, 0.25
    fig, axes = plt.subplots(2, 5, figsize=(19.0, 7.6), sharey=True, constrained_layout=True)

    for row_i, zt in enumerate([20.0, 50.0]):
        for fnd in ["wakeref", "spar", "semisub"]:
            rec = ts_store.get((fnd, zt, dT_sel, u0_sel))
            if not rec:
                continue
            ds, grid, _ = open_roms_dataset(rec["resolved_config"])
            try:
                t_idx = min(len(rec["days"]) - 1, int(round(15.0 * 24)))
                z_r = -ds["z_rho"].mean(dim=("eta_rho", "xi_rho")).values
                z_w = -ds["z_w"].mean(dim=("eta_rho", "xi_rho")).values
                rho_15 = ds["rho"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values
                rho_0 = ds["rho"].isel(ocean_time=0).mean(dim=("eta_rho", "xi_rho")).values
                tke_15 = ds["tke"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values
                akt_15 = ds["AKt"].isel(ocean_time=t_idx).mean(dim=("eta_rho", "xi_rho")).values

                u_r = grid.interp(ds["u"].isel(ocean_time=t_idx), "X")
                v_r = grid.interp(ds["v"].isel(ocean_time=t_idx), "Y")
                speed_15 = np.hypot(u_r, v_r).mean(dim=("eta_rho", "xi_rho")).values

                # N^2 = -(g/rho0) * d(rho)/dz on w-points (>0 for stable stratification).
                dz_rho_w = grid.diff(ds["z_rho"], "Z", padding="extend")
                drho_w = grid.diff(ds["rho"].isel(ocean_time=t_idx), "Z", padding="extend")
                n2_15 = (-G / RHO0 * drho_w / dz_rho_w).mean(dim=("eta_rho", "xi_rho")).values
            finally:
                ds.close()

            col = FOUNDATION_COLORS[fnd]
            ls, lw = ("--", 1.5) if fnd == "wakeref" else ("-", 2.1)
            if fnd == "wakeref":
                axes[row_i, 0].plot(rho_0, z_r, color="black", ls=":", lw=1.2, label="Initial (day 0)")
            for c_i, (prof, z_ax) in enumerate([(rho_15, z_r), (speed_15, z_r), (n2_15, z_w), (tke_15, z_w), (akt_15, z_w)]):
                axes[row_i, c_i].plot(prof, z_ax, color=col, ls=ls, lw=lw, label=FOUNDATION_LABELS[fnd])

        for col_j in range(5):
            ax = axes[row_i, col_j]
            ax.axhline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.75)
            ax.axhline(130.0, color=FOUNDATION_COLORS["spar"], ls=":", lw=1.1, alpha=0.75)
            ax.axhline(zt, color="gray", ls="-.", lw=0.9, alpha=0.5)
            ax.grid(True, alpha=0.28)
            if col_j == 0:
                ax.set_ylabel("Depth (m)")

        titles = [
            f"Density Anomaly at Day 15 ($z_t = {zt:.0f}$ m)",
            f"Velocity (Speed/Shear) at Day 15 ($z_t = {zt:.0f}$ m)",
            f"Buoyancy Frequency $N^2$ at Day 15 ($z_t = {zt:.0f}$ m)",
            f"TKE Profile at Day 15 ($z_t = {zt:.0f}$ m)",
            f"Eddy Diffusivity $AK_t$ at Day 15 ($z_t = {zt:.0f}$ m)",
        ]
        for col_j, title in enumerate(titles):
            axes[row_i, col_j].set_title(title, fontsize=10, fontweight="bold")
        axes[row_i, 3].set(xscale="log", xlim=(5e-9, 2e-3))
        axes[row_i, 4].set(xscale="log", xlim=(5e-7, 2e-1))
        axes[row_i, 2].axvline(0.0, color="k", lw=0.8, alpha=0.5)

    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylim(160.0, 0.0)
    axes[0, 0].legend(fontsize=8.0, loc="lower left")
    for col_j, xl in enumerate([r"$\rho - 1000$ (kg m$^{-3}$)", r"Speed (m s$^{-1}$)", r"$N^2$ (s$^{-2}$)",
                                r"TKE $k$ (m$^2$ s$^{-2}$)", r"$AK_t$ (m$^2$ s$^{-1}$)"]):
        axes[1, col_j].set_xlabel(xl)

    fig.suptitle(r"Vertical Mechanism Comparison at Day 15 ($\Delta\rho = 1.05$ kg m$^{-3}$, $U_0 = 0.25$ m s$^{-1}$; dotted lines = 25 m & 130 m drafts)",
                 fontsize=11.5, fontweight="bold")
    out_path = os.path.join(FIG_DIR, "floating_profiles_vertical_mechanism.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved vertical mechanism figure -> {out_path}")


def analyze_shear(manifest_path: str = "sweeps/floating_shear/manifest.yaml") -> list:
    """Analyze Sweep 2 (sheared-flow factorial) and save summary CSV + shear comparison figures."""
    raw_data, meta_map, _ = _load_done_runs(manifest_path)

    wakeref_map = {
        (meta["profile_tag"], float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"])): raw_data[name]
        for name, meta in meta_map.items() if meta["foundation"] == "wakeref"
    }
    summary_rows, store = [], {}

    for name, meta in meta_map.items():
        subset, fnd, tag = meta["subset"], meta["foundation"], meta["profile_tag"]
        r_shear, hs = float(meta["shear_ratio"]), float(meta["hs_m"])
        zt, dT = float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"])
        d, w = raw_data[name], wakeref_map[(tag, zt, dT)]
        H0 = d["H0"]

        dphi_str = w["phi"] - d["phi"]
        frac_str = dphi_str / d["phi0"]
        total_frac = (d["phi0"] - d["phi"]) / d["phi0"]
        t10_str_days = _crossing_time(d["days"], frac_str, threshold=0.10)

        if d["Pstr_diag"] > 0:
            gamma_15d = (_interp_at_day(d["days"], dphi_str, 15.0) / (15.0 * 86400.0)) / d["Pstr_diag"]
            gamma_1_5d = ((_interp_at_day(d["days"], dphi_str, 5.0) - _interp_at_day(d["days"], dphi_str, 1.0))
                          / (4.0 * 86400.0)) / d["Pstr_diag"]
        else:
            gamma_15d = gamma_1_5d = 0.0

        row = {
            "run_name": name, "subset": subset, "foundation": fnd, "profile_tag": tag,
            "shear_ratio": r_shear, "hs_m": hs, "u_surf_ms": meta["u_surf"], "u_deep_ms": meta["u_deep"],
            "temp_zt_m": zt, "temp_dT_C": dT, "delta_rho_kgm3": round(d["delta_rho"], 4),
            "Pstr_theory_Wm2": d["Pstr_theory"], "Pstr_diag_Wm2": d["Pstr_diag"],
            "wakeref_loss_15d_pct": round(100.0 * (w["phi0"] - _interp_at_day(w["days"], w["phi"], 15.0)) / w["phi0"], 3),
            "wakeref_loss_30d_pct": round(100.0 * (w["phi0"] - w["phi"][-1]) / w["phi0"], 3),
            "dPEA_str_15d_Jm3": round(_interp_at_day(d["days"], dphi_str / H0, 15.0), 4),
            "dPEA_str_30d_Jm3": round(_interp_at_day(d["days"], dphi_str / H0, 30.0), 4),
            "dPEA50_str_15d_Jm3": round(_interp_at_day(d["days"], w["pea50"] - d["pea50"], 15.0), 4),
            "dSST_str_15d_C": round(_interp_at_day(d["days"], d["sst"] - w["sst"], 15.0), 4),
            "loss_str_15d_pct": round(100.0 * _interp_at_day(d["days"], frac_str, 15.0), 3),
            "loss_str_30d_pct": round(100.0 * _interp_at_day(d["days"], frac_str, 30.0), 3),
            "loss_total_15d_pct": round(100.0 * _interp_at_day(d["days"], total_frac, 15.0), 3),
            "t10_str_days": round(t10_str_days, 3) if np.isfinite(t10_str_days) else np.nan,
            "gamma_eff_1_5d": round(gamma_1_5d, 4), "gamma_eff_15d": round(gamma_15d, 4),
            "rho_rel_err": d["rho_rel_err"],
        }
        summary_rows.append(row)
        store[(subset, fnd, tag, zt, dT)] = row

    summary_rows.sort(key=lambda r: (r["subset"], r["foundation"], r["shear_ratio"], r["hs_m"], r["temp_dT_C"], r["temp_zt_m"]))
    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_shear/summary_metrics.csv")
    _write_csv(out_csv, summary_rows)

    ensure_dir(FIG_DIR)
    r_colors = {1.0: "#333333", 1.4: "#2b83ba", 2.0: "#d7191c"}
    r_ls = {1.0: ":", 1.4: "--", 2.0: "-"}
    main_tags = [("r1p0_hs35", 1.0), ("r1p4_hs35", 1.4), ("r2p0_hs35", 2.0)]
    zt_main = [12.0, 25.0, 40.0, 70.0]

    # Figure 5: Shear profiles + 15-day structure anomaly + Semisub/Spar ratio
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0), constrained_layout=True)

    ax0 = axes[0]
    for tag, r_val in main_tags:
        pdata = np.loadtxt(os.path.join(ROOT_DIR, f"profiles/floating_shear_{tag}.txt"), comments="#")
        ax0.plot(pdata[:, 1], pdata[:, 0], color=r_colors[r_val], lw=2.2, label=f"r = {r_val:.1f} (hs=35 m)")
    ax0.axhspan(0.0, 25.0, facecolor=FOUNDATION_COLORS["semisub"], alpha=0.12, label="Semisub (0–25 m)")
    ax0.axhline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.2)
    ax0.axhline(130.0, color=FOUNDATION_COLORS["spar"], ls=":", lw=1.2, label="Spar draft (130 m)")
    ax0.invert_yaxis()
    ax0.set(ylim=(200.0, 0.0), xlabel=r"Target current speed $u(z)$ (m s$^{-1}$)", ylabel="Depth (m)")
    ax0.set_title(r"(a) Matched-Transport Profiles ($\bar{U}=0.20$ m s$^{-1}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=8.0, loc="lower right")

    ax1 = axes[1]
    for fnd in ["spar", "semisub"]:
        for tag, r_val in main_tags:
            ys = [store[("main", fnd, tag, zt, 6.0)]["dPEA_str_15d_Jm3"] for zt in zt_main]
            ax1.plot(zt_main, ys, color=FOUNDATION_COLORS[fnd], ls=r_ls[r_val],
                     marker="o" if fnd == "spar" else "s", lw=2.0, label=f"{fnd.capitalize()}, r={r_val:.1f}")
    ax1.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.7)
    ax1.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=r"15-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$, vs. wakeref)")
    ax1.set_title(r"(b) Shear Boost ($\Delta\rho = 1.05$ kg m$^{-3}$)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=7.8, ncol=2, loc="upper right")

    ax2 = axes[2]
    dT_styles = {2.0: ("^", 0.55), 6.0: ("o", 1.0), 17.2: ("s", 0.8)}
    for tag, r_val in main_tags:
        for dT, (mk, alph) in dT_styles.items():
            drho = store[("main", "spar", tag, 12.0, dT)]["delta_rho_kgm3"]
            ratios = [
                store[("main", "semisub", tag, zt, dT)]["dPEA_str_15d_Jm3"] / v_spar
                if (v_spar := store[("main", "spar", tag, zt, dT)]["dPEA_str_15d_Jm3"]) > 1e-5 else np.nan
                for zt in zt_main
            ]
            lbl = f"r={r_val:.1f}, Δρ={drho:.2f}" if dT in (6.0, 17.2) else None
            ax2.plot(zt_main, ratios, color=r_colors[r_val], marker=mk, alpha=alph, lw=1.8 if dT == 6.0 else 1.2, label=lbl)
    ax2.axhline(1.0, color="black", ls="--", lw=1.3, label="Equal impact (Semisub = Spar)")
    ax2.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1, alpha=0.7)
    ax2.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=r"15-day ratio $\Delta\mathrm{PEA}_{\mathrm{semisub}} / \Delta\mathrm{PEA}_{\mathrm{spar}}$")
    ax2.set_title("(c) Semisub-to-Spar Crossover Ratio", fontsize=10.5, fontweight="bold")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=7.6, loc="upper right")

    fig5_path = os.path.join(FIG_DIR, "floating_shear_comparison.png")
    fig.savefig(fig5_path, dpi=180)
    plt.close(fig)

    # Figure 6: Power-normalized efficiency under shear + h_s sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), constrained_layout=True)

    ax0 = axes[0]
    for fnd in ["spar", "semisub"]:
        for tag, r_val in main_tags:
            ys = [store[("main", fnd, tag, zt, 6.0)]["gamma_eff_15d"] for zt in zt_main]
            ax0.plot(zt_main, ys, color=FOUNDATION_COLORS[fnd], ls=r_ls[r_val],
                     marker="o" if fnd == "spar" else "s", lw=1.9, label=f"{fnd.capitalize()}, r={r_val:.1f}")
    ax0.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1)
    ax0.set(xlabel=r"Pycnocline depth $z_t$ (m)",
            ylabel=r"15-day Efficiency $\Gamma_{\mathrm{eff}} = (\Delta\phi_{\mathrm{str}} / \Delta t) / P_{\mathrm{str,diag}}$")
    ax0.set_title(r"(a) Power-Normalized Efficiency ($\Delta\rho = 1.05$ kg m$^{-3}$)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=8.0, ncol=2, loc="upper right")

    ax1 = axes[1]
    zt_hs = [12.0, 25.0, 40.0]
    hs_specs = [("hs_sens", "r1p4_hs20", 20.0, ":"), ("main", "r1p4_hs35", 35.0, "-"), ("hs_sens", "r1p4_hs50", 50.0, "--")]
    for fnd in ["spar", "semisub"]:
        for sub, tag, hs_val, ls in hs_specs:
            ys = [store[(sub, fnd, tag, zt, 6.0)]["dPEA_str_15d_Jm3"] for zt in zt_hs]
            ax1.plot(zt_hs, ys, color=FOUNDATION_COLORS[fnd], ls=ls,
                     marker="o" if fnd == "spar" else "s", lw=1.9, label=f"{fnd.capitalize()}, h_s={hs_val:.0f} m")
    ax1.axvline(25.0, color=FOUNDATION_COLORS["semisub"], ls=":", lw=1.1)
    ax1.set(xlabel=r"Pycnocline depth $z_t$ (m)", ylabel=r"15-day $\Delta\mathrm{PEA}_{\mathrm{str}}$ (J m$^{-3}$)")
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
