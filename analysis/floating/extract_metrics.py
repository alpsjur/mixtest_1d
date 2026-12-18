#!/usr/bin/env python3
"""Extract summary_metrics.csv from completed ROMS runs for pilot, uniform, and shear sweeps.

Usage:
    python analysis/floating/extract_metrics.py [--pilot] [--uniform] [--shear] [--all]
"""
import argparse
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import (
    ROOT_DIR,
    interp_at_day,
    crossing_time,
    load_done_runs,
    write_csv,
)


def extract_pilot_metrics(manifest_path: str = "sweeps/floating_pilot_stra/manifest.yaml") -> list:
    """Extract Sweep 0 (pilot str_a scaling) summary_metrics.csv."""
    data_by_name, meta_by_name, _ = load_done_runs(manifest_path)
    summary_rows = []
    curves = {}

    for name, meta in meta_by_name.items():
        zt, fnd, sc_label = float(meta["initial.temp_zt"]), meta["foundation"], meta["scale_label"]
        d = data_by_name[name]
        if fnd == "wakeref":
            raw_loss = (d["phi0"] - d["phi"][-1]) / d["phi0"]
            summary_rows.append({
                "run_name": name, "foundation": fnd, "scale_label": sc_label, "scale_factor": 0.0,
                "temp_zt_m": zt, "duration_days": round(float(d["days"][-1]), 3),
                "Pstr_theory_Wm2": 0.0, "Pstr_diag_Wm2": 0.0, "du_draft_step_ms": 0.0,
                "loss_end_pct": round(100.0 * raw_loss, 4),
                "t_star_end": 0.0, "rho_rel_err": d["rho_rel_err"], "rmse_vs_1turb": 0.0,
            })
            continue

        phi_star = d["phi"] / d["phi0"]
        t_star = (d["days"] * 86400.0) * d["Pstr_diag"] / d["phi0"]
        curves[(zt, fnd, sc_label)] = (t_star, phi_star)
        summary_rows.append({
            "run_name": name, "foundation": fnd, "scale_label": sc_label,
            "scale_factor": float(meta["scale_factor"]), "temp_zt_m": zt,
            "duration_days": round(float(d["days"][-1]), 3),
            "Pstr_theory_Wm2": d["Pstr_theory"], "Pstr_diag_Wm2": d["Pstr_diag"],
            "du_draft_step_ms": round(d["du_draft_step"], 6),
            "loss_end_pct": round(100.0 * (1.0 - phi_star[-1]), 4),
            "t_star_end": round(float(t_star[-1]), 4), "rho_rel_err": d["rho_rel_err"],
            "rmse_vs_1turb": 0.0,
        })

    for r in summary_rows:
        if r["foundation"] == "wakeref":
            continue
        ref_c = curves.get((r["temp_zt_m"], r["foundation"], "1turb"))
        cur_c = curves.get((r["temp_zt_m"], r["foundation"], r["scale_label"]))
        if ref_c and cur_c:
            ts = np.linspace(0.0, min(ref_c[0][-1], cur_c[0][-1]), 200)
            r["rmse_vs_1turb"] = round(float(np.sqrt(np.mean(
                (np.interp(ts, cur_c[0], cur_c[1]) - np.interp(ts, ref_c[0], ref_c[1])) ** 2))), 5)

    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_pilot_stra/summary_metrics.csv")
    write_csv(out_csv, summary_rows)
    print(f"Saved pilot summary ({len(summary_rows)} rows) -> {out_csv}")
    return summary_rows


def extract_uniform_metrics(manifest_path: str = "sweeps/floating_uniform/manifest.yaml") -> list:
    """Extract Sweep 1 (uniform-flow) summary_metrics.csv.

    Wakeref runs are optional in uniform flow (since background AKT_BAK loss is <0.2% over 30 d);
    when absent, anomalies are computed directly relative to initial state (t=0).
    """
    raw_data, meta_map, _ = load_done_runs(manifest_path)
    wakeref_by_state = {
        (float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"]), float(meta["bodyforce.U0"])): raw_data[name]
        for name, meta in meta_map.items() if meta["foundation"] == "wakeref"
    }

    summary_rows = []
    for name, meta in meta_map.items():
        fnd = meta["foundation"]
        if fnd == "wakeref":
            continue
        zt, dT, u0 = float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"]), float(meta["bodyforce.U0"])
        d = raw_data[name]
        w = wakeref_by_state.get((zt, dT, u0))
        H0 = d["H0"]

        if w is not None:
            dphi_str = w["phi"] - d["phi"]
            dpea50_str = w["pea50"] - d["pea50"]
            dpea150_str = w["pea150"] - d["pea150"]
            dsst_str = d["sst"] - w["sst"]
            pea50_0 = float(w["pea50"][0])
            wk_5d = 100.0 * (w["phi0"] - interp_at_day(w["days"], w["phi"], 5.0)) / w["phi0"]
            wk_30d = 100.0 * (w["phi0"] - w["phi"][-1]) / w["phi0"]
        else:
            dphi_str = d["phi0"] - d["phi"]
            dpea50_str = d["pea50"][0] - d["pea50"]
            dpea150_str = d["pea150"][0] - d["pea150"]
            dsst_str = d["sst"] - d["sst"][0]
            pea50_0 = float(d["pea50"][0])
            wk_5d = wk_30d = 0.0

        frac_loss = dphi_str / d["phi0"]
        dpea50_5d = interp_at_day(d["days"], dpea50_str, 5.0)
        loss50_5d_pct = 100.0 * dpea50_5d / pea50_0 if pea50_0 > 1.0 else np.nan
        dpea50_15d = interp_at_day(d["days"], dpea50_str, 15.0)
        loss50_15d_pct = 100.0 * dpea50_15d / pea50_0 if pea50_0 > 1.0 else np.nan

        t1_days = crossing_time(d["days"], frac_loss, threshold=0.01)
        t10_days = crossing_time(d["days"], frac_loss, threshold=0.10)

        if d["Pstr_diag"] > 0:
            t1_star = (t1_days * 86400.0) * d["Pstr_diag"] / d["phi0"] if np.isfinite(t1_days) else np.nan
            t10_star = (t10_days * 86400.0) * d["Pstr_diag"] / d["phi0"] if np.isfinite(t10_days) else np.nan
            gamma_eff_early = ((interp_at_day(d["days"], dphi_str, 2.5) - interp_at_day(d["days"], dphi_str, 0.5))
                               / (2.0 * 86400.0)) / d["Pstr_diag"]
            gamma_eff_5d = (interp_at_day(d["days"], dphi_str, 5.0) / (5.0 * 86400.0)) / d["Pstr_diag"]
            gamma_eff_15d = (interp_at_day(d["days"], dphi_str, 15.0) / (15.0 * 86400.0)) / d["Pstr_diag"]
        else:
            t1_star = t10_star = np.nan
            gamma_eff_early = gamma_eff_5d = gamma_eff_15d = 0.0

        summary_rows.append({
            "run_name": name, "foundation": fnd,
            "draft_nominal_m": float(meta["structure.depth_zero_below"]),
            "draft_eff_m": round(d["draft_eff"], 3), "temp_zt_m": zt,
            "zt_over_draft": round(zt / d["draft_eff"], 4) if d["draft_eff"] > 0 else np.nan,
            "temp_dT_C": dT, "delta_rho_kgm3": round(d["delta_rho"], 4), "U0_ms": u0,
            "phi0_Jm2": round(d["phi0"], 2), "PEA0_Jm3": round(d["phi0"] / H0, 3),
            "Pstr_theory_Wm2": d["Pstr_theory"], "Pstr_diag_Wm2": d["Pstr_diag"],
            "dPEA_3d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 3.0), 4),
            "dPEA_5d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 5.0), 4),
            "dPEA_15d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 15.0), 4),
            "dPEA_30d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 30.0), 4),
            "dPEA150_5d_Jm3": round(interp_at_day(d["days"], dpea150_str, 5.0), 4),
            "dPEA50_5d_Jm3": round(dpea50_5d, 4),
            "loss50_5d_pct": round(loss50_5d_pct, 3) if np.isfinite(loss50_5d_pct) else np.nan,
            "dSST_5d_C": round(interp_at_day(d["days"], dsst_str, 5.0), 4),
            "dPEA150_15d_Jm3": round(interp_at_day(d["days"], dpea150_str, 15.0), 4),
            "dPEA50_15d_Jm3": round(dpea50_15d, 4),
            "loss50_15d_pct": round(loss50_15d_pct, 3) if np.isfinite(loss50_15d_pct) else np.nan,
            "dSST_15d_C": round(interp_at_day(d["days"], dsst_str, 15.0), 4),
            "loss_3d_pct": round(100.0 * interp_at_day(d["days"], frac_loss, 3.0), 3),
            "loss_5d_pct": round(100.0 * interp_at_day(d["days"], frac_loss, 5.0), 3),
            "loss_15d_pct": round(100.0 * interp_at_day(d["days"], frac_loss, 15.0), 3),
            "loss_30d_pct": round(100.0 * interp_at_day(d["days"], frac_loss, 30.0), 3),
            "t1_days": round(t1_days, 3) if np.isfinite(t1_days) else np.nan,
            "t1_star": round(t1_star, 5) if np.isfinite(t1_star) else np.nan,
            "t10_days": round(t10_days, 3) if np.isfinite(t10_days) else np.nan,
            "t10_star": round(t10_star, 4) if np.isfinite(t10_star) else np.nan,
            "gamma_eff_early": round(gamma_eff_early, 4),
            "gamma_eff_5d": round(gamma_eff_5d, 4),
            "gamma_eff_15d": round(gamma_eff_15d, 4),
            "wakeref_loss_5d_pct": round(wk_5d, 4),
            "wakeref_loss_30d_pct": round(wk_30d, 4),
            "rho_rel_err": d["rho_rel_err"],
        })

    summary_rows.sort(key=lambda r: (r["foundation"], r["U0_ms"], r["temp_dT_C"], r["temp_zt_m"]))
    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_uniform/summary_metrics.csv")
    write_csv(out_csv, summary_rows)
    print(f"Saved uniform sweep summary ({len(summary_rows)} rows) -> {out_csv}")
    return summary_rows


def extract_shear_metrics(manifest_path: str = "sweeps/floating_shear/manifest.yaml") -> list:
    """Extract Sweep 2 (sheared-flow) summary_metrics.csv."""
    raw_data, meta_map, _ = load_done_runs(manifest_path)
    wakeref_map = {
        (meta["profile_tag"], float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"])): raw_data[name]
        for name, meta in meta_map.items() if meta["foundation"] == "wakeref"
    }
    summary_rows = []
    for name, meta in meta_map.items():
        subset, fnd, tag = meta["subset"], meta["foundation"], meta["profile_tag"]
        r_shear, hs = float(meta["shear_ratio"]), float(meta["hs_m"])
        zt, dT = float(meta["initial.temp_zt"]), float(meta["initial.temp_dT"])
        d, w = raw_data[name], wakeref_map[(tag, zt, dT)]
        H0 = d["H0"]

        dphi_str = w["phi"] - d["phi"]
        frac_str = dphi_str / d["phi0"]
        total_frac = (d["phi0"] - d["phi"]) / d["phi0"]
        t10_str_days = crossing_time(d["days"], frac_str, threshold=0.10)

        if d["Pstr_diag"] > 0:
            gamma_5d = (interp_at_day(d["days"], dphi_str, 5.0) / (5.0 * 86400.0)) / d["Pstr_diag"]
            gamma_15d = (interp_at_day(d["days"], dphi_str, 15.0) / (15.0 * 86400.0)) / d["Pstr_diag"]
            gamma_1_5d = ((interp_at_day(d["days"], dphi_str, 5.0) - interp_at_day(d["days"], dphi_str, 1.0))
                          / (4.0 * 86400.0)) / d["Pstr_diag"]
        else:
            gamma_5d = gamma_15d = gamma_1_5d = 0.0

        summary_rows.append({
            "run_name": name, "subset": subset, "foundation": fnd, "profile_tag": tag,
            "shear_ratio": r_shear, "hs_m": hs, "u_surf_ms": meta["u_surf"], "u_deep_ms": meta["u_deep"],
            "temp_zt_m": zt, "temp_dT_C": dT, "delta_rho_kgm3": round(d["delta_rho"], 4),
            "Pstr_theory_Wm2": d["Pstr_theory"], "Pstr_diag_Wm2": d["Pstr_diag"],
            "wakeref_loss_5d_pct": round(100.0 * (w["phi0"] - interp_at_day(w["days"], w["phi"], 5.0)) / w["phi0"], 3),
            "wakeref_loss_15d_pct": round(100.0 * (w["phi0"] - interp_at_day(w["days"], w["phi"], 15.0)) / w["phi0"], 3),
            "wakeref_loss_30d_pct": round(100.0 * (w["phi0"] - w["phi"][-1]) / w["phi0"], 3),
            "dPEA_str_5d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 5.0), 4),
            "dPEA_str_15d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 15.0), 4),
            "dPEA_str_30d_Jm3": round(interp_at_day(d["days"], dphi_str / H0, 30.0), 4),
            "dPEA50_str_5d_Jm3": round(interp_at_day(d["days"], w["pea50"] - d["pea50"], 5.0), 4),
            "dSST_str_5d_C": round(interp_at_day(d["days"], d["sst"] - w["sst"], 5.0), 4),
            "dPEA50_str_15d_Jm3": round(interp_at_day(d["days"], w["pea50"] - d["pea50"], 15.0), 4),
            "dSST_str_15d_C": round(interp_at_day(d["days"], d["sst"] - w["sst"], 15.0), 4),
            "loss_str_5d_pct": round(100.0 * interp_at_day(d["days"], frac_str, 5.0), 3),
            "loss_str_15d_pct": round(100.0 * interp_at_day(d["days"], frac_str, 15.0), 3),
            "loss_str_30d_pct": round(100.0 * interp_at_day(d["days"], frac_str, 30.0), 3),
            "loss_total_5d_pct": round(100.0 * interp_at_day(d["days"], total_frac, 5.0), 3),
            "loss_total_15d_pct": round(100.0 * interp_at_day(d["days"], total_frac, 15.0), 3),
            "t10_str_days": round(t10_str_days, 3) if np.isfinite(t10_str_days) else np.nan,
            "gamma_eff_1_5d": round(gamma_1_5d, 4),
            "gamma_eff_5d": round(gamma_5d, 4),
            "gamma_eff_15d": round(gamma_15d, 4),
            "rho_rel_err": d["rho_rel_err"],
        })

    summary_rows.sort(key=lambda r: (r["subset"], r["foundation"], r["shear_ratio"], r["hs_m"], r["temp_dT_C"], r["temp_zt_m"]))
    out_csv = os.path.join(ROOT_DIR, "sweeps/floating_shear/summary_metrics.csv")
    write_csv(out_csv, summary_rows)
    print(f"Saved shear sweep summary ({len(summary_rows)} rows) -> {out_csv}")
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--shear", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    run_all = args.all or not (args.pilot or args.uniform or args.shear)
    if args.pilot or run_all:
        extract_pilot_metrics()
    if args.uniform or run_all:
        extract_uniform_metrics()
    if args.shear or run_all:
        extract_shear_metrics()


if __name__ == "__main__":
    main()
