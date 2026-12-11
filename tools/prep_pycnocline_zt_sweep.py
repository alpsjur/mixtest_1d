#!/usr/bin/env python3
"""Prepare mixing-timescale sweeps with explicit (H0, temp_zt) pairs and NTIMES/NHIS
sized automatically from analytic_mixing_timescale().

Usage: python tools/prep_pycnocline_zt_sweep.py sweeps/<sweep_id>/sweep.yaml
"""
import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import ensure_dir, load_yaml
from utils.theory import analytic_mixing_timescale
from prep_experiment import prepare_run_from_resolved, deep_merge
from prep_sweep import (
    cartesian_dict,
    set_by_dotted_key,
    format_run_name,
    write_manifest_yaml,
    write_manifest_csv,
)


def derive_ntimes(cfg: dict, margin: float, target_frames: int = 240) -> dict:
    """Size NHIS and NTIMES in cfg from analytic tau_mix so duration ~= margin * tau_mix
    and total history frames stay <= ~target_frames (without shrinking base NHIS).

    Parameters: cfg (dict), margin (float), target_frames (int).
    Returns: analytic_mixing_timescale dict augmented with NHIS, NTIMES, duration_days.
    """
    result = {k: float(v) for k, v in analytic_mixing_timescale(cfg).items()}
    DT = float(cfg["time_stepping"]["DT"])
    base_NHIS = int(cfg["time_stepping"]["NHIS"])

    ntimes_raw = margin * result["tau_mix"] / DT
    nhis_mult = max(1, int(np.ceil((ntimes_raw / base_NHIS) / target_frames)))
    NHIS = base_NHIS * nhis_mult
    ntimes = max(1, int(np.ceil(ntimes_raw / NHIS))) * NHIS

    cfg["time_stepping"]["NHIS"] = NHIS
    cfg["time_stepping"]["NTIMES"] = ntimes
    result.update({"NHIS": NHIS, "NTIMES": ntimes, "duration_days": ntimes * DT / 86400.0})
    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python tools/prep_pycnocline_zt_sweep.py sweeps/<sweep_id>/sweep.yaml")
        sys.exit(1)

    sdef = load_yaml(sys.argv[1])["sweep"]
    sweep_id = sdef["id"]
    sweep_out_dir = sdef["output_dir"]
    ensure_dir(sweep_out_dir)

    base = load_yaml(sdef["base_config"]) or {}
    if sdef.get("apply_config"):
        base = deep_merge(base, load_yaml(sdef["apply_config"]) or {})

    fixed = sdef.get("fixed", {})
    parameters = sdef.get("parameters", {})
    ntimes_margin = float(sdef.get("ntimes_margin", 2.5))
    target_frames = int(sdef.get("target_frames", 240))

    manifest_rows = []
    index = 1
    for pair in sdef["pairs"]:
        for param_combo in cartesian_dict(parameters) if parameters else [{}]:
            combo = {"grid.H0": pair["H0"], "initial.temp_zt": pair["temp_zt"], **fixed, **param_combo}

            over = {}
            for k, v in combo.items():
                set_by_dotted_key(over, k, v)
            cfg = deep_merge(base, over)

            if sdef.get("sync_initial_U0", False) and "bodyforce.U0" in combo:
                cfg.setdefault("initial", {})["U0"] = float(cfg["bodyforce"]["U0"])

            run_name = format_run_name(sdef["run_name_template"], cfg, combo, index)
            cfg.setdefault("run", {})["name"] = run_name

            tau_info = derive_ntimes(cfg, ntimes_margin, target_frames=target_frames)
            result = prepare_run_from_resolved(cfg)

            manifest_rows.append({
                "hash_exact": result["hash_exact"],
                "status": "prepared",
                "run_name": run_name,
                "resolved_config": result["resolved_config"],
                "params": combo,
                "tau_mix_theory_days": tau_info["tau_mix"] / 86400.0,
                "u_inf": tau_info["u_inf"],
                "Pstr_theory": tau_info["Pstr"],
                "NTIMES": tau_info["NTIMES"],
                "duration_days": tau_info["duration_days"],
            })
            print(
                f"Prepared run {index}: {run_name}  "
                f"(tau_mix_theory={tau_info['tau_mix']/86400.0:.2f} d, "
                f"NTIMES={tau_info['NTIMES']}, duration={tau_info['duration_days']:.2f} d)"
            )
            index += 1

    write_manifest_yaml(os.path.join(sweep_out_dir, "manifest.yaml"), sweep_id, manifest_rows)
    write_manifest_csv(os.path.join(sweep_out_dir, "manifest.csv"), manifest_rows)


if __name__ == "__main__":
    main()
