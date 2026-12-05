#!/usr/bin/env python3
"""
tools/prep_floating_foundation_sweeps.py

Prepare the three floating-foundation (spar vs. semisubmersible) parameter
sweeps anchored to Norkyst wind-farm parameters:
  - templates/floating_pilot_stra_sweep.yaml  -> sweeps/floating_pilot_stra
  - templates/floating_uniform_sweep.yaml     -> sweeps/floating_uniform
  - templates/floating_shear_sweep.yaml       -> sweeps/floating_shear

Usage:
    python tools/prep_floating_foundation_sweeps.py --all
    python tools/prep_floating_foundation_sweeps.py templates/floating_uniform_sweep.yaml
"""

import argparse
import filecmp
import os
import shutil
import sys
import numpy as np
import yaml

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from utils.utils import (
    ensure_dir,
    compute_depths,
    partial_depth_power_estimate,
)
from prep_experiment import prepare_run_from_resolved, deep_merge
from prep_sweep import (
    cartesian_dict,
    set_by_dotted_key,
    write_manifest_yaml,
    write_manifest_csv,
)

DEFAULT_TEMPLATES = [
    "templates/floating_pilot_stra_sweep.yaml",
    "templates/floating_uniform_sweep.yaml",
    "templates/floating_shear_sweep.yaml",
]


def _fmt_num(val: float) -> str:
    """Clean compact token for run directory names."""
    s = f"{val:g}"
    return s.replace(".", "p").replace("-", "m")


def write_shear_profile(
    rel_path: str,
    H0: float,
    N: int,
    HC: float,
    THETA_S: float,
    THETA_B: float,
    mean_speed: float,
    shear_ratio: float,
    hs: float,
) -> dict:
    """
    Generate an exponential surface-intensified velocity profile text file:
        u(z) = u_deep + (u_surf - u_deep) * exp(-z / hs)
    tuned so that, after linear interpolation onto ROMS' discrete s_rho grid,
    the dz-weighted 0-H0 column mean equals `mean_speed` and the dz-weighted
    layer-speed ratio u(0-25 m) / u(25-130 m) equals `shear_ratio`.
    """
    abs_path = os.path.join(ROOT_DIR, rel_path)
    ensure_dir(os.path.dirname(abs_path))

    depth_grid = np.linspace(0.0, H0, int(round(H0 * 2)) + 1)  # 0.5 m spacing
    phi_grid = np.exp(-depth_grid / hs)

    z_r_3d, z_w_3d = compute_depths(np.array([[H0]]), HC, THETA_S, THETA_B, N)
    z_pos = -z_r_3d[:, 0, 0]  # positive downward
    dz = np.diff(z_w_3d[:, 0, 0])

    phi_roms = np.interp(z_pos, depth_grid, phi_grid)
    m25 = z_pos <= 25.0
    m25_130 = (z_pos > 25.0) & (z_pos <= 130.0)

    p_col = float(np.sum(phi_roms * dz) / np.sum(dz))
    p_25 = float(np.sum(phi_roms[m25] * dz[m25]) / np.sum(dz[m25]))
    p_25_130 = float(np.sum(phi_roms[m25_130] * dz[m25_130]) / np.sum(dz[m25_130]))

    if abs(shear_ratio - 1.0) < 1e-12:
        u_deep = float(mean_speed)
        du = 0.0
    else:
        A = np.array([
            [1.0, p_col],
            [1.0 - shear_ratio, p_25 - shear_ratio * p_25_130],
        ], dtype=float)
        b = np.array([mean_speed, 0.0], dtype=float)
        u_deep, du = [float(x) for x in np.linalg.solve(A, b)]

    u_surf = u_deep + du
    u_grid = u_deep + du * phi_grid

    u_roms = np.interp(z_pos, depth_grid, u_grid)
    u_col_mean = float(np.sum(u_roms * dz) / np.sum(dz))
    u_0_25 = float(np.sum(u_roms[m25] * dz[m25]) / np.sum(dz[m25]))
    u_25_130 = float(np.sum(u_roms[m25_130] * dz[m25_130]) / np.sum(dz[m25_130]))

    header = [
        f"# Exponential surface-intensified coastal-current profile ({rel_path})",
        f"# u(depth) = u_deep + (u_surf - u_deep) * exp(-depth / hs)",
        f"#   hs = {hs:.1f} m, shear_ratio u(0-25)/u(25-130) = {shear_ratio:.3f}",
        f"#   u_surf = {u_surf:.6f} m/s, u_deep = {u_deep:.6f} m/s",
        f"#   ROMS N={N}, H0={H0:.1f}m discrete means: col={u_col_mean:.6f} m/s, "
        f"0-25m={u_0_25:.6f} m/s, 25-130m={u_25_130:.6f} m/s",
        "# depth_m   u_ms",
    ]
    with open(abs_path, "w") as f:
        for line in header:
            f.write(line + "\n")
        for d_val, u_val in zip(depth_grid, u_grid):
            f.write(f"{d_val:8.2f}  {u_val:12.6f}\n")

    return {
        "profile_file": rel_path,
        "u_surf": u_surf,
        "u_deep": u_deep,
        "u_col_mean": u_col_mean,
        "u_0_25": u_0_25,
        "u_25_130": u_25_130,
        "shear_ratio": shear_ratio,
        "hs": hs,
    }


def _load_merged_base(sdef: dict) -> dict:
    with open(os.path.join(ROOT_DIR, sdef["base_config"]), "r") as f:
        base = yaml.safe_load(f) or {}
    apply_cfg = sdef.get("apply_config")
    if apply_cfg:
        with open(os.path.join(ROOT_DIR, apply_cfg), "r") as f:
            applied = yaml.safe_load(f) or {}
        base = deep_merge(base, applied)
    fixed_over = {}
    for k, v in (sdef.get("fixed") or {}).items():
        set_by_dotted_key(fixed_over, k, v)
    return deep_merge(base, fixed_over)


def _finalize_and_prepare(cfg: dict, run_name: str, params_meta: dict) -> dict:
    cfg.setdefault("run", {})
    cfg["run"]["name"] = run_name
    cfg.setdefault("ROMS", {})
    cfg["ROMS"]["yaml_loc"] = os.path.join(ROOT_DIR, "roms-related")

    est = partial_depth_power_estimate(cfg)
    result = prepare_run_from_resolved(cfg)

    DT = float(cfg["time_stepping"]["DT"])
    NTIMES = int(cfg["time_stepping"]["NTIMES"])
    NHIS = int(cfg["time_stepping"]["NHIS"])

    return {
        "hash_exact": result["hash_exact"],
        "status": "prepared",
        "run_name": run_name,
        "resolved_config": result["resolved_config"],
        "params": params_meta,
        "Pstr_theory": est["Pstr"],
        "draft_eff_m": est["draft_eff"],
        "delta_rho": est["delta_rho"],
        "L_pyc_m": est["L_pyc"],
        "tau_mix_pyc_days": (
            est["tau_mix_pyc"] / 86400.0 if np.isfinite(est["tau_mix_pyc"]) else None
        ),
        "NTIMES": NTIMES,
        "NHIS": NHIS,
        "duration_days": NTIMES * DT / 86400.0,
    }


def build_pilot_stra(sdef: dict, base: dict) -> list:
    rows = []
    DT = float(base["time_stepping"]["DT"])
    foundations = sdef["foundations"]

    for zt in sdef["temp_zt_values"]:
        zt_f = float(zt)
        # Wakeref controls
        for ctrl in sdef["wakeref_controls"]:
            nhis = int(ctrl["nhis"])
            raw_steps = float(ctrl["duration_days"]) * 86400.0 / DT
            ntimes = max(nhis, int(round(raw_steps / nhis)) * nhis)
            over = {}
            set_by_dotted_key(over, "initial.temp_zt", zt_f)
            set_by_dotted_key(over, "structure.str_a", 0.0)
            set_by_dotted_key(over, "structure.depth_zero_below", float(base["grid"]["H0"]))
            set_by_dotted_key(over, "time_stepping.NHIS", nhis)
            set_by_dotted_key(over, "time_stepping.NTIMES", ntimes)
            cfg = deep_merge(base, over)

            run_name = f"fpilot_wakeref_{ctrl['label']}_zt{_fmt_num(zt_f)}"
            meta = {
                "foundation": "wakeref",
                "scale_label": ctrl["label"],
                "scale_factor": 0.0,
                "structure.str_a": 0.0,
                "structure.depth_zero_below": float(base["grid"]["H0"]),
                "initial.temp_zt": zt_f,
                "initial.temp_dT": float(cfg["initial"]["temp_dT"]),
                "bodyforce.U0": float(cfg["bodyforce"]["U0"]),
            }
            rows.append(_finalize_and_prepare(cfg, run_name, meta))

        # Scaled spar & semisub runs
        for f_name, f_spec in foundations.items():
            draft = float(f_spec["draft"])
            str_a_1 = float(f_spec["str_a_1turb"])
            for sc in sdef["scales"]:
                factor = float(sc["factor"])
                str_a = str_a_1 * factor
                nhis = int(sc["nhis"])
                raw_steps = float(sc["duration_days"]) * 86400.0 / DT
                ntimes = max(nhis, int(round(raw_steps / nhis)) * nhis)

                over = {}
                set_by_dotted_key(over, "initial.temp_zt", zt_f)
                set_by_dotted_key(over, "structure.str_a", str_a)
                set_by_dotted_key(over, "structure.depth_zero_below", draft)
                set_by_dotted_key(over, "time_stepping.NHIS", nhis)
                set_by_dotted_key(over, "time_stepping.NTIMES", ntimes)
                cfg = deep_merge(base, over)

                run_name = f"fpilot_{f_name}_{sc['label']}_zt{_fmt_num(zt_f)}"
                meta = {
                    "foundation": f_name,
                    "scale_label": sc["label"],
                    "scale_factor": factor,
                    "structure.str_a": str_a,
                    "structure.depth_zero_below": draft,
                    "initial.temp_zt": zt_f,
                    "initial.temp_dT": float(cfg["initial"]["temp_dT"]),
                    "bodyforce.U0": float(cfg["bodyforce"]["U0"]),
                }
                rows.append(_finalize_and_prepare(cfg, run_name, meta))
    return rows


def build_uniform_factorial(sdef: dict, base: dict) -> list:
    rows = []
    structures = sdef["structures"]
    combos = list(cartesian_dict(sdef["parameters"]))

    for s_name, s_spec in structures.items():
        for p in combos:
            over = {}
            set_by_dotted_key(over, "structure.str_a", float(s_spec["str_a"]))
            set_by_dotted_key(over, "structure.depth_zero_below", float(s_spec["depth_zero_below"]))
            for k, v in p.items():
                set_by_dotted_key(over, k, float(v))
            set_by_dotted_key(over, "initial.mode", "uniform")
            set_by_dotted_key(over, "initial.U0", float(p["bodyforce.U0"]))
            cfg = deep_merge(base, over)

            zt = float(p["initial.temp_zt"])
            dT = float(p["initial.temp_dT"])
            u0 = float(p["bodyforce.U0"])
            run_name = f"funif_{s_name}_zt{_fmt_num(zt)}_dT{_fmt_num(dT)}_u{_fmt_num(u0)}"
            meta = {
                "foundation": s_name,
                "structure.str_a": float(s_spec["str_a"]),
                "structure.depth_zero_below": float(s_spec["depth_zero_below"]),
                "initial.temp_zt": zt,
                "initial.temp_dT": dT,
                "bodyforce.U0": u0,
            }
            rows.append(_finalize_and_prepare(cfg, run_name, meta))
    return rows


def build_shear_factorial(sdef: dict, base: dict) -> list:
    rows = []
    H0 = float(base["grid"]["H0"])
    N = int(base["grid"]["N"])
    HC = float(base["vertical"]["HC"])
    THETA_S = float(base["vertical"]["THETA_S"])
    THETA_B = float(base["vertical"]["THETA_B"])
    mean_speed = float(sdef["mean_speed"])
    structures = sdef["structures"]

    blocks = [
        ("main", sdef["main_profiles"], sdef["main_parameters"]),
        ("hs_sens", sdef.get("hs_sensitivity_profiles", []), sdef.get("hs_sensitivity_parameters", {})),
    ]

    for block_name, prof_list, param_spec in blocks:
        if not prof_list or not param_spec:
            continue
        combos = list(cartesian_dict(param_spec))
        for prof in prof_list:
            tag = prof["tag"]
            rel_prof = f"profiles/floating_shear_{tag}.txt"
            prof_info = write_shear_profile(
                rel_path=rel_prof,
                H0=H0,
                N=N,
                HC=HC,
                THETA_S=THETA_S,
                THETA_B=THETA_B,
                mean_speed=mean_speed,
                shear_ratio=float(prof["shear_ratio"]),
                hs=float(prof["hs"]),
            )
            for s_name, s_spec in structures.items():
                for p in combos:
                    over = {}
                    set_by_dotted_key(over, "structure.str_a", float(s_spec["str_a"]))
                    set_by_dotted_key(over, "structure.depth_zero_below", float(s_spec["depth_zero_below"]))
                    set_by_dotted_key(over, "bodyforce.mode", "profile")
                    set_by_dotted_key(over, "bodyforce.profile_file", rel_prof)
                    set_by_dotted_key(over, "initial.mode", "profile")
                    set_by_dotted_key(over, "initial.profile_file", rel_prof)
                    for k, v in p.items():
                        set_by_dotted_key(over, k, float(v))
                    cfg = deep_merge(base, over)

                    zt = float(p["initial.temp_zt"])
                    dT = float(p["initial.temp_dT"])
                    run_name = f"fshear_{s_name}_{tag}_zt{_fmt_num(zt)}_dT{_fmt_num(dT)}"
                    meta = {
                        "subset": block_name,
                        "foundation": s_name,
                        "profile_tag": tag,
                        "shear_ratio": float(prof["shear_ratio"]),
                        "hs_m": float(prof["hs"]),
                        "u_surf": round(prof_info["u_surf"], 5),
                        "u_deep": round(prof_info["u_deep"], 5),
                        "u_0_25": round(prof_info["u_0_25"], 5),
                        "u_25_130": round(prof_info["u_25_130"], 5),
                        "structure.str_a": float(s_spec["str_a"]),
                        "structure.depth_zero_below": float(s_spec["depth_zero_below"]),
                        "initial.temp_zt": zt,
                        "initial.temp_dT": dT,
                        "mean_speed": mean_speed,
                    }
                    rows.append(_finalize_and_prepare(cfg, run_name, meta))
    return rows


def prepare_sweep(template_path: str) -> str:
    abs_template = os.path.abspath(template_path)
    with open(abs_template, "r") as f:
        sweep = yaml.safe_load(f)

    sdef = sweep["sweep"]
    sweep_id = sdef["id"]
    kind = sdef["kind"]
    out_dir = os.path.join(ROOT_DIR, sdef["output_dir"])
    ensure_dir(out_dir)

    dst_yaml = os.path.join(out_dir, "sweep.yaml")
    if not (os.path.exists(dst_yaml) and filecmp.cmp(abs_template, dst_yaml, shallow=False)):
        shutil.copy2(abs_template, dst_yaml)

    base = _load_merged_base(sdef)
    if kind == "pilot_stra":
        rows = build_pilot_stra(sdef, base)
    elif kind == "uniform_factorial":
        rows = build_uniform_factorial(sdef, base)
    elif kind == "shear_factorial":
        rows = build_shear_factorial(sdef, base)
    else:
        raise ValueError(f"Unknown sweep kind: {kind!r}")

    manifest_yaml = os.path.join(out_dir, "manifest.yaml")
    manifest_csv = os.path.join(out_dir, "manifest.csv")
    write_manifest_yaml(manifest_yaml, sweep_id, rows)
    write_manifest_csv(manifest_csv, rows)
    print(f"Prepared {len(rows)} runs -> {manifest_yaml}")
    return manifest_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("templates", nargs="*", help="Sweep YAML template(s)")
    parser.add_argument("--all", action="store_true", help="Prepare all 3 floating-foundation sweeps")
    args = parser.parse_args()

    targets = DEFAULT_TEMPLATES if (args.all or not args.templates) else args.templates
    for t in targets:
        prepare_sweep(t)


if __name__ == "__main__":
    main()
