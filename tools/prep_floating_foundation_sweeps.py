#!/usr/bin/env python3
"""Prepare the floating-foundation (spar vs. semisubmersible) parameter sweeps.

Usage:
    python tools/prep_floating_foundation_sweeps.py --all
    python tools/prep_floating_foundation_sweeps.py sweeps/floating_uniform/sweep.yaml
"""
import argparse
import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import ensure_dir, load_yaml
from utils.grid import compute_depths
from utils.theory import partial_depth_power_estimate
from prep_experiment import prepare_run_from_resolved, deep_merge
from prep_sweep import (
    cartesian_dict,
    set_by_dotted_key,
    write_manifest_yaml,
    write_manifest_csv,
)

DEFAULT_SWEEPS = [
    "sweeps/floating_pilot_stra/sweep.yaml",
    "sweeps/floating_uniform/sweep.yaml",
    "sweeps/floating_shear/sweep.yaml",
]


def _fmt_num(val: float) -> str:
    """Compact token for run directory names (e.g. 0.5 -> '0p5')."""
    return f"{val:g}".replace(".", "p").replace("-", "m")


def _apply_overrides(base: dict, overrides: dict) -> dict:
    """Return a copy of base with a {dotted.key: value} dict merged on top."""
    over = {}
    for k, v in overrides.items():
        set_by_dotted_key(over, k, v)
    return deep_merge(base, over)


def write_shear_profile(rel_path: str, H0: float, N: int, HC: float, THETA_S: float,
                        THETA_B: float, mean_speed: float, shear_ratio: float, hs: float) -> dict:
    """Write an exponential current profile u(z) = u_deep + (u_surf - u_deep) * exp(-z / hs)
    tuned so ROMS' dz-weighted column mean equals mean_speed and u(0-25m)/u(25-130m) equals shear_ratio.

    Parameters: rel_path (str), grid/vertical params (H0, N, HC, THETA_S, THETA_B),
                mean_speed [m/s], shear_ratio, e-folding scale hs [m].
    Returns: dict with profile_file, u_surf, u_deep, u_col_mean, u_0_25, u_25_130, shear_ratio, hs.
    """
    abs_path = os.path.join(ROOT_DIR, rel_path)
    ensure_dir(os.path.dirname(abs_path))

    depth_grid = np.linspace(0.0, H0, int(round(H0 * 2)) + 1)  # 0.5 m spacing
    phi_grid = np.exp(-depth_grid / hs)

    z_r_3d, z_w_3d = compute_depths(np.array([[H0]]), HC, THETA_S, THETA_B, N)
    z_pos = -z_r_3d[:, 0, 0]
    dz = np.diff(z_w_3d[:, 0, 0])

    # Solve 2x2 linear system on ROMS' discrete s_rho grid so discrete means match targets exactly.
    phi_roms = np.interp(z_pos, depth_grid, phi_grid)
    m25 = z_pos <= 25.0
    m25_130 = (z_pos > 25.0) & (z_pos <= 130.0)
    wmean = lambda arr, mask=slice(None): float(np.sum(arr[mask] * dz[mask]) / np.sum(dz[mask]))

    p_col, p_25, p_25_130 = wmean(phi_roms), wmean(phi_roms, m25), wmean(phi_roms, m25_130)
    if abs(shear_ratio - 1.0) < 1e-12:
        u_deep, du = float(mean_speed), 0.0
    else:
        A = np.array([[1.0, p_col], [1.0 - shear_ratio, p_25 - shear_ratio * p_25_130]], dtype=float)
        u_deep, du = [float(x) for x in np.linalg.solve(A, [mean_speed, 0.0])]

    u_surf = u_deep + du
    u_grid = u_deep + du * phi_grid
    u_roms = np.interp(z_pos, depth_grid, u_grid)
    u_col_mean, u_0_25, u_25_130 = wmean(u_roms), wmean(u_roms, m25), wmean(u_roms, m25_130)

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
        f.write("\n".join(header) + "\n")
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
    base = load_yaml(os.path.join(ROOT_DIR, sdef["base_config"])) or {}
    if sdef.get("apply_config"):
        base = deep_merge(base, load_yaml(os.path.join(ROOT_DIR, sdef["apply_config"])) or {})
    return _apply_overrides(base, sdef.get("fixed") or {})


def _finalize_and_prepare(cfg: dict, run_name: str, params_meta: dict) -> dict:
    cfg.setdefault("run", {})["name"] = run_name
    cfg.setdefault("ROMS", {})["yaml_loc"] = os.path.join(ROOT_DIR, "roms-related")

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
        "tau_mix_pyc_days": est["tau_mix_pyc"] / 86400.0 if np.isfinite(est["tau_mix_pyc"]) else None,
        "NTIMES": NTIMES,
        "NHIS": NHIS,
        "duration_days": NTIMES * DT / 86400.0,
    }


def build_pilot_stra(sdef: dict, base: dict) -> list:
    """Build pilot str_a-scaling sweep (wakeref controls + scaled spar/semisub runs)."""
    rows = []
    DT = float(base["time_stepping"]["DT"])
    H0 = float(base["grid"]["H0"])

    for zt in sdef["temp_zt_values"]:
        zt_f = float(zt)
        for ctrl in sdef["wakeref_controls"]:
            nhis = int(ctrl["nhis"])
            ntimes = max(nhis, int(round(float(ctrl["duration_days"]) * 86400.0 / DT / nhis)) * nhis)
            cfg = _apply_overrides(base, {
                "initial.temp_zt": zt_f,
                "structure.str_a": 0.0,
                "structure.depth_zero_below": H0,
                "time_stepping.NHIS": nhis,
                "time_stepping.NTIMES": ntimes,
            })
            run_name = f"fpilot_wakeref_{ctrl['label']}_zt{_fmt_num(zt_f)}"
            meta = {
                "foundation": "wakeref",
                "scale_label": ctrl["label"],
                "scale_factor": 0.0,
                "structure.str_a": 0.0,
                "structure.depth_zero_below": H0,
                "initial.temp_zt": zt_f,
                "initial.temp_dT": float(cfg["initial"]["temp_dT"]),
                "bodyforce.U0": float(cfg["bodyforce"]["U0"]),
            }
            rows.append(_finalize_and_prepare(cfg, run_name, meta))

        for f_name, f_spec in sdef["foundations"].items():
            draft = float(f_spec["draft"])
            for sc in sdef["scales"]:
                factor = float(sc["factor"])
                str_a = float(f_spec["str_a_1turb"]) * factor
                nhis = int(sc["nhis"])
                ntimes = max(nhis, int(round(float(sc["duration_days"]) * 86400.0 / DT / nhis)) * nhis)
                cfg = _apply_overrides(base, {
                    "initial.temp_zt": zt_f,
                    "structure.str_a": str_a,
                    "structure.depth_zero_below": draft,
                    "time_stepping.NHIS": nhis,
                    "time_stepping.NTIMES": ntimes,
                })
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
    """Build uniform-current factorial sweep over structures x parameters."""
    rows = []
    combos = list(cartesian_dict(sdef["parameters"]))
    for s_name, s_spec in sdef["structures"].items():
        if s_name == "wakeref":
            continue
        str_a, draft = float(s_spec["str_a"]), float(s_spec["depth_zero_below"])
        for p in combos:
            zt, dT, u0 = float(p["initial.temp_zt"]), float(p["initial.temp_dT"]), float(p["bodyforce.U0"])
            cfg = _apply_overrides(base, {
                "structure.str_a": str_a,
                "structure.depth_zero_below": draft,
                **{k: float(v) for k, v in p.items()},
                "initial.mode": "uniform",
                "initial.U0": u0,
            })
            run_name = f"funif_{s_name}_zt{_fmt_num(zt)}_dT{_fmt_num(dT)}_u{_fmt_num(u0)}"
            meta = {
                "foundation": s_name,
                "structure.str_a": str_a,
                "structure.depth_zero_below": draft,
                "initial.temp_zt": zt,
                "initial.temp_dT": dT,
                "bodyforce.U0": u0,
            }
            rows.append(_finalize_and_prepare(cfg, run_name, meta))
    return rows


def build_shear_factorial(sdef: dict, base: dict) -> list:
    """Build sheared-current factorial sweep (generates exponential profile files on the fly)."""
    rows = []
    H0, N = float(base["grid"]["H0"]), int(base["grid"]["N"])
    v = base["vertical"]
    HC, THETA_S, THETA_B = float(v["HC"]), float(v["THETA_S"]), float(v["THETA_B"])
    mean_speed = float(sdef["mean_speed"])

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
                rel_prof, H0, N, HC, THETA_S, THETA_B,
                mean_speed, float(prof["shear_ratio"]), float(prof["hs"]),
            )
            for s_name, s_spec in sdef["structures"].items():
                str_a, draft = float(s_spec["str_a"]), float(s_spec["depth_zero_below"])
                for p in combos:
                    zt, dT = float(p["initial.temp_zt"]), float(p["initial.temp_dT"])
                    cfg = _apply_overrides(base, {
                        "structure.str_a": str_a,
                        "structure.depth_zero_below": draft,
                        "bodyforce.mode": "profile",
                        "bodyforce.profile_file": rel_prof,
                        "initial.mode": "profile",
                        "initial.profile_file": rel_prof,
                        **{k: float(v) for k, v in p.items()},
                    })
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
                        "structure.str_a": str_a,
                        "structure.depth_zero_below": draft,
                        "initial.temp_zt": zt,
                        "initial.temp_dT": dT,
                        "mean_speed": mean_speed,
                    }
                    rows.append(_finalize_and_prepare(cfg, run_name, meta))
    return rows


def prepare_sweep(sweep_path: str) -> str:
    """Prepare one floating-foundation sweep from sweep.yaml and write manifests."""
    sdef = load_yaml(os.path.abspath(sweep_path))["sweep"]
    out_dir = os.path.join(ROOT_DIR, sdef["output_dir"])
    ensure_dir(out_dir)

    builders = {
        "pilot_stra": build_pilot_stra,
        "uniform_factorial": build_uniform_factorial,
        "shear_factorial": build_shear_factorial,
    }
    kind = sdef["kind"]
    if kind not in builders:
        raise ValueError(f"Unknown sweep kind: {kind!r}")
    rows = builders[kind](sdef, _load_merged_base(sdef))

    manifest_yaml = os.path.join(out_dir, "manifest.yaml")
    write_manifest_yaml(manifest_yaml, sdef["id"], rows)
    write_manifest_csv(os.path.join(out_dir, "manifest.csv"), rows)
    print(f"Prepared {len(rows)} runs -> {manifest_yaml}")
    return manifest_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweeps", nargs="*", help="Sweep YAML file(s) (sweeps/<id>/sweep.yaml)")
    parser.add_argument("--all", action="store_true", help="Prepare all 3 floating-foundation sweeps")
    args = parser.parse_args()
    for target in DEFAULT_SWEEPS if (args.all or not args.sweeps) else args.sweeps:
        prepare_sweep(target)


if __name__ == "__main__":
    main()
