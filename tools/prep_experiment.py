#!/usr/bin/env python3
"""Prepare a single 1D ROMS experiment: merge configs, create run dirs, generate
grid/ini/frc NetCDFs, and render mixtest_1d.in.

Usage: python tools/prep_experiment.py [baseline.yaml] [override.yaml]
"""
import os
import sys
import yaml
import hashlib
from copy import deepcopy
from jinja2 import Environment, FileSystemLoader

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

RUNS_ROOT = os.path.join(ROOT_DIR, "runs")

from utils.io import load_yaml, save_yaml
from tools.make_grd import make_grid_from_config
from tools.make_ini import make_ini_from_config
from tools.make_frc import make_frc_from_config


def config_hash(cfg: dict) -> str:
    """12-char SHA-256 hash of a resolved config dict."""
    dumped = yaml.safe_dump(cfg, sort_keys=True)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:12]


def deep_merge(a: dict, b: dict) -> dict:
    """Return a new dict with b recursively merged over a."""
    out = deepcopy(a)
    for k, v in (b or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def resolve_config(baseline_path: str, override_path: str | None = None) -> dict:
    """Load baseline YAML and optionally deep-merge an override YAML on top."""
    base = load_yaml(baseline_path) or {}
    over = (load_yaml(override_path) or {}) if override_path else {}
    return deep_merge(base, over)


def prepare_run_dirs(cfg: dict) -> tuple[str, str, str, str]:
    """Create runs/<name>/{input,output,logs} and return (run_dir, input_dir, output_dir, logs_dir)."""
    run_dir = os.path.join(RUNS_ROOT, cfg["run"]["name"])
    input_dir = os.path.join(run_dir, "input")
    output_dir = os.path.join(run_dir, "output")
    logs_dir = os.path.join(run_dir, "logs")
    for d in (input_dir, output_dir, logs_dir):
        os.makedirs(d, exist_ok=True)
    return run_dir, input_dir, output_dir, logs_dir


def write_resolved_config(cfg: dict, run_dir: str) -> str:
    """Write resolved_config.yaml with repo-relative io/ROMS paths for portability.

    Parameters: cfg (dict), run_dir (str).
    Returns: path to resolved_config.yaml.
    """
    cfg_out = deepcopy(cfg)
    io_out = cfg_out.setdefault("io", {})
    for key in ("input_dir", "output_dir"):
        if key in io_out:
            io_out[key] = os.path.relpath(io_out[key], ROOT_DIR)
    roms_out = cfg_out.setdefault("ROMS", {})
    if "yaml_loc" in roms_out:
        roms_out["yaml_loc"] = os.path.relpath(roms_out["yaml_loc"], ROOT_DIR)

    resolved_path = os.path.join(run_dir, "resolved_config.yaml")
    save_yaml(resolved_path, cfg_out)
    return resolved_path


def render_roms_input(cfg: dict, input_dir: str, template_name: str = "mixtest_1d.in.j2") -> str:
    """Render templates/<template_name> into <input_dir>/mixtest_1d.in."""
    env = Environment(loader=FileSystemLoader(os.path.join(ROOT_DIR, "templates")), autoescape=False)
    rendered = env.get_template(template_name).render(**cfg)
    out_path = os.path.join(input_dir, "mixtest_1d.in")
    with open(out_path, "w") as f:
        f.write(rendered)
    return out_path


def prepare_run_from_resolved(cfg: dict) -> dict:
    """Create run dirs, persist resolved_config.yaml, build grid/ini/frc, and render mixtest_1d.in.

    Parameters: cfg (dict) -- resolved config.
    Returns: dict of artifact paths (resolved_config is repo-relative) and hash_exact.
    """
    run_dir, input_dir, output_dir, logs_dir = prepare_run_dirs(cfg)

    cfg.setdefault("io", {})
    cfg["io"]["input_dir"] = input_dir
    cfg["io"]["output_dir"] = output_dir

    # Always anchor ROMS.yaml_loc to this repo clone rather than a hardcoded path in YAML.
    cfg.setdefault("ROMS", {})
    cfg["ROMS"]["yaml_loc"] = os.path.join(ROOT_DIR, "roms-related")

    cfg.setdefault("_meta", {})
    cfg["_meta"]["hash"] = {"exact": config_hash(cfg)}

    resolved_path = write_resolved_config(cfg, run_dir)
    grid_path = make_grid_from_config(cfg)
    ini_path = make_ini_from_config(cfg)
    frc_path = make_frc_from_config(cfg)
    in_path = render_roms_input(cfg, input_dir)

    return {
        "run_dir": run_dir,
        "input_dir": input_dir,
        "output_dir": output_dir,
        "logs_dir": logs_dir,
        "resolved_config": os.path.relpath(resolved_path, ROOT_DIR),
        "grid": grid_path,
        "ini": ini_path,
        "frc": frc_path,
        "in_file": in_path,
        "hash_exact": cfg["_meta"]["hash"]["exact"],
    }


def main():
    baseline_path = sys.argv[1] if len(sys.argv) > 1 else "configs/baseline.yaml"
    override_path = sys.argv[2] if len(sys.argv) > 2 else None
    prepare_run_from_resolved(resolve_config(baseline_path, override_path))


if __name__ == "__main__":
    main()
