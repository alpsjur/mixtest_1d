#!/usr/bin/env python3
"""
tools/migrate_paths.py

One-off migration for run/sweep data prepared before resolved_config.yaml
and sweep manifests stored repo-relative paths (see utils.io.load_resolved_config
/ tools/prep_experiment.py::write_resolved_config). Run this *after* moving or
copying the whole mixtest_1d tree (e.g. onto lustre) to make old runs/sweeps
usable again from their new location.

For every runs/<name>/resolved_config.yaml:
  - rewrites io.input_dir/output_dir and ROMS.yaml_loc to be relative to the
    repo root (recomputed from the file's current location -- not by
    string-replacing the old absolute prefix, since that may not be known/
    stable across clones).
  - regenerates runs/<name>/input/mixtest_1d.in from the (now-portable)
    resolved_config.yaml, so its absolute paths match where the repo
    actually lives now. Only rendered -- this never touches the grid/ini/frc
    NetCDF files, which contain no embedded paths.

For every sweeps/<id>/manifest.yaml (+ manifest.csv):
  - rewrites each run's "resolved_config" field to "runs/<run_name>/
    resolved_config.yaml" (relative to the repo root), regardless of what
    absolute path it previously held.

Usage:
    python tools/migrate_paths.py            # dry run, prints a summary
    python tools/migrate_paths.py --apply     # actually rewrite files
"""
import argparse
import glob
import os
import sys

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import yaml

from utils.io import load_yaml, save_yaml, resolve_cfg_paths
from prep_experiment import render_roms_input
from prep_sweep import write_manifest_csv


def migrate_run(config_path: str, apply: bool) -> bool:
    """Relativize one runs/<name>/resolved_config.yaml and (if applying)
    regenerate its rendered .in file. Returns True if anything changed."""
    cfg = load_yaml(config_path)
    run_dir = os.path.dirname(os.path.abspath(config_path))
    root_dir = os.path.dirname(os.path.dirname(run_dir))

    io_cfg = cfg.setdefault("io", {})
    roms_cfg = cfg.setdefault("ROMS", {})

    new_input_dir = os.path.relpath(os.path.join(run_dir, "input"), root_dir)
    new_output_dir = os.path.relpath(os.path.join(run_dir, "output"), root_dir)
    new_yaml_loc = os.path.relpath(os.path.join(root_dir, "roms-related"), root_dir)

    changed = (
        io_cfg.get("input_dir") != new_input_dir
        or io_cfg.get("output_dir") != new_output_dir
        or roms_cfg.get("yaml_loc") != new_yaml_loc
    )
    if not changed:
        return False

    print(f"[run] {config_path}")
    print(f"       io.input_dir:  {io_cfg.get('input_dir')!r} -> {new_input_dir!r}")
    print(f"       io.output_dir: {io_cfg.get('output_dir')!r} -> {new_output_dir!r}")
    print(f"       ROMS.yaml_loc: {roms_cfg.get('yaml_loc')!r} -> {new_yaml_loc!r}")

    if not apply:
        return True

    io_cfg["input_dir"] = new_input_dir
    io_cfg["output_dir"] = new_output_dir
    roms_cfg["yaml_loc"] = new_yaml_loc
    save_yaml(config_path, cfg)

    # Re-render mixtest_1d.in with absolute paths matching this location.
    abs_cfg = resolve_cfg_paths(dict(cfg), root_dir)
    abs_cfg["io"] = dict(abs_cfg["io"])
    abs_cfg["ROMS"] = dict(abs_cfg["ROMS"])
    input_dir_abs = abs_cfg["io"]["input_dir"]
    render_roms_input(abs_cfg, input_dir_abs)
    print(f"       regenerated {os.path.join(input_dir_abs, 'mixtest_1d.in')}")
    return True


def migrate_manifest(manifest_path: str, apply: bool) -> bool:
    """Rewrite every run's resolved_config field in a sweep manifest to the
    deterministic repo-relative path runs/<run_name>/resolved_config.yaml."""
    manifest = load_yaml(manifest_path)
    runs = manifest.get("runs", [])
    changed = False
    for row in runs:
        run_name = row.get("run_name")
        if not run_name:
            continue
        new_path = os.path.join("runs", run_name, "resolved_config.yaml")
        if row.get("resolved_config") != new_path:
            print(f"[manifest] {manifest_path}: {run_name}: "
                  f"{row.get('resolved_config')!r} -> {new_path!r}")
            row["resolved_config"] = new_path
            changed = True

    if changed and apply:
        save_yaml(manifest_path, manifest)
        csv_path = os.path.join(os.path.dirname(manifest_path), "manifest.csv")
        if os.path.isfile(csv_path):
            write_manifest_csv(csv_path, runs)

    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="Write changes (default: dry run)")
    args = parser.parse_args()

    run_configs = sorted(glob.glob(os.path.join(ROOT_DIR, "runs", "*", "resolved_config.yaml")))
    manifests = sorted(glob.glob(os.path.join(ROOT_DIR, "sweeps", "*", "manifest.yaml")))

    n_runs_changed = sum(migrate_run(p, args.apply) for p in run_configs)
    n_manifests_changed = sum(migrate_manifest(p, args.apply) for p in manifests)

    print(
        f"\n{'Applied' if args.apply else 'Would change'}: "
        f"{n_runs_changed}/{len(run_configs)} run configs, "
        f"{n_manifests_changed}/{len(manifests)} manifests."
    )
    if not args.apply and (n_runs_changed or n_manifests_changed):
        print("Re-run with --apply to write these changes.")


if __name__ == "__main__":
    main()
