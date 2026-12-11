#!/usr/bin/env python3
"""Prepare a cartesian parameter sweep from a sweep.yaml and write YAML/CSV manifests.

Usage: python tools/prep_sweep.py sweeps/<id>/sweep.yaml
"""
import os
import re
import sys
import yaml
import itertools

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import ensure_dir, load_yaml, save_yaml
from prep_experiment import prepare_run_from_resolved, deep_merge


def set_by_dotted_key(d: dict, dotted: str, value):
    """Set a nested dict value using a dotted key path, creating intermediate dicts."""
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def get_by_dotted_key(d: dict, dotted: str):
    """Get a nested dict value by dotted key path."""
    cur = d
    for p in dotted.split("."):
        cur = cur[p]
    return cur


def cartesian_dict(param_dict: dict):
    """Yield one dict per cartesian combination of parameter lists."""
    keys = list(param_dict.keys())
    for combo in itertools.product(*(param_dict[k] for k in keys)):
        yield dict(zip(keys, combo))


def format_run_name(template: str, cfg: dict, params: dict, index: int) -> str:
    """Fill {dotted.path} placeholders from cfg (fallback: params) and {index}."""
    def repl(m):
        key = m.group(1).strip()
        if key == "index":
            return str(index)
        try:
            val = get_by_dotted_key(cfg, key)
        except Exception:
            val = params.get(key, "")
        return str(val).replace("/", "-").replace(" ", "")
    return re.sub(r"\{([^{}]+)\}", repl, template)


def write_manifest_yaml(path: str, sweep_id: str, rows: list) -> None:
    """Write sweep manifest YAML."""
    save_yaml(path, {"sweep_id": sweep_id, "runs": rows})


def write_manifest_csv(path: str, rows: list) -> None:
    """Write sweep manifest CSV (one row per prepared run)."""
    cols = ["hash_exact", "status", "run_name", "resolved_config", "params"]
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            params_str = yaml.safe_dump(r.get("params", {}), sort_keys=True).strip().replace("\n", "; ")
            line = [
                r.get("hash_exact", ""),
                r.get("status", ""),
                r.get("run_name", ""),
                r.get("resolved_config", ""),
                f"\"{params_str}\"",
            ]
            f.write(",".join(line) + "\n")


def main():
    sweep_path = sys.argv[1] if len(sys.argv) > 1 else "sweeps/sweep.yaml"
    sdef = load_yaml(sweep_path)["sweep"]
    sweep_id = sdef["id"]
    sweep_out_dir = sdef["output_dir"]
    ensure_dir(sweep_out_dir)

    base = load_yaml(sdef["base_config"]) or {}
    if sdef.get("apply_config"):
        base = deep_merge(base, load_yaml(sdef["apply_config"]) or {})

    manifest_rows = []
    for index, combo in enumerate(cartesian_dict(sdef["parameters"]), start=1):
        over = {}
        for k, v in combo.items():
            set_by_dotted_key(over, k, v)
        cfg = deep_merge(base, over)

        run_name = format_run_name(sdef["run_name_template"], cfg, combo, index)
        cfg.setdefault("run", {})["name"] = run_name

        result = prepare_run_from_resolved(cfg)
        manifest_rows.append({
            "hash_exact": result["hash_exact"],
            "status": "prepared",
            "run_name": run_name,
            "resolved_config": result["resolved_config"],
            "params": combo,
        })
        print(f"Prepared run {index}: {run_name}")

    write_manifest_yaml(os.path.join(sweep_out_dir, "manifest.yaml"), sweep_id, manifest_rows)
    write_manifest_csv(os.path.join(sweep_out_dir, "manifest.csv"), manifest_rows)


if __name__ == "__main__":
    main()
