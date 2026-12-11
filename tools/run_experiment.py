#!/usr/bin/env python3
"""Execute a single ROMS simulation from a resolved_config.yaml.

Usage: python tools/run_experiment.py runs/<run_name>/resolved_config.yaml
"""
import os
import sys
import datetime
import subprocess
import shlex

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import load_resolved_config, save_yaml, ensure_dir

ROMS_EXEC = os.path.join(ROOT_DIR, "roms-related", "romsS")


def run_single_resolved(resolved_cfg_path: str) -> dict:
    """Run ROMS for a prepared experiment and record logs/status.yaml.

    Parameters: resolved_cfg_path (str).
    Returns: dict with run_dir, log, status_file, returncode, started_at, finished_at, state.
    """
    resolved_cfg_path = os.path.abspath(resolved_cfg_path)
    cfg = load_resolved_config(resolved_cfg_path)

    run_dir = os.path.dirname(resolved_cfg_path)
    logs_dir = os.path.join(run_dir, "logs")
    ensure_dir(logs_dir)

    in_file = os.path.join(cfg["io"]["input_dir"], "mixtest_1d.in")
    log_file = os.path.join(logs_dir, "simulation.log")
    status_file = os.path.join(logs_dir, "status.yaml")

    if not os.path.isfile(ROMS_EXEC):
        raise FileNotFoundError(f"ROMS executable not found: {ROMS_EXEC}")
    if not os.path.isfile(in_file):
        raise FileNotFoundError(f"Input file not found: {in_file}")

    cmd = [ROMS_EXEC]
    started_at = datetime.datetime.now().isoformat(timespec="seconds")
    status = {
        "state": "running",
        "started_at": started_at,
        "cmd": f"{shlex.join(cmd)} < {in_file} > {log_file} (cwd={run_dir})",
    }
    save_yaml(status_file, status)

    with open(in_file, "rb") as fin, open(log_file, "wb") as flog:
        proc = subprocess.run(cmd, stdin=fin, stdout=flog, stderr=subprocess.STDOUT, cwd=run_dir, check=False)

    finished_at = datetime.datetime.now().isoformat(timespec="seconds")
    state = "done" if proc.returncode == 0 else "failed"
    status.update({"state": state, "finished_at": finished_at, "returncode": proc.returncode})
    save_yaml(status_file, status)

    return {
        "run_dir": run_dir,
        "log": log_file,
        "status_file": status_file,
        "returncode": proc.returncode,
        "started_at": started_at,
        "finished_at": finished_at,
        "state": state,
    }


def main():
    if len(sys.argv) != 2:
        print("Usage: python tools/run_experiment.py runs/<run_name>/resolved_config.yaml", file=sys.stderr)
        sys.exit(1)
    res = run_single_resolved(sys.argv[1])
    print(f"Run finished: state={res['state']} returncode={res['returncode']}")
    print(f"Log: {res['log']}")
    print(f"Status: {res['status_file']}")


if __name__ == "__main__":
    main()
