#!/usr/bin/env python3
"""
tools/run_sweep.py

Run all ROMS simulations listed in a sweep manifest (manifest.yaml).

Iterates the runs in order, calls run_single_resolved for each, and updates
the manifest YAML + CSV after every run (so a crash mid-sweep doesn't lose progress).

Usage:
    python tools/run_sweep.py sweeps/<sweep_id>/manifest.yaml
"""

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict

# Ensure project root and tools/ are importable when called from tools/
THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from utils.io import load_yaml, save_yaml, resolve_repo_path
from run_experiment import run_single_resolved
from prep_sweep import write_manifest_csv


def run_from_manifest(
    manifest_yaml_path: str,
    jobs: int = 1,
    stagger_seconds: float = 2.0,
) -> None:
    """
    Iterate runs in a sweep manifest and execute each simulation.
    Updates manifest YAML and CSV after each run for robustness.
    Per-run status is written by run_single_resolved to runs/<name>/logs/status.yaml.

    When jobs > 1, launches are serialized through a startup lock separated by
    `stagger_seconds` so concurrent `romsS` processes never collide when opening
    shared `roms-related/varinfo.yaml` at startup, and any failed run is retried
    sequentially at the end.
    """
    manifest = load_yaml(manifest_yaml_path)
    runs = manifest.get("runs", [])
    sweep_dir = os.path.dirname(os.path.abspath(manifest_yaml_path))
    csv_path = os.path.join(sweep_dir, "manifest.csv")
    sweep_id = os.path.basename(sweep_dir)
    print(f"Running sweep from {sweep_id} (jobs={jobs})")
    total = len(runs)

    if jobs <= 1:
        for i, row in enumerate(runs, start=1):
            run_name = row.get("run_name", "<unnamed>")
            resolved_cfg_path = row.get("resolved_config")
            if resolved_cfg_path:
                resolved_cfg_path = resolve_repo_path(resolved_cfg_path, ROOT_DIR)

            if not resolved_cfg_path or not os.path.isfile(resolved_cfg_path):
                print(f"[{i}/{total}] Skipping (missing resolved_config): {run_name}")
                row["status"] = "missing_config"
                save_yaml(manifest_yaml_path, manifest)
                write_manifest_csv(csv_path, runs)
                continue

            if row.get("status") == "done":
                print(f"[{i}/{total}] Already done: {run_name}")
                continue

            print(f"[{i}/{total}] Running: {run_name}")
            result = run_single_resolved(resolved_cfg_path)
            row["status"] = result["state"]
            row["returncode"] = result["returncode"]

            save_yaml(manifest_yaml_path, manifest)
            write_manifest_csv(csv_path, runs)
    else:
        startup_lock = threading.Lock()
        manifest_lock = threading.Lock()
        todo = []

        for i, row in enumerate(runs, start=1):
            run_name = row.get("run_name", "<unnamed>")
            resolved_cfg_path = row.get("resolved_config")
            if resolved_cfg_path:
                resolved_cfg_path = resolve_repo_path(resolved_cfg_path, ROOT_DIR)
            if not resolved_cfg_path or not os.path.isfile(resolved_cfg_path):
                print(f"[{i}/{total}] Skipping (missing resolved_config): {run_name}")
                row["status"] = "missing_config"
            elif row.get("status") == "done":
                print(f"[{i}/{total}] Already done: {run_name}")
            else:
                todo.append((i, row))

        save_yaml(manifest_yaml_path, manifest)
        write_manifest_csv(csv_path, runs)

        last_start = [0.0]

        def _worker(idx: int, row: Dict):
            run_name = row.get("run_name", "<unnamed>")
            resolved_cfg_path = resolve_repo_path(row["resolved_config"], ROOT_DIR)
            with startup_lock:
                wait = (last_start[0] + stagger_seconds) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                last_start[0] = time.monotonic()
                print(f"[{idx}/{total}] Starting: {run_name}", flush=True)
            res = run_single_resolved(resolved_cfg_path)
            with manifest_lock:
                row["status"] = res["state"]
                row["returncode"] = res["returncode"]
                save_yaml(manifest_yaml_path, manifest)
                write_manifest_csv(csv_path, runs)
                print(
                    f"[{idx}/{total}] Finished: {run_name} -> {res['state']} (rc={res['returncode']})",
                    flush=True,
                )
            return idx, row, res

        failed_rows = []
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(_worker, idx, row) for idx, row in todo]
            for fut in as_completed(futs):
                idx, row, res = fut.result()
                if res["returncode"] != 0:
                    failed_rows.append((idx, row))

        # Sequential fallback retry for any run that failed under concurrency
        for idx, row in failed_rows:
            run_name = row.get("run_name", "<unnamed>")
            print(f"[{idx}/{total}] Retrying sequentially: {run_name}", flush=True)
            res = run_single_resolved(resolve_repo_path(row["resolved_config"], ROOT_DIR))
            row["status"] = res["state"]
            row["returncode"] = res["returncode"]
            save_yaml(manifest_yaml_path, manifest)
            write_manifest_csv(csv_path, runs)

    save_yaml(manifest_yaml_path, manifest)
    write_manifest_csv(csv_path, runs)
    print("All simulations processed from manifest.")


def main():
    parser = argparse.ArgumentParser(description="Run all simulations in a sweep manifest.")
    parser.add_argument("manifest", help="Path to sweeps/<sweep_id>/manifest.yaml")
    parser.add_argument("--jobs", "-j", type=int, default=1, help="Number of concurrent ROMS runs (default: 1)")
    parser.add_argument("--stagger", type=float, default=2.0, help="Startup stagger in seconds when --jobs > 1")
    args = parser.parse_args()
    run_from_manifest(args.manifest, jobs=args.jobs, stagger_seconds=args.stagger)


if __name__ == "__main__":
    main()