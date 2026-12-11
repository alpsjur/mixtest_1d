#!/usr/bin/env python3
"""Execute all ROMS simulations in a sweep manifest, updating manifest YAML/CSV after each run.

Usage: python tools/run_sweep.py sweeps/<sweep_id>/manifest.yaml [--jobs N]
"""
import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import load_yaml, save_yaml, resolve_repo_path
from run_experiment import run_single_resolved
from prep_sweep import write_manifest_csv


def run_from_manifest(manifest_yaml_path: str, jobs: int = 1, stagger_seconds: float = 2.0) -> None:
    """Run all unfinished simulations in a sweep manifest (sequentially or with a thread pool).

    Parameters: manifest_yaml_path (str), jobs (int), stagger_seconds (float, startup delay when jobs > 1).
    """
    manifest = load_yaml(manifest_yaml_path)
    runs = manifest.get("runs", [])
    sweep_dir = os.path.dirname(os.path.abspath(manifest_yaml_path))
    csv_path = os.path.join(sweep_dir, "manifest.csv")
    total = len(runs)
    print(f"Running sweep from {os.path.basename(sweep_dir)} (jobs={jobs})")

    def save_manifests():
        save_yaml(manifest_yaml_path, manifest)
        write_manifest_csv(csv_path, runs)

    # Filter runs into pending work; mark missing configs immediately.
    todo = []
    for i, row in enumerate(runs, start=1):
        run_name = row.get("run_name", "<unnamed>")
        cfg_path = resolve_repo_path(row["resolved_config"], ROOT_DIR) if row.get("resolved_config") else None
        if not cfg_path or not os.path.isfile(cfg_path):
            print(f"[{i}/{total}] Skipping (missing resolved_config): {run_name}")
            row["status"] = "missing_config"
        elif row.get("status") == "done":
            print(f"[{i}/{total}] Already done: {run_name}")
        else:
            todo.append((i, row, cfg_path))
    save_manifests()

    if jobs <= 1:
        for i, row, cfg_path in todo:
            print(f"[{i}/{total}] Running: {row.get('run_name', '<unnamed>')}")
            res = run_single_resolved(cfg_path)
            row["status"], row["returncode"] = res["state"], res["returncode"]
            save_manifests()
    else:
        startup_lock = threading.Lock()
        manifest_lock = threading.Lock()
        last_start = [0.0]

        def worker(idx, row, cfg_path):
            run_name = row.get("run_name", "<unnamed>")
            # Stagger launches so concurrent romsS processes don't collide opening varinfo.yaml.
            with startup_lock:
                wait = (last_start[0] + stagger_seconds) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                last_start[0] = time.monotonic()
                print(f"[{idx}/{total}] Starting: {run_name}", flush=True)

            res = run_single_resolved(cfg_path)
            with manifest_lock:
                row["status"], row["returncode"] = res["state"], res["returncode"]
                save_manifests()
                print(f"[{idx}/{total}] Finished: {run_name} -> {res['state']} (rc={res['returncode']})", flush=True)
            return idx, row, cfg_path, res

        failed = []
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(worker, i, row, cfg_path) for i, row, cfg_path in todo]
            for fut in as_completed(futs):
                idx, row, cfg_path, res = fut.result()
                if res["returncode"] != 0:
                    failed.append((idx, row, cfg_path))

        # Retry any concurrent failures sequentially.
        for idx, row, cfg_path in failed:
            print(f"[{idx}/{total}] Retrying sequentially: {row.get('run_name', '<unnamed>')}", flush=True)
            res = run_single_resolved(cfg_path)
            row["status"], row["returncode"] = res["state"], res["returncode"]
            save_manifests()

    print("All simulations processed from manifest.")


def main():
    parser = argparse.ArgumentParser(description="Run all simulations in a sweep manifest.")
    parser.add_argument("manifest", help="Path to sweeps/<sweep_id>/manifest.yaml")
    parser.add_argument("--jobs", "-j", type=int, default=1, help="Concurrent ROMS runs (default: 1)")
    parser.add_argument("--stagger", type=float, default=2.0, help="Startup stagger [s] when --jobs > 1")
    args = parser.parse_args()
    run_from_manifest(args.manifest, jobs=args.jobs, stagger_seconds=args.stagger)


if __name__ == "__main__":
    main()
