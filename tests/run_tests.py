#!/usr/bin/env python3
"""Auto-discover and run analytical validation tests in tests/test_*.py.

By default analyzes existing runs (auto-running ROMS if outputs are missing);
pass --run-model to always re-prepare and re-run ROMS first.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import yaml

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
TOOLS_DIR = ROOT / "tools"
CONFIGS_DIR = ROOT / "configs"
VARIANTS_DIR = CONFIGS_DIR / "variants"
RUNS_DIR = ROOT / "runs"

PREP_SCRIPT = TOOLS_DIR / "prep_experiment.py"
RUN_SCRIPT = TOOLS_DIR / "run_experiment.py"
BASELINE_YAML = CONFIGS_DIR / "baseline.yaml"


def run_cmd(cmd, env=None):
    """Run a command from repo root and return (returncode, combined_output)."""
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout


def his_path_from_config(resolved_cfg: Path) -> Path:
    """Return the expected history NetCDF path from a resolved_config.yaml."""
    with open(resolved_cfg, "r") as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(cfg["io"]["output_dir"])
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    return out_dir / cfg["files"]["his"]


def ensure_outputs(test_name: str, force_model: bool = False, verbose: bool = False):
    """Prepare and run ROMS for test_name if outputs are missing or force_model is True.

    Parameters: test_name (str), force_model (bool), verbose (bool).
    Returns: (ran: bool, ok: bool, log: str).
    """
    resolved_cfg = RUNS_DIR / test_name / "resolved_config.yaml"
    if not force_model and resolved_cfg.exists() and his_path_from_config(resolved_cfg).exists():
        return False, True, ""

    logs = []
    cmds = [
        ("Prep", [sys.executable, str(PREP_SCRIPT), str(BASELINE_YAML), str(VARIANTS_DIR / f"{test_name}.yaml")]),
        ("Run", [sys.executable, str(RUN_SCRIPT), str(resolved_cfg)]),
    ]
    for label, cmd in cmds:
        if verbose:
            logs.append(f"[{test_name}] {label}: {' '.join(cmd)}")
        rc, out = run_cmd(cmd)
        logs.append(out)
        if rc != 0:
            return True, False, "\n".join(logs)

    his_path = his_path_from_config(resolved_cfg)
    if not his_path.exists():
        logs.append(f"[{test_name}] History file not found after run: {his_path}")
        return True, False, "\n".join(logs)
    return True, True, "\n".join(logs)


def run_test_script(test_name: str):
    """Execute tests/<test_name>.py as a subprocess and return (rc, elapsed_s, output)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.time()
    rc, out = run_cmd([sys.executable, str(TESTS_DIR / f"{test_name}.py")], env=env)
    return rc, time.time() - t0, out


def main():
    RUNS_DIR.mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", action="store_true", help="Always prep and run ROMS before testing.")
    parser.add_argument("--tests", nargs="*", help="Subset of test names (without .py). Default: all test_*.py.")
    parser.add_argument("--verbose", action="store_true", help="Show prep/run command lines and logs.")
    args = parser.parse_args()

    all_tests = sorted(p.stem for p in TESTS_DIR.glob("test_*.py"))
    if args.tests:
        selected = [t for t in args.tests if (TESTS_DIR / f"{t}.py").exists()]
        missing = sorted(set(args.tests) - set(selected))
        if missing:
            print("Warning: tests not found:", ", ".join(missing))
    else:
        selected = all_tests

    print(f"Project root: {ROOT}")
    print("Selected tests:", ", ".join(selected))

    any_fail = False
    results = []
    for test in selected:
        print(f"\n=== {test} ===")
        ran, ok, model_log = ensure_outputs(test, force_model=args.run_model, verbose=args.verbose)
        if args.verbose and model_log:
            print(model_log)
        if not ok:
            print(f"[{test}] Model step FAILED.")
            results.append((test, "MODEL FAILED", 0.0))
            any_fail = True
            continue
        print(f"[{test}] {'Model step completed.' if ran else 'Using existing outputs.'}")

        rc, elapsed, out = run_test_script(test)
        print(out.strip())
        status = "PASS" if rc == 0 else "FAIL"
        print(f"[{test}] {status if rc == 0 else f'FAIL (rc={rc})'} in {elapsed:.1f}s")
        any_fail = any_fail or (rc != 0)
        results.append((test, status, elapsed))

    print("\n=== Summary ===")
    for test, status, elapsed in results:
        suffix = "" if status == "MODEL FAILED" else f" ({elapsed:.1f}s)"
        print(f"- {test}: {status}{suffix}")
    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
