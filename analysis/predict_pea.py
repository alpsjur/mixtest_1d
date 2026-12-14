#!/usr/bin/env python3
"""Empirical predictive model for potential energy anomaly:
    phi(t) ~= phi(0) * S(t / (tau_mix * A(c4))),     tau_mix = phi(0) / P_str.

Usage:
    python analysis/predict_pea.py --fit [--save]
    python analysis/predict_pea.py --validate [--save]
"""
import argparse
import os
import sys
from collections import defaultdict
import numpy as np
from scipy.optimize import curve_fit

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import load_yaml, resolve_repo_path
from utils.theory import analytic_mixing_timescale
from mixing_timescale import mixing_timescale, summarize_sweep, _get_cmap

# Fit to sweeps/c4_scaling under exact initial-PEA scaling t* = t * P_str / phi(0) (re-derive with --fit).
DEFAULT_A_C4_PARAMS = dict(a0=4.930539, a1=-0.005465, a2=0.525001, a3=2.223041, n=15.688375)
PHI_STAR_MIX_THRESHOLD = 0.01

ALL_SWEEP_MANIFESTS = [
    "sweeps/pilot_str_a/manifest.yaml",
    "sweeps/dimensional_scaling/manifest.yaml",
    "sweeps/c4_scaling/manifest.yaml",
    "sweeps/depth_c4_scaling/manifest.yaml",
    "sweeps/depth_controls/manifest.yaml",
    "sweeps/depth_res_check/manifest.yaml",
]


def A_c4_model(c4, a0, a1, a2, a3, n):
    """Empirical inverse mixing-efficiency function A(c4) = a0 + a1*c4 + a2*c4^2 + a3*c4^n."""
    return a0 + a1 * c4 + a2 * c4 ** 2 + a3 * c4 ** n


def shape_function(x):
    """Universal linear shape S(x) passing through (0, 1) and (1, PHI_STAR_MIX_THRESHOLD)."""
    x = np.asarray(x, dtype=float)
    return np.clip(1.0 - (1.0 - PHI_STAR_MIX_THRESHOLD) * x, 0.0, 1.0)


def fit_A_c4(manifest="sweeps/c4_scaling/manifest.yaml") -> dict:
    """Fit A(c4) to t*_mix(c4) averaged over H0/zt.

    Parameters: manifest (str).
    Returns: dict with fitted (a0, a1, a2, a3, n), rmse, rel_rmse, c4_vals, A_vals, A_std.
    """
    by_c4 = defaultdict(list)
    rows = summarize_sweep(os.path.join(ROOT_DIR, manifest), mix_threshold=PHI_STAR_MIX_THRESHOLD)
    for r in rows:
        by_c4[r["params"]["structure.c4"]].append(r["t_star_mix"])

    c4_vals = np.array(sorted(by_c4))
    A_vals = np.array([np.mean(by_c4[c4]) for c4 in c4_vals])
    A_std = np.array([np.std(by_c4[c4]) for c4 in c4_vals])

    popt, _ = curve_fit(A_c4_model, c4_vals, A_vals, p0=[4.9, 0.0, 0.5, 2.2, 15.0], maxfev=20000)
    rmse = float(np.sqrt(np.mean((A_c4_model(c4_vals, *popt) - A_vals) ** 2)))

    return {
        **dict(zip(("a0", "a1", "a2", "a3", "n"), (float(p) for p in popt))),
        "rmse": rmse, "rel_rmse": rmse / float(np.mean(A_vals)),
        "c4_vals": c4_vals, "A_vals": A_vals, "A_std": A_std,
    }


def _completed_runs(manifests):
    """Yield (run_name, mixing_timescale dict) for all completed runs across manifests."""
    for manifest in manifests:
        mpath = os.path.join(ROOT_DIR, manifest)
        if not os.path.isfile(mpath):
            continue
        for r in load_yaml(mpath).get("runs", []):
            resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
            if not os.path.isfile(resolved_config):
                continue
            try:
                yield r.get("run_name"), mixing_timescale(resolved_config)
            except Exception as e:
                print(f"Skipping {r.get('run_name')}: {e}")


def predict_phi(t_seconds, params: dict, phi0: float, A_c4_params: dict = None):
    """Predict phi(t) = phi0 * S(t / ((phi0 / P_str) * A(c4))).

    Parameters: t_seconds (array-like), params (dict), phi0 (float), A_c4_params (dict, optional).
    Returns: predicted phi(t) ndarray [J m-2].
    """
    A_c4_params = A_c4_params or DEFAULT_A_C4_PARAMS
    theory = analytic_mixing_timescale(params)
    tau_mix = phi0 / theory["Pstr"]
    A = A_c4_model(float(params["structure"]["c4"]), **A_c4_params)
    x = np.asarray(t_seconds, dtype=float) / (tau_mix * A)
    return phi0 * shape_function(x)


def plot_universal_collapse(manifests=ALL_SWEEP_MANIFESTS, A_c4_params: dict = None,
                            ax=None, legend_max_runs: int = 12, x_max: float = 1.3):
    """Plot phi*(t*/A(c4)) across all completed runs overlaid with S(x)."""
    import matplotlib.pyplot as plt
    cmap = _get_cmap()
    A_c4_params = A_c4_params or DEFAULT_A_C4_PARAMS

    rows = []
    for run_name, res in _completed_runs(manifests):
        c4 = float(res["params"]["structure"]["c4"])
        A = A_c4_model(c4, **A_c4_params)
        rows.append({"run_name": run_name, "x": res["t_star"] / A, "phi_star": res["phi_star"], "c4": c4})
    rows.sort(key=lambda row: row["c4"])

    c4s = [row["c4"] for row in rows]
    norm = plt.Normalize(vmin=min(c4s), vmax=max(c4s)) if max(c4s) > min(c4s) else None

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    for i, row in enumerate(rows):
        color = cmap(norm(row["c4"])) if norm else cmap(i / max(len(rows) - 1, 1))
        ax.plot(row["x"], row["phi_star"], color=color, lw=0.8, alpha=0.5, label=row["run_name"])

    x_fit = np.linspace(0.0, x_max, 200)
    slope = 1.0 - PHI_STAR_MIX_THRESHOLD
    ax.plot(x_fit, shape_function(x_fit), color="k", lw=2.5,
            label=f"$S(x) = \\mathrm{{clip}}(1-{slope:.2f}x, 0, 1)$")
    ax.axvline(1.0, color="k", ls="--", lw=1)
    ax.axhline(0.0, color="k", ls=":", lw=1)
    ax.set(xlim=(0.0, x_max), xlabel=r"$t^* / A(c_4)$", ylabel=r"$\phi(t)/\phi(0)$")
    ax.grid(True, alpha=0.3)
    ax.annotate(f"{len(rows)} runs", xy=(0.95, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=8)
    if len(rows) <= legend_max_runs:
        ax.legend(fontsize=7, loc="best")
    elif norm is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        ax.figure.colorbar(sm, ax=ax, pad=0.02).set_label(r"$c_4$")
    return ax


def validate_predict_phi(manifests=ALL_SWEEP_MANIFESTS, A_c4_params=None) -> list:
    """Compare predict_phi(t) against actual phi(t) for every completed run.

    Parameters: manifests (list of str), A_c4_params (dict, optional).
    Returns: list of dicts with run_name, params, rmse_rel, r2.
    """
    rows = []
    for run_name, res in _completed_runs(manifests):
        phi_actual = res["phi"]
        phi0 = phi_actual[0]
        phi_pred = predict_phi(res["days"] * 86400.0, res["params"], phi0=phi0, A_c4_params=A_c4_params)

        rmse = float(np.sqrt(np.mean(((phi_pred - phi_actual) / phi0) ** 2)))
        ss_res = np.sum((phi_actual - phi_pred) ** 2)
        ss_tot = np.sum((phi_actual - np.mean(phi_actual)) ** 2)
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
        rows.append({"run_name": run_name, "params": res["params"], "rmse_rel": rmse, "r2": r2})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true", help="Refit A(c4) from sweeps/c4_scaling")
    parser.add_argument("--validate", action="store_true", help="Validate predict_phi() against all completed runs")
    parser.add_argument("--save", action="store_true", help="Save figures to figures/")
    args = parser.parse_args()

    if args.fit:
        print("=== Fitting A(c4) (sweeps/c4_scaling) ===")
        A_fit = fit_A_c4()
        print(f"a0={A_fit['a0']:.6f} a1={A_fit['a1']:.6f} a2={A_fit['a2']:.6f} "
              f"a3={A_fit['a3']:.6f} n={A_fit['n']:.6f}")
        print(f"RMSE={A_fit['rmse']:.5f}  relative RMSE={A_fit['rel_rmse']*100:.3f}%")
        fit_params = {k: A_fit[k] for k in ("a0", "a1", "a2", "a3", "n")}
        for c4, a, s in zip(A_fit["c4_vals"], A_fit["A_vals"], A_fit["A_std"]):
            print(f"  c4={c4:.3f}  A_data={a:.4f}  std={s:.4f}  A_model={A_c4_model(c4, **fit_params):.4f}")

        if args.save:
            import matplotlib.pyplot as plt
            plot_universal_collapse()
            os.makedirs(os.path.join(ROOT_DIR, "figures"), exist_ok=True)
            fname = os.path.join(ROOT_DIR, "figures", "mixing_timescale_collapse_all_A_c4_scaled.png")
            plt.savefig(fname, dpi=150)
            print(f"Saved universal collapse figure to {fname}")
        return

    if args.validate:
        rows = validate_predict_phi()
        rmses = np.array([r["rmse_rel"] for r in rows])
        r2s = np.array([r["r2"] for r in rows])
        print(f"n_runs validated: {len(rows)}")
        print(f"RMSE (relative to phi(0)): mean={rmses.mean():.4f} median={np.median(rmses):.4f} max={rmses.max():.4f}")
        print(f"R^2: mean={r2s.mean():.4f} median={np.median(r2s):.4f} min={r2s.min():.4f}")
        print("\nWorst 5 runs by relative RMSE:")
        for r in sorted(rows, key=lambda r: -r["rmse_rel"])[:5]:
            p = r["params"]
            print(f"  {r['run_name']}: rmse={r['rmse_rel']:.4f} r2={r['r2']:.4f} "
                  f"(H0={p['grid']['H0']}, zt={p['initial']['temp_zt']}, c4={p['structure']['c4']}, "
                  f"dT={p['initial']['temp_dT']}, U0={p['bodyforce']['U0']})")

        if args.save:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.hist(rmses, bins=30)
            ax.set(xlabel="Relative RMSE of predict_phi(t) vs actual phi(t)", ylabel="Number of runs",
                   title=f"predict_phi validation across {len(rows)} runs")
            os.makedirs(os.path.join(ROOT_DIR, "figures"), exist_ok=True)
            fname = os.path.join(ROOT_DIR, "figures", "predict_pea_validation_rmse_hist.png")
            plt.savefig(fname, dpi=150)
            print(f"\nSaved validation histogram to {fname}")
        return

    parser.error("Provide --fit and/or --validate")


if __name__ == "__main__":
    main()
