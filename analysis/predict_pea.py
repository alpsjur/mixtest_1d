#!/usr/bin/env python3
# analysis/predict_pea.py
"""
Predictive model for the potential energy anomaly PEA(t) = phi(t), given
STRUCTURE_MIXING/GLS parameters:

    phi(t) ~= phi(0) * S( t / (tau_mix_theory_pycnocline * A(c4)) )

  - tau_mix_theory_pycnocline: the analytic power-balance time scale
    (Carpenter et al. 2016; utils.theory.analytic_mixing_timescale), using
    the pycnocline length scale L = sqrt(z_t*(H0-z_t)) instead of the raw
    H0 (see notes/mixing_timescale_analysis.md, sections 4/6).
  - A(c4): an empirical closure-efficiency correction, fit to
    sweeps/c4_scaling (22 runs). A(c4) = a0 + a1*c4 + a2*c4^2 + a3*c4^n --
    a smooth quadratic base plus a steep power-law term that only matters
    as c4 -> GLS.C1 (see fit_A_c4).
  - S(x): a universal shape function for phi_star(x), x = t_star/A(c4),
    found to collapse all 152 completed runs in sweeps/{pilot_str_a,
    dimensional_scaling, c4_scaling} to ~1-2%. Kept deliberately simple --
    the point of this dimensional analysis is to find simple relations --
    as a straight line with no free parameters, S(x) = clip(1 - s*x, 0, 1)
    with slope s = 1 - PHI_STAR_MIX_THRESHOLD: this passes through (0, 1)
    and (1, PHI_STAR_MIX_THRESHOLD), matching how A(c4) itself is fit (to
    t_star_mix, the x where phi_star first drops below
    PHI_STAR_MIX_THRESHOLD, not exactly 0 -- see
    mixing_timescale.mixing_timescale), and reaches 0 just past x=1.

Usage:
    # Refit A(c4) from sweeps/c4_scaling and print the parameters:
    python analysis/predict_pea.py --fit

    # Validate predict_phi() against every completed run across all 3
    # sweeps (reports per-run and overall RMSE/R^2, saves a histogram):
    python analysis/predict_pea.py --validate
"""
import os
import sys

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import numpy as np
from scipy.optimize import curve_fit

from utils.io import load_yaml, resolve_repo_path
from utils.theory import analytic_mixing_timescale
from utils.constants import G
from mixing_timescale import mixing_timescale, summarize_sweep, pycnocline_length_scale

# Fitted default (from sweeps/c4_scaling -- see notes/mixing_timescale_analysis.md
# section 6). Re-derive with --fit.
DEFAULT_A_C4_PARAMS = dict(a0=2.372115, a1=-0.001559, a2=0.252261, a3=1.069077, n=15.702152)

# phi_star level that defines "mixing complete" (t_star_mix, and hence
# A(c4)) -- see mixing_timescale.mixing_timescale.
PHI_STAR_MIX_THRESHOLD = 0.01

ALL_SWEEP_MANIFESTS = [
    "sweeps/pilot_str_a/manifest.yaml",
    "sweeps/dimensional_scaling/manifest.yaml",
    "sweeps/c4_scaling/manifest.yaml",
]


def A_c4_model(c4, a0, a1, a2, a3, n):
    """Blended quadratic + steep-power-law correction model for A(c4)."""
    return a0 + a1 * c4 + a2 * c4 ** 2 + a3 * c4 ** n


def shape_function(x):
    """Universal linear shape S(x): 1 at x=0, PHI_STAR_MIX_THRESHOLD at x=1."""
    x = np.asarray(x, dtype=float)
    return np.clip(1.0 - (1.0 - PHI_STAR_MIX_THRESHOLD) * x, 0.0, 1.0)


def fit_A_c4(manifest="sweeps/c4_scaling/manifest.yaml", length_scale: str = "pycnocline") -> dict:
    """
    Fit A(c4) = a0 + a1*c4 + a2*c4^2 + a3*c4^n to t_star_mix(c4), averaged
    over grid.H0/initial.temp_zt (a negligible residual dependence once
    t_star_mix uses the pycnocline length scale -- see
    notes/mixing_timescale_analysis.md sections 4/6).

    Returns dict of fitted parameters plus the raw (c4, mean t_star_mix,
    std) data used, for diagnostics/plotting.
    """
    from collections import defaultdict
    by_c4 = defaultdict(list)
    rows = summarize_sweep(os.path.join(ROOT_DIR, manifest), length_scale=length_scale,
                            mix_threshold=PHI_STAR_MIX_THRESHOLD)
    for r in rows:
        by_c4[r["params"]["structure.c4"]].append(r["t_star_mix"])

    c4_vals = np.array(sorted(by_c4.keys()))
    A_vals = np.array([np.mean(by_c4[c4]) for c4 in c4_vals])
    A_std = np.array([np.std(by_c4[c4]) for c4 in c4_vals])

    popt, _ = curve_fit(A_c4_model, c4_vals, A_vals, p0=[2.1, 0.2, 0.3, 1.0, 8.0], maxfev=20000)
    rmse = float(np.sqrt(np.mean((A_c4_model(c4_vals, *popt) - A_vals) ** 2)))

    return {
        **dict(zip(("a0", "a1", "a2", "a3", "n"), (float(p) for p in popt))),
        "rmse": rmse, "rel_rmse": rmse / float(np.mean(A_vals)),
        "c4_vals": c4_vals, "A_vals": A_vals, "A_std": A_std,
    }


def _completed_runs(manifests, length_scale="pycnocline"):
    """Yield (run_name, mixing_timescale() result dict) for every completed run."""
    for manifest in manifests:
        m = load_yaml(os.path.join(ROOT_DIR, manifest))
        for r in m.get("runs", []):
            resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
            if not os.path.isfile(resolved_config):
                continue
            try:
                yield r.get("run_name"), mixing_timescale(resolved_config, length_scale=length_scale)
            except Exception as e:
                print(f"Skipping {r.get('run_name')}: {e}")


def predict_phi(t_seconds, params: dict, phi0: float, A_c4_params: dict = None):
    """
    Predict phi(t) = phi(0) * S(t / (tau_mix_theory_pycnocline * A(c4)))
    for a run's resolved config `params` and time axis `t_seconds`
    (seconds since run start). `phi0` (phi at t=0) must be supplied --
    e.g. from the run's own diagnosed utils.diagnostics.compute_phi()[0][0].
    """
    A_c4_params = A_c4_params or DEFAULT_A_C4_PARAMS
    theory = analytic_mixing_timescale(params)
    L = pycnocline_length_scale(params)
    tau_mix_theory_pyc = G * theory["delta_rho"] * L ** 2 / theory["Pstr"]
    A = A_c4_model(float(params["structure"]["c4"]), **A_c4_params)
    x = np.asarray(t_seconds, dtype=float) / (tau_mix_theory_pyc * A)
    return phi0 * shape_function(x)


def plot_universal_collapse(manifests=ALL_SWEEP_MANIFESTS, A_c4_params: dict = None,
                             ax=None, legend_max_runs: int = 12, x_max: float = 1.3):
    """
    Plot phi_star(x) for every completed run in `manifests` (default: all 3
    sweeps, 152 runs), x = t_star / A(c4), overlaid with the fixed linear
    shape function S(x). Lines are colored by structure.c4 (colorbar);
    the per-run legend is dropped beyond `legend_max_runs` runs.
    """
    import matplotlib.pyplot as plt
    try:
        from cmcrameri import cm as cmc
        cmap = cmc.batlow
    except ModuleNotFoundError:
        cmap = plt.get_cmap("viridis")

    A_c4_params = A_c4_params or DEFAULT_A_C4_PARAMS

    rows = []
    for run_name, result in _completed_runs(manifests):
        c4 = float(result["params"]["structure"]["c4"])
        A = A_c4_model(c4, **A_c4_params)
        rows.append({"run_name": run_name, "x": result["t_star"] / A,
                     "phi_star": result["phi_star"], "c4": c4})
    rows.sort(key=lambda row: row["c4"])

    valid_c4 = [row["c4"] for row in rows]
    norm = plt.Normalize(vmin=min(valid_c4), vmax=max(valid_c4)) if max(valid_c4) > min(valid_c4) else None

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    for i, row in enumerate(rows):
        color = cmap(norm(row["c4"])) if norm is not None else cmap(i / max(len(rows) - 1, 1))
        ax.plot(row["x"], row["phi_star"], color=color, lw=0.8, alpha=0.6, label=row["run_name"])

    x_fit = np.linspace(0.0, x_max, 200)
    slope = 1.0 - PHI_STAR_MIX_THRESHOLD
    ax.plot(x_fit, shape_function(x_fit), color="k", lw=2.5,
            label=f"$S(x) = \\mathrm{{clip}}(1-{slope:.2f}x, 0, 1)$")

    ax.axvline(1.0, color="k", linestyle="--", linewidth=1)
    ax.axhline(0.0, color="k", linestyle=":", linewidth=1)
    ax.set_xlim(0.0, x_max)
    ax.set_xlabel(r"$t^* / A(c_4)$")
    ax.set_ylabel(r"$\phi(t)/\phi(0)$")
    ax.grid(True, alpha=0.3)
    ax.annotate(f"{len(rows)} runs", xy=(0.95, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=8)
    if len(rows) <= legend_max_runs:
        ax.legend(fontsize=7, loc="best")
    return ax


def validate_predict_phi(manifests=ALL_SWEEP_MANIFESTS, A_c4_params=None) -> list:
    """
    For every completed run in `manifests`, compare predict_phi(t) (using
    the run's own diagnosed phi(0)) against the actual phi(t) time series.
    Returns a list of per-run dicts: run_name, params, rmse_rel (relative
    to phi(0)), r2.
    """
    rows = []
    for run_name, result in _completed_runs(manifests):
        phi_actual = result["phi"]
        phi0 = phi_actual[0]
        t_seconds = result["days"] * 86400.0
        phi_pred = predict_phi(t_seconds, result["params"], phi0=phi0, A_c4_params=A_c4_params)

        rmse = float(np.sqrt(np.mean(((phi_pred - phi_actual) / phi0) ** 2)))
        ss_res = np.sum((phi_actual - phi_pred) ** 2)
        ss_tot = np.sum((phi_actual - np.mean(phi_actual)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

        rows.append({"run_name": run_name, "params": result["params"], "rmse_rel": rmse, "r2": r2})
    return rows


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true", help="Refit A(c4) from sweeps/c4_scaling and print parameters")
    parser.add_argument("--validate", action="store_true", help="Validate predict_phi() against all completed runs")
    parser.add_argument("--save", action="store_true", help="Save figures to figures/")
    args = parser.parse_args()

    if args.fit:
        print("=== Fitting A(c4) (sweeps/c4_scaling) ===")
        A_fit = fit_A_c4()
        print(f"a0={A_fit['a0']:.6f} a1={A_fit['a1']:.6f} a2={A_fit['a2']:.6f} "
              f"a3={A_fit['a3']:.6f} n={A_fit['n']:.6f}")
        print(f"RMSE={A_fit['rmse']:.5f}  relative RMSE={A_fit['rel_rmse']*100:.3f}%")
        for c4, a, s in zip(A_fit["c4_vals"], A_fit["A_vals"], A_fit["A_std"]):
            params = {k: A_fit[k] for k in ("a0", "a1", "a2", "a3", "n")}
            print(f"  c4={c4:.3f}  A_data={a:.4f}  std={s:.4f}  A_model={A_c4_model(c4, **params):.4f}")

        if args.save:
            import matplotlib.pyplot as plt
            plot_universal_collapse()
            os.makedirs(os.path.join(ROOT_DIR, "figures"), exist_ok=True)
            fname = os.path.join(ROOT_DIR, "figures", "mixing_timescale_collapse_all_A_c4_scaled.png")
            plt.savefig(fname)
            print(f"Saved universal collapse figure to {fname}")
        return

    if args.validate:
        rows = validate_predict_phi()
        rmses = np.array([r["rmse_rel"] for r in rows])
        r2s = np.array([r["r2"] for r in rows])
        print(f"n_runs validated: {len(rows)}")
        print(f"RMSE (relative to phi(0)): mean={rmses.mean():.4f} median={np.median(rmses):.4f} "
              f"max={rmses.max():.4f}")
        print(f"R^2: mean={r2s.mean():.4f} median={np.median(r2s):.4f} min={r2s.min():.4f}")
        print("\nWorst 5 runs by relative RMSE:")
        for r in sorted(rows, key=lambda r: -r["rmse_rel"])[:5]:
            print(f"  {r['run_name']}: rmse={r['rmse_rel']:.4f} r2={r['r2']:.4f} params={r['params']}")

        if args.save:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.hist(rmses, bins=30)
            ax.set_xlabel("Relative RMSE of predict_phi(t) vs actual phi(t)")
            ax.set_ylabel("Number of runs")
            ax.set_title(f"predict_phi validation across {len(rows)} runs")
            os.makedirs(os.path.join(ROOT_DIR, "figures"), exist_ok=True)
            fname = os.path.join(ROOT_DIR, "figures", "predict_pea_validation_rmse_hist.png")
            plt.savefig(fname)
            print(f"\nSaved validation histogram to {fname}")
        return

    parser.error("Provide --fit and/or --validate")


if __name__ == "__main__":
    main()
