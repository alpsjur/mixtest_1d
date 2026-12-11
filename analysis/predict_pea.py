#!/usr/bin/env python3
# analysis/predict_pea.py
"""
Predictive function for the potential energy anomaly PEA(t) = phi(t), given
STRUCTURE_MIXING/GLS parameters, combining:

  1. tau_mix_theory: the pure power-balance analytic time scale (Carpenter
     et al. 2016), computed BEFORE any run from utils.theory.analytic_mixing_timescale,
     using the pycnocline length scale L = sqrt(z_t*(H0-z_t)) (found in
     notes/mixing_timescale_analysis.md sections 4.5/4.6 to collapse the
     H0/z_t geometry dependence far better than the raw water-column depth
     H0 used in Carpenter et al.'s original formula).
  2. A(c4): an empirical closure-efficiency correction factor, fit to the
     sweeps/c4_scaling sweep (22 runs: 11 c4 values in [0.10, 1.00], most
     densely sampled near c4 -> GLS.C1, x 2 (H0, z_t) pairs).
     A(c4) is well described by a smooth quadratic base plus a steeply
     rising term that only matters as c4 -> GLS.C1:

         A(c4) = a0 + a1*c4 + a2*c4^2 + a3*c4^n

     (no true singularity at c4 = C1 -- A(c4) stays finite there; it is
     simply a rapidly-but-smoothly accelerating function of c4). This
     single functional form fits smoothly across the whole valid range
     0 < c4 <= C1, so -- contrary to the original working hypothesis in
     notes/mixing_timescale_analysis.md section 6 -- *no* separate
     "low-c4"/"near-c1" piecewise functions are needed; one continuous fit
     suffices given fine enough sampling near c4 = C1.
  3. S(x): a universal dimensionless shape function for phi_star(t_star),
     evaluated as a function of x = t_star / A(c4) (c4-corrected
     dimensionless time): phi_star collapses onto a single curve to
     ~1-2% (the per-run scatter at fixed x) across all 152 completed runs
     in sweeps/{pilot_str_a, dimensional_scaling, c4_scaling}
     (ALL_SWEEP_MANIFESTS, 3 sweeps). Rather than fitting a flexible
     curve to this shape, S(x) is kept deliberately simple -- the whole
     point of this dimensional analysis is to find simple relations, not
     to fit a complicated function -- and is taken to be a plain linear
     ramp with no free parameters:

         S(x) = clip(1 - (1 - PHI_STAR_MIX_THRESHOLD)*x, 0, 1),   x >= 0

     i.e. S(x) = clip(1 - 0.95*x, 0, 1): exactly 1 at x=0 and
     PHI_STAR_MIX_THRESHOLD (0.05, NOT 0) at x=1, continuing at the same
     slope to 0 just past x=1 where it is clipped. The x=1 -> 0.05
     endpoint (rather than x=1 -> 0) is required for consistency with how
     A(c4) itself is fit: A(c4) is fit to t_star_mix, defined as the x
     where phi_star first drops below PHI_STAR_MIX_THRESHOLD = 0.05 (see
     mixing_timescale.mixing_timescale), not where it reaches exactly 0.

Putting these together:

    phi(t) ~= phi(0) * S( t / (tau_mix_theory_pycnocline * A(c4)) )

Usage:
    # Refit A(c4) and check the fixed linear S(x) model, print parameters:
    python analysis/predict_pea.py --fit

    # Validate predict_phi() against every completed run across all 3 sweeps
    # (reports per-run and overall RMSE/R^2, saves a comparison figure):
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
from mixing_timescale import (
    mixing_timescale,
    summarize_sweep,
    pycnocline_length_scale,
)

# ---------------------------------------------------------------------------
# Fitted defaults (from the 152-run sweep set: pilot_str_a,
# dimensional_scaling, c4_scaling -- see notes/mixing_timescale_analysis.md).
# Re-derive with --fit.
# ---------------------------------------------------------------------------
DEFAULT_A_C4_PARAMS = dict(a0=2.372115, a1=-0.001559, a2=0.252261, a3=1.069077, n=15.702152)

C4_SWEEP_MANIFESTS = [
    "sweeps/c4_scaling/manifest.yaml",
]
ALL_SWEEP_MANIFESTS = [
    "sweeps/pilot_str_a/manifest.yaml",
    "sweeps/dimensional_scaling/manifest.yaml",
    "sweeps/c4_scaling/manifest.yaml",
]


def A_c4_model(c4, a0, a1, a2, a3, n):
    """Blended quadratic + steep-power-law correction model for A(c4)."""
    return a0 + a1 * c4 + a2 * c4 ** 2 + a3 * c4 ** n


# Threshold used to define t_star_mix (and hence A(c4)) in
# mixing_timescale.mixing_timescale(): phi_star drops below this value at
# x = t_star/A(c4) = 1 by construction, NOT phi_star = 0. The simplest
# linear shape consistent with that definition therefore has slope
# (1 - PHI_STAR_MIX_THRESHOLD) per unit x, reaching exactly 0 slightly
# past x = 1. A tighter threshold (0.01, vs. mixing_timescale()'s own
# default of 0.05) is used here so A(c4)/S(x) describe mixing being
# "complete" much closer to phi_star = 0.
PHI_STAR_MIX_THRESHOLD = 0.01


def shape_function(x):
    """
    Universal normalized phi_star(x) shape, x = t_star / A(c4): a simple
    linear ramp with no free parameters, from 1 at x=0 to
    PHI_STAR_MIX_THRESHOLD (0.05) at x=1 -- consistent with A(c4) being fit
    to t_star_mix, the x where phi_star first drops below that threshold
    (see mixing_timescale.mixing_timescale) -- and continuing at the same
    slope to 0 just past x=1, where it is clipped. This is deliberately
    the simplest possible shape -- the point of the dimensional analysis is
    to find a simple relation, not to fit a complicated curve; all of the
    geometry/c4 dependence is already absorbed into the A(c4)
    normalization of x.
    """
    x = np.asarray(x, dtype=float)
    slope = 1.0 - PHI_STAR_MIX_THRESHOLD
    return np.clip(1.0 - slope * x, 0.0, 1.0)


def fit_A_c4(manifests=C4_SWEEP_MANIFESTS, length_scale: str = "pycnocline") -> dict:
    """
    Fit A(c4) = a0 + a1*c4 + a2*c4^2 + a3*c4^n to t_star_mix(c4), averaged
    over grid.H0/initial.temp_zt (found to be a negligible residual
    dependence once t_star_mix is computed with the pycnocline length
    scale -- see notes/mixing_timescale_analysis.md sections 4.5/4.6/4.9).

    Returns dict of fitted parameters (a0, a1, a2, a3, n) plus the raw
    (c4, mean t_star_mix, std) data used, for diagnostics/plotting.
    """
    from collections import defaultdict
    by_c4 = defaultdict(list)
    for manifest in manifests:
        path = os.path.join(ROOT_DIR, manifest)
        rows = summarize_sweep(path, length_scale=length_scale, mix_threshold=PHI_STAR_MIX_THRESHOLD)
        for r in rows:
            c4 = r["params"]["structure.c4"]
            by_c4[c4].append(r["t_star_mix"])

    c4_vals = np.array(sorted(by_c4.keys()))
    A_vals = np.array([np.mean(by_c4[c4]) for c4 in c4_vals])
    A_std = np.array([np.std(by_c4[c4]) for c4 in c4_vals])

    popt, _ = curve_fit(
        A_c4_model, c4_vals, A_vals,
        p0=[2.1, 0.2, 0.3, 1.0, 8.0], maxfev=20000,
    )
    pred = A_c4_model(c4_vals, *popt)
    rmse = float(np.sqrt(np.mean((pred - A_vals) ** 2)))

    return {
        "a0": float(popt[0]), "a1": float(popt[1]), "a2": float(popt[2]),
        "a3": float(popt[3]), "n": float(popt[4]),
        "rmse": rmse, "rel_rmse": rmse / float(np.mean(A_vals)),
        "c4_vals": c4_vals, "A_vals": A_vals, "A_std": A_std,
    }


def fit_shape_function(manifests=ALL_SWEEP_MANIFESTS, length_scale: str = "pycnocline",
                        n_bins: int = 40, x_max: float = 1.3,
                        A_c4_params: dict = None) -> dict:
    """
    Aggregate phi_star(x) across every completed run in the given sweeps,
    where x = t_star / A(c4) (A(c4) from fit_A_c4), bin-average, and report
    the goodness-of-fit of the fixed linear shape function
    S(x) = clip(1 - x, 0, 1) against the binned ensemble mean (no free
    parameters are fit here -- the linear model is intentionally simple).

    Returns dict with the fixed model's RMSE and the binned (x, mean, std)
    diagnostic arrays used for plotting / goodness-of-fit checks.
    """
    if A_c4_params is None:
        A_c4_params = DEFAULT_A_C4_PARAMS

    all_x, all_y = [], []
    n_used = 0
    for manifest in manifests:
        path = os.path.join(ROOT_DIR, manifest)
        m = load_yaml(path)
        for r in m.get("runs", []):
            resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
            if not os.path.isfile(resolved_config):
                continue
            try:
                result = mixing_timescale(resolved_config, length_scale=length_scale,
                                           mix_threshold=PHI_STAR_MIX_THRESHOLD)
            except Exception:
                continue
            c4 = float(result["params"]["structure"]["c4"])
            A = A_c4_model(c4, A_c4_params["a0"], A_c4_params["a1"], A_c4_params["a2"],
                            A_c4_params["a3"], A_c4_params["n"])
            x = result["t_star"] / A
            y = result["phi_star"]
            mask = x <= x_max
            all_x.append(x[mask])
            all_y.append(y[mask])
            n_used += 1

    x = np.concatenate(all_x)
    y = np.concatenate(all_y)

    bins = np.linspace(0, x_max, n_bins)
    idx = np.digitize(x, bins)
    centers, means, stds = [], [], []
    for i in range(1, len(bins)):
        sel = idx == i
        if sel.sum() > 5:
            centers.append(0.5 * (bins[i - 1] + bins[i]))
            means.append(y[sel].mean())
            stds.append(y[sel].std())
    centers = np.array(centers)
    means = np.array(means)
    stds = np.array(stds)

    fit_mask = centers <= 1.05
    pred = shape_function(centers[fit_mask])
    rmse = float(np.sqrt(np.mean((pred - means[fit_mask]) ** 2)))

    return {
        "rmse": rmse,
        "n_runs_used": n_used,
        "x_centers": centers, "y_means": means, "y_stds": stds,
    }


def predict_phi(t_seconds, params: dict, phi0: float = None, A_c4_params: dict = None):
    """
    Predict phi(t) given a run's resolved config `params` and a time axis
    `t_seconds` (array or scalar, seconds since run start).

    phi(t) ~= phi(0) * S( t / (tau_mix_theory_pycnocline * A(c4)) )
             = phi(0) * clip(1 - x, 0, 1),   x = t* / A(c4)

    where tau_mix_theory_pycnocline is the analytic power-balance mixing
    time scale (utils.theory.analytic_mixing_timescale), renormalized to use the
    pycnocline length scale L = sqrt(z_t*(H0-z_t)) instead of the raw H0,
    A(c4) is the closure-efficiency correction (fit_A_c4), and S(x) is the
    simple linear shape function (shape_function; no free parameters).

    If `phi0` (phi at t=0) is not supplied, it is computed analytically
    from the initial condition: phi(0) = (rho0/8) * g * TCOEF * temp_dT *
    temp_ht * H0^2 for the tanh thermocline profile used in this repo's
    initial conditions -- NOT implemented here (would require importing
    the initial-condition profile shape); callers should generally pass
    the actual phi(0) diagnosed from compute_phi()[0] instead.

    Returns
    -------
    phi_pred : np.ndarray (or float), same shape as t_seconds
    """
    if A_c4_params is None:
        A_c4_params = DEFAULT_A_C4_PARAMS
    if phi0 is None:
        raise ValueError(
            "predict_phi requires phi0 (phi(t=0)); compute it from the "
            "initial condition via utils.compute_phi(ds, grid, params)[0][0] "
            "on the run's own history file, or from a matching run's "
            "diagnosed phi(0)."
        )

    theory = analytic_mixing_timescale(params)
    delta_rho = theory["delta_rho"]
    Pstr_theory = theory["Pstr"]

    L = pycnocline_length_scale(params)
    tau_mix_theory_pyc = G * delta_rho * L ** 2 / Pstr_theory

    c4 = float(params["structure"]["c4"])
    A = A_c4_model(c4, A_c4_params["a0"], A_c4_params["a1"], A_c4_params["a2"],
                    A_c4_params["a3"], A_c4_params["n"])

    x = np.asarray(t_seconds, dtype=float) / (tau_mix_theory_pyc * A)
    S = shape_function(x)
    return phi0 * S


def plot_universal_collapse(manifests=ALL_SWEEP_MANIFESTS, A_c4_params: dict = None,
                             length_scale: str = "pycnocline", ax=None, legend_max_runs: int = 12,
                             x_max: float = 1.3):
    """
    Plot phi_star(x) for every completed run in `manifests` (default: all 3
    sweeps, 152 runs) onto one axis, with x = t_star / A(c4) -- the
    closure-efficiency-corrected dimensionless time (see fit_A_c4).
    Overlays the fixed linear shape function S(x) = clip(1 - (1-PHI_STAR_MIX_THRESHOLD)*x, 0, 1)
    as a
    thick reference curve.

    Runs are ordered and colored by structure.c4 (via a colorbar), and the
    per-run legend is dropped once there are more than `legend_max_runs`
    runs plotted -- see mixing_timescale.plot_collapse, which uses the
    same convention.
    """
    import matplotlib.pyplot as plt
    try:
        from cmcrameri import cm as cmc
        cmap = cmc.batlow
    except ModuleNotFoundError:
        cmap = plt.get_cmap("viridis")

    if A_c4_params is None:
        A_c4_params = DEFAULT_A_C4_PARAMS

    rows = []
    for manifest in manifests:
        path = os.path.join(ROOT_DIR, manifest)
        m = load_yaml(path)
        for r in m.get("runs", []):
            resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
            if not os.path.isfile(resolved_config):
                continue
            try:
                result = mixing_timescale(resolved_config, length_scale=length_scale)
            except Exception as e:
                print(f"Skipping {r.get('run_name')}: {e}")
                continue
            c4 = float(result["params"]["structure"]["c4"])
            A = A_c4_model(c4, A_c4_params["a0"], A_c4_params["a1"], A_c4_params["a2"],
                            A_c4_params["a3"], A_c4_params["n"])
            rows.append({
                "run_name": r.get("run_name"),
                "x": result["t_star"] / A,
                "phi_star": result["phi_star"],
                "c4": c4,
            })

    have_c4 = any(row["c4"] is not None for row in rows)
    rows.sort(key=lambda row: (row["c4"] is None, row["c4"] if row["c4"] is not None else 0.0))
    if have_c4:
        valid_c4 = [row["c4"] for row in rows if row["c4"] is not None]
        norm = plt.Normalize(vmin=min(valid_c4), vmax=max(valid_c4)) if max(valid_c4) > min(valid_c4) else None
    else:
        norm = None

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    for i, row in enumerate(rows):
        if have_c4 and row["c4"] is not None and norm is not None:
            color = cmap(norm(row["c4"]))
        else:
            color = cmap(i / max(len(rows) - 1, 1))
        ax.plot(row["x"], row["phi_star"], color=color, lw=0.8, alpha=0.6, label=row["run_name"])

    x_fit = np.linspace(0.0, min(x_max, 1.3), 200)
    slope = 1.0 - PHI_STAR_MIX_THRESHOLD
    line_fit = ax.plot(x_fit, shape_function(x_fit),
                        color="k", lw=2.5, label=f"$S(x) = \\mathrm{{clip}}(1-{slope:.2f}x, 0, 1)$")[0]

    ax.axvline(1.0, color="k", linestyle="--", linewidth=1)
    ax.axhline(0.0, color="k", linestyle=":", linewidth=1)
    ax.set_xlim(0.0, x_max)
    ax.set_xlabel(r"$x = t^* / A(c_4)$")
    ax.set_ylabel(r"$\phi(t)/\phi(0)$")
    ax.grid(True, alpha=0.3)

    # add annotation with the number of runs
    ax.annotate(f"{len(rows)} runs", xy=(0.95, 0.95), xycoords="axes fraction",
                ha="right", va="top", fontsize=8)

    if len(rows) <= legend_max_runs:
        ax.legend(fontsize=7, loc="best")
    return ax


def validate_predict_phi(manifests=ALL_SWEEP_MANIFESTS, A_c4_params=None,
                          length_scale: str = "pycnocline") -> list:
    """
    For every completed run in `manifests`, compute predict_phi(t) (using
    the run's own diagnosed phi(0) as the anchor) and compare against the
    actual phi(t) time series. Returns a list of per-run dicts with
    run_name, params, rmse (relative to phi(0)), and R^2.
    """
    rows = []
    for manifest in manifests:
        path = os.path.join(ROOT_DIR, manifest)
        m = load_yaml(path)
        for r in m.get("runs", []):
            resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
            if not os.path.isfile(resolved_config):
                continue
            try:
                result = mixing_timescale(resolved_config, length_scale=length_scale)
            except Exception as e:
                print(f"Skipping {r.get('run_name')}: {e}")
                continue

            phi_actual = result["phi"]
            phi0 = phi_actual[0]
            t_seconds = result["days"] * 86400.0
            phi_pred = predict_phi(t_seconds, result["params"], phi0=phi0,
                                    A_c4_params=A_c4_params)

            resid = (phi_pred - phi_actual) / phi0
            rmse = float(np.sqrt(np.mean(resid ** 2)))
            ss_res = np.sum((phi_actual - phi_pred) ** 2)
            ss_tot = np.sum((phi_actual - np.mean(phi_actual)) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

            rows.append({
                "run_name": r.get("run_name"),
                "params": r.get("params", {}),
                "rmse_rel": rmse,
                "r2": r2,
            })
    return rows


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true", help="Refit A(c4) from the sweeps and check the fixed linear S(x) model")
    parser.add_argument("--validate", action="store_true", help="Validate predict_phi() against all completed runs")
    parser.add_argument("--save", action="store_true", help="Save validation figure to figures/")
    args = parser.parse_args()

    if args.fit:
        print("=== Fitting A(c4) (sweeps/c4_scaling) ===")
        A_fit = fit_A_c4()
        print(f"a0={A_fit['a0']:.6f} a1={A_fit['a1']:.6f} a2={A_fit['a2']:.6f} "
              f"a3={A_fit['a3']:.6f} n={A_fit['n']:.6f}")
        print(f"RMSE={A_fit['rmse']:.5f}  relative RMSE={A_fit['rel_rmse']*100:.3f}%")
        for c4, a, s in zip(A_fit["c4_vals"], A_fit["A_vals"], A_fit["A_std"]):
            print(f"  c4={c4:.3f}  A_data={a:.4f}  std={s:.4f}  A_model={A_c4_model(c4, *[A_fit[k] for k in ('a0','a1','a2','a3','n')]):.4f}")

        print(f"\n=== Checking linear shape function S(x) = clip(1-{1-PHI_STAR_MIX_THRESHOLD:.2f}x, 0, 1) (all 3 sweeps) ===")
        S_fit = fit_shape_function()
        print(f"RMSE (fixed linear model, no free parameters)={S_fit['rmse']:.5f}")
        print(f"n_runs_used={S_fit['n_runs_used']}")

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
        worst = sorted(rows, key=lambda r: -r["rmse_rel"])[:5]
        print("\nWorst 5 runs by relative RMSE:")
        for r in worst:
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
