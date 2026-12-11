#!/usr/bin/env python3
"""Mixing-timescale sensitivity analysis (Carpenter et al. 2016 style): phi(t),
Pstr(t), dimensionless t*, and sweep collapse/sensitivity plots.

Usage:
    python analysis/mixing_timescale.py runs/<name>/resolved_config.yaml
    python analysis/mixing_timescale.py --sweep sweeps/dimensional_scaling/manifest.yaml
"""
import argparse
import os
import sys
from collections import defaultdict
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset, load_yaml, resolve_repo_path
from utils.diagnostics import compute_time_vector, compute_phi, compute_Pstr
from utils.theory import analytic_mixing_timescale
from utils.constants import G


def _get_cmap():
    import matplotlib.pyplot as plt
    try:
        from cmcrameri import cm as cmc
        return cmc.batlow
    except ModuleNotFoundError:
        return plt.get_cmap("viridis")


def pycnocline_length_scale(params: dict) -> float:
    """Geometric mean of pycnocline distances to surface and bed: L = sqrt(zt * (H0 - zt))."""
    H0 = float(params["grid"]["H0"])
    zt = float(params["initial"]["temp_zt"])
    return np.sqrt(zt * (H0 - zt))


def mixing_timescale(resolved_config_path: str, plateau_frac: float = 0.5,
                     length_scale: str = "pycnocline", mix_threshold: float = 0.01) -> dict:
    """Compute phi(t), Pstr(t), and theoretical/diagnostic mixing timescales for one run.

    Parameters: resolved_config_path (str), plateau_frac (float, tail fraction for steady Pstr),
                length_scale ('H0' or 'pycnocline'), mix_threshold (float, phi_star completion level).
    Returns: dict with days, phi, phi_star, Pstr, Pstr_diag, tau_mix_theory,
             tau_mix_diagnostic, t_star, t_star_mix, params.
    """
    ds, grid, params = open_roms_dataset(resolved_config_path)
    phi, _ = compute_phi(ds, grid, params)
    Pstr = compute_Pstr(ds, grid, params)
    days = compute_time_vector(params)

    phi_vals = phi.values
    phi_star = phi_vals / phi_vals[0] if phi_vals[0] != 0 else np.full_like(phi_vals, np.nan)

    # Average Pstr over the final plateau_frac of the run to exclude spin-up transient.
    i0 = max(0, int(np.floor(len(phi_vals) * (1.0 - plateau_frac))))
    Pstr_diag = float(np.mean(Pstr.values[i0:]))

    theory = analytic_mixing_timescale(params)
    delta_rho = theory["delta_rho"]
    if length_scale == "H0":
        L = float(params["grid"]["H0"])
    elif length_scale == "pycnocline":
        L = pycnocline_length_scale(params)
    else:
        raise ValueError(f"Unknown length_scale {length_scale!r}: use 'H0' or 'pycnocline'.")

    denom = G * delta_rho * L ** 2
    tau_mix_diagnostic = denom / Pstr_diag if Pstr_diag > 0 else np.nan
    t_star = (days * 86400.0) * Pstr_diag / denom

    # Linearly interpolate first crossing below mix_threshold for sub-output-step resolution.
    below = np.where(phi_star < mix_threshold)[0]
    if len(below):
        i1 = int(below[0])
        if i1 > 0:
            x0, x1 = phi_star[i1 - 1], phi_star[i1]
            t0, t1 = t_star[i1 - 1], t_star[i1]
            frac = (mix_threshold - x0) / (x1 - x0) if x1 != x0 else 0.0
            t_star_mix = float(t0 + frac * (t1 - t0))
        else:
            t_star_mix = float(t_star[i1])
    else:
        t_star_mix = np.nan

    return {
        "days": days,
        "phi": phi_vals,
        "phi_star": phi_star,
        "Pstr": Pstr.values,
        "Pstr_diag": Pstr_diag,
        "tau_mix_theory": theory["tau_mix"],
        "tau_mix_diagnostic": tau_mix_diagnostic,
        "t_star": t_star,
        "t_star_mix": t_star_mix,
        "params": params,
    }


def summarize_sweep(manifest_path: str, plateau_frac: float = 0.5, length_scale: str = "pycnocline",
                    mix_threshold: float = 0.01) -> list:
    """Compute mixing_timescale() summary rows for all completed runs in a sweep manifest.

    Parameters: manifest_path (str), plateau_frac (float), length_scale (str), mix_threshold (float).
    Returns: list of per-run summary dicts.
    """
    rows = []
    for r in load_yaml(manifest_path).get("runs", []):
        resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(resolved_config):
            continue
        try:
            res = mixing_timescale(resolved_config, plateau_frac=plateau_frac,
                                   length_scale=length_scale, mix_threshold=mix_threshold)
        except Exception as e:
            print(f"Skipping {r.get('run_name')}: {e}")
            continue
        rows.append({
            "run_name": r.get("run_name"),
            "params": r.get("params", {}),
            "tau_mix_theory_days": res["tau_mix_theory"] / 86400.0,
            "tau_mix_diagnostic_days": res["tau_mix_diagnostic"] / 86400.0,
            "Pstr_diag": res["Pstr_diag"],
            "t_star_mix": res["t_star_mix"],
        })
    return rows


def plot_sensitivity(manifest_path: str, ax=None, plateau_frac: float = 0.5, length_scale: str = "pycnocline"):
    """Plot empirical t*_mix vs structure.c4, grouped by grid.H0 (mean +/- std over other params)."""
    import matplotlib.pyplot as plt
    cmap = _get_cmap()

    by_c4_H0 = defaultdict(list)
    for row in summarize_sweep(manifest_path, plateau_frac=plateau_frac, length_scale=length_scale):
        p = row["params"]
        by_c4_H0[(p.get("structure.c4"), p.get("grid.H0"))].append(row["t_star_mix"])

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    H0_vals = sorted({k[1] for k in by_c4_H0})
    for i, H0 in enumerate(H0_vals):
        c4_vals = sorted(k[0] for k in by_c4_H0 if k[1] == H0)
        means = [np.mean(by_c4_H0[(c4, H0)]) for c4 in c4_vals]
        stds = [np.std(by_c4_H0[(c4, H0)]) for c4 in c4_vals]
        ax.errorbar(c4_vals, means, yerr=stds, marker="o", label=f"H0={H0} m",
                    color=cmap(i / max(len(H0_vals) - 1, 1)))

    ax.set(xlabel="c4", ylabel=r"$t^*_{mix}$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_collapse(manifest_path: str, ax=None, plateau_frac: float = 0.5,
                  length_scale: str = "pycnocline", legend_max_runs: int = 12):
    """Plot phi*(t*) for all completed runs in a sweep (colored by c4 when swept)."""
    import matplotlib.pyplot as plt
    cmap = _get_cmap()

    runs = load_yaml(manifest_path).get("runs", [])
    c4_of = lambda r: float(v) if (v := r.get("params", {}).get("structure.c4")) is not None else None
    c4_vals = [c4_of(r) for r in runs]
    have_c4 = any(v is not None for v in c4_vals)

    norm = None
    if have_c4:
        order = sorted(range(len(runs)), key=lambda i: (c4_vals[i] is None, c4_vals[i] or 0.0))
        runs = [runs[i] for i in order]
        c4_vals = [c4_vals[i] for i in order]
        valid = [v for v in c4_vals if v is not None]
        if max(valid) > min(valid):
            norm = plt.Normalize(vmin=min(valid), vmax=max(valid))

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    n_plotted = 0
    for i, r in enumerate(runs):
        resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(resolved_config):
            continue
        try:
            res = mixing_timescale(resolved_config, plateau_frac=plateau_frac, length_scale=length_scale)
        except Exception as e:
            print(f"Skipping {r.get('run_name')}: {e}")
            continue
        color = cmap(norm(c4_vals[i])) if (have_c4 and c4_vals[i] is not None and norm) \
            else cmap(n_plotted / max(len(runs) - 1, 1))
        ax.plot(res["t_star"], res["phi_star"], label=r.get("run_name"), color=color)
        n_plotted += 1

    ax.axhline(0.0, color="k", ls=":", lw=1)
    if length_scale == "H0":
        ax.set(xlabel=r"$t^* = t\,P_{str}/(g\,\Delta\rho\,H_0^2)$", xlim=(0.0, 1.5))
    else:
        ax.set(xlabel=r"$t^* = t\,P_{str}/(g\,\Delta\rho\,L^2)$, $L=\sqrt{z_t(H_0-z_t)}$", xlim=(0.0, 5.0))
    ax.set_ylabel(r"$\phi(t)/\phi(0)$")
    ax.grid(True, alpha=0.3)

    if n_plotted <= legend_max_runs:
        ax.legend(fontsize=7, loc="best")
    elif have_c4 and norm is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        ax.figure.colorbar(sm, ax=ax, pad=0.02).set_label("c4")
    return ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolved_config", nargs="?", help="Path to a single run's resolved_config.yaml")
    parser.add_argument("--sweep", type=str, help="Path to a sweep manifest.yaml")
    parser.add_argument("--plateau-frac", type=float, default=0.5)
    parser.add_argument("--length-scale", choices=["H0", "pycnocline"], default="H0")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    if args.sweep:
        sweep_name = os.path.basename(os.path.dirname(args.sweep))
        plot_collapse(args.sweep, plateau_frac=args.plateau_frac, length_scale=args.length_scale)
        if args.save:
            fn = f"figures/mixing_timescale_collapse_{sweep_name}_{args.length_scale}.png"
            os.makedirs("figures", exist_ok=True)
            plt.savefig(fn)
            print(f"Plot saved to {fn}")
        else:
            plt.show()

        plot_sensitivity(args.sweep, plateau_frac=args.plateau_frac, length_scale=args.length_scale)
        if args.save:
            fn2 = f"figures/mixing_timescale_sensitivity_{sweep_name}_{args.length_scale}.png"
            plt.savefig(fn2)
            print(f"Plot saved to {fn2}")
        else:
            plt.show()
    elif args.resolved_config:
        res = mixing_timescale(args.resolved_config, plateau_frac=args.plateau_frac, length_scale=args.length_scale)
        print(f"tau_mix_theory:      {res['tau_mix_theory']/86400.0:.3f} days")
        print(f"tau_mix_diagnostic:  {res['tau_mix_diagnostic']/86400.0:.3f} days")
        print(f"Pstr_diag:           {res['Pstr_diag']:.6g} W/m2")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        axes[0].plot(res["days"], res["phi"])
        axes[0].set(xlabel="Time (days)", ylabel=r"$\phi$ (J m$^{-2}$)")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(res["t_star"], res["phi_star"])
        axes[1].axhline(0.0, color="k", ls=":", lw=1)
        axes[1].set(xlabel=r"$t^*$", ylabel=r"$\phi/\phi(0)$")
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()

        if args.save:
            fn = f"figures/mixing_timescale_{args.resolved_config.split('/')[-2]}.png"
            os.makedirs("figures", exist_ok=True)
            plt.savefig(fn)
            print(f"Plot saved to {fn}")
        else:
            plt.show()
    else:
        parser.error("Provide either a resolved_config path or --sweep manifest.yaml")


if __name__ == "__main__":
    main()
