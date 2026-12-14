#!/usr/bin/env python3
"""Mixing-timescale analysis using exact initial-PEA scaling:
    t* = t * P_str / phi(0),     tau_mix = phi(0) / P_str,     phi* = phi(t) / phi(0).

Usage:
    python analysis/mixing_timescale.py runs/<name>/resolved_config.yaml [--save]
    python analysis/mixing_timescale.py --sweep sweeps/dimensional_scaling/manifest.yaml [--save]
    python analysis/mixing_timescale.py --depth-summary [--save]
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
from utils.constants import G, RHO0


def _get_cmap():
    import matplotlib.pyplot as plt
    try:
        from cmcrameri import cm as cmc
        return cmc.batlow
    except ModuleNotFoundError:
        return plt.get_cmap("viridis")


def _interp_crossing(t_arr: np.ndarray, phi_star: np.ndarray, threshold: float) -> float:
    """Linearly interpolate first crossing of phi_star below threshold."""
    below = np.where(phi_star < threshold)[0]
    if not len(below):
        return float("nan")
    i1 = int(below[0])
    if i1 == 0:
        return float(t_arr[0])
    x0, x1 = phi_star[i1 - 1], phi_star[i1]
    t0, t1 = t_arr[i1 - 1], t_arr[i1]
    frac = (threshold - x0) / (x1 - x0) if x1 != x0 else 0.0
    return float(t0 + frac * (t1 - t0))


def mixing_timescale(resolved_config_path: str, plateau_frac: float = 0.5,
                     mix_threshold: float = 0.01) -> dict:
    """Compute phi(t), Pstr(t), and initial-PEA mixing timescales for one run.

    Parameters: resolved_config_path (str), plateau_frac (float, tail fraction for steady Pstr),
                mix_threshold (float, phi_star completion level).
    Returns: dict with days, phi, phi_star, Pstr, Pstr_diag, tau_mix_theory,
             tau_mix_diagnostic, t_star, t_star_mix, gamma_mid, Pi_L, params.
    """
    ds, grid, params = open_roms_dataset(resolved_config_path)
    phi, _ = compute_phi(ds, grid, params)
    Pstr = compute_Pstr(ds, grid, params)
    days = compute_time_vector(params)

    phi_vals = phi.values
    phi0 = float(phi_vals[0])
    phi_star = phi_vals / phi0 if phi0 != 0.0 else np.full_like(phi_vals, np.nan)

    # Average Pstr over the final plateau_frac of the run to exclude spin-up transient.
    i0 = max(0, int(np.floor(len(phi_vals) * (1.0 - plateau_frac))))
    Pstr_diag = float(np.mean(Pstr.values[i0:]))

    theory = analytic_mixing_timescale(params)
    tau_mix_theory = phi0 / theory["Pstr"] if theory["Pstr"] > 0 else np.nan
    tau_mix_diagnostic = phi0 / Pstr_diag if Pstr_diag > 0 else np.nan
    t_star = (days * 86400.0) * Pstr_diag / phi0 if phi0 > 0 else np.full_like(days, np.nan)

    t_star_mix = _interp_crossing(t_star, phi_star, mix_threshold)
    t80 = _interp_crossing(t_star, phi_star, 0.80)
    t30 = _interp_crossing(t_star, phi_star, 0.30)
    gamma_mid = (0.80 - 0.30) / (t30 - t80) if np.isfinite(t30) and np.isfinite(t80) and t30 > t80 else np.nan

    H0 = float(params["grid"]["H0"])
    zt = float(params["initial"]["temp_zt"])
    L_pyc = float(np.sqrt(max(0.0, zt * (H0 - zt))))
    gprime = G * theory["delta_rho"] / RHO0
    Pi_L = float(theory["Pd"] / (gprime ** 1.5 * L_pyc ** 0.5)) if (gprime > 0 and L_pyc > 0) else np.nan

    return {
        "days": days,
        "phi": phi_vals,
        "phi_star": phi_star,
        "Pstr": Pstr.values,
        "Pstr_diag": Pstr_diag,
        "tau_mix_theory": tau_mix_theory,
        "tau_mix_diagnostic": tau_mix_diagnostic,
        "t_star": t_star,
        "t_star_mix": t_star_mix,
        "gamma_mid": gamma_mid,
        "Pi_L": Pi_L,
        "params": params,
    }


def summarize_sweep(manifest_path: str, plateau_frac: float = 0.5,
                    mix_threshold: float = 0.01) -> list:
    """Compute mixing_timescale() summary rows for all completed runs in a sweep manifest.

    Parameters: manifest_path (str), plateau_frac (float), mix_threshold (float).
    Returns: list of per-run summary dicts.
    """
    rows = []
    for r in load_yaml(manifest_path).get("runs", []):
        resolved_config = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(resolved_config):
            continue
        try:
            res = mixing_timescale(resolved_config, plateau_frac=plateau_frac,
                                   mix_threshold=mix_threshold)
        except Exception as e:
            print(f"Skipping {r.get('run_name')}: {e}")
            continue
        rows.append({
            "run_name": r.get("run_name"),
            "params": r.get("params", {}),
            "full_params": res["params"],
            "phi0": float(res["phi"][0]),
            "tau_mix_theory_days": res["tau_mix_theory"] / 86400.0,
            "tau_mix_diagnostic_days": res["tau_mix_diagnostic"] / 86400.0,
            "Pstr_diag": res["Pstr_diag"],
            "t_star_mix": res["t_star_mix"],
            "gamma_mid": res["gamma_mid"],
            "Pi_L": res["Pi_L"],
            "t_star": res["t_star"],
            "phi_star": res["phi_star"],
        })
    return rows


def plot_sensitivity(manifest_path: str, ax=None, plateau_frac: float = 0.5):
    """Plot empirical t*_mix vs structure.c4, grouped by grid.H0 (mean +/- std over other params)."""
    import matplotlib.pyplot as plt
    cmap = _get_cmap()

    by_c4_H0 = defaultdict(list)
    for row in summarize_sweep(manifest_path, plateau_frac=plateau_frac):
        p = row["params"]
        by_c4_H0[(p.get("structure.c4"), p.get("grid.H0"))].append(row["t_star_mix"])

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    H0_vals = sorted({k[1] for k in by_c4_H0})
    for i, H0 in enumerate(H0_vals):
        c4_vals = sorted(k[0] for k in by_c4_H0 if k[1] == H0)
        means = [np.mean(by_c4_H0[(c4, H0)]) for c4 in c4_vals]
        stds = [np.std(by_c4_H0[(c4, H0)]) for c4 in c4_vals]
        ax.errorbar(c4_vals, means, yerr=stds, marker="o", label=f"H0={H0:.0f} m",
                    color=cmap(i / max(len(H0_vals) - 1, 1)))

    ax.set(xlabel=r"$c_4$", ylabel=r"$t^*_{\mathrm{mix}} = t_{\mathrm{mix}}\,P_{\mathrm{str}} / \phi(0)$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_collapse(manifest_path: str, ax=None, plateau_frac: float = 0.5,
                  legend_max_runs: int = 12):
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
            res = mixing_timescale(resolved_config, plateau_frac=plateau_frac)
        except Exception as e:
            print(f"Skipping {r.get('run_name')}: {e}")
            continue
        color = cmap(norm(c4_vals[i])) if (have_c4 and c4_vals[i] is not None and norm) \
            else cmap(n_plotted / max(len(runs) - 1, 1))
        ax.plot(res["t_star"], res["phi_star"], label=r.get("run_name"), color=color)
        n_plotted += 1

    ax.axhline(0.0, color="k", ls=":", lw=1)
    ax.set(xlabel=r"$t^* = t\,P_{\mathrm{str}}/\phi(0)$", ylabel=r"$\phi(t)/\phi(0)$", xlim=(0.0, 9.0))
    ax.grid(True, alpha=0.3)

    if n_plotted <= legend_max_runs:
        ax.legend(fontsize=7, loc="best")
    elif have_c4 and norm is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        ax.figure.colorbar(sm, ax=ax, pad=0.02).set_label(r"$c_4$")
    return ax


def plot_depth_summary(save: bool = False):
    """Plot depth-independence sweep (H0=40-300 m), ht/N controls, and Pi_L regime diagnostic."""
    import matplotlib.pyplot as plt
    cmap = _get_cmap()

    manifests = {
        "pilot_str_a": "sweeps/pilot_str_a/manifest.yaml",
        "dimensional_scaling": "sweeps/dimensional_scaling/manifest.yaml",
        "c4_scaling": "sweeps/c4_scaling/manifest.yaml",
        "depth_c4_scaling": "sweeps/depth_c4_scaling/manifest.yaml",
        "depth_controls": "sweeps/depth_controls/manifest.yaml",
        "depth_res_check": "sweeps/depth_res_check/manifest.yaml",
    }
    data = {k: summarize_sweep(os.path.join(ROOT_DIR, m)) for k, m in manifests.items()}

    # Print concise depth & control summary
    dc = data["depth_c4_scaling"]
    print("=== Depth sweep (H0 = 40..300 m, z_t/H0 in {0.3, 0.5}) ===")
    for c4 in sorted({float(r["full_params"]["structure"]["c4"]) for r in dc}):
        sub = [r for r in dc if float(r["full_params"]["structure"]["c4"]) == c4]
        ts = np.array([r["t_star_mix"] for r in sub])
        gs = np.array([r["gamma_mid"] for r in sub])
        print(f"  c4={c4:.2f}: t*_mix={ts.mean():.4f}+/-{ts.std():.4f} (CV={ts.std()/ts.mean():.4f}) | "
              f"Gamma_mid={gs.mean():.4f}+/-{gs.std():.4f} (CV={gs.std()/gs.mean():.4f})")

    # --- Figure 1: H0=40..300 m curves + ht / N=80 controls ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    c4_list = sorted({float(r["full_params"]["structure"]["c4"]) for r in dc})
    for i, c4 in enumerate(c4_list):
        color = cmap(i / max(len(c4_list) - 1, 1))
        for zf, ls, mk in [(0.5, "-", "o"), (0.3, "--", "^")]:
            sub = sorted(
                [r for r in dc if float(r["full_params"]["structure"]["c4"]) == c4
                 and abs(float(r["full_params"]["initial"]["temp_zt"]) / float(r["full_params"]["grid"]["H0"]) - zf) < 0.02],
                key=lambda r: float(r["full_params"]["grid"]["H0"]),
            )
            H0s = [float(r["full_params"]["grid"]["H0"]) for r in sub]
            axes[0].plot(H0s, [r["t_star_mix"] for r in sub], ls=ls, marker=mk, color=color,
                         label=f"$c_4={c4:.2f}$" if zf == 0.5 else None, alpha=0.9)
    axes[0].set(xlabel=r"Water depth $H_0$ (m)", ylabel=r"$t^*_{\mathrm{mix}} = t_{\mathrm{mix}}\,P_{\mathrm{str}}/\phi(0)$",
                title=r"Depth sweep (solid: $z_t/H_0=0.5$, dashed: $0.3$)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)

    # Right panel: ht={5,10,20} m and N=80 control at c4=0.45 and 0.95 (zt/H0=0.5)
    ht_rows = [r for r in dc if abs(float(r["full_params"]["initial"]["temp_zt"]) / float(r["full_params"]["grid"]["H0"]) - 0.5) < 0.02
               and float(r["full_params"]["structure"]["c4"]) in (0.45, 0.95)
               and float(r["full_params"]["grid"]["H0"]) in (40.0, 75.0, 150.0, 300.0)]
    ht_rows += data["depth_controls"]
    for idx_c, c4 in enumerate([0.45, 0.95]):
        for j, (ht, ls, mk) in enumerate([(5.0, ":", "s"), (10.0, "-", "o"), (20.0, "--", "d")]):
            sub = sorted([r for r in ht_rows if float(r["full_params"]["structure"]["c4"]) == c4
                          and float(r["full_params"]["initial"]["temp_ht"]) == ht],
                         key=lambda r: float(r["full_params"]["grid"]["H0"]))
            color = cmap(0.15 + 0.55 * idx_c + 0.08 * j)
            axes[1].plot([float(r["full_params"]["grid"]["H0"]) for r in sub], [r["t_star_mix"] for r in sub],
                         ls=ls, marker=mk, color=color, label=f"$c_4={c4}$, $h_t={ht:.0f}$ m")
        s80 = sorted([r for r in data["depth_res_check"] if float(r["full_params"]["structure"]["c4"]) == c4],
                     key=lambda r: float(r["full_params"]["grid"]["H0"]))
        axes[1].scatter([float(r["full_params"]["grid"]["H0"]) for r in s80], [r["t_star_mix"] for r in s80],
                        marker="^", s=55, facecolors="none", edgecolors="k", linewidths=1.2,
                        zorder=5, label=r"$N=80$ ($h_t=10$ m)" if idx_c == 0 else None)
    axes[1].set(xlabel=r"Water depth $H_0$ (m)", ylabel=r"$t^*_{\mathrm{mix}}$",
                title=r"Controls: $h_t \in \{5,10,20\}$ m and $N=80$ ($z_t/H_0=0.5$)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    if save:
        os.makedirs(os.path.join(ROOT_DIR, "figures"), exist_ok=True)
        fn1 = os.path.join(ROOT_DIR, "figures", "mixing_timescale_depth_and_controls.png")
        fig.savefig(fn1, dpi=150)
        print(f"Plot saved to {fn1}")
        plt.close(fig)
    else:
        plt.show()

    # --- Figure 2: Regime parameter Pi_L = (L_O / L_pyc)^2 across all 234 runs ---
    all_runs = sum(data.values(), [])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for idx, c4 in enumerate([0.45, 0.95]):
        color = cmap(0.2 + 0.6 * idx)
        sub = [r for r in all_runs if abs(float(r["full_params"]["structure"]["c4"]) - c4) < 1e-6]
        pis = np.array([r["Pi_L"] for r in sub])
        ts = np.array([r["t_star_mix"] for r in sub])
        axes[0].scatter(pis * 1e3, ts, s=22, alpha=0.75, color=color, label=f"$c_4={c4}$ (n={len(sub)})")
        b, a = np.polyfit(pis, ts, 1)
        px = np.linspace(0, pis.max() * 1.05, 100)
        axes[0].plot(px * 1e3, a + b * px, color=color, lw=1.8, ls="--")
    axes[0].set(xlabel=r"$10^3\,\Pi_L = 10^3\,(L_O / L_{\mathrm{pyc}})^2 = 10^3\,P_d / (g'^{3/2} L_{\mathrm{pyc}}^{1/2})$",
                ylabel=r"$t^*_{\mathrm{mix}} = t_{\mathrm{mix}}\,P_{\mathrm{str}}/\phi(0)$",
                title=r"Residual spread vs. $\Pi_L = (L_O/L_{\mathrm{pyc}})^2$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    demo_names = [
        ("pilot_stra7.5e-05", r"Realistic $str_a$ ($\Pi_L=1.1\times10^{-5}$)"),
        ("dep_H300.0_zt150.0_c40.45", r"$H_0=300$ m ($\Pi_L=5.6\times10^{-4}$)"),
        ("dep_H40.0_zt20.0_c40.45", r"$H_0=40$ m ($\Pi_L=1.5\times10^{-3}$)"),
        ("dim_H150.0_zt75.0_CD1.26_c40.45_dT5.0_U0.2", r"$H_0=150$ m, $2C_D$, $\Delta T=5$ ($\Pi_L=3.6\times10^{-3}$)"),
    ]
    by_name = {r["run_name"]: r for r in all_runs}
    for i, (rname, lbl) in enumerate(demo_names):
        if rname in by_name:
            r = by_name[rname]
            axes[1].plot(r["t_star"], r["phi_star"], lw=1.8, color=cmap(i / 3.0 * 0.85 + 0.05), label=lbl)
    axes[1].axhline(0.01, color="k", ls=":", lw=1, label=r"$\phi^*=0.01$ threshold")
    axes[1].set(xlim=(0, 6.2), ylim=(-0.02, 1.03),
                xlabel=r"$t^* = t\,P_{\mathrm{str}}/\phi(0)$",
                ylabel=r"$\phi^*(t) = \phi(t)/\phi(0)$",
                title=r"Identical linear-phase $\Gamma_{\mathrm{eff}}$, longer late tail at high $\Pi_L$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    if save:
        fn2 = os.path.join(ROOT_DIR, "figures", "mixing_timescale_regime_PiL.png")
        fig.savefig(fn2, dpi=150)
        print(f"Plot saved to {fn2}")
        plt.close(fig)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("resolved_config", nargs="?", help="Path to a single run's resolved_config.yaml")
    parser.add_argument("--sweep", type=str, help="Path to a sweep manifest.yaml")
    parser.add_argument("--depth-summary", action="store_true", help="Plot depth sweep, controls, and Pi_L regime")
    parser.add_argument("--plateau-frac", type=float, default=0.5)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    if args.depth_summary:
        plot_depth_summary(save=args.save)
    elif args.sweep:
        sweep_name = os.path.basename(os.path.dirname(args.sweep))
        plot_collapse(args.sweep, plateau_frac=args.plateau_frac)
        if args.save:
            fn = f"figures/mixing_timescale_collapse_{sweep_name}.png"
            os.makedirs("figures", exist_ok=True)
            plt.savefig(fn, dpi=150)
            print(f"Plot saved to {fn}")
            plt.close()
        else:
            plt.show()

        plot_sensitivity(args.sweep, plateau_frac=args.plateau_frac)
        if args.save:
            fn2 = f"figures/mixing_timescale_sensitivity_{sweep_name}.png"
            plt.savefig(fn2, dpi=150)
            print(f"Plot saved to {fn2}")
            plt.close()
        else:
            plt.show()
    elif args.resolved_config:
        res = mixing_timescale(args.resolved_config, plateau_frac=args.plateau_frac)
        print(f"tau_mix_theory:      {res['tau_mix_theory']/86400.0:.3f} days")
        print(f"tau_mix_diagnostic:  {res['tau_mix_diagnostic']/86400.0:.3f} days")
        print(f"Pstr_diag:           {res['Pstr_diag']:.6g} W/m2")
        print(f"t_star_mix:          {res['t_star_mix']:.4f}")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        axes[0].plot(res["days"], res["phi"])
        axes[0].set(xlabel="Time (days)", ylabel=r"$\phi$ (J m$^{-2}$)")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(res["t_star"], res["phi_star"])
        axes[1].axhline(0.0, color="k", ls=":", lw=1)
        axes[1].set(xlabel=r"$t^* = t\,P_{\mathrm{str}}/\phi(0)$", ylabel=r"$\phi/\phi(0)$")
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()

        if args.save:
            fn = f"figures/mixing_timescale_{args.resolved_config.split('/')[-2]}.png"
            os.makedirs("figures", exist_ok=True)
            plt.savefig(fn, dpi=150)
            print(f"Plot saved to {fn}")
            plt.close()
        else:
            plt.show()
    else:
        parser.error("Provide a resolved_config path, --sweep manifest.yaml, or --depth-summary")


if __name__ == "__main__":
    main()
