#!/usr/bin/env python3
"""Overview plot of stratification vs. time across all structured runs in a sweep,
supporting dimensional phi(t) and nondimensional phi*(t* / A(c4)) views,
where t* = t * P_str / phi(0).

Wakeref runs (str_a = 0 / Pstr_diag <= 0) are excluded.

Usage:
    python analysis/floating_stratification_overview.py sweeps/floating_uniform/manifest.yaml
    python analysis/floating_stratification_overview.py sweeps/floating_uniform/manifest.yaml --mode both --save
    python analysis/floating_stratification_overview.py sweeps/floating_uniform/manifest.yaml --mode nondimensional --color-by zt_over_draft --save
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.io import open_roms_dataset, load_yaml, ensure_dir, resolve_repo_path
from utils.diagnostics import compute_time_vector, compute_phi, compute_Pstr
from utils.theory import partial_depth_power_estimate
from predict_pea import A_c4_model, shape_function, DEFAULT_A_C4_PARAMS, PHI_STAR_MIX_THRESHOLD

FIG_DIR = os.path.join(ROOT_DIR, "figures")
FOUNDATION_COLORS = {"spar": "#1b6ca8", "semisub": "#d95f02"}
FOUNDATION_LS = {"spar": "-", "semisub": "--"}
FOUNDATION_ORDER = {"spar": 0, "semisub": 1}

COLOR_LABELS = {
    "zt_over_draft": r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$",
    "temp_zt": r"Pycnocline depth $z_t$ (m)",
    "temp_dT": r"Temperature jump $\Delta T$ ($^\circ$C)",
}


def _get_cmap():
    try:
        from cmcrameri import cm as cmc
        return cmc.batlow
    except ModuleNotFoundError:
        return plt.get_cmap("viridis")


def load_sweep_runs(manifest_path: str, plateau_frac: float = 0.8) -> list:
    """Load dimensional and nondimensional stratification time series for all
    completed structured runs in a sweep manifest (excluding wakeref / Pstr <= 0).

    Parameters: manifest_path (str), plateau_frac (float).
    Returns: list of per-run dicts.
    """
    manifest = load_yaml(resolve_repo_path(manifest_path, ROOT_DIR))
    records = []

    for r in manifest.get("runs", []):
        if r.get("status") not in (None, "done"):
            continue
        meta = r.get("params", {})
        foundation = meta.get("foundation")
        if foundation == "wakeref":
            continue

        cfg_path = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(cfg_path):
            continue

        ds, grid, params = open_roms_dataset(cfg_path)
        try:
            phi_da, _ = compute_phi(ds, grid, params)
            Pstr_da = compute_Pstr(ds, grid, params)
            days = compute_time_vector(params)
            phi = np.asarray(phi_da.values, dtype=float)
            Pstr = np.asarray(Pstr_da.values, dtype=float)
        finally:
            ds.close()

        i0 = max(1, int(np.floor(len(Pstr) * (1.0 - plateau_frac)))) if len(Pstr) > 1 else 0
        Pstr_diag = float(np.mean(Pstr[i0:]))
        if Pstr_diag <= 0.0 or phi[0] <= 0.0:
            continue

        est = partial_depth_power_estimate(params)
        draft_eff = est["draft_eff"]

        c4 = float(params["structure"]["c4"])
        A_c4 = float(A_c4_model(c4, **DEFAULT_A_C4_PARAMS))
        t_star = (days * 86400.0) * Pstr_diag / phi[0]
        t_star_scaled = t_star / A_c4

        zt = float(params["initial"]["temp_zt"])
        dT = float(params["initial"]["temp_dT"])
        records.append({
            "run_name": r.get("run_name", os.path.basename(os.path.dirname(cfg_path))),
            "foundation": foundation or "all",
            "days": days,
            "phi": phi,
            "phi_star": phi / phi[0],
            "Pstr_diag": Pstr_diag,
            "draft_eff": draft_eff,
            "temp_zt": zt,
            "temp_dT": dT,
            "zt_over_draft": zt / draft_eff if draft_eff > 0.0 else np.nan,
            "c4": c4,
            "A_c4": A_c4,
            "t_star": t_star,
            "t_star_scaled": t_star_scaled,
        })

    return records


def plot_sweep_stratification(
    manifest_path: str,
    mode: str = "both",
    color_by: str = "zt_over_draft",
    split_foundations: bool = True,
    plateau_frac: float = 0.8,
    x_max: float = None,
    save: bool = False,
):
    """Plot stratification vs. time for all structured runs in a sweep.

    Parameters:
        manifest_path (str): Path to sweep manifest.yaml.
        mode (str): 'dimensional', 'nondimensional', or 'both'.
        color_by (str): 'zt_over_draft', 'temp_zt', 'temp_dT', or 'foundation'.
        split_foundations (bool): Separate rows per foundation when multiple exist.
        plateau_frac (float): Tail fraction used to compute steady Pstr_diag.
        x_max (float, optional): Upper x-limit for nondimensional t*/A(c4) panel.
        save (bool): Save figure to figures/ instead of calling plt.show().
    Returns: (fig, axes).
    """
    if mode not in ("dimensional", "nondimensional", "both"):
        raise ValueError(f"Unknown mode {mode!r}: use 'dimensional', 'nondimensional', or 'both'.")
    if color_by not in ("zt_over_draft", "temp_zt", "temp_dT", "foundation"):
        raise ValueError(f"Unknown color_by {color_by!r}.")

    records = load_sweep_runs(manifest_path, plateau_frac=plateau_frac)
    if not records:
        raise RuntimeError(f"No completed structured runs found in {manifest_path}.")

    foundations = sorted(
        {rec["foundation"] for rec in records},
        key=lambda f: (FOUNDATION_ORDER.get(f, 99), f),
    )
    row_groups = (
        [(f, [rec for rec in records if rec["foundation"] == f]) for f in foundations]
        if (split_foundations and len(foundations) > 1)
        else [("all", records)]
    )

    cols = ["dimensional", "nondimensional"] if mode == "both" else [mode]
    n_rows, n_cols = len(row_groups), len(cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(6.4 * n_cols + (0.6 if color_by != "foundation" else 0.0), 4.2 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    cmap = _get_cmap()
    norm = None
    if color_by != "foundation":
        vals = np.array([rec[color_by] for rec in records], dtype=float)
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        if color_by == "zt_over_draft" and vmin > 0.0 and vmax / vmin > 3.0:
            norm = LogNorm(vmin=vmin, vmax=vmax)
        elif vmax > vmin:
            norm = Normalize(vmin=vmin, vmax=vmax)

    def _color_for(rec, idx, total):
        if color_by == "foundation":
            return FOUNDATION_COLORS.get(rec["foundation"], cmap(idx / max(total - 1, 1)))
        if norm is not None:
            return cmap(norm(rec[color_by]))
        return cmap(idx / max(total - 1, 1))

    global_xmax = max(float(rec["t_star_scaled"][-1]) for rec in records)
    nd_xmax = x_max if x_max is not None else max(1.05, global_xmax * 1.03)
    x_ref = np.linspace(0.0, nd_xmax, 250)
    slope = 1.0 - PHI_STAR_MIX_THRESHOLD

    for row_i, (group_name, group_recs) in enumerate(row_groups):
        ordered = sorted(
            group_recs,
            key=lambda rec: (rec[color_by] if color_by != "foundation" else rec["run_name"]),
        )
        draft_vals = sorted({round(rec["draft_eff"], 1) for rec in group_recs})
        if group_name == "all":
            row_label = f"All structured runs (N={len(group_recs)})"
        else:
            d_str = f", $d_{{\\mathrm{{eff}}}}={draft_vals[0]:g}$ m" if len(draft_vals) == 1 else ""
            row_label = f"{group_name.capitalize()}{d_str} (N={len(group_recs)})"

        for col_j, col_mode in enumerate(cols):
            ax = axes[row_i, col_j]
            seen_labels = set()
            for idx, rec in enumerate(ordered):
                col = _color_for(rec, idx, len(ordered))
                lbl = None
                if color_by == "foundation" and rec["foundation"] not in seen_labels:
                    lbl = rec["foundation"].capitalize()
                    seen_labels.add(rec["foundation"])
                ls = FOUNDATION_LS.get(rec["foundation"], "-") if not split_foundations else "-"
                if col_mode == "dimensional":
                    ax.plot(rec["days"], rec["phi"], color=col, ls=ls, lw=1.1, alpha=0.8, label=lbl)
                else:
                    ax.plot(rec["t_star_scaled"], rec["phi_star"], color=col, ls=ls, lw=1.1, alpha=0.8, label=lbl)

            if not split_foundations and color_by != "foundation" and col_mode == cols[-1] and row_i == 0:
                for fnd_key in foundations:
                    ax.plot([], [], color="#333333", ls=FOUNDATION_LS.get(fnd_key, "-"), lw=1.6,
                            label=f"{fnd_key.capitalize()} ({'solid' if FOUNDATION_LS.get(fnd_key, '-') == '-' else 'dashed'})")

            if col_mode == "dimensional":
                ax.set(xlabel="Time (days)", ylabel=r"Stratification $\phi(t)$ (J m$^{-2}$)")
                ax.set_title(f"{row_label} — Dimensional", fontsize=10.5, fontweight="bold")
            else:
                ax.plot(
                    x_ref, shape_function(x_ref), color="k", lw=2.2, zorder=10,
                    label=rf"Full-depth $S(x) = \mathrm{{clip}}(1-{slope:.2f}x, 0, 1)$",
                )
                ax.axvline(1.0, color="k", ls="--", lw=1.0, alpha=0.7)
                ax.axhline(0.0, color="k", ls=":", lw=0.9, alpha=0.7)
                ax.set(
                    xlim=(0.0, nd_xmax),
                    ylim=(-0.03, 1.05),
                    xlabel=r"$t^* / A(c_4)$,  $t^* = t\,P_{\mathrm{str}}/\phi(0)$",
                    ylabel=r"$\phi^*(t) = \phi(t) / \phi(0)$",
                )
                ax.set_title(f"{row_label} — Nondimensional", fontsize=10.5, fontweight="bold")
                if row_i == 0:
                    ax.legend(fontsize=8.0, loc="upper right")

            if color_by == "foundation" and col_mode == "dimensional" and row_i == 0:
                ax.legend(fontsize=8.5, loc="upper right")
            ax.grid(True, alpha=0.28)

    if color_by != "foundation" and norm is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, pad=0.02, shrink=0.92)
        cbar.set_label(COLOR_LABELS[color_by], fontsize=10)
        if color_by == "zt_over_draft" and norm.vmin < 1.0 < norm.vmax:
            cbar.ax.axhline(1.0, color="white", ls="--", lw=1.2)

    sweep_name = os.path.basename(os.path.dirname(os.path.abspath(resolve_repo_path(manifest_path, ROOT_DIR))))
    fig.suptitle(f"Stratification Overview: {sweep_name}", fontsize=12, fontweight="bold")

    if save:
        ensure_dir(FIG_DIR)
        out_path = os.path.join(FIG_DIR, f"{sweep_name}_stratification_{mode}.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        print(f"Saved figure ({len(records)} structured runs) -> {out_path}")
    else:
        plt.show()

    return fig, axes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("manifest", help="Path to sweep manifest.yaml")
    parser.add_argument(
        "--mode", choices=["both", "dimensional", "nondimensional"], default="both",
        help="Plot dimensional, nondimensional, or both side-by-side (default: both)",
    )
    parser.add_argument(
        "--color-by", choices=["zt_over_draft", "temp_zt", "temp_dT", "foundation"],
        default="zt_over_draft",
        help="Variable used to color runs (default: zt_over_draft)",
    )
    parser.add_argument(
        "--no-split", action="store_true",
        help="Plot all foundations on the same panel instead of separate rows",
    )
    parser.add_argument(
        "--plateau-frac", type=float, default=0.8,
        help="Final fraction of run averaged for steady Pstr_diag (default: 0.8)",
    )
    parser.add_argument(
        "--x-max", type=float, default=None,
        help="Optional upper x-limit for the nondimensional t*/A(c4) axis",
    )
    parser.add_argument("--save", action="store_true", help="Save figure to figures/ instead of showing")
    args = parser.parse_args()

    plot_sweep_stratification(
        args.manifest,
        mode=args.mode,
        color_by=args.color_by,
        split_foundations=not args.no_split,
        plateau_frac=args.plateau_frac,
        x_max=args.x_max,
        save=args.save,
    )


if __name__ == "__main__":
    main()
