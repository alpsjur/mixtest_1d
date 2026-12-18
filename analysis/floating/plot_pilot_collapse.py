#!/usr/bin/env python3
"""Plot Sweep 0 (pilot str_a scaling collapse): figures/floating_pilot_stra_collapse.png."""
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_LABELS, load_done_runs
from utils.io import ensure_dir
from predict_pea import A_c4_model, shape_function, DEFAULT_A_C4_PARAMS


def plot_pilot_collapse(manifest_path: str = "sweeps/floating_pilot_stra/manifest.yaml") -> str:
    data_by_name, meta_by_name, _ = load_done_runs(manifest_path, skip_wakeref=True)
    A_045 = float(A_c4_model(0.45, **DEFAULT_A_C4_PARAMS))
    curves = defaultdict(dict)
    for name, meta in meta_by_name.items():
        zt, fnd, sc_label = float(meta["initial.temp_zt"]), meta["foundation"], meta["scale_label"]
        d = data_by_name[name]
        curves[(zt, fnd)][sc_label] = {
            "t_star": (d["days"] * 86400.0) * d["Pstr_diag"] / d["phi0"],
            "phi_star": d["phi"] / d["phi0"],
        }

    ensure_dir(FIG_DIR)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True)
    scale_styles = {
        "farm_avg": ("#2b83ba", "-", 2.2, "Farm-avg (0.14×, 214 d)"),
        "1turb": ("#111111", "--", 2.0, "1-turbine (1×, 30 d)"),
        "10x": ("#fdae61", "-.", 1.9, "10× scaled (3 d)"),
        "100x": ("#d7191c", ":", 2.1, "100× scaled (0.5 d)"),
    }
    for row_i, zt in enumerate([20.0, 50.0]):
        for col_j, fnd in enumerate(["spar", "semisub"]):
            ax = axes[row_i, col_j]
            cdict = curves.get((zt, fnd), {})
            tmax_plot = 0.0
            for sc_key, (col, ls, lw, lbl) in scale_styles.items():
                if sc_key not in cdict:
                    continue
                c = cdict[sc_key]
                ax.plot(c["t_star"], c["phi_star"], color=col, ls=ls, lw=lw, label=lbl)
                tmax_plot = max(tmax_plot, float(c["t_star"][-1]))
            if tmax_plot > 0:
                ts_grid = np.linspace(0.0, tmax_plot, 250)
                ax.plot(ts_grid, shape_function(ts_grid / A_045), color="#7b3294", ls="--", lw=1.3, alpha=0.75,
                        label="Full-depth S(t*/A(c4))")
                ax.set_xlim(0.0, tmax_plot * 1.03)
            ax.axhline(0.90, color="gray", ls=":", lw=1.0, alpha=0.8)
            draft_val = 130 if fnd == "spar" else 25
            regime = r"$z_t < d$, direct" if zt < draft_val else r"$z_t > d$, sub-draft"
            fnd_short = FOUNDATION_LABELS[fnd].split(" (")[0]
            ax.set_title(rf"{fnd_short} ($d={draft_val}$ m), $z_t={zt:.0f}$ m ({regime})", fontsize=10, fontweight="bold")
            ax.set(xlabel=r"$t^* = t\,P_{\mathrm{str}} / \phi(0)$", ylabel=r"$\phi^*(t) = \phi(t)/\phi(0)$")
            ax.grid(True, alpha=0.28)
            if row_i == 0 and col_j == 0:
                ax.legend(fontsize=8.0, loc="lower left")

    fig.suptitle(r"Partial-depth $\mathrm{str\_a}$ scaling pilot ($H_0=200$ m, $\Delta\rho=1.05$ kg m$^{-3}$, $U_0=0.20$ m s$^{-1}$)",
                 fontsize=12, fontweight="bold")
    out_fig = os.path.join(FIG_DIR, "floating_pilot_stra_collapse.png")
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved pilot figure -> {out_fig}")
    return out_fig


if __name__ == "__main__":
    plot_pilot_collapse()
