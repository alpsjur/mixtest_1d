#!/usr/bin/env python3
"""Plot 2-panel efficiency Gamma_eff and 1%-loss time t*_1% vs z_t/d_eff from summary_metrics.csv (<1 s)."""
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_COLORS, FOUNDATION_LABELS, read_csv
from utils.io import ensure_dir
from predict_pea import A_c4_model, shape_function, DEFAULT_A_C4_PARAMS


def plot_uniform_efficiency(csv_path: str = "sweeps/floating_uniform/summary_metrics.csv") -> str:
    rows = [r for r in read_csv(csv_path) if r["foundation"] != "wakeref"]
    A_045 = float(A_c4_model(0.45, **DEFAULT_A_C4_PARAMS))

    ensure_dir(FIG_DIR)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)

    # Panel (a): Master Efficiency Curve (Days 0.5-2.5)
    fit_x_g, fit_y_g = [], []
    for fnd in ["spar", "semisub"]:
        by_ratio = defaultdict(list)
        for r in rows:
            if r["foundation"] == fnd and r["loss_3d_pct"] < 25.0:
                by_ratio[r["zt_over_draft"]].append(r["gamma_eff_early"])
                fit_x_g.append(r["zt_over_draft"])
                fit_y_g.append(r["gamma_eff_early"])
        xs = sorted(by_ratio)
        ax0.errorbar(xs, [np.mean(by_ratio[x]) for x in xs], yerr=[np.std(by_ratio[x]) for x in xs],
                     color=FOUNDATION_COLORS[fnd], marker="o" if fnd == "spar" else "s",
                     lw=1.8, capsize=3, ls="none", label=FOUNDATION_LABELS[fnd])

    gamma_hill = lambda x, g0, x0, p: g0 / (1.0 + (x / x0) ** p)
    popt_g, _ = curve_fit(gamma_hill, np.array(fit_x_g), np.array(fit_y_g), p0=[0.30, 1.3, 2.2])
    r2_g = 1.0 - np.sum((np.array(fit_y_g) - gamma_hill(np.array(fit_x_g), *popt_g)) ** 2) / np.sum((np.array(fit_y_g) - np.mean(fit_y_g)) ** 2)
    print(f"Gamma fit: g0={popt_g[0]:.4f}, x0={popt_g[1]:.4f}, p={popt_g[2]:.4f}, R^2={r2_g:.4f}")
    xg = np.geomspace(0.08, 3.4, 200)
    ax0.plot(xg, gamma_hill(xg, *popt_g), color="black", lw=1.8,
             label=rf"Fit ($R^2={r2_g:.3f}$): $\Gamma_0={popt_g[0]:.2f}, \xi_0={popt_g[1]:.2f}, p={popt_g[2]:.2f}$")
    ax0.axvline(1.0, color="gray", ls="--", lw=1.0, label=r"$z_t / d_{\mathrm{eff}} = 1$")
    ax0.set(xscale="log", xlabel=r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$",
            ylabel=r"Initial efficiency $\Gamma_{\mathrm{eff}} = (-\Delta\phi_{\mathrm{str}}/\Delta t)/P_{\mathrm{str}}$")
    ax0.set_title(r"(a) Master Efficiency Curve (Days 0.5–2.5)", fontsize=10.5, fontweight="bold")
    ax0.grid(True, which="both", alpha=0.28)
    ax0.legend(fontsize=7.8, loc="lower left")

    # Panel (b): Universal t*_1% collapse (pre-kink linear regime, covers 67/72 runs)
    fit_x_t, fit_y_t = [], []
    for fnd in ["spar", "semisub"]:
        xs_f, ys_f = [], []
        for r in rows:
            if r["foundation"] == fnd and np.isfinite(r["t1_star"]):
                xs_f.append(r["zt_over_draft"])
                ys_f.append(r["t1_star"])
        fit_x_t.extend(xs_f)
        fit_y_t.extend(ys_f)
        ax1.scatter(xs_f, ys_f, color=FOUNDATION_COLORS[fnd], marker="o" if fnd == "spar" else "s",
                    s=38, alpha=0.82, label=FOUNDATION_LABELS[fnd])

    t1_law = lambda x, t0, x0, q: t0 * (1.0 + (x / x0) ** q)
    popt_t, _ = curve_fit(t1_law, np.array(fit_x_t), np.array(fit_y_t), p0=[0.034, 1.3, 2.0])
    r2_t = 1.0 - np.sum((np.array(fit_y_t) - t1_law(np.array(fit_x_t), *popt_t)) ** 2) / np.sum((np.array(fit_y_t) - np.mean(fit_y_t)) ** 2)
    x_grid_s = np.linspace(0.0, 1.0, 2000)
    t1_univ = float(np.interp(0.99, shape_function(x_grid_s)[::-1], x_grid_s[::-1])) * A_045
    print(f"t*_1 fit (N={len(fit_x_t)}): t0={popt_t[0]:.5f}, x0={popt_t[1]:.4f}, q={popt_t[2]:.4f}, R^2={r2_t:.4f} (full-depth t*_1={t1_univ:.5f})")
    xt = np.geomspace(0.08, 3.4, 200)
    ax1.plot(xt, t1_law(xt, *popt_t), color="black", lw=1.9,
             label=rf"Master fit ($R^2={r2_t:.3f}$): $t^*_0={popt_t[0]:.3f}[1+(z_t/({popt_t[1]:.2f}d))^{{{popt_t[2]:.2f}}}]$")
    ax1.axhline(t1_univ, color="#7b3294", ls=":", lw=1.4, label=rf"Full-depth $S(t^*/A)$ ($t^*_{{1\%}}={t1_univ:.3f}$)")
    ax1.axvline(1.0, color="gray", ls="--", lw=1.0)
    ax1.set(xscale="log", xlabel=r"Normalized pycnocline depth $z_t / d_{\mathrm{eff}}$",
            ylabel=r"Dimensionless 1%-loss time $t^*_{1\%} = t_{1\%}\,P_{\mathrm{str}}/\phi(0)$")
    ax1.set_title(rf"(b) Universal $t^*_{{1\%}}$ Collapse ($N={len(fit_x_t)}/{len(rows)}$)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=7.6, loc="upper left")

    out_path = os.path.join(FIG_DIR, "floating_uniform_t1_and_efficiency.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved efficiency & t*_1% figure -> {out_path}")
    return out_path


if __name__ == "__main__":
    plot_uniform_efficiency()
