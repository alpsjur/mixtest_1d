#!/usr/bin/env python3
"""Depth-dependence investigation for STRUCTURE_MIXING dimensional analysis.

Compares the original pycnocline length-scale normalization
    t*_pyc = t * P_str / (g * delta_rho * L_pyc^2)
against the exact initial-PEA normalization
    t*_phi = t * P_str / phi(0)
and diagnoses the residual physical depth/regime dependence via the
dimensionless Ozmidov-to-pycnocline ratio
    Pi_L = P_d / (g'^(3/2) * L_pyc^(1/2)) = (L_O / L_pyc)^2.

Usage:
    python analysis/depth_dependence.py [--save]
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
from utils.constants import G, RHO0
from utils.theory import analytic_mixing_timescale
from mixing_timescale import mixing_timescale, pycnocline_length_scale, _get_cmap
from predict_pea import A_c4_model, shape_function, PHI_STAR_MIX_THRESHOLD

MANIFESTS = {
    "pilot_str_a": "sweeps/pilot_str_a/manifest.yaml",
    "dimensional_scaling": "sweeps/dimensional_scaling/manifest.yaml",
    "c4_scaling": "sweeps/c4_scaling/manifest.yaml",
    "depth_c4_scaling": "sweeps/depth_c4_scaling/manifest.yaml",
    "depth_controls": "sweeps/depth_controls/manifest.yaml",
    "depth_res_check": "sweeps/depth_res_check/manifest.yaml",
}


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


def load_sweep_metrics(sweep_key: str) -> list:
    """Compute extended mixing-timescale and depth-scaling metrics for one sweep."""
    manifest_path = os.path.join(ROOT_DIR, MANIFESTS[sweep_key])
    if not os.path.isfile(manifest_path):
        return []
    rows = []
    for r in load_yaml(manifest_path).get("runs", []):
        resolved = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(resolved):
            continue
        try:
            res = mixing_timescale(resolved, length_scale="pycnocline",
                                   mix_threshold=PHI_STAR_MIX_THRESHOLD)
        except Exception as e:
            print(f"Skipping {r.get('run_name')}: {e}")
            continue

        p = res["params"]
        H0 = float(p["grid"]["H0"])
        N_z = int(p["grid"]["N"])
        zt = float(p["initial"]["temp_zt"])
        ht = float(p["initial"]["temp_ht"])
        dT = float(p["initial"]["temp_dT"])
        c4 = float(p["structure"]["c4"])
        CD = float(p["structure"]["CD"])
        str_a = float(p["structure"]["str_a"])
        U0 = float(p["bodyforce"]["U0"])

        L = pycnocline_length_scale(p)
        th = analytic_mixing_timescale(p)
        phi0 = float(res["phi"][0])
        phi0_2l = 0.5 * G * th["delta_rho"] * L ** 2
        gprime = G * th["delta_rho"] / RHO0
        Pd = th["Pd"]

        t_sec = res["days"] * 86400.0
        t_phi = t_sec * res["Pstr_diag"] / phi0
        ps = res["phi_star"]

        t_phi_01 = _interp_crossing(t_phi, ps, PHI_STAR_MIX_THRESHOLD)
        t_phi_20 = _interp_crossing(t_phi, ps, 0.20)
        t_phi_50 = _interp_crossing(t_phi, ps, 0.50)
        t_phi_80 = _interp_crossing(t_phi, ps, 0.80)
        t_phi_30 = _interp_crossing(t_phi, ps, 0.30)
        gamma_mid = (0.80 - 0.30) / (t_phi_30 - t_phi_80) if (t_phi_30 > t_phi_80) else float("nan")

        # Dimensionless Ozmidov-to-pycnocline and Ozmidov-to-depth ratios:
        # Pi_L = (L_O / L_pyc)^2 = P_d / (g'^(3/2) * L_pyc^(1/2))
        Pi_L = Pd / (gprime ** 1.5 * L ** 0.5)
        Pi_H = Pd / (gprime ** 1.5 * H0 ** 0.5)

        rows.append({
            "sweep": sweep_key,
            "run_name": r.get("run_name"),
            "H0": H0,
            "N_z": N_z,
            "zt": zt,
            "zt_frac": zt / H0,
            "ht": ht,
            "ht_frac": ht / H0,
            "dT": dT,
            "c4": c4,
            "CD": CD,
            "str_a": str_a,
            "U0": U0,
            "L_pyc": L,
            "phi0": phi0,
            "phi0_ratio": phi0 / phi0_2l,
            "t_star_pyc": float(res["t_star_mix"]),
            "t_star_phi": t_phi_01,
            "t_star_phi_20": t_phi_20,
            "t_star_phi_50": t_phi_50,
            "gamma_mid": gamma_mid,
            "Pi_L": Pi_L,
            "Pi_H": Pi_H,
            "t_phi_series": t_phi,
            "phi_star_series": ps,
        })
    return rows


def fit_A_phi(rows: list) -> dict:
    """Fit A_phi(c4) = a0 + a1*c4 + a2*c4^2 + a3*c4^n to t*_phi from c4_scaling."""
    by_c4 = defaultdict(list)
    for r in rows:
        by_c4[r["c4"]].append(r["t_star_phi"])
    c4_vals = np.array(sorted(by_c4))
    A_vals = np.array([np.mean(by_c4[c]) for c in c4_vals])
    popt, _ = curve_fit(A_c4_model, c4_vals, A_vals, p0=[4.9, 0.0, 0.5, 2.2, 15.0], maxfev=20000)
    rmse = float(np.sqrt(np.mean((A_c4_model(c4_vals, *popt) - A_vals) ** 2)))
    return {
        **dict(zip(("a0", "a1", "a2", "a3", "n"), (float(v) for v in popt))),
        "rmse": rmse,
        "rel_rmse": rmse / float(np.mean(A_vals)),
        "c4_vals": c4_vals,
        "A_vals": A_vals,
    }


def _cv(vals) -> tuple:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    m = float(np.mean(arr))
    s = float(np.std(arr))
    return m, s, s / m if m != 0 else float("nan")


def print_summary(all_data: dict, A_phi_fit: dict):
    print("\n================ 1. c4_scaling: H0=75 vs H0=150 ================")
    by_c4 = defaultdict(dict)
    for r in all_data["c4_scaling"]:
        by_c4[r["c4"]][r["H0"]] = r
    print(f"{'c4':>6s} | {'t*_pyc(75)':>10s} {'t*_pyc(150)':>11s} {'ratio':>7s} | {'t*_phi(75)':>10s} {'t*_phi(150)':>11s} {'ratio':>7s}")
    ratios_pyc, ratios_phi = [], []
    for c4 in sorted(by_c4):
        r75, r150 = by_c4[c4][75.0], by_c4[c4][150.0]
        rp = r150["t_star_pyc"] / r75["t_star_pyc"]
        rf = r150["t_star_phi"] / r75["t_star_phi"]
        ratios_pyc.append(rp)
        ratios_phi.append(rf)
        print(f"{c4:6.3f} | {r75['t_star_pyc']:10.4f} {r150['t_star_pyc']:11.4f} {rp:7.4f} | "
              f"{r75['t_star_phi']:10.4f} {r150['t_star_phi']:11.4f} {rf:7.4f}")
    print(f"Mean ratio (150/75): t*_pyc = {np.mean(ratios_pyc):.4f} (range {min(ratios_pyc):.4f}-{max(ratios_pyc):.4f}), "
          f"t*_phi = {np.mean(ratios_phi):.4f} (range {min(ratios_phi):.4f}-{max(ratios_phi):.4f})")

    print("\n================ 2. depth_c4_scaling (H0=40..300 m) ================")
    dc = all_data["depth_c4_scaling"]
    for c4 in sorted({r["c4"] for r in dc}):
        sub = [r for r in dc if r["c4"] == c4]
        mp, sp, cvp = _cv([r["t_star_pyc"] for r in sub])
        mf, sf, cvf = _cv([r["t_star_phi"] for r in sub])
        mg, sg, cvg = _cv([r["gamma_mid"] for r in sub])
        print(f"c4={c4:.2f} (n={len(sub)}): t*_pyc={mp:.4f}+/-{sp:.4f} (CV={cvp:.4f}) | "
              f"t*_phi={mf:.4f}+/-{sf:.4f} (CV={cvf:.4f}) | Gamma_mid={mg:.4f}+/-{sg:.4f} (CV={cvg:.4f})")
        for zf in [0.5, 0.3]:
            s2 = sorted([r for r in sub if abs(r["zt_frac"] - zf) < 0.02], key=lambda x: x["H0"])
            vals_pyc = ", ".join(f"{r['H0']:.0f}:{r['t_star_pyc']:.3f}" for r in s2)
            vals_phi = ", ".join(f"{r['H0']:.0f}:{r['t_star_phi']:.3f}" for r in s2)
            print(f"  zt/H0={zf:.1f} t*_pyc: {vals_pyc}")
            print(f"  zt/H0={zf:.1f} t*_phi: {vals_phi}")

    print("\n================ 3. Controls: temp_ht and N=80 ================")
    # Combine zt/H0=0.5 runs from depth_c4_scaling (ht=10) and depth_controls (ht=5,20)
    ht_rows = [r for r in dc if abs(r["zt_frac"] - 0.5) < 0.02 and r["c4"] in (0.45, 0.95) and r["H0"] in (40, 75, 150, 300)]
    ht_rows += all_data["depth_controls"]
    for c4 in [0.45, 0.95]:
        print(f"  -- temp_ht sweep (c4={c4}, zt/H0=0.5) --")
        for H0 in [40.0, 75.0, 150.0, 300.0]:
            s = sorted([r for r in ht_rows if r["c4"] == c4 and r["H0"] == H0], key=lambda x: x["ht"])
            parts = [f"ht={r['ht']:4.1f}(r={r['phi0_ratio']:.3f}): pyc={r['t_star_pyc']:.3f}, phi={r['t_star_phi']:.3f}" for r in s]
            print(f"    H0={H0:5.1f}: " + " | ".join(parts))

    print("  -- Vertical resolution N=40 vs N=80 (ht=10, zt/H0=0.5) --")
    for r80 in all_data["depth_res_check"]:
        r40 = next((r for r in dc if r["H0"] == r80["H0"] and abs(r["zt_frac"] - 0.5) < 0.02 and r["c4"] == r80["c4"]), None)
        if r40:
            diff_pct = 100.0 * (r80["t_star_phi"] - r40["t_star_phi"]) / r40["t_star_phi"]
            print(f"    H0={r80['H0']:5.1f} c4={r80['c4']:.2f}: N=40 t*_phi={r40['t_star_phi']:.4f}, "
                  f"N=80 t*_phi={r80['t_star_phi']:.4f} ({diff_pct:+.2f}%)")

    print("\n================ 4. A_phi(c4) fit & Universal Collapse ================")
    print(f"A_phi(c4) fit (c4_scaling): a0={A_phi_fit['a0']:.6f}, a1={A_phi_fit['a1']:.6f}, "
          f"a2={A_phi_fit['a2']:.6f}, a3={A_phi_fit['a3']:.6f}, n={A_phi_fit['n']:.6f} "
          f"(rel RMSE={A_phi_fit['rel_rmse']*100:.3f}%)")

    fit_p = {k: A_phi_fit[k] for k in ("a0", "a1", "a2", "a3", "n")}
    # Original A(c4) params from predict_pea.py
    from predict_pea import DEFAULT_A_C4_PARAMS

    sets = {
        "Original 152 runs": all_data["pilot_str_a"] + all_data["dimensional_scaling"] + all_data["c4_scaling"],
        "depth_c4_scaling (60 runs)": all_data["depth_c4_scaling"],
        "depth_controls (16 runs)": all_data["depth_controls"],
        "All 234 runs": sum(all_data.values(), []),
    }
    for label, subset in sets.items():
        x_pyc = [r["t_star_pyc"] / A_c4_model(r["c4"], **DEFAULT_A_C4_PARAMS) for r in subset]
        x_phi = [r["t_star_phi"] / A_c4_model(r["c4"], **fit_p) for r in subset]
        mp, sp, cvp = _cv(x_pyc)
        mf, sf, cvf = _cv(x_phi)
        print(f"  {label:28s}: t*_pyc/A(c4)={mp:.4f}+/-{sp:.4f} (CV={cvp:.4f}) | "
              f"t*_phi/A_phi(c4)={mf:.4f}+/-{sf:.4f} (CV={cvf:.4f})")

    # Check single-parameter Pi_L correction: x_corr = t*_phi / (A_phi_0(c4) * (1 + beta * Pi_L))
    all_runs = sets["All 234 runs"]
    x_phi_all = np.array([r["t_star_phi"] / A_c4_model(r["c4"], **fit_p) for r in all_runs])
    Pi_L_all = np.array([r["Pi_L"] for r in all_runs])
    b, a = np.polyfit(Pi_L_all, x_phi_all, 1)
    beta = b / a
    x_corr = x_phi_all / (a * (1.0 + beta * Pi_L_all))
    mc, sc, cvc = _cv(x_corr)
    corr_r = float(np.corrcoef(Pi_L_all, x_phi_all)[0, 1])
    print(f"\n  Simple Pi_L correction across ALL {len(all_runs)} runs:")
    print(f"    t*_phi / A_phi(c4) ~= {a:.4f} * (1 + {beta:.1f} * Pi_L)  [r = {corr_r:+.4f}]")
    print(f"    Residual CV after Pi_L correction: {cvc:.4f} (down from {_cv(x_phi_all)[2]:.4f})")


def make_figures(all_data: dict, A_phi_fit: dict, out_dir: str):
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    cmap = _get_cmap()
    fit_p = {k: A_phi_fit[k] for k in ("a0", "a1", "a2", "a3", "n")}

    # --- Fig 1: c4_scaling H0=75 vs H0=150 under t*_pyc vs t*_phi ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for H0, color, marker in [(75.0, cmap(0.15), "o"), (150.0, cmap(0.80), "s")]:
        sub = sorted([r for r in all_data["c4_scaling"] if r["H0"] == H0], key=lambda x: x["c4"])
        c4s = [r["c4"] for r in sub]
        axes[0].plot(c4s, [r["t_star_pyc"] for r in sub], marker=marker, color=color, label=f"H0={H0:.0f} m (zt={sub[0]['zt']:.0f} m)")
        axes[1].plot(c4s, [r["t_star_phi"] for r in sub], marker=marker, color=color, label=f"H0={H0:.0f} m (zt={sub[0]['zt']:.0f} m)")
    axes[0].set(xlabel=r"$c_4$", ylabel=r"$t^*_{\mathrm{mix}} = t_{\mathrm{mix}} P_{\mathrm{str}} / (g \Delta\rho L_{\mathrm{pyc}}^2)$",
                title=r"Original $L_{\mathrm{pyc}}$ scaling (+4.0–5.7% offset)")
    axes[1].set(xlabel=r"$c_4$", ylabel=r"$t^*_{\phi,\mathrm{mix}} = t_{\mathrm{mix}} P_{\mathrm{str}} / \phi(0)$",
                title=r"Exact initial-PEA $\phi(0)$ scaling (<1.3% offset)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "depth_dep_c4_scaling_comparison.png"), dpi=150)
    plt.close(fig)

    # --- Fig 2: depth_c4_scaling across H0=40..300 m ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    dc = all_data["depth_c4_scaling"]
    c4_list = sorted({r["c4"] for r in dc})
    for i, c4 in enumerate(c4_list):
        color = cmap(i / max(len(c4_list) - 1, 1))
        for zf, ls, mk in [(0.5, "-", "o"), (0.3, "--", "^")]:
            sub = sorted([r for r in dc if r["c4"] == c4 and abs(r["zt_frac"] - zf) < 0.02], key=lambda x: x["H0"])
            H0s = [r["H0"] for r in sub]
            lbl = f"c4={c4:.2f}" if zf == 0.5 else None
            axes[0].plot(H0s, [r["t_star_pyc"] for r in sub], ls=ls, marker=mk, color=color, label=lbl, alpha=0.9)
            axes[1].plot(H0s, [r["t_star_phi"] for r in sub], ls=ls, marker=mk, color=color, label=lbl, alpha=0.9)
    axes[0].set(xlabel=r"Water depth $H_0$ (m)", ylabel=r"$t^*_{\mathrm{mix}}$ ($L_{\mathrm{pyc}}$)",
                title=r"Original $L_{\mathrm{pyc}}$ scaling (solid: $z_t/H_0=0.5$, dashed: $0.3$)")
    axes[1].set(xlabel=r"Water depth $H_0$ (m)", ylabel=r"$t^*_{\phi,\mathrm{mix}} = t_{\mathrm{mix}} P_{\mathrm{str}} / \phi(0)$",
                title=r"Exact initial-PEA $\phi(0)$ scaling (solid: $z_t/H_0=0.5$, dashed: $0.3$)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "depth_dep_H0_curves.png"), dpi=150)
    plt.close(fig)

    # --- Fig 3: Controls (temp_ht and N=80) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ht_rows = [r for r in dc if abs(r["zt_frac"] - 0.5) < 0.02 and r["c4"] == 0.45 and r["H0"] in (40, 75, 150, 300)]
    ht_rows += [r for r in all_data["depth_controls"] if r["c4"] == 0.45]
    for i, ht in enumerate([5.0, 10.0, 20.0]):
        color = cmap(i / 2.0 * 0.8 + 0.1)
        sub = sorted([r for r in ht_rows if r["ht"] == ht], key=lambda x: x["H0"])
        H0s = [r["H0"] for r in sub]
        axes[0].plot(H0s, [r["t_star_pyc"] for r in sub], "--s", color=color, alpha=0.55, label=f"$t^*_{{pyc}}$ ($h_t={ht:.0f}$ m)")
        axes[0].plot(H0s, [0.5 * r["t_star_phi"] for r in sub], "-o", color=color, lw=2, label=f"$\\frac{{1}}{{2}} t^*_\\phi$ ($h_t={ht:.0f}$ m)")
    axes[0].set(xlabel=r"$H_0$ (m)", ylabel=r"Dimensionless mixing time ($c_4=0.45$)",
                title=r"Thermocline thickness control ($z_t/H_0=0.5$)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, ncol=2)

    # Right panel: N=40 vs N=80
    for i, c4 in enumerate([0.45, 0.95]):
        color = cmap(0.2 + 0.6 * i)
        s80 = sorted([r for r in all_data["depth_res_check"] if r["c4"] == c4], key=lambda x: x["H0"])
        s40 = sorted([r for r in dc if r["c4"] == c4 and abs(r["zt_frac"] - 0.5) < 0.02 and r["H0"] in (40, 150, 300)], key=lambda x: x["H0"])
        axes[1].plot([r["H0"] for r in s40], [r["t_star_phi"] for r in s40], "-o", color=color, label=f"N=40, c4={c4}")
        axes[1].plot([r["H0"] for r in s80], [r["t_star_phi"] for r in s80], "--^", color=color, label=f"N=80, c4={c4}")
    axes[1].set(xlabel=r"$H_0$ (m)", ylabel=r"$t^*_{\phi,\mathrm{mix}}$",
                title=r"Vertical resolution control ($h_t=10$ m, $z_t/H_0=0.5$)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "depth_dep_controls_ht_res.png"), dpi=150)
    plt.close(fig)

    # --- Fig 4: Physical mechanism (Pi_L collapse + linear-phase vs tail curves) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    all_runs = sum(all_data.values(), [])
    for idx, c4 in enumerate([0.45, 0.95]):
        color = cmap(0.2 + 0.6 * idx)
        sub = [r for r in all_runs if abs(r["c4"] - c4) < 1e-6]
        pis = np.array([r["Pi_L"] for r in sub])
        tfs = np.array([r["t_star_phi"] for r in sub])
        axes[0].scatter(pis * 1e3, tfs, s=22, alpha=0.75, color=color, label=f"$c_4={c4}$ (n={len(sub)})")
        b, a = np.polyfit(pis, tfs, 1)
        px = np.linspace(0, pis.max() * 1.05, 100)
        axes[0].plot(px * 1e3, a + b * px, color=color, lw=1.8, ls="--")
    axes[0].set(xlabel=r"$10^3 \, \Pi_L = 10^3 \, (L_O / L_{\mathrm{pyc}})^2 = 10^3 \, P_d / (g'^{3/2} L_{\mathrm{pyc}}^{1/2})$",
                ylabel=r"$t^*_{\phi,\mathrm{mix}} = t_{\mathrm{mix}} P_{\mathrm{str}} / \phi(0)$",
                title=r"Residual spread collapses onto $\Pi_L = (L_O/L_{\mathrm{pyc}})^2$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Right panel: representative phi*(t*_phi) curves at c4=0.45 spanning Pi_L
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
            axes[1].plot(r["t_phi_series"], r["phi_star_series"], lw=1.8, color=cmap(i / 3.0 * 0.85 + 0.05), label=lbl)
    axes[1].axhline(0.01, color="k", ls=":", lw=1, label=r"$\phi^*=0.01$ threshold")
    axes[1].set(xlim=(0, 6.2), ylim=(-0.02, 1.03),
                xlabel=r"$t^*_\phi = t \, P_{\mathrm{str}} / \phi(0)$",
                ylabel=r"$\phi^*(t) = \phi(t) / \phi(0)$",
                title=r"Same linear-phase $\Gamma_{\mathrm{eff}}$, longer late-stage tail at high $\Pi_L$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "depth_dep_mechanism_PiL.png"), dpi=150)
    plt.close(fig)

    # --- Fig 5: Universal collapse across all 234 runs ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    c4s_all = [r["c4"] for r in all_runs]
    norm = plt.Normalize(vmin=min(c4s_all), vmax=max(c4s_all))
    # Compute Pi_L linear correction factor
    x_phi_all = np.array([r["t_star_phi"] / A_c4_model(r["c4"], **fit_p) for r in all_runs])
    Pi_L_all = np.array([r["Pi_L"] for r in all_runs])
    b, a = np.polyfit(Pi_L_all, x_phi_all, 1)
    beta = b / a

    for r in sorted(all_runs, key=lambda x: x["c4"]):
        color = cmap(norm(r["c4"]))
        A_val = A_c4_model(r["c4"], **fit_p)
        axes[0].plot(r["t_phi_series"] / A_val, r["phi_star_series"], color=color, lw=0.7, alpha=0.45)
        axes[1].plot(r["t_phi_series"] / (A_val * a * (1.0 + beta * r["Pi_L"])), r["phi_star_series"], color=color, lw=0.7, alpha=0.45)

    x_line = np.linspace(0, 1.3, 200)
    for ax, title, xlabel in [
        (axes[0], f"All {len(all_runs)} runs: $t^*_\\phi / A_\\phi(c_4)$", r"$t^*_\phi / A_\phi(c_4)$"),
        (axes[1], f"All {len(all_runs)} runs: with $(1 + {beta:.0f}\\,\\Pi_L)$ correction", r"$t^*_\phi / [A_{\phi,0}(c_4)(1 + \beta \Pi_L)]$"),
    ]:
        ax.plot(x_line, shape_function(x_line), "k-", lw=2.2, label=r"$S(x)=\mathrm{clip}(1-0.99x, 0, 1)$")
        ax.axvline(1.0, color="k", ls="--", lw=1)
        ax.axhline(0.0, color="k", ls=":", lw=1)
        ax.set(xlim=(0, 1.3), ylim=(-0.02, 1.03), xlabel=xlabel, ylabel=r"$\phi(t)/\phi(0)$", title=title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "depth_dep_universal_collapse.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved 5 figures to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Save figures to figures/")
    args = parser.parse_args()

    all_data = {}
    for key in MANIFESTS:
        all_data[key] = load_sweep_metrics(key)
        print(f"Loaded {key:22s}: {len(all_data[key])} runs")

    A_phi_fit = fit_A_phi(all_data["c4_scaling"])
    print_summary(all_data, A_phi_fit)

    if args.save:
        make_figures(all_data, A_phi_fit, os.path.join(ROOT_DIR, "figures"))


if __name__ == "__main__":
    main()
