#!/usr/bin/env python3
"""Plot phi*(t) vs mixed-layer depth MLD(t) for Semisub (0-10 d) and Spar (0-30 d) (~2 s)."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(__file__)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from common import FIG_DIR, FOUNDATION_COLORS, ROOT_DIR, compute_mld_threshold
from utils.io import ensure_dir, load_yaml, open_roms_dataset, resolve_repo_path
from utils.diagnostics import compute_phi, compute_time_vector


def _load_cases(manifest_path: str, specs: list) -> dict:
    needed = {(fnd, zt, dT, u0) for fnd, zt, dT, u0, *_ in specs}
    manifest = load_yaml(resolve_repo_path(manifest_path, ROOT_DIR))["runs"]
    loaded = {}
    for r in manifest:
        m = r["params"]
        key = (m["foundation"], float(m["initial.temp_zt"]), float(m["initial.temp_dT"]), float(m["bodyforce.U0"]))
        if key not in needed:
            continue
        cfg = resolve_repo_path(r["resolved_config"], ROOT_DIR)
        if not os.path.isfile(cfg):
            continue
        ds, grid, params = open_roms_dataset(cfg)
        try:
            phi_da, _ = compute_phi(ds, grid, params)
            days = compute_time_vector(params)
            phi = np.asarray(phi_da.values, dtype=float)
            mld = compute_mld_threshold(ds, delta_sigma=0.03)
        finally:
            ds.close()
        loaded[key] = {
            "days": days,
            "phi_star": phi / phi[0],
            "mld": mld,
            "draft_eff": float(r["draft_eff_m"]),
        }
    return loaded


def _plot_panel_pair(loaded: dict, specs: list, draft_fnd: str, xlim: tuple, phi_ylim: tuple, mld_ylim: tuple,
                     title_sub: str, suptitle: str, out_name: str) -> str:
    ensure_dir(FIG_DIR)
    fig, (ax_phi, ax_z) = plt.subplots(2, 1, figsize=(8.8, 7.2), sharex=True, constrained_layout=True)
    draft_val = None

    for fnd, zt, dT, u0, col, ls, lbl, mark_cross in specs:
        rec = loaded.get((fnd, zt, dT, u0))
        if not rec:
            continue
        if fnd == draft_fnd and draft_val is None:
            draft_val = rec["draft_eff"]
        days, phi_star, mld = rec["days"], rec["phi_star"], rec["mld"]
        ax_phi.plot(days, phi_star, color=col, ls=ls, lw=2.0, label=lbl)
        ax_z.plot(days, mld, color=col, ls=ls, lw=2.0, label=lbl)

        if mark_cross and zt < rec["draft_eff"]:
            cross = np.where(mld >= rec["draft_eff"])[0]
            if len(cross):
                i1 = int(cross[0])
                if i1 > 0:
                    w = (rec["draft_eff"] - mld[i1 - 1]) / (mld[i1] - mld[i1 - 1])
                    t_c = float(days[i1 - 1] + w * (days[i1] - days[i1 - 1]))
                    p_c = float(phi_star[i1 - 1] + w * (phi_star[i1] - phi_star[i1 - 1]))
                else:
                    t_c, p_c = float(days[0]), float(phi_star[0])
                ax_phi.axvline(t_c, color=col, ls=":", lw=1.1, alpha=0.75)
                ax_z.axvline(t_c, color=col, ls=":", lw=1.1, alpha=0.75)
                ax_phi.plot(t_c, p_c, marker="o", ms=6, color=col)
                ax_z.plot(t_c, rec["draft_eff"], marker="o", ms=6, color=col)
                print(f"Kink check ({fnd} z_t={zt:.0f} m, dT={dT:g}): MLD crosses d_eff={rec['draft_eff']:.2f} m at day {t_c:.2f} (phi*={p_c:.3f})")

    if draft_val is not None:
        ax_z.axhline(draft_val, color=FOUNDATION_COLORS[draft_fnd], ls="--", lw=1.4,
                     label=rf"{draft_fnd.capitalize()} $d_{{\mathrm{{eff}}}} = {draft_val:.1f}$ m")
    for ax in (ax_phi, ax_z):
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.28)

    ax_phi.set_ylim(*phi_ylim)
    ax_phi.set_ylabel(r"Normalized PEA $\phi^*(t) = \phi(t)/\phi(0)$")
    ax_phi.set_title(rf"(a) Stratification Evolution $\phi^*(t)$ ({title_sub})", fontsize=10.5, fontweight="bold")
    ax_phi.legend(fontsize=8.2, loc="lower left")

    ax_z.invert_yaxis()
    ax_z.set_ylim(*mld_ylim)
    ax_z.set(xlabel="Time (days)", ylabel=r"Mixed-layer depth $\mathrm{MLD}(t)$ (m)")
    ax_z.set_title(rf"(b) Mixed-Layer Depth $\mathrm{{MLD}}(t)$ ($\Delta\sigma_0 = 0.03$ kg m$^{{-3}}$) vs. {draft_fnd.capitalize()} Effective Draft",
                   fontsize=10.5, fontweight="bold")
    ax_z.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold")
    out_path = os.path.join(FIG_DIR, out_name)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved kink vs MLD figure -> {out_path}")
    return out_path


def plot_kink_mld(manifest_path: str = "sweeps/floating_uniform/manifest.yaml") -> list:
    semisub_specs = [
        ("semisub", 12.0, 6.0, 0.25, "#d95f02", "-",  r"Semisub, $z_t=12$ m ($< d_{\mathrm{eff}}$)", True),
        ("semisub", 20.0, 6.0, 0.25, "#e7298a", "-",  r"Semisub, $z_t=20$ m ($< d_{\mathrm{eff}}$)", True),
        ("semisub", 25.0, 6.0, 0.25, "#7570b3", "--", r"Semisub, $z_t=25$ m ($\approx d_{\mathrm{eff}}$)", True),
        ("semisub", 35.0, 6.0, 0.25, "#66a61e", ":",  r"Semisub, $z_t=35$ m ($> d_{\mathrm{eff}}$)", False),
        ("spar",    20.0, 6.0, 0.25, "#1b6ca8", "-",  r"Spar, $z_t=20$ m ($d_{\mathrm{eff}}=125$ m)", False),
    ]
    spar_specs = [
        ("spar", 12.0, 2.0, 0.25, "#1b6ca8", "-",  r"Spar, $z_t=12$ m, $\Delta\rho=0.35$", True),
        ("spar", 20.0, 2.0, 0.25, "#2b8cbe", "--", r"Spar, $z_t=20$ m, $\Delta\rho=0.35$", True),
        ("spar", 50.0, 2.0, 0.25, "#7b3294", "-.", r"Spar, $z_t=50$ m, $\Delta\rho=0.35$", True),
        ("spar", 12.0, 6.0, 0.25, "#08306b", ":",  r"Spar, $z_t=12$ m, $\Delta\rho=1.05$", True),
    ]
    loaded = _load_cases(manifest_path, semisub_specs + spar_specs)
    out1 = _plot_panel_pair(
        loaded, semisub_specs, "semisub", xlim=(0.0, 10.0), phi_ylim=(0.70, 1.01), mld_ylim=(45.0, 0.0),
        title_sub=r"$\Delta\rho = 1.05$ kg m$^{-3}$, $U_0 = 0.25$ m s$^{-1}$",
        suptitle=r"Kink in Semisub $\phi^*(t)$ Coincides with Mixed-Layer Base Reaching Draft ($\mathrm{MLD} = d_{\mathrm{eff}}$)",
        out_name="floating_kink_vs_pycnocline_depth.png",
    )
    out2 = _plot_panel_pair(
        loaded, spar_specs, "spar", xlim=(0.0, 30.0), phi_ylim=(-0.03, 1.03), mld_ylim=(200.0, 0.0),
        title_sub=r"Spar, $U_0 = 0.25$ m s$^{-1}$",
        suptitle=r"Kink in Spar $\phi^*(t)$ Also Coincides with Mixed-Layer Base Reaching Draft ($\mathrm{MLD} = 125$ m)",
        out_name="floating_kink_vs_mld_spar.png",
    )
    return [out1, out2]


if __name__ == "__main__":
    plot_kink_mld()
