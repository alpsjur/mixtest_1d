"""
Analytical/budget test for partial-depth (floating) STRUCTURE_MIXING production
and utils.compute_Pd / compute_Pstr:

In an unstratified water column with a 25 m partial-depth structure (semisub
draft) and negligible shear production (realistic str_a = 7.5e-5 m^-1 so
velocity deceleration across z = -25 m is < 0.05%), domain-integrated TKE
dissipation must balance domain-integrated partial-depth structure production
P_d(z) = 0.5 * CD * str_a(z) * |u|^3 (with str_a(z) = 0 below 25 m), and must
be ~(26.23 / 200) ~= 0.131x of the naive full-depth value.
"""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.utils import (
    open_roms_dataset,
    compute_Pd,
    compute_Pstr,
    compute_epsilon,
    partial_depth_power_estimate,
)


def run_test(make_plots: bool = True) -> bool:
    experimentpath = "runs/test_STRUCTURE_PRODUCTION_PARTIAL"
    ds, grid, params = open_roms_dataset(f"{experimentpath}/resolved_config.yaml")

    # Partial-depth Pd from utils.compute_Pd (reads 3D str_a from grd.nc)
    Pd = compute_Pd(ds, grid, params)
    eps_w = compute_epsilon(ds, params)
    eps_rho = grid.interp(eps_w, "Z")

    # Verify Pd is strictly zero below depth_zero_below (25 m)
    z_rho = ds["z_rho"]
    deep_Pd_max = float(np.abs(Pd.where((-z_rho) > 25.0)).max())
    assert deep_Pd_max == 0.0, f"Expected Pd == 0 below 25 m, got max={deep_Pd_max}"

    # Steady-state domain-integrated dissipation vs partial-depth production
    EPS_int = grid.integrate(eps_rho, ("X", "Y", "Z"))
    PD_int = grid.integrate(Pd, ("X", "Y", "Z"))

    rel_err = float(np.abs(EPS_int[-1] - PD_int[-1]) / np.abs(PD_int[-1]))
    assert rel_err < 2e-2, (
        f"Mismatch between partial-depth production and dissipation: {rel_err * 100:.2f}%"
    )

    # Also verify partial_depth_power_estimate matches compute_Pstr to < 0.5%
    Pstr_diag = float(compute_Pstr(ds, grid, params).isel(ocean_time=-1))
    est = partial_depth_power_estimate(params)
    pstr_err = abs(Pstr_diag - est["Pstr"]) / est["Pstr"]
    assert pstr_err < 5e-3, (
        f"Mismatch between compute_Pstr ({Pstr_diag:.6g}) and "
        f"partial_depth_power_estimate ({est['Pstr']:.6g}): {pstr_err * 100:.3f}%"
    )

    print(
        f"Partial-depth production matches dissipation within {rel_err * 100:.2f}% "
        f"and theoretical Pstr within {pstr_err * 100:.3f}% (draft_eff={est['draft_eff']:.2f} m)."
    )

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(PD_int, label=r"Partial-depth $P_d$ (0–25 m)", color="blue")
        ax.plot(EPS_int, label=r"Domain-integrated $\epsilon$", color="orange", linestyle="--")
        ax.set_xlabel("Output step (hours)")
        ax.set_ylabel(r"Domain-integrated rate (m$^5$ s$^{-3}$)")
        ax.set_title("Partial-depth (25 m) structure production vs. dissipation")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig("figures/test_STRUCTURE_PRODUCTION_PARTIAL.png")
        plt.close(fig)

    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    try:
        ok = run_test(make_plots=not args.no_plot)
        sys.exit(0 if ok else 1)
    except AssertionError as e:
        print(str(e))
        sys.exit(1)
