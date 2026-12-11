"""
Analytical/budget test for partial-depth (floating) STRUCTURE_MIXING production
and utils.diagnostics.compute_Pd / compute_Pstr:

In an unstratified water column with a 25 m partial-depth structure (semisub
draft) and negligible shear production (realistic str_a = 7.5e-5 m^-1 so
velocity deceleration across z = -25 m is < 0.05%), domain-integrated TKE
dissipation must balance domain-integrated partial-depth structure production
P_d(z) = 0.5 * CD * str_a(z) * |u|^3 (with str_a(z) = 0 below 25 m).
"""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset
from utils.diagnostics import compute_Pd, compute_epsilon


def run_test(make_plots: bool = True) -> bool:
    experimentpath = "runs/test_STRUCTURE_PRODUCTION_PARTIAL"
    ds, grid, params = open_roms_dataset(f"{experimentpath}/resolved_config.yaml")

    # Partial-depth analytical production Pd from utils.diagnostics.compute_Pd
    # compudet from velocity field and str_a in the grid
    Pd = compute_Pd(ds, grid, params)
    eps_w = compute_epsilon(ds, params)
    eps_rho = grid.interp(eps_w, "Z")

    # Steady-state domain-integrated dissipation vs partial-depth production
    EPS_int = grid.integrate(eps_rho, ("X", "Y", "Z"))
    PD_int = grid.integrate(Pd, ("X", "Y", "Z"))

    rel_err = float(np.abs(EPS_int[-1] - PD_int[-1]) / np.abs(PD_int[-1]))
    assert rel_err < 2e-2, (
        f"Mismatch between partial-depth production and dissipation: {rel_err * 100:.2f}%"
    )

    print(
        f"Partial-depth production matches dissipation within {rel_err * 100:.2f}% "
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
