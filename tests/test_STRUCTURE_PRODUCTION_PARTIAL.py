"""Validate steady-state TKE balance (partial-depth structure production Pd == dissipation epsilon)
for a 25 m floating structure in an unstratified column."""
import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset
from utils.diagnostics import compute_Pd, compute_epsilon


def run_test(make_plots: bool = True) -> bool:
    ds, grid, params = open_roms_dataset("runs/test_STRUCTURE_PRODUCTION_PARTIAL/resolved_config.yaml")

    Pd = compute_Pd(ds, grid, params)
    eps_rho = grid.interp(compute_epsilon(ds, params), "Z")

    EPS_int = grid.integrate(eps_rho, ("X", "Y", "Z"))
    PD_int = grid.integrate(Pd, ("X", "Y", "Z"))

    rel_err = float(np.abs(EPS_int[-1] - PD_int[-1]) / np.abs(PD_int[-1]))
    assert rel_err < 2e-2, f"Mismatch between partial-depth production and dissipation: {rel_err * 100:.2f}%"
    print(f"Partial-depth production matches dissipation within {rel_err * 100:.2f}%")

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(PD_int, label=r"Partial-depth $P_d$ (0–25 m)", color="blue")
        ax.plot(EPS_int, label=r"Domain-integrated $\epsilon$", color="orange", ls="--")
        ax.set(xlabel="Output step (hours)", ylabel=r"Domain-integrated rate (m$^5$ s$^{-3}$)",
               title="Partial-depth (25 m) structure production vs. dissipation")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig("figures/test_STRUCTURE_PRODUCTION_PARTIAL.png")
        plt.close(fig)

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true", help="Disable plotting.")
    args = parser.parse_args()
    try:
        sys.exit(0 if run_test(make_plots=not args.no_plot) else 1)
    except AssertionError as e:
        print(e)
        sys.exit(1)
