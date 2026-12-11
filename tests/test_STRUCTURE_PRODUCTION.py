"""Validate steady-state TKE balance (structure production Pd == dissipation epsilon)
in a shear-free, unstratified column."""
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
    ds, grid, params = open_roms_dataset("runs/test_STRUCTURE_PRODUCTION/resolved_config.yaml")

    Pd = compute_Pd(ds, grid, params)
    eps_rho = grid.interp(compute_epsilon(ds, params), "Z")

    EPS_int = grid.integrate(eps_rho, ("X", "Y", "Z"))
    PD_int = grid.integrate(Pd, ("X", "Y", "Z"))

    accuracy = float(np.abs(EPS_int[-1] - PD_int[-1]) / np.abs(PD_int[-1]))
    assert accuracy < 2e-2, f"Mismatch between domain integrated production and dissipation: {accuracy * 100:.2f}%"
    print(f"Domain integrated production and dissipation terms are equal in steady state with {accuracy * 100:.2f}% tolerance.")

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(PD_int, label=r"Analytical $P_d$", color="blue")
        ax.plot(EPS_int, label=r"Numerical $\epsilon$", color="orange", ls="--")
        ax.set(xlabel="Time (hours)", ylabel="Domain integrated values",
               title="Comparing domain integrated structure production\nand dissipation terms for shear free, unstratified flow")
        ax.legend()
        ax.grid()
        fig.tight_layout()
        fig.savefig("figures/test_STRUCTURE_PRODUCTION.png")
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
