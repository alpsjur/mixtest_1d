"""
The idea if this test is to see if the production term
in STRUCTURE_MIXING balance dissipation in steady state,
when no other production term is present (i.e. no shear, 
no stratification).
"""

import numpy as np
import os
import sys

THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset
from utils.diagnostics import compute_Pd, compute_epsilon


def run_test(make_plots: bool = True) -> bool:
    experimentpath = "runs/test_STRUCTURE_PRODUCTION"
    ds, grid, params = open_roms_dataset(f"{experimentpath}/resolved_config.yaml")

    # Compute analytical production based on model velocity
    Pd = compute_Pd(ds, grid, params)

    # Compute dissipation from the model
    eps_w = compute_epsilon(ds, params)
    eps_rho = grid.interp(eps_w, "Z")

    # Integrate over the domain to get total production and dissipation
    EPS_int = grid.integrate(eps_rho, ("X", "Y", "Z"))
    PD_int = grid.integrate(Pd, ("X", "Y", "Z"))

    # Check that the domain integrated production and dissipation terms are equal
    # in steady state up to 2 percent tolerance
    diff = np.abs(EPS_int[-1] - PD_int[-1])
    accuracy = diff / np.abs(PD_int[-1])
    assert accuracy < 2e-2, (
        f"Mismatch between domain integrated production and dissipation terms: "
        f"{accuracy * 100:.2f}%"
    )
    print(
        f"Domain integrated production and dissipation terms are equal in steady state "
        f"with {accuracy * 100:.2f}% tolerance."
    )

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(PD_int, label=r'Analytical $P_d$', color='blue')
        ax.plot(EPS_int, label=r'Numerical $\epsilon$', color='orange', linestyle='--')
        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('Domain integrated values')
        ax.legend()
        ax.set_title('Comparing domain integrated structure production\nand dissipation terms for shear free, unstratified flow')
        ax.grid()
        fig.tight_layout()
        fig.savefig("figures/test_STRUCTURE_PRODUCTION.png")
        plt.close(fig)

    return True


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-plot", action="store_true", help="Disable plotting (useful in CI)."
    )
    args = parser.parse_args()

    try:
        ok = run_test(make_plots=not args.no_plot)
        sys.exit(0 if ok else 1)
    except AssertionError as e:
        print(str(e))
        sys.exit(1)