"""Validate quadratic structure drag against du/dt = F - 0.5 * Cd * str_a * u^2."""
import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset


def analytical_u(F, str_a, Cd, t):
    """Exact solution of du/dt = F - alpha * u^2 from rest (alpha = 0.5 * Cd * str_a)."""
    alpha = 0.5 * Cd * str_a
    return np.sqrt(F / alpha) * np.tanh(t * np.sqrt(F * alpha))


def run_test(make_plots: bool = True) -> bool:
    ds, _, params = open_roms_dataset("runs/test_STRUCTURE_DRAG/resolved_config.yaml")

    ts = params["time_stepping"]
    dt = ts["DT"] * ts["NHIS"]
    t = np.arange(0, ts["NTIMES"] * ts["DT"] + dt / 2, dt)
    u_ref = analytical_u(params["bodyforce"]["F_U"], params["structure"]["str_a"], params["structure"]["CD"], t)
    u_sim = ds.u.values

    assert np.allclose(u_ref[:, None, None, None], u_sim, rtol=1e-4), "Simulated u does not match analytical u"
    print("Simulated u is equal to analytical u for all grid points with relative tolerance 1e-4.")

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        th = t / 3600.0
        ax.plot(th, u_ref, label="Analytical solution", color="blue", lw=2)
        ax.plot(th, u_sim.mean(axis=(1, 2, 3)), label="Numerical solution,\ndomain mean", color="orange", ls="--", lw=2)
        ax.fill_between(
            th, u_sim.min(axis=(1, 2, 3)), u_sim.max(axis=(1, 2, 3)),
            color="orange", alpha=0.2, label="Numerical solution\ndomain spread",
        )
        ax.set(xlabel="Time (hours)", ylabel="u (m/s)",
               title="Comparison of analytical and numerical solutions for\nu given a constant body force and structure drag")
        ax.text(0.5, 0.1, r"$u(t) = \sqrt{\frac{F}{\alpha}} \tanh(t \sqrt{F \alpha}),\quad \alpha = \frac{1}{2} C_d str_a$",
                transform=ax.transAxes, fontsize=12, va="bottom", ha="center")
        ax.legend()
        ax.grid()
        fig.tight_layout()
        fig.savefig("figures/test_STRUCTURE_DRAG.png")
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
