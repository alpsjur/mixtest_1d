"""Validate depth-varying UV_BODYFORCE profile against u(z, t) = U0(z) * (1 - exp(-bfrc_cd * t))."""
import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset
from utils.profiles import load_velocity_profile


def analytical_u(U0, bfrc_cd, t):
    """Exact solution of du/dt = bfrc_cd * (U0 - u) from rest."""
    return U0 * (1.0 - np.exp(-bfrc_cd * t))


def run_test(make_plots: bool = True) -> bool:
    ds, _, params = open_roms_dataset("runs/test_UV_BODYFORCE_PROFILE/resolved_config.yaml")

    ts = params["time_stepping"]
    bfrc_cd = params["bodyforce"]["BFRC_CD"]
    dt = ts["DT"] * ts["NHIS"]
    t = np.arange(0, ts["NTIMES"] * ts["DT"] + dt / 2, dt)

    profile_file = os.path.join(ROOT_DIR, params["bodyforce"]["profile_file"])
    depth, prof_u, _ = load_velocity_profile(profile_file)
    z_r = ds.z_rho.mean(dim=["eta_rho", "xi_rho"]).values
    U0_k = np.interp(-z_r, depth, prof_u)  # target per s_rho level

    u_ref = analytical_u(U0_k[None, :], bfrc_cd, t[:, None])  # (time, s_rho)
    u_sim = ds.u.values  # (time, s_rho, eta_rho, xi_u)

    # Looser tolerance because vertical GLS mixing continuously smooths the prescribed shear.
    assert np.allclose(u_ref[:, :, None, None], u_sim, rtol=2e-2, atol=1e-4), \
        "Simulated depth-varying u deviates from prescribed velocity profile"
    print("Simulated depth-varying u matches the prescribed velocity profile for all grid points with relative tolerance 2e-2.")

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        th = t / 3600.0
        u_mean = u_sim.mean(axis=(2, 3))
        cmap = plt.get_cmap("viridis")
        for k in range(ds.s_rho.size):
            color = cmap(k / max(ds.s_rho.size - 1, 1))
            ax.plot(th, u_ref[:, k], color=color, lw=2)
            ax.plot(th, u_mean[:, k], color=color, ls="--", lw=1)
        ax.set(xlabel="Time (hours)", ylabel="u (m/s)",
               title="UV_BODYFORCE velocity-shear profile test\n(solid: analytical per level, dashed: simulated, colored by depth)")
        ax.grid()
        fig.tight_layout()
        fig.savefig("figures/test_UV_BODYFORCE_PROFILE.png")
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
