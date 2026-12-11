"""Validate cosine ramp-up of structure drag against RK4 integration of
du/dt = F - fac(t) * alpha * u^2."""
import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.io import open_roms_dataset


def ramp_factor(t, T):
    """Cosine ramp factor: 0.5*(1 - cos(pi*t/T)) for t < T, else 1."""
    return np.where(t >= T, 1.0, 0.5 * (1.0 - np.cos(np.pi * t / T)))


def integrate_u(F, alpha, T_ramp, t, nsub=200):
    """Integrate du/dt = F - fac(t)*alpha*u^2 with RK4 on output times t."""
    rhs = lambda tt, u: F - float(ramp_factor(tt, T_ramp)) * alpha * u * u
    u = np.zeros_like(t)
    for n in range(1, t.size):
        h = (t[n] - t[n - 1]) / nsub
        tt, un = t[n - 1], u[n - 1]
        for _ in range(nsub):
            k1 = rhs(tt, un)
            k2 = rhs(tt + 0.5 * h, un + 0.5 * h * k1)
            k3 = rhs(tt + 0.5 * h, un + 0.5 * h * k2)
            k4 = rhs(tt + h, un + h * k3)
            un += (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            tt += h
        u[n] = un
    return u


def run_test(make_plots: bool = True) -> bool:
    ds, _, params = open_roms_dataset("runs/test_STRUCTURE_RAMP/resolved_config.yaml")

    ts = params["time_stepping"]
    F = params["bodyforce"]["F_U"]
    alpha = 0.5 * params["structure"]["CD"] * params["structure"]["str_a"]
    ramp = params["structure"]["ramp"]
    assert ramp > 0, "This test requires structure.ramp > 0"

    T_ramp = ramp * ts["DT"]
    dt = ts["DT"] * ts["NHIS"]
    t = np.arange(0, ts["NTIMES"] * ts["DT"] + dt / 2, dt)

    u_ramp = integrate_u(F, alpha, T_ramp, t)
    u_noramp = np.sqrt(F / alpha) * np.tanh(t * np.sqrt(F * alpha))
    u_sim = ds.u.values

    assert np.allclose(u_ramp[:, None, None, None], u_sim, rtol=1e-3, atol=1e-6), \
        "Simulated u does not match ramped ODE solution"
    print("Simulated u matches the ramped analytical/ODE solution (rtol 1e-3).")

    # Less drag during ramp -> higher velocity than un-ramped, decaying as flow equilibrates.
    u_mean = u_sim.mean(axis=(1, 2, 3))
    after = t > T_ramp
    assert (u_mean[after] >= u_noramp[after] - 1e-9).all(), "Ramped u should stay >= un-ramped u"
    gap = u_mean - u_noramp
    assert gap[-1] < gap.max(), "Ramp influence should decay after the ramp ends"
    print("Ramp behaviour consistent with expectation.")

    if make_plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        th = t / 3600.0
        ax.plot(th, u_noramp, label="Analytical, no ramp", color="gray")
        ax.plot(th, u_ramp, label="ODE with cosine ramp", color="blue", lw=2)
        ax.plot(th, u_mean, label="Numerical, domain mean", color="orange", ls="--", lw=2)
        ax.axvline(T_ramp / 3600.0, color="k", ls=":", label="End of ramp")
        ax.set(xlabel="Time (hours)", ylabel="u (m/s)", title="Structure drag with cosine ramp-up")
        ax.legend()
        ax.grid()
        fig.tight_layout()
        os.makedirs("figures", exist_ok=True)
        fig.savefig("figures/test_STRUCTURE_RAMP.png")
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
