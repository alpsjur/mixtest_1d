"""Pre-run analytic estimators for steady speed, structure-drag power extraction,
and mixing timescale (Carpenter et al. 2016; Rennau, Schimmels & Burchard 2012)."""
import numpy as np

from utils.constants import G, RHO0, R0, TCOEF
from utils.grid import compute_depths
from utils.profiles import resolve_velocity_profile
from utils.io import repo_root_from_cfg


def analytic_mixing_timescale(cfg: dict) -> dict:
    """Pre-run mixing timescale tau_mix = g * delta_rho * H^2 / P_str [s] for a
    full-depth structure under steady 1D body-force / quadratic-drag balance.

    Parameters: cfg (dict) -- resolved run config.
    Returns: dict with keys u_inf [m/s], Pd [m2/s3], Pstr [W/m2], delta_rho [kg/m3], tau_mix [s].
    """
    CD = float(cfg["structure"]["CD"])
    str_a = float(cfg["structure"]["str_a"])
    depth_zero_below = float(cfg["structure"]["depth_zero_below"])
    H0 = float(cfg["grid"]["H0"])
    bf = cfg["bodyforce"]
    temp_dT = float(cfg["initial"]["temp_dT"])

    # Guard against silent physics mismatches with the full-depth 1D assumptions.
    if depth_zero_below < H0:
        raise ValueError("analytic_mixing_timescale requires full-depth str_a (depth_zero_below >= H0).")
    c4 = cfg.get("structure", {}).get("c4")
    c1 = cfg.get("GLS", {}).get("C1")
    if c4 is not None and c1 is not None and float(c4) > float(c1):
        raise ValueError(f"structure.c4 ({c4}) > GLS.C1 ({c1}) is outside the validated regime.")

    a = 0.5 * CD * str_a
    mode = bf.get("mode")
    if mode == "uniform":
        U0 = float(bf["U0"])
        BFRC_CD = float(bf["BFRC_CD"])
        if abs(float(bf.get("V0", 0.0))) > 0.0:
            raise ValueError("analytic_mixing_timescale assumes V0 == 0.")
        # Positive root of BFRC_CD * (U0 - u) = a * u^2 (written to avoid cancellation).
        u_inf = (2.0 * BFRC_CD * U0) / (BFRC_CD + np.sqrt(BFRC_CD ** 2 + 4.0 * a * BFRC_CD * U0))
    elif mode == "force":
        F_U = float(bf.get("F_U", 0.0))
        BFRC_CD = float(bf.get("BFRC_CD", 0.0))
        if abs(float(bf.get("F_V", 0.0))) > 0.0:
            raise ValueError("analytic_mixing_timescale assumes F_V == 0.")
        # Positive root of F_U - BFRC_CD * u = a * u^2.
        u_inf = (2.0 * F_U) / (BFRC_CD + np.sqrt(BFRC_CD ** 2 + 4.0 * a * F_U))
    else:
        raise ValueError(f"Unsupported bodyforce.mode={mode!r}.")

    Pd = a * u_inf ** 3
    Pstr = RHO0 * H0 * Pd
    delta_rho = R0 * TCOEF * temp_dT
    tau_mix = G * delta_rho * H0 ** 2 / Pstr

    return {
        "u_inf": u_inf,
        "Pd": Pd,
        "Pstr": Pstr,
        "delta_rho": delta_rho,
        "tau_mix": tau_mix,
    }


def partial_depth_power_estimate(cfg: dict) -> dict:
    """Layer-by-layer steady inviscid estimate of structure power extraction and
    mixing timescales for partial-depth structures and uniform/profile currents.

    Parameters: cfg (dict) -- resolved run config.
    Returns: dict with z_r, dz, str_a_z, draft_eff, s_target, s_inf, Pd_z, Pstr,
             delta_rho, L_pyc, phi0_twolayer, tau_mix_H0, tau_mix_pyc.
    """
    H0 = float(cfg["grid"]["H0"])
    N = int(cfg["grid"]["N"])
    v = cfg["vertical"]
    z_r_3d, z_w_3d = compute_depths(np.array([[H0]]), float(v["HC"]), float(v["THETA_S"]), float(v["THETA_B"]), N)
    z_r = z_r_3d[:, 0, 0]
    dz = np.diff(z_w_3d[:, 0, 0])

    CD = float(cfg["structure"]["CD"])
    str_a_val = float(cfg["structure"]["str_a"])
    depth_zero_below = float(cfg["structure"].get("depth_zero_below", 1.0e9))
    in_struct = (-z_r) <= depth_zero_below
    str_a_z = np.where(in_struct, str_a_val, 0.0)
    draft_eff = float(dz[in_struct].sum()) if str_a_val > 0 else 0.0

    bf = cfg["bodyforce"]
    mode = bf.get("mode", "uniform")
    BFRC_CD = float(bf.get("BFRC_CD", 0.0))
    a_z = 0.5 * CD * str_a_z

    # Local balance per layer (neglecting vertical viscous momentum transfer across draft base).
    if mode in ("uniform", "profile"):
        z_col = z_r[:, np.newaxis, np.newaxis]
        u_t, v_t = resolve_velocity_profile(bf, z_col, z_col, repo_root=repo_root_from_cfg(cfg))
        s_target = np.hypot(u_t[:, 0, 0], v_t[:, 0, 0])
        if BFRC_CD > 0.0:
            s_inf = np.where(
                a_z > 0.0,
                (2.0 * BFRC_CD * s_target)
                / (BFRC_CD + np.sqrt(BFRC_CD ** 2 + 4.0 * a_z * BFRC_CD * s_target)),
                s_target,
            )
        else:
            s_inf = np.where(a_z > 0.0, 0.0, s_target)
    elif mode == "force":
        F_mag = float(np.hypot(float(bf.get("F_U", 0.0)), float(bf.get("F_V", 0.0))))
        s_target = np.full_like(z_r, F_mag / BFRC_CD if BFRC_CD > 0 else np.nan)
        s_inf = (2.0 * F_mag) / (BFRC_CD + np.sqrt(BFRC_CD ** 2 + 4.0 * a_z * F_mag))
    else:
        raise ValueError(f"Unsupported bodyforce.mode={mode!r}.")

    Pd_z = a_z * (s_inf ** 3)
    Pstr = float(RHO0 * np.sum(Pd_z * dz))

    delta_rho = R0 * TCOEF * float(cfg["initial"]["temp_dT"])
    zt = float(cfg["initial"]["temp_zt"])
    L_pyc = float(np.sqrt(max(0.0, zt * (H0 - zt))))
    phi0_twolayer = 0.5 * G * delta_rho * (L_pyc ** 2)

    if Pstr > 0.0 and delta_rho > 0.0:
        tau_mix_H0 = float(G * delta_rho * (H0 ** 2) / Pstr)
        tau_mix_pyc = float(G * delta_rho * (L_pyc ** 2) / Pstr)
    else:
        tau_mix_H0 = np.inf
        tau_mix_pyc = np.inf

    return {
        "z_r": z_r,
        "dz": dz,
        "str_a_z": str_a_z,
        "draft_eff": draft_eff,
        "s_target": s_target,
        "s_inf": s_inf,
        "Pd_z": Pd_z,
        "Pstr": Pstr,
        "delta_rho": delta_rho,
        "L_pyc": L_pyc,
        "phi0_twolayer": phi0_twolayer,
        "tau_mix_H0": tau_mix_H0,
        "tau_mix_pyc": tau_mix_pyc,
    }
