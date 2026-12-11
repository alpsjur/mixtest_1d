# python
"""Pre-run analytic/closed-form estimators: predicted quasi-steady speed,
structure-drag power extraction, and the resulting mixing time scale,
following Carpenter et al. (2016) and Rennau, Schimmels & Burchard (2012)."""
import numpy as np

from utils.constants import G, RHO0, R0, TCOEF
from utils.grid import compute_depths
from utils.profiles import resolve_velocity_profile
from utils.io import repo_root_from_cfg


def analytic_mixing_timescale(cfg: dict) -> dict:
    """
    Analytic (pre-run) estimate of the mixing time scale tau_mix, following
    Carpenter et al. (2016).

    Assumes the body-force-driven flow reaches a quasi-steady balance with
    structure drag (and UV_BODYFORCE linear damping when mode == "uniform"):

      - mode == "uniform" (current default):
          BFRC_CD * (U0 - u_inf) = 0.5 * CD * str_a * u_inf^2
      - mode == "force":
          F_U - BFRC_CD * u_inf = 0.5 * CD * str_a * u_inf^2
      - legacy (no mode, BFRC_U in 1e-7 m/s2):
          u_inf = sqrt(2 * BFRC_U / (CD * str_a))

    This requires V0 == 0 (or F_V/BFRC_V == 0) and str_a active over the
    full depth (structure.depth_zero_below >= grid.H0), since
    P_str = rho0 * H * P_d assumes P_d is depth-uniform.

    tau_mix = g * delta_rho * H^2 / P_str
            = g * delta_rho * H / (rho0 * P_d)

    Use this to size NTIMES for a run *before* it has been executed (e.g. in
    a sensitivity sweep where each parameter combination implies a different
    tau_mix). To check whether the actual model run mixes on this predicted
    time scale, compare against the diagnostic P_str from compute_Pstr()
    and the phi(t) curve from compute_phi() after the fact.

    Parameters
    ----------
    cfg : dict
        Resolved (or about-to-be-resolved) run config, with at least
        structure.{CD,str_a,depth_zero_below}, bodyforce.{BFRC_U,BFRC_V},
        grid.H0, initial.temp_dT.

    Returns
    -------
    dict with keys:
        u_inf         quasi-steady speed [m/s]
        Pd            structure-drag production [m2/s3]
        Pstr          depth-integrated power extraction [W/m2]
        delta_rho     top-to-bottom density difference [kg/m3]
        tau_mix       predicted mixing time scale [s]
    """
    CD = float(cfg["structure"]["CD"])
    str_a = float(cfg["structure"]["str_a"])
    depth_zero_below = float(cfg["structure"]["depth_zero_below"])
    H0 = float(cfg["grid"]["H0"])
    bf = cfg["bodyforce"]
    temp_dT = float(cfg["initial"]["temp_dT"])

    if depth_zero_below < H0:
        raise ValueError(
            "analytic_mixing_timescale assumes str_a is uniform over the "
            "full water column (structure.depth_zero_below >= grid.H0)."
        )
    if str_a <= 0.0 or CD <= 0.0:
        raise ValueError("analytic_mixing_timescale requires str_a > 0 and CD > 0.")

    c4 = cfg.get("structure", {}).get("c4")
    c1 = cfg.get("GLS", {}).get("C1")
    if c4 is not None and c1 is not None and float(c4) > float(c1):
        raise ValueError(
            f"structure.c4 ({c4}) > GLS.C1 ({c1}). In Carpenter et al., c4 > C1 "
            "corresponds to reduced structure-induced mixing efficiency "
            "(c4 = C1 is the neutral point). In this implementation that regime "
            "is also outside the validated/numerically robust range, so "
            "analytic_mixing_timescale() rejects it."
        )

    a = 0.5 * CD * str_a
    mode = bf.get("mode")
    if mode == "uniform":
        U0 = float(bf["U0"])
        V0 = float(bf.get("V0", 0.0))
        BFRC_CD = float(bf["BFRC_CD"])
        if abs(V0) > 0.0:
            raise ValueError(
                "analytic_mixing_timescale assumes V0 == 0 (simple 1D force/"
                "drag balance). For V0 != 0, estimate tau_mix from a model "
                "run instead (compute_Pstr + compute_phi)."
            )
        if BFRC_CD <= 0.0 or U0 <= 0.0:
            raise ValueError("analytic_mixing_timescale requires BFRC_CD > 0 and U0 > 0 in uniform mode.")
        u_inf = (2.0 * BFRC_CD * U0) / (BFRC_CD + np.sqrt(BFRC_CD ** 2 + 4.0 * a * BFRC_CD * U0))
    elif mode == "force":
        F_U = float(bf.get("F_U", 0.0))
        F_V = float(bf.get("F_V", 0.0))
        BFRC_CD = float(bf.get("BFRC_CD", 0.0))
        if abs(F_V) > 0.0:
            raise ValueError(
                "analytic_mixing_timescale assumes F_V == 0 (simple 1D force/"
                "drag balance). For F_V != 0, estimate tau_mix from a model "
                "run instead (compute_Pstr + compute_phi)."
            )
        if F_U <= 0.0:
            raise ValueError("analytic_mixing_timescale requires F_U > 0 in force mode.")
        u_inf = (2.0 * F_U) / (BFRC_CD + np.sqrt(BFRC_CD ** 2 + 4.0 * a * F_U))
    elif "BFRC_U" in bf:
        BFRC_U = float(bf["BFRC_U"]) * 1e-7  # legacy config stores e-7 m/s2
        BFRC_V = float(bf.get("BFRC_V", 0.0)) * 1e-7
        if abs(BFRC_V) > 0.0:
            raise ValueError(
                "analytic_mixing_timescale assumes BFRC_V == 0 (simple 1D force/"
                "drag balance). For BFRC_V != 0, estimate tau_mix from a model "
                "run instead (compute_Pstr + compute_phi)."
            )
        u_inf = np.sqrt(2.0 * BFRC_U / (CD * str_a))
    else:
        raise ValueError(
            f"analytic_mixing_timescale does not support bodyforce.mode={mode!r}."
        )
    Pd = 0.5 * CD * str_a * u_inf ** 3
    Pstr = RHO0 * H0 * Pd
    delta_rho = R0 * TCOEF * temp_dT

    if delta_rho <= 0.0:
        raise ValueError("analytic_mixing_timescale requires initial.temp_dT > 0.")

    tau_mix = G * delta_rho * H0 ** 2 / Pstr

    return {
        "u_inf": u_inf,
        "Pd": Pd,
        "Pstr": Pstr,
        "delta_rho": delta_rho,
        "tau_mix": tau_mix,
    }


def partial_depth_power_estimate(cfg: dict) -> dict:
    """
    Pre-run discrete layer-by-layer estimate of structure power extraction and
    dimensional mixing timescales for partial-depth (floating) structures and
    uniform or depth-varying (profile) body-force currents.

    Uses the exact ROMS vertical grid (compute_depths) and discrete str_a
    mask (-z_r <= depth_zero_below), solving the local steady 1D balance
    between UV_BODYFORCE and quadratic structure drag in each layer (neglecting
    vertical viscous momentum redistribution across the draft base):

        BFRC_CD * (s_target(z) - s_inf(z)) = 0.5 * CD * str_a(z) * s_inf(z)^2

    Returns
    -------
    dict with keys:
        z_r             1D array of rho-point depths (negative downward) [m]
        dz              1D array of layer thicknesses [m]
        str_a_z         1D array of discrete str_a(z) [m-1]
        draft_eff       discrete effective structure thickness [m]
        s_target        1D target speed profile [m/s]
        s_inf           1D steady inviscid speed profile [m/s]
        Pd_z            1D structure TKE production profile [m2/s3]
        Pstr            depth-integrated power extraction [W/m2]
        delta_rho       top-to-bottom density jump R0*TCOEF*temp_dT [kg/m3]
        L_pyc           pycnocline length scale sqrt(zt*(H0-zt)) [m]
        phi0_twolayer   ideal sharp two-layer initial PEA [J/m2]
        tau_mix_H0      g * delta_rho * H0^2 / Pstr [s] (inf if Pstr == 0)
        tau_mix_pyc     g * delta_rho * L_pyc^2 / Pstr [s] (inf if Pstr == 0)
    """
    H0 = float(cfg["grid"]["H0"])
    N = int(cfg["grid"]["N"])
    HC = float(cfg["vertical"]["HC"])
    THETA_S = float(cfg["vertical"]["THETA_S"])
    THETA_B = float(cfg["vertical"]["THETA_B"])

    z_r_3d, z_w_3d = compute_depths(np.array([[H0]]), HC, THETA_S, THETA_B, N)
    z_r = z_r_3d[:, 0, 0]
    z_w = z_w_3d[:, 0, 0]
    dz = np.diff(z_w)

    CD = float(cfg["structure"]["CD"])
    str_a_val = float(cfg["structure"]["str_a"])
    depth_zero_below = float(cfg["structure"].get("depth_zero_below", 1.0e9))
    str_a_z = np.where((-z_r) <= depth_zero_below, str_a_val, 0.0)
    draft_eff = float(dz[(-z_r) <= depth_zero_below].sum()) if str_a_val > 0 else 0.0

    bf = cfg["bodyforce"]
    mode = bf.get("mode", "uniform")
    BFRC_CD = float(bf.get("BFRC_CD", 0.0))
    a_z = 0.5 * CD * str_a_z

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
        raise ValueError(f"Unsupported bodyforce.mode={mode!r} in partial_depth_power_estimate.")

    Pd_z = a_z * (s_inf ** 3)
    Pstr = float(RHO0 * np.sum(Pd_z * dz))

    temp_dT = float(cfg["initial"]["temp_dT"])
    zt = float(cfg["initial"]["temp_zt"])
    delta_rho = R0 * TCOEF * temp_dT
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
