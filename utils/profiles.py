"""Depth-dependent velocity and scalar profile loaders for forcing/IC setup."""
import os
import numpy as np


def load_velocity_profile(path: str):
    """Load a text velocity profile with columns `depth u [v]` (depth positive down [m]).

    Parameters: path (str).
    Returns: (depth, u, v) -- 1D ndarrays sorted by increasing depth (v defaults to 0).
    """
    data = np.loadtxt(path, comments="#", ndmin=2)
    depth, u = data[:, 0], data[:, 1]
    v = data[:, 2] if data.shape[1] == 3 else np.zeros_like(u)
    order = np.argsort(depth)
    return depth[order], u[order], v[order]


def resolve_velocity_profile(section: dict, z_r_u, z_r_v, repo_root=None):
    """Resolve (u_target, v_target) from a config section ('uniform' or 'profile').

    Parameters: section (dict), z_r_u/z_r_v (ndarray, negative down), repo_root (str, optional).
    Returns: (u_target, v_target) -- ndarrays matching z_r_u, z_r_v shapes.
    """
    mode = section.get("mode", "uniform")
    if mode == "uniform":
        u_target = np.full_like(z_r_u, float(section.get("U0", 0.0)), dtype=np.float64)
        v_target = np.full_like(z_r_v, float(section.get("V0", 0.0)), dtype=np.float64)
    elif mode == "profile":
        profile_file = section["profile_file"]
        if not os.path.isabs(profile_file):
            profile_file = os.path.join(repo_root or ".", profile_file)
        depth, prof_u, prof_v = load_velocity_profile(profile_file)
        # Profile depths are positive downward; ROMS z_r is negative downward.
        u_target = np.interp(-z_r_u, depth, prof_u)
        v_target = np.interp(-z_r_v, depth, prof_v)
    else:
        raise ValueError(f"Unknown velocity mode: {mode!r}")
    return u_target, v_target


def load_scalar_profile(path: str):
    """Load a 2-column text scalar profile (`depth value`, depth positive down [m]).

    Parameters: path (str).
    Returns: (depth, value) -- 1D ndarrays sorted by increasing depth.
    """
    data = np.loadtxt(path, comments="#", ndmin=2)
    depth, value = data[:, 0], data[:, 1]
    order = np.argsort(depth)
    return depth[order], value[order]


def resolve_scalar_profile(profile_file: str, z_r, repo_root=None):
    """Interpolate a depth-dependent scalar profile onto ROMS z_r (negative down).

    Parameters: profile_file (str), z_r (ndarray), repo_root (str, optional).
    Returns: ndarray matching z_r shape.
    """
    if not os.path.isabs(profile_file):
        profile_file = os.path.join(repo_root or ".", profile_file)
    depth, prof_value = load_scalar_profile(profile_file)
    return np.interp(-z_r, depth, prof_value)
