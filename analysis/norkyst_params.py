#!/usr/bin/env python3
"""Reproduce the Norkyst (6 farms) parameter-range table in
notes/floating_foundation_mixing_analysis.md from precomputed wakeref farm profiles.

Usage: python analysis/norkyst_params.py
"""
import glob
import os
import numpy as np
import xarray as xr

# NFS/lustre file locking is unreliable for concurrent reads of these NetCDF files.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

FARM_PROFILES_DIR = "/lustre/storeB/project/nwp/havvind/structure_mixing/processed/full/farm_profiles"
RUN = "wakeref"
# Minimum |drho/dz| [kg m-3 m-1] to treat a snapshot as stratified (~0.5 kg/m3 over 100 m).
PYCNOCLINE_GRAD_THRESHOLD = 5.0e-3


def _depth_weights(z: np.ndarray, zmin: float, zmax: float) -> np.ndarray:
    """Approx dz weights [m] for negative-down depths z clipped to [zmin, zmax]."""
    dz = np.gradient(-z)
    return np.where((z <= zmax) & (z >= zmin), dz, 0.0)


def _depth_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted vertical mean over axis=1 for values (t, z) and weights (z,)."""
    wsum = weights.sum()
    return np.nansum(values * weights[None, :], axis=1) / wsum if wsum > 0 else np.full(values.shape[0], np.nan)


def farm_stats(path: str) -> dict:
    """Compute temporal p10/p50/p90 of speed, shear ratio, dsigma0, and z_pyc for one farm.

    Parameters: path (str) -- path to profiles_<farm>_wakeref.nc.
    Returns: dict with speed_0_25, speed_ratio, dsigma0, z_pyc (each a (p10,p50,p90) tuple),
             and n_stratified_frac.
    """
    with xr.open_dataset(path, decode_times=False) as ds:
        z = ds["z"].values  # negative down
        speed = ds["speed_mean"].values
        speed_0_25 = _depth_average(speed, _depth_weights(z, -25.0, 0.0))
        speed_25_130 = _depth_average(speed, _depth_weights(z, -130.0, -25.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            speed_ratio = speed_0_25 / speed_25_130

        rho = ds["rho_mean"].values
        dsigma0 = np.nanmax(rho, axis=1) - np.nanmin(rho, axis=1)

        in_150 = (z <= 0.0) & (z >= -150.0)
        drho_dz = np.gradient(rho[:, in_150], z[in_150], axis=1)
        max_idx = np.nanargmax(np.abs(drho_dz), axis=1)
        max_grad = np.abs(drho_dz)[np.arange(drho_dz.shape[0]), max_idx]
        stratified = max_grad > PYCNOCLINE_GRAD_THRESHOLD
        z_pyc_strat = np.where(stratified, -z[in_150][max_idx], np.nan)

    def _pctl(x):
        x = x[np.isfinite(x)]
        return tuple(np.percentile(x, [10, 50, 90])) if x.size else (np.nan, np.nan, np.nan)

    return {
        "speed_0_25": _pctl(speed_0_25),
        "speed_ratio": _pctl(speed_ratio),
        "dsigma0": _pctl(dsigma0),
        "z_pyc": _pctl(z_pyc_strat),
        "n_stratified_frac": float(np.mean(stratified)),
    }


def main():
    paths = sorted(glob.glob(os.path.join(FARM_PROFILES_DIR, f"profiles_*_{RUN}.nc")))
    if not paths:
        raise FileNotFoundError(f"No farm profile files found in {FARM_PROFILES_DIR}")

    per_farm = {}
    for path in paths:
        farm = os.path.basename(path).removeprefix("profiles_").removesuffix(f"_{RUN}.nc")
        print(f"Processing {farm} ...")
        per_farm[farm] = farm_stats(path)

    def _range(key, idx):
        vals = [per_farm[f][key][idx] for f in per_farm if np.isfinite(per_farm[f][key][idx])]
        return (min(vals), max(vals)) if vals else (np.nan, np.nan)

    print(f"\n=== Reproduced Norkyst (6 farms) parameter ranges ({len(per_farm)} farms, run={RUN}) ===\n")

    p50_s, p90_s = _range("speed_0_25", 1), _range("speed_0_25", 2)
    print("3-hourly speed, 0-25 m (p50/p90):")
    print(f"  p50: {p50_s[0]:.2f}-{p50_s[1]:.2f} m/s   p90: {p90_s[0]:.2f}-{p90_s[1]:.2f} m/s")

    p50_r, p90_r = _range("speed_ratio", 1), _range("speed_ratio", 2)
    print("Speed ratio u(0-25)/u(25-130) (p50/p90):")
    print(f"  p50: {p50_r[0]:.1f}-{p50_r[1]:.1f}   p90: {p90_r[0]:.1f}-{p90_r[1]:.1f}")

    p50_d, p90_d = _range("dsigma0", 1), _range("dsigma0", 2)
    print("Top-bottom Delta_sigma0 (p50/p90):")
    print(f"  p50: {p50_d[0]:.2f}-{p50_d[1]:.2f} kg/m3   p90: {p90_d[0]:.2f}-{p90_d[1]:.2f} kg/m3")

    p10_z, p50_z, p90_z = _range("z_pyc", 0), _range("z_pyc", 1), _range("z_pyc", 2)
    strat_fracs = [per_farm[f]["n_stratified_frac"] for f in per_farm]
    print(f"Pycnocline depth when stratified (grad > {PYCNOCLINE_GRAD_THRESHOLD:g} kg/m3/m):")
    print(f"  p10: {p10_z[0]:.0f}-{p10_z[1]:.0f} m   p50: {p50_z[0]:.0f}-{p50_z[1]:.0f} m   p90: {p90_z[0]:.0f}-{p90_z[1]:.0f} m")
    print(f"  (stratified snapshot fraction: {min(strat_fracs)*100:.0f}-{max(strat_fracs)*100:.0f}%)")


if __name__ == "__main__":
    main()
