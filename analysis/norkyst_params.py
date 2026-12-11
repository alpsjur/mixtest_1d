#!/usr/bin/env python3
# analysis/norkyst_params.py
"""
Reproduces the "Norkyst (6 farms)" parameter-range table in
notes/floating_foundation_mixing_analysis.md (section "Parameter ranges")
from the precomputed Norkyst wind-farm profile files, so those numbers are
traceable to source data instead of being hand-transcribed.

Source data (read-only, from the structure-mixing-norkyst-analysis project):
    /lustre/storeB/project/nwp/havvind/structure_mixing/processed/full/farm_profiles/
    profiles_<farm>_wakeref.nc  (6 farms: Nordavind_C, Nordavind_D, Nordvest_C,
    Sorvest_F, Vestavind_B, Vestavind_F; 3-hourly, Feb-Aug 2022, wakeref run
    only -- see that repo's norkyst-data/processed-data/metrics skills).

Method (documented here since it is a judgment call, not given by the raw
files): for each farm, build 3-hourly time series of the *farm-mean*
profile (the "_mean" variables, i.e. spatial mean over farm cells already
done upstream), reduce each timestep to a single scalar as described per
metric below, then take the *temporal* p10/p50/p90 across all timesteps for
that farm. The table reports the range (min-max) spanned by the 6 farms'
own temporal percentiles -- i.e. "Norkyst (6 farms): p50 range 0.13-0.26"
means the 6 farms' individual temporal medians span 0.13-0.26.

Metrics:
  - Speed, 0-25 m / 25-130 m: speed_mean depth-averaged (dz-weighted) over
    each range (water above 200 m everywhere in these files, so no masking
    needed). Ratio = (0-25 m average) / (25-130 m average) per timestep.
  - Top-bottom `Δσ0`: max(rho_mean(t, z)) - min(rho_mean(t, z)) over the
    full 0-200 m profile at each timestep (matches the existing caveat in
    the note: "computed as max-min of the farm-mean profile over 0-200 m").
  - Pycnocline depth "when stratified": depth of max |d(rho_mean)/dz| over
    0-150 m at each timestep, restricted to timesteps where that maximum
    gradient exceeds PYCNOCLINE_GRAD_THRESHOLD (a free choice, see below)
    -- i.e. excludes well-mixed periods with no clear pycnocline. This is
    a *proposed* definition (not verified against whatever method produced
    the existing table numbers); treat the pycnocline-depth row as
    best-effort and compare against the existing table rather than
    assuming an exact match.

Usage:
    python analysis/norkyst_params.py
"""
import glob
import os

import numpy as np
import xarray as xr

# NFS/lustre file locking is unreliable for concurrent reads of these files.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

FARM_PROFILES_DIR = "/lustre/storeB/project/nwp/havvind/structure_mixing/processed/full/farm_profiles"
RUN = "wakeref"

# Depth of max |drho/dz| is only counted as "the pycnocline" when the
# gradient exceeds this value -- otherwise the water column is considered
# unstratified at that timestep (excluded from the pycnocline-depth stats).
# This threshold is a free choice (see module docstring); 5e-3 kg/m3/m
# corresponds to a ~0.5 kg/m3 jump smeared over ~100 m, well below any of
# the swept Delta_rho values (0.35-3.0 kg/m3) at the swept thermocline
# thicknesses, so it mainly excludes genuinely well-mixed periods.
PYCNOCLINE_GRAD_THRESHOLD = 5.0e-3  # kg m-3 per m


def _depth_weights(z: np.ndarray, zmin: float, zmax: float) -> np.ndarray:
    """dz weights (m) for cell-centered depths z (negative down) clipped to [zmin, zmax]."""
    dz = np.gradient(-z)  # approx cell thickness from the piecewise 1/2.5/5 m grid
    in_range = (z <= zmax) & (z >= zmin)
    return np.where(in_range, dz, 0.0)


def _depth_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """weights: (z,); values: (t, z). Returns (t,) weighted mean, NaN where weights sum to 0."""
    wsum = weights.sum()
    if wsum <= 0:
        return np.full(values.shape[0], np.nan)
    return np.nansum(values * weights[None, :], axis=1) / wsum


def farm_stats(path: str) -> dict:
    """Per-farm temporal p10/p50/p90 for each metric, from one profiles_<farm>_wakeref.nc file."""
    with xr.open_dataset(path, decode_times=False) as ds:
        z = ds["z"].values  # negative down, 0 at surface

        speed_mean = ds["speed_mean"].values  # (t, z)
        w_0_25 = _depth_weights(z, zmin=-25.0, zmax=0.0)
        w_25_130 = _depth_weights(z, zmin=-130.0, zmax=-25.0)
        speed_0_25 = _depth_average(speed_mean, w_0_25)
        speed_25_130 = _depth_average(speed_mean, w_25_130)
        with np.errstate(invalid="ignore", divide="ignore"):
            speed_ratio = speed_0_25 / speed_25_130

        rho_mean = ds["rho_mean"].values  # (t, z), potential density at p=0
        dsigma0 = np.nanmax(rho_mean, axis=1) - np.nanmin(rho_mean, axis=1)

        in_150 = (z <= 0.0) & (z >= -150.0)
        drho_dz = np.gradient(rho_mean[:, in_150], z[in_150], axis=1)
        max_grad_idx = np.nanargmax(np.abs(drho_dz), axis=1)
        max_grad = np.abs(drho_dz)[np.arange(drho_dz.shape[0]), max_grad_idx]
        z_pyc = -z[in_150][max_grad_idx]  # positive depth, m
        stratified = max_grad > PYCNOCLINE_GRAD_THRESHOLD
        z_pyc_strat = np.where(stratified, z_pyc, np.nan)

    def _pctl(x):
        x = x[np.isfinite(x)]
        if x.size == 0:
            return (np.nan, np.nan, np.nan)
        return tuple(np.percentile(x, [10, 50, 90]))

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

    def _range(key, pctl_idx, scale=1.0):
        vals = [per_farm[f][key][pctl_idx] * scale for f in per_farm]
        vals = [v for v in vals if np.isfinite(v)]
        return (min(vals), max(vals)) if vals else (np.nan, np.nan)

    print(f"\n=== Reproduced Norkyst (6 farms) parameter ranges ({len(per_farm)} farms, run={RUN}) ===\n")

    p10_speed, p50_speed, p90_speed = _range("speed_0_25", 0), _range("speed_0_25", 1), _range("speed_0_25", 2)
    print("3-hourly speed, 0-25 m (p50/p90):")
    print(f"  p50: {p50_speed[0]:.2f}-{p50_speed[1]:.2f} m/s   p90: {p90_speed[0]:.2f}-{p90_speed[1]:.2f} m/s")

    p50_ratio, p90_ratio = _range("speed_ratio", 1), _range("speed_ratio", 2)
    print("Speed ratio u(0-25)/u(25-130) (p50/p90):")
    print(f"  p50: {p50_ratio[0]:.1f}-{p50_ratio[1]:.1f}   p90: {p90_ratio[0]:.1f}-{p90_ratio[1]:.1f}")

    p50_dsig, p90_dsig = _range("dsigma0", 1), _range("dsigma0", 2)
    print("Top-bottom Delta_sigma0 (p50/p90):")
    print(f"  p50: {p50_dsig[0]:.2f}-{p50_dsig[1]:.2f} kg/m3   p90: {p90_dsig[0]:.2f}-{p90_dsig[1]:.2f} kg/m3")

    p10_z, p50_z, p90_z = _range("z_pyc", 0), _range("z_pyc", 1), _range("z_pyc", 2)
    strat_fracs = [per_farm[f]["n_stratified_frac"] for f in per_farm]
    print(f"Pycnocline depth when stratified (p10/p50/p90) [PROPOSED definition, grad threshold "
          f"{PYCNOCLINE_GRAD_THRESHOLD:g} kg/m3/m, best-effort -- not verified against the original table]:")
    print(f"  p10: {p10_z[0]:.0f}-{p10_z[1]:.0f} m   p50: {p50_z[0]:.0f}-{p50_z[1]:.0f} m   p90: {p90_z[0]:.0f}-{p90_z[1]:.0f} m")
    print(f"  (fraction of 3-hourly snapshots counted as 'stratified' per farm: "
          f"{min(strat_fracs)*100:.0f}-{max(strat_fracs)*100:.0f}%)")


if __name__ == "__main__":
    main()
