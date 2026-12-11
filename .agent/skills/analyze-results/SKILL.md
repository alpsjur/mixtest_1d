---
name: analyze-results
description: Analyze and plot mixtest_1d output (time series, profiles, sweep comparisons). Use when asked to plot or compare ROMS results.
---

# Analyze results

Load data with `utils.io.open_roms_dataset` (config → NetCDF → xgcm metrics dx, dy, dz, dA, dV). Reuse helpers in `utils/` (`io.py`, `grid.py`, `profiles.py`, `diagnostics.py`, `theory.py`, `constants.py`) rather than reimplementing.

```bash
# Mixing-timescale collapse/sensitivity across a sweep
python analysis/mixing_timescale.py --sweep sweeps/c4_scaling/manifest.yaml

# Refit/validate the predictive phi(t) model across all mixing-timescale sweeps
# (--fit also saves the universal-collapse figure; --validate saves an RMSE histogram)
python analysis/predict_pea.py --fit --save
python analysis/predict_pea.py --validate --save

# Floating-foundation (spar vs. semisub) sweep analysis
python -c "from analysis.floating_foundation_analysis import analyze_uniform; analyze_uniform()"

# Model-setup schematic (velocity + density/temperature profile, no sweep/manifest needed)
python analysis/plot_setup_schematic.py configs/baseline.yaml [configs/variants/<variant>.yaml]

# Reproduce the Norkyst 6-farm parameter-range table (reads raw Norkyst data directly)
python analysis/norkyst_params.py
```

- `analysis/` has one script per study (`mixing_timescale.py`, `predict_pea.py`, `floating_foundation_analysis.py`, plus the standalone `plot_setup_schematic.py` and `norkyst_params.py`); each reads one or more `sweeps/<id>/manifest.yaml` files and produces figures/tables. See each script's module docstring for its exact usage.
- Background/theory notes are in `notes/` (start with `notes/README_index.md`). Figures referenced from notes live in `figures/` (git-ignored, regenerable) -- regenerate with the commands in each note's "Reproduction" section rather than expecting the PNGs to already exist after a fresh clone.
- Norkyst source data (used by `norkyst_params.py` and referenced in `notes/floating_foundation_mixing_analysis.md`) lives read-only at `/lustre/storeB/project/nwp/havvind/structure_mixing/`; see the `norkyst-data`/`processed-data`/`metrics` skills in `../structure-mixing-norkyst-analysis/.agent/skills/` for its layout and conventions. If reads over NFS/lustre raise `HDF5: HDF error`, set `HDF5_USE_FILE_LOCKING=FALSE`.
- If `sweeps/<id>/manifest.yaml` references `runs/<name>/` that don't exist locally (e.g. data lives on lustre while this checkout doesn't), symlink the needed `runs/<name>` directories in rather than copying; `runs/` is git-ignored so this is safe and reversible. `tools/migrate_paths.py` fixes up manifests/configs after moving/copying the whole repo tree.
- Before re-running any sweep to regenerate analysis/figures, check whether completed runs already exist at `/lustre/storeB/users/ansju8054/Projects/01-Active/mixtest_1d` (another checkout of this same repo, with `runs/` and `sweeps/*/manifest.{yaml,csv}` populated from prior sweeps). If so, symlink the missing `runs/<name>` dirs and `sweeps/<id>/manifest.{yaml,csv}` files from there instead of re-running ROMS (which can take a long time, e.g. the realistic/unscaled `str_a` pilot run spans 231 simulated days).
