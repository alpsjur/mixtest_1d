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
python analysis/predict_pea.py --validate

# Floating-foundation (spar vs. semisub) sweep analysis
python -c "from analysis.floating_foundation_analysis import analyze_uniform; analyze_uniform()"
```

- `analysis/` has one script per study (`mixing_timescale.py`, `predict_pea.py`, `floating_foundation_analysis.py`); each reads one or more `sweeps/<id>/manifest.yaml` files and produces figures/tables. See each script's module docstring for its exact usage.
- Background/theory notes are in `notes/` (start with `notes/README_index.md`).
