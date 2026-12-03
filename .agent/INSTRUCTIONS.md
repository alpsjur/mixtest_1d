# Project instructions

Idealized 1D ROMS application (`mixtest_1d`) for testing turbulence closures (GLS: k-ε, k-ω, GEN) and the `STRUCTURE_MIXING` parameterization (subgrid structure drag and TKE production) against analytical solutions and parameter sweeps.

## Setup and running
- Environment: `conda env create -f environment.yml`, then `conda activate roms` (or `mamba`). Add new Python dependencies to `environment.yml`.
- Run all scripts from the repository root (e.g., `python tools/prep_experiment.py ...`, `python tests/run_tests.py`, `python analysis/wrapper.py ...`).
- The compiled ROMS executable is expected at `roms-related/romsS` (built from the `velocity-shear-bodyforce` branch of `../roms` via `roms-related/build_roms.sh`). Do not modify `roms-related/romsS` unless intentionally rebuilding ROMS.

## Architecture
- `configs/`: `baseline.yaml` holds the default parameters; `configs/variants/` holds per-experiment overrides deep-merged on top of `baseline.yaml`.
- `templates/`: `mixtest_1d.in.j2` (Jinja2 template for the ROMS `.in` file) and sweep templates (`k-e_sweep.yaml`, `gen_sweep.yaml`). Never hand-edit generated `.in` files — change the YAML config or `templates/mixtest_1d.in.j2`.
- `tools/`: experiment and sweep preparation/execution (`prep_experiment.py`, `run_experiment.py`, `make_grd.py`, `make_ini.py`, `make_frc.py`, `prep_sweep.py`, `run_sweep.py`, and specialized `prep_*_sweep.py` drivers).
- `utils/utils.py`: shared foundation (`load_yaml`, `save_yaml`, `compute_stretching`, `compute_depths`, `prep_ds`, `open_roms_dataset`, and constants `G`, `RHO0`, `R0`, `TCOEF` synced with `templates/mixtest_1d.in.j2`). Reuse these helpers rather than reimplementing.
- `analysis/`: post-processing and plotting scripts (`prep_timeseries.py`, `prep_profiles.py`, `plot_sweep.py`, `wrapper.py`, and study-specific scripts).
- `tests/`: analytical-solution validation suite (`run_tests.py` auto-discovers `test_*.py`).
- `profiles/`: external velocity/shear profile `.txt` files used by forcing/initial condition setup.
- `notes/`: physics and sensitivity-study notes (see `notes/README_index.md`).
- Generated outputs (`runs/`, `sweeps/`, `figures/`, `*.nc`) are git-ignored.

## Skills
- Project workflows are documented in `.agent/skills/` (symlinked at `.github/skills/` and `.opencode/skills/`): `run-experiment`, `run-tests`, `analyze-results`. Consult them when preparing/running simulations, running validation tests, or analyzing/plotting output.
