---
name: run-experiment
description: Prepare and run a single 1D ROMS experiment or a parameter sweep. Use when asked to run, configure, or sweep mixtest_1d simulations.
---

# Run experiments

Config = `configs/baseline.yaml` deep-merged with an optional variant from `configs/variants/` (variants list only differing keys).

## Single run
```bash
python tools/prep_experiment.py configs/baseline.yaml [configs/variants/<variant>.yaml]
python tools/run_experiment.py runs/<name>/resolved_config.yaml
```
Outputs: `runs/<name>/output/mixtest_1d_his.nc`, `logs/simulation.log`, `logs/status.yaml`.

## Sweep
1. Author `sweeps/<name>/sweep.yaml` directly (copy an existing one, e.g. `sweeps/pilot_str_a/sweep.yaml`, as a starting point); set `parameters` (dotted keys, e.g. `structure.c4: [0.6, 1.4]`), `run_name_template`, `output_dir` (`sweeps/<name>`).
2. `python tools/prep_sweep.py sweeps/<name>/sweep.yaml`
3. `python tools/run_sweep.py sweeps/<name>/manifest.yaml` (skips runs marked `done`).

Specialized sweep generators also live in `tools/prep_*_sweep.py`.

## Moving/copying the repo
`resolved_config.yaml` and sweep manifests store paths relative to the repo root, so runs/sweeps keep working after the whole tree is moved/copied (e.g. onto lustre) -- no action needed for new runs. For runs/manifests prepared before this convention (absolute paths baked in), run `python tools/migrate_paths.py` (dry run) / `--apply` to fix them up and regenerate the affected `.in` files.

## Notes
- Never hand-edit generated `.in` files; change config or `templates/mixtest_1d.in.j2`.
- ROMS executable lives at `roms-related/romsS` — don't modify it unless rebuilding.
- Activate the `roms` conda environment from `environment.yml` first (`conda activate roms`).
