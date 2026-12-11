# python
"""Shared, run-agnostic foundation for mixtest_1d: YAML/dataset I/O
(io.py), ROMS grid math (grid.py), forcing/IC profile files (profiles.py),
simulation-output diagnostics (diagnostics.py), and pre-run analytic
estimators (theory.py).

Re-exports the public API of all submodules so existing
``from utils.utils import x`` call sites keep working during the
transition to ``from utils.<module> import x``.
"""
from utils.constants import G, RHO0, R0, TCOEF
from utils.grid import (
    compute_stretching,
    compute_depths,
    compute_z_r,
    compute_z_w,
    prep_ds,
)
from utils.profiles import (
    load_velocity_profile,
    resolve_velocity_profile,
    load_scalar_profile,
    resolve_scalar_profile,
)
from utils.io import (
    repo_root_from_cfg,
    root_dir_from_config_path,
    resolve_repo_path,
    resolve_cfg_paths,
    load_yaml,
    load_resolved_config,
    save_yaml,
    ensure_dir,
    open_roms_dataset,
)
from utils.diagnostics import (
    compute_phi,
    compute_epsilon,
    resolve_str_a_field,
    compute_Pd,
    compute_Pstr,
    compute_time_vector,
)
from utils.theory import (
    analytic_mixing_timescale,
    partial_depth_power_estimate,
)

__all__ = [
    "G", "RHO0", "R0", "TCOEF",
    "compute_stretching", "compute_depths", "compute_z_r", "compute_z_w", "prep_ds",
    "load_velocity_profile", "resolve_velocity_profile",
    "load_scalar_profile", "resolve_scalar_profile",
    "repo_root_from_cfg", "root_dir_from_config_path", "resolve_repo_path",
    "resolve_cfg_paths", "load_yaml", "load_resolved_config", "save_yaml",
    "ensure_dir", "open_roms_dataset",
    "compute_phi", "compute_epsilon", "resolve_str_a_field",
    "compute_Pd", "compute_Pstr", "compute_time_vector",
    "analytic_mixing_timescale", "partial_depth_power_estimate",
]
