"""YAML/filesystem helpers and the ROMS history-dataset loader."""
import os
import yaml
import xarray as xr

from utils.grid import prep_ds


def repo_root_from_cfg(cfg: dict) -> str:
    """Derive repo root from cfg['ROMS']['yaml_loc'] (<ROOT>/roms-related)."""
    yaml_loc = cfg.get("ROMS", {}).get("yaml_loc")
    return os.path.dirname(yaml_loc) if yaml_loc else "."


def root_dir_from_config_path(config_path: str) -> str:
    """Infer repo root from <ROOT>/runs/<run_name>/resolved_config.yaml."""
    run_dir = os.path.dirname(os.path.abspath(config_path))
    return os.path.dirname(os.path.dirname(run_dir))


def resolve_repo_path(path: str, root_dir: str) -> str:
    """Join a repo-relative path to root_dir (leave absolute paths untouched)."""
    return path if os.path.isabs(path) else os.path.join(root_dir, path)


def resolve_cfg_paths(cfg: dict, root_dir: str) -> dict:
    """Absolutize io.{input_dir,output_dir} and ROMS.yaml_loc against root_dir (in place).

    Parameters: cfg (dict), root_dir (str).
    Returns: cfg (dict).
    """
    io_cfg = cfg.get("io", {})
    for key in ("input_dir", "output_dir"):
        if io_cfg.get(key):
            io_cfg[key] = resolve_repo_path(io_cfg[key], root_dir)
    roms_cfg = cfg.get("ROMS", {})
    if roms_cfg.get("yaml_loc"):
        roms_cfg["yaml_loc"] = resolve_repo_path(roms_cfg["yaml_loc"], root_dir)
    return cfg


def load_yaml(path: str) -> dict:
    """Load a YAML file and return its contents as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_resolved_config(config_path: str) -> dict:
    """Load resolved_config.yaml and absolutize its paths from its own location.

    Keeping paths relative on disk lets the repo/runs tree be moved across machines.

    Parameters: config_path (str).
    Returns: cfg (dict).
    """
    cfg = load_yaml(config_path)
    return resolve_cfg_paths(cfg, root_dir_from_config_path(config_path))


def save_yaml(path: str, data: dict) -> None:
    """Write a dict to a YAML file."""
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def ensure_dir(path: str) -> None:
    """Create directory (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)


def open_roms_dataset(config_path: str):
    """Open a ROMS history NetCDF and attach xgcm grid metrics.

    Parameters: config_path (str) -- path to resolved_config.yaml.
    Returns: (ds, grid, params) -- prepared Dataset, xgcm.Grid, and config dict.
    """
    params = load_resolved_config(config_path)
    his_path = os.path.join(params["io"]["output_dir"], params["files"]["his"])
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    ds = xr.open_dataset(his_path, decode_times=time_coder)
    ds, grid = prep_ds(ds, params)
    return ds, grid, params
