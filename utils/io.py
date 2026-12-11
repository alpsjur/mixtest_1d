# python
"""YAML/filesystem helpers and the ROMS history-dataset loader."""
import os
import yaml
import xarray as xr

from utils.grid import prep_ds


def repo_root_from_cfg(cfg: dict) -> str:
    """
    Repo root directory (where configs/ and profile files live), derived
    from cfg["ROMS"]["yaml_loc"] (which points at <ROOT_DIR>/roms-related).
    """
    yaml_loc = cfg.get("ROMS", {}).get("yaml_loc")
    return os.path.dirname(yaml_loc) if yaml_loc else "."


def root_dir_from_config_path(config_path: str) -> str:
    """
    Repo root inferred purely from a resolved_config.yaml's own location
    (it always lives at <ROOT_DIR>/runs/<run_name>/resolved_config.yaml).
    Used to make a run directory (and the repo it belongs to) portable:
    moving/copying the whole tree elsewhere still resolves correctly,
    without relying on any path baked into the file itself.
    """
    run_dir = os.path.dirname(os.path.abspath(config_path))
    return os.path.dirname(os.path.dirname(run_dir))


def resolve_repo_path(path: str, root_dir: str) -> str:
    """Join a repo-root-relative path to an absolute one (left untouched if already absolute)."""
    return path if os.path.isabs(path) else os.path.join(root_dir, path)


def resolve_cfg_paths(cfg: dict, root_dir: str) -> dict:
    """
    Absolutize cfg["io"]["input_dir"/"output_dir"] and cfg["ROMS"]["yaml_loc"]
    against root_dir if they are stored relative (the current convention).
    Already-absolute paths (older resolved_config.yaml files) are left as-is.
    Mutates and returns cfg.
    """
    io_cfg = cfg.get("io", {})
    for key in ("input_dir", "output_dir"):
        val = io_cfg.get(key)
        if val:
            io_cfg[key] = resolve_repo_path(val, root_dir)
    roms_cfg = cfg.get("ROMS", {})
    yaml_loc = roms_cfg.get("yaml_loc")
    if yaml_loc:
        roms_cfg["yaml_loc"] = resolve_repo_path(yaml_loc, root_dir)
    return cfg


def load_yaml(path: str) -> dict:
    """Load a YAML file and return its contents as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_resolved_config(config_path: str) -> dict:
    """
    Load a resolved_config.yaml and absolutize its io/ROMS paths relative to
    the repo root inferred from config_path's own location (see
    root_dir_from_config_path). This is what makes a run directory portable:
    the repo can be cloned/moved/copied anywhere (e.g. onto lustre) and
    runs/<name>/resolved_config.yaml still resolves to the right files.
    """
    cfg = load_yaml(config_path)
    root_dir = root_dir_from_config_path(config_path)
    return resolve_cfg_paths(cfg, root_dir)


def save_yaml(path: str, data: dict) -> None:
    """Write a dict to a YAML file."""
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def ensure_dir(path: str) -> None:
    """Create a directory (and any parents) if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def open_roms_dataset(config_path: str):
    """
    Open a ROMS history file and return a prepared dataset, grid, and config.

    Reads the resolved config at `config_path`, opens the history NetCDF file
    referenced by that config, and calls `prep_ds` to attach grid metrics.

    Parameters
    ----------
    config_path : str
        Path to a resolved_config.yaml produced by prep_experiment.

    Returns
    -------
    ds : xarray.Dataset
        History dataset with vertical/horizontal metrics attached.
    grid : xgcm.Grid
        xgcm Grid with coordinate metrics for averaging/differencing.
    params : dict
        The loaded config dict (useful for accessing run parameters).
    """
    params = load_resolved_config(config_path)
    his_path = os.path.join(params["io"]["output_dir"], params["files"]["his"])
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    ds = xr.open_dataset(his_path, decode_times=time_coder)
    ds, grid = prep_ds(ds, params)
    return ds, grid, params
