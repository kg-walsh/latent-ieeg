"""Load the project config and resolve output paths (same conventions as before)."""
from pathlib import Path

import yaml


def load_config(path="config.yaml"):
    """Read config.yaml. Relative paths in it are resolved against the config file's folder."""
    path = Path(path).expanduser().resolve()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(path.parent)
    return cfg


def resolve(cfg, p):
    if p is None:
        return None
    p = Path(p).expanduser()
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def dataset_names(cfg):
    return [d["name"] for d in cfg["datasets"]]


def dataset_cfg(cfg, name=None):
    if name is None:
        return cfg["datasets"][0]
    for d in cfg["datasets"]:
        if d["name"] == name:
            return d
    raise KeyError(f"Dataset {name!r} not in config")


def out_dir(cfg, name, *sub):
    """outputs/<dataset>/<sub...>, created if missing."""
    d = resolve(cfg, cfg["output_dir"]) / name
    for s in sub:
        d = d / s
    d.mkdir(parents=True, exist_ok=True)
    return d
