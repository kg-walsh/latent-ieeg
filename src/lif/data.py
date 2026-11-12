"""Load the saved hourly feature files into one array."""
import numpy as np

from .config import out_dir
from . import ieeg_io


def load_features(cfg, name):
    """Returns F [windows, features, channels], t_s [windows], labels, feature_names, meta."""
    fdir = out_dir(cfg, name, "features")
    files = sorted(fdir.glob("hour_*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"No feature files in {fdir}; run scripts/02_features.py")
    parts = [np.load(f) for f in files]
    F = np.concatenate([p["F"] for p in parts]); t = np.concatenate([p["t_s"] for p in parts])
    labels = [str(l) for l in parts[0]["labels"]]; names = [str(n) for n in parts[0]["feature_names"]]
    meta = ieeg_io.load_json(out_dir(cfg, name) / "metadata.json")
    return F, t, labels, names, meta
