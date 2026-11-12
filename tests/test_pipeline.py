"""End-to-end test with a fake dataset: metadata -> features -> load."""
import sys, importlib.util
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
from fake_ieeg import FakeDataset
from lif import ieeg_io, data
from lif.config import load_config


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_end_to_end(tmp_path, monkeypatch):
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["datasets"] = [dict(name="FAKE", start_h=0, hours=3)]
    cfg["output_dir"] = str(tmp_path / "outputs")
    cfg_path = tmp_path / "config.yaml"; yaml.safe_dump(cfg, open(cfg_path, "w"))
    ds = FakeDataset(hours=3)
    monkeypatch.setattr(ieeg_io, "open_dataset", lambda cfg, name: ds)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path)])
    load_script("01_metadata").main()
    load_script("02_features").main()
    c = load_config(cfg_path)
    F, t, labels, names, meta = data.load_features(c, "FAKE")
    assert F.shape == (90, 7, 10)                   # 3 h of 2-min windows, 6 bands + line length, 10 bipolar channels
    assert "EKG1" not in " ".join(labels)
    assert np.isfinite(F).all()
    # delta power should follow the shared 90-minute rhythm in every channel
    d = F[:, names.index("delta"), :]
    assert np.median(np.corrcoef(d.T)[np.triu_indices(10, 1)]) > 0.5
