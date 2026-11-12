"""Checks for the time-series helpers: PACF of an AR(2), signal fraction of AR(1) + noise, QC flags."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif import tsdiag


def test_pacf_ar2():
    rng = np.random.default_rng(0); x = np.zeros(5000)
    for t in range(2, 5000):
        x[t] = 0.6 * x[t - 1] + 0.3 * x[t - 2] + rng.normal()
    p = tsdiag.pacf_from_acf(tsdiag.acf(x[:, None], 6)[:, 0])
    assert abs(p[2] - 0.3) < 0.05 and np.all(np.abs(p[3:]) < 0.05)


def test_signal_fraction():
    rng = np.random.default_rng(1); s = np.zeros(20000)
    for t in range(1, 20000):
        s[t] = 0.9 * s[t - 1] + rng.normal()
    y = s + rng.normal(0, s.std(), 20000)                  # half signal, half noise
    assert abs(tsdiag.signal_fraction(tsdiag.acf(y[:, None], 2))[0] - 0.5) < 0.05


def test_qc_flags_bad_channels():
    rng = np.random.default_rng(2); X = rng.normal(size=(500, 20))
    X[:, 3] *= 0.01; X[rng.random(500) < 0.05, 7] += 20
    qc = tsdiag.channel_qc(X, [f"c{i}" for i in range(20)])
    assert set(qc.index[qc.flag]) == {"c3", "c7"}


def test_artifact_windows():
    rng = np.random.default_rng(3); T = 2000
    F = rng.normal(size=(T, 3, 30))
    F += np.linspace(0, 20, T)[:, None, None]              # strong slow drift: must NOT be flagged
    F[1500, 1, :25] += 15                                  # brief glitch, most channels: flagged
    F[700, 0, :5] += 15                                    # local event in a few channels: not flagged
    mask, score = tsdiag.artifact_windows(F, slice(0, 500), z=8, pad=2)
    assert mask[1498:1503].all() and not mask[700] and mask.sum() == 5
    old, _ = tsdiag.artifact_windows(F, slice(0, 500), z=8, pad=2, local_win=None)
    assert old.sum() > 10 * mask.sum()                     # the old fixed-reference rule flags the drift
