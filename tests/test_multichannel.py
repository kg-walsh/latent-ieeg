"""fit_and_forecast on synthetic data: a slow shared factor + private AR noise. Adding the filtered shared state to
each channel's own lags should beat the per-channel AR; with no shared factor it should not help."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif import multichannel


def synth(T=2160, n=20, shared=0.8, seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros(T); e = np.zeros((T, n))
    for t in range(1, T):
        f[t] = 0.9 * f[t - 1] + rng.normal()
        e[t] = 0.5 * e[t - 1] + rng.normal(size=n)
    return f[:, None] * shared + e + rng.normal(scale=1.0, size=(T, n))     # plus measurement noise


def gain(X):
    T = len(X); bad = np.zeros(T, bool); bad[700:703] = True
    r = multichannel.fit_and_forecast(X, np.zeros(T), bad, bad, slice(0, 1440), slice(1440, T), (1, 5), 2, ("ewm", 30),
                                      [1], [1], dict(n_iter=100, tol=1e-6))
    rm = lambda m, h: np.sqrt(np.mean((r["FC"][h][m] - r["Y"][h]) ** 2))
    return 1 - rm("AR(2) + state(1)", 1) / rm("AR(2)", 1)


def test_shared_state_helps_only_when_present():
    assert gain(synth(shared=0.8)) > 0.02
    assert gain(synth(shared=0.0)) < 0.01


def test_stouffer():
    z, p = multichannel.stouffer([1.96, 1.96])
    assert np.isclose(z, 2 * 1.96 / np.sqrt(2)) and p < 0.01
