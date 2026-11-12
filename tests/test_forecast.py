"""Synthetic check: one slow shared factor + channel-specific AR noise. A 1-factor model with own AR
should beat per-channel AR, and the factor-only model should hurt channels that don't load on the factor."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif import forecast


def synth(T=1440, n=30, seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros(T); e = np.zeros((T, n))
    for t in range(1, T):
        f[t] = 0.97 * f[t - 1] + rng.normal()
        e[t] = 0.8 * e[t - 1] + rng.normal(size=n)
    load = np.r_[np.ones(n - 5), np.zeros(5)]        # last 5 channels ignore the shared factor
    clock = (18 + np.arange(T) * 2 / 60) % 24
    X = f[:, None] * load * 0.6 + e + 0.3 * np.sin(2 * np.pi * clock / 24)[:, None]
    return X, clock, load


def test_factor_helps_and_harms():
    X, clock, load = synth()
    T = len(X)
    df, info = forecast.run(X, clock, slice(0, T // 2), slice(T // 2, T), horizons=(5,), ks=(1, 3, 10), p=2)
    med = df.groupby(["model", "k"]).r2.median()
    assert med[("factor+AR", 1)] > med[("AR", 0)] + 0.02
    per = df[df.horizon == 5].pivot_table(index="ch", columns=["model", "k"], values="r2")
    harm = per[("factor only", 1)] - per[("AR", 0)]
    assert harm[load == 0].mean() < harm[load == 1].mean() - 0.1
    assert info["communality"][1][load == 0].max() < info["communality"][1][load == 1].min()
