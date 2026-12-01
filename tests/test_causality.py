"""Timing audit: a forecast made at time t must not change if any data after t are altered.

We build features with a shared slow factor, artifacts and missing values; run the whole chain
(artifact detection -> masks -> causal fill -> EWMA -> AR / VAR / LSSM / AR + state); then corrupt everything after
T0 (huge jumps that trigger new artifacts, missing values, noise) and rerun the chain from scratch. Every forecast
whose origin is before T0 must be bit-for-bit identical."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif import multichannel, prep, tsdiag

T, N, DAY = 2160, 12, 720
TRAIN, TEST = slice(0, 2 * DAY), slice(2 * DAY, T)
HORIZONS = (1, 5, 15)


def make_raw(seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros(T); e = np.zeros((T, N))
    for t in range(1, T):
        f[t] = 0.95 * f[t - 1] + rng.normal()
        e[t] = 0.6 * e[t - 1] + rng.normal(size=N)
    X = 3 + 0.3 * f[:, None] + 0.5 * e + 0.2 * np.sin(np.arange(T) / 300)[:, None]
    X[[300, 1000, 1700], :] += 8                     # artifacts hitting all channels
    X[[500, 1600], 3] = np.nan                       # missing values
    return X


def chain(Xraw):
    """Everything from raw feature values to forecasts, recomputed from scratch."""
    core, _ = tsdiag.artifact_windows(Xraw[:, None, :], TRAIN, z=6.0, frac=0.5, pad=0, local_win=30)
    X, ch_ok, live, retro, missing = prep.series_from_feature(Xraw, core, TRAIN, pad=2)
    r = multichannel.fit_and_forecast(X, np.zeros(T), live, retro, TRAIN, TEST, HORIZONS, 2, ("ewm", 30),
                                      [1], [1], dict(n_iter=40, tol=1e-6))
    return r, live, retro


def test_masks_live_is_causal_retro_looks_back():
    core = np.zeros(10, bool); core[5] = True
    live, retro = prep.pad_masks(core, 2)
    assert np.flatnonzero(live).tolist() == [5, 6, 7]
    assert np.flatnonzero(retro).tolist() == [3, 4, 5, 6, 7]


def test_forecasts_do_not_change_when_later_data_change():
    X1 = make_raw()
    T0 = 1800                                        # inside the test period
    X2 = X1.copy()
    rng = np.random.default_rng(9)
    X2[T0:] += rng.normal(scale=2.0, size=X2[T0:].shape)
    X2[[T0, T0 + 50, T0 + 200], :] += 20             # new artifacts after T0
    X2[T0 + 10:T0 + 30, :5] = np.nan                 # new missing values after T0
    r1, live1, _ = chain(X1)
    r2, live2, _ = chain(X2)
    assert np.array_equal(live1[:T0], live2[:T0])
    n_checked = 0
    for h in HORIZONS:
        o1, o2 = r1["TE"][h], r2["TE"][h]
        keep = np.intersect1d(o1[o1 < T0], o2[o2 < T0])
        assert len(keep) > 0.8 * len(o1[o1 < T0 - h])   # origins before T0 are (almost all) still scored
        for name, F1 in r1["FC"][h].items():
            a = F1[np.searchsorted(o1, keep)]
            b = r2["FC"][h][name][np.searchsorted(o2, keep)]
            assert np.array_equal(a, b), f"{name} at h={h} changed when data after T0 changed"
            n_checked += a.size
    assert n_checked > 0
