"""From saved features to the model-ready series, with timing kept honest.

Two masks over windows:
  live   = what a real-time system knows at each window: artifact windows (the causal rule flags a window using
           only the past), the `pad` windows AFTER each one, and windows with missing values.
           Used for model inputs at forecast time and for the LSSM filter outside the training period.
  retro  = live plus the `pad` windows BEFORE each artifact (only knowable later). Used to exclude forecast
           TARGETS from scoring and to drop windows from training (training data are all in the past when a
           model is fit, so hindsight is allowed there).

Values: windows in the live mask are blanked and filled with the last good value (forward fill), so a filled value
never uses later data. They are never inputs or targets; the fill only feeds the EWMA level. Channels are kept if
at most `max_nan_ch` of their TRAINING windows are missing.
"""
import datetime as dt

import numpy as np
import pandas as pd

from . import data


def pad_masks(core, pad):
    """core: boolean artifact flags per window. Returns (live, retro): live adds the `pad` windows after each
    flagged window; retro also adds the `pad` windows before it."""
    core = np.asarray(core, bool)
    live, retro = core.copy(), core.copy()
    for k in range(1, pad + 1):
        live[k:] |= core[:-k]
        retro[k:] |= core[:-k]
        retro[:-k] |= core[k:]
    return live, retro


def series_from_feature(Xraw, core, train_rows, pad=2, max_nan_ch=0.2):
    """Xraw: windows x channels (one feature, kept channels, may contain NaN). core: artifact flags.
    train_rows: index or slice of training windows (decides which channels to keep).
    Returns X (no NaN), ch_ok (channels kept), live, retro, missing (windows with any missing kept channel)."""
    ch_ok = np.isnan(Xraw[train_rows]).mean(0) <= max_nan_ch
    Xk = Xraw[:, ch_ok]
    missing = np.isnan(Xk).any(1)
    live, retro = pad_masks(core, pad)
    live |= missing
    retro |= missing
    X = Xk.copy()
    X[live] = np.nan
    X = pd.DataFrame(X).ffill().bfill().to_numpy()   # bfill only touches the first windows of the training period
    return X, ch_ok, live, retro, missing


def load_series(cfg, name, ch, start_h=None, end_h=None):
    """Load one feature for the kept channels between start_h and end_h (default: training-day start to end of the
    last test day), using the QC decisions in `ch` (qc.json / choices.json). Returns a dict with X, chans, t_s,
    clock_h, live, retro, missing, core, n_day, per_h, W."""
    tday = ch["train_day_h"] if "train_day_h" in ch else ch["train_h"]     # choices.json vs qc.json naming
    F, t_s, labels, fnames, meta = data.load_features(cfg, name)
    W = cfg["features"]["window_s"]; per_h = int(3600 / W)
    start_h = tday[0] if start_h is None else start_h
    end_h = ch["test_days_h"][-1][1] if end_h is None else end_h
    m = (t_s >= start_h * 3600) & (t_s < end_h * 3600)
    F, t_s = F[m], t_s[m]
    assert np.allclose(np.diff(t_s), W), "expected one window every W seconds with no gaps"
    t0 = dt.datetime.fromtimestamp(meta["start_time_usec"] / 1e6, dt.timezone.utc)
    clock_h = (t0.hour + t0.minute / 60 + t0.second / 3600 + t_s / 3600) % 24
    keep = np.array([l not in ch["drop_channels"] for l in labels])
    Xraw = F[:, fnames.index(ch["feature"]), :][:, keep]
    core = np.isin(t_s, ch["artifact_core_t_s"])
    n_day = 24 * per_h
    train_rows = (t_s >= tday[0] * 3600) & (t_s < tday[1] * 3600)
    X, ch_ok, live, retro, missing = series_from_feature(Xraw, core, train_rows, pad=ch["artifact_rule"]["pad"])
    chans = [l for l, k in zip(np.array(labels)[keep], ch_ok) if k]
    return dict(X=X, chans=chans, t_s=t_s, clock_h=clock_h, live=live, retro=retro, missing=missing, core=core,
                n_day=n_day, per_h=per_h, W=W)
