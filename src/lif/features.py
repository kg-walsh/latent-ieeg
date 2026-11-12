"""Channel selection, referencing, and slow features (log band power + line length) per window."""
import re

import numpy as np
from scipy.signal import welch, resample_poly


def keep_channels(labels, exclude_patterns):
    """Indices of channels whose label does not match any excluded pattern (case-insensitive, whole token)."""
    pats = [p.upper() for p in exclude_patterns]
    keep = []
    for i, l in enumerate(labels):
        u = l.upper().replace(" ", "")
        if not any(u == p or u.startswith(p) and not u[len(p):len(p) + 1].isalpha() for p in pats):
            keep.append(i)
    return keep


def bipolar_pairs(labels):
    """Neighbouring contacts by name: (prefix, n) with (prefix, n+1). Returns list of (i, j, 'A1-A2')."""
    lookup = {}
    for i, l in enumerate(labels):
        m = re.match(r"^(.*?)(\d+)$", l.strip())
        if m:
            lookup[(m.group(1), int(m.group(2)))] = i
    pairs = [(i, lookup[(p, n + 1)], f"{labels[i]}-{labels[lookup[(p, n + 1)]]}")
             for (p, n), i in sorted(lookup.items()) if (p, n + 1) in lookup]
    return pairs


def reference(x, labels, how):
    """x: samples × channels. Returns (x_ref, new_labels)."""
    if how == "bipolar":
        pr = bipolar_pairs(labels)
        return np.stack([x[:, i] - x[:, j] for i, j, _ in pr], 1), [n for _, _, n in pr]
    if how == "car":
        return x - np.nanmean(x, 1, keepdims=True), list(labels)
    return x, list(labels)


def downsample(x, fs_in, fs_out):
    """Polyphase resampling along time (samples × channels). NaNs are filled with 0 first and
    restored as NaN where the original was NaN (approximately)."""
    if fs_out >= fs_in:
        return x, fs_in
    from fractions import Fraction
    fr = Fraction(fs_out / fs_in).limit_denominator(100)
    nan = np.isnan(x)
    y = resample_poly(np.where(nan, 0, x), fr.numerator, fr.denominator, axis=0)
    if nan.any():
        m = resample_poly(nan.astype(float), fr.numerator, fr.denominator, axis=0) > 0.01
        y[m] = np.nan
    return y.astype(np.float32), fs_in * fr.numerator / fr.denominator


def window_features(x, fs, bands, welch_s=2.0, max_nan_frac=0.1):
    """One window (samples × channels) → features × channels: log10 band power per band, then line length.
    Channels with too much missing data get NaN."""
    nan_frac = np.isnan(x).mean(0)
    xf = np.where(np.isnan(x), 0, x)
    xf = xf - xf.mean(0)
    f, pxx = welch(xf, fs=fs, nperseg=int(welch_s * fs), axis=0)          # freq × channels
    feats = []
    for lo, hi in bands.values():
        m = (f >= lo) & (f < hi)
        feats.append(np.log10(np.trapezoid(pxx[m], f[m], axis=0) + 1e-12))
    feats.append(np.log10(np.nanmean(np.abs(np.diff(x, axis=0)), 0) + 1e-12))   # line length
    out = np.array(feats, dtype=np.float32)
    out[:, nan_frac > max_nan_frac] = np.nan
    return out


FEATURE_NAMES = None  # set by feature_names()


def feature_names(cfg):
    return list(cfg["features"]["bands"]) + ["line_length"]
