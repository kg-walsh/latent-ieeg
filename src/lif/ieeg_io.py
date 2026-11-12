"""Thin wrapper around ieegpy: open a dataset, read metadata/annotations, load a window of data."""
import json
import time

import numpy as np

from .config import resolve


def open_dataset(cfg, name):
    from ieeg.auth import Session
    with open(resolve(cfg, cfg["ieeg"]["password_file"])) as f:
        pwd = f.read().strip()
    return Session(cfg["ieeg"]["username"], pwd).open_dataset(name)


def metadata(ds):
    """Labels, sampling rate, duration and start time (as stored on iEEG.org; may be de-identified)."""
    labels = list(ds.get_channel_labels())
    det = ds.get_time_series_details(labels[0])
    start_usec = getattr(ds, "start_time", None) or getattr(det, "start_time", None)
    # everything simple the portal reports about the first channel (e.g. units, voltage conversion factor)
    details = {k: v for k, v in vars(det).items() if isinstance(v, (int, float, str)) and not k.startswith("_")}
    return dict(labels=labels, fs=float(det.sample_rate),
                duration_s=float(det.duration) / 1e6,
                start_time_usec=int(start_usec) if start_usec is not None else None,
                channel_details=details)


def annotations(ds):
    """All annotation layers as rows: layer, start_s, end_s, description."""
    rows = []
    for layer in ds.get_annotation_layers():
        for a in ds.get_annotations(layer):
            rows.append(dict(layer=layer, start_s=a.start_time_offset_usec / 1e6,
                             end_s=a.end_time_offset_usec / 1e6, description=a.description,
                             type=getattr(a, "type", "")))
    return rows


def load_window(ds, start_s, dur_s, fs, idx, max_points, retries=3):
    """samples × channels for [start_s, start_s + dur_s), split into requests of <= max_points."""
    n_total = int(round(dur_s * fs))
    step = max(1, int(max_points // len(idx)))
    out, done = [], 0
    while done < n_total:
        n = min(step, n_total - done)
        t0 = start_s + done / fs
        for attempt in range(retries):
            try:
                x = ds.get_data(int(round(t0 * 1e6)), int(round(n / fs * 1e6)), list(idx))
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        x = np.asarray(x, dtype=np.float32)
        if x.shape[0] < n:                                   # pad short returns with NaN
            x = np.vstack([x, np.full((n - x.shape[0], x.shape[1]), np.nan, np.float32)])
        out.append(x[:n]); done += n
    return np.vstack(out)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)
