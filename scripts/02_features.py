"""Step 2 (can run overnight): stream each dataset in chunks and save slow features per window.

One file per hour: outputs/<dataset>/features/hour_XXXX.npz with
    F [windows, features, channels] float32, t_s [windows] (window start, s from recording start),
    labels [channels], feature_names. Resumable: rerun to skip hours already saved.

    uv run python scripts/02_features.py
    uv run python scripts/02_features.py --hours 1        # quick test: first hour only
"""
import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif.config import load_config, dataset_names, dataset_cfg, out_dir
from lif import ieeg_io, features as feat


def process_hour(ds, meta, cfg, hour_start_s, idx, raw_labels):
    fc, dc = cfg["features"], cfg["download"]
    fs = meta["fs"]; win = fc["window_s"]; chunk = dc["chunk_min"] * 60
    F, T, labels = [], [], None
    for c0 in np.arange(hour_start_s, hour_start_s + 3600, chunk):
        x = ieeg_io.load_window(ds, c0, chunk, fs, idx, dc["max_points"], dc["retries"])
        x, labels = feat.reference(x, raw_labels, fc["reference"])
        x, fs_w = feat.downsample(x, fs, fc["fs_work"])
        n_win = int(round(win * fs_w))
        for w in range(int(chunk // win)):
            seg = x[w * n_win:(w + 1) * n_win]
            if len(seg) < n_win:
                break
            F.append(feat.window_features(seg, fs_w, fc["bands"], fc["welch_s"], fc["max_nan_frac"]))
            T.append(c0 + w * win)
    return np.array(F, np.float32), np.array(T), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--hours", type=int, default=None, help="override the number of hours (testing)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in dataset_names(cfg):
        dcfg = dataset_cfg(cfg, name); od = out_dir(cfg, name); fdir = out_dir(cfg, name, "features")
        meta = ieeg_io.load_json(od / "metadata.json")                   # run 01_metadata.py first
        idx = feat.keep_channels(meta["labels"], cfg["features"]["exclude_patterns"])
        raw_labels = [meta["labels"][i] for i in idx]
        hours = a.hours or dcfg["hours"]
        h_max = int(meta["duration_s"] // 3600)
        todo = [h for h in range(dcfg["start_h"], min(dcfg["start_h"] + hours, h_max))
                if not (fdir / f"hour_{h:04d}.npz").exists()]
        print(f"\n=== {name} === {len(raw_labels)} channels kept, {len(todo)} hours to process "
              f"(started {dt.datetime.now():%H:%M})")
        ds = ieeg_io.open_dataset(cfg, name)
        for k, h in enumerate(todo):
            tic = time.time()
            try:
                F, T, labels = process_hour(ds, meta, cfg, h * 3600, idx, raw_labels)
            except Exception as e:
                print(f"  hour {h}: error ({str(e)[:120]}); reopening session and retrying once")
                ds = ieeg_io.open_dataset(cfg, name)
                F, T, labels = process_hour(ds, meta, cfg, h * 3600, idx, raw_labels)
            tmp = fdir / f"hour_{h:04d}.tmp.npz"
            np.savez(tmp, F=F, t_s=T, labels=np.array(labels), feature_names=np.array(feat.feature_names(cfg)))
            tmp.replace(fdir / f"hour_{h:04d}.npz")
            eta = (time.time() - tic) * (len(todo) - k - 1) / 3600
            print(f"  hour {h}: {F.shape[0]} windows × {F.shape[2]} channels, {time.time() - tic:.0f} s | ETA {eta:.1f} h",
                  flush=True)


if __name__ == "__main__":
    main()
