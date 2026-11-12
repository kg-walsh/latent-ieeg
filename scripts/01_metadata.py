"""Step 1: save metadata (channels, fs, duration, start time) and ALL annotation layers for each dataset.

    uv run python scripts/01_metadata.py
Writes outputs/<dataset>/metadata.json and annotations.csv. Look at annotations.csv to find seizure layers.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif.config import load_config, dataset_names, out_dir
from lif import ieeg_io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in dataset_names(cfg):
        od = out_dir(cfg, name)
        ds = ieeg_io.open_dataset(cfg, name)
        meta = ieeg_io.metadata(ds)
        ieeg_io.save_json(meta, od / "metadata.json")
        ann = pd.DataFrame(ieeg_io.annotations(ds))
        ann.to_csv(od / "annotations.csv", index=False)
        print(f"{name}: {len(meta['labels'])} channels, {meta['fs']:g} Hz, {meta['duration_s'] / 3600:.1f} h, "
              f"start_time_usec={meta['start_time_usec']}")
        print("  channel details reported by iEEG.org:", meta.get("channel_details", {}))
        if len(ann):
            print(ann.groupby("layer").size().rename("n_annotations").to_string())
            print(ann.description.value_counts().head(15).to_string())
        else:
            print("  no annotations")


if __name__ == "__main__":
    main()
