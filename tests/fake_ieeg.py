"""A fake iEEG.org dataset for testing without network access: 2 strips of contacts whose
power follows a shared slow 'sleep' rhythm plus channel-specific slow drifts."""
import numpy as np


class FakeDetails:
    def __init__(s, fs, dur_us): s.sample_rate, s.duration, s.start_time = fs, dur_us, 1_600_000_000_000_000


class FakeAnn:
    def __init__(s, t0, t1, d): s.start_time_offset_usec, s.end_time_offset_usec, s.description = t0, t1, d


class FakeDataset:
    def __init__(s, hours=3, fs=512.0, n_per_strip=6, seed=0):
        s.fs, s.hours = fs, hours
        s.labels = [f"LA{i}" for i in range(1, n_per_strip + 1)] + [f"RB{i}" for i in range(1, n_per_strip + 1)] + ["EKG1"]
        rng = np.random.default_rng(seed)
        s.load = rng.uniform(0.5, 1.5, len(s.labels))                  # how strongly each channel follows 'sleep'
        s.own_phase = rng.uniform(0, 2 * np.pi, len(s.labels))
        s.rng = rng

    def get_channel_labels(s): return s.labels
    def get_time_series_details(s, label): return FakeDetails(s.fs, s.hours * 3600e6)
    def get_annotation_layers(s): return {"Seizures": 1}
    def get_annotations(s, layer): return [FakeAnn(5000e6, 5060e6, "seizure")]

    def get_data(s, start_us, dur_us, idx):
        n = int(round(dur_us / 1e6 * s.fs)); t = start_us / 1e6 + np.arange(n) / s.fs
        sleep = 1 + 0.8 * np.sin(2 * np.pi * t / 5400)                     # shared 90-min rhythm (fast for testing)
        out = np.zeros((n, len(idx)), np.float32)
        for k, i in enumerate(idx):
            own = 1 + 0.3 * np.sin(2 * np.pi * t / 2400 + s.own_phase[i])
            amp_slow = sleep ** s.load[i] * own
            slow = np.sin(2 * np.pi * (2.0 + 0.2 * i) * t + s.own_phase[i]) * amp_slow * 20   # delta-ish rhythm, own frequency
            out[:, k] = slow + s.rng.normal(0, 5, n)
        return out
