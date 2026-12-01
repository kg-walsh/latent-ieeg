# latent-ieeg

How much of iEEG forecasting skill comes from a low-dimensional shared state, versus each channel's own history?
Data: log band power in 2-min windows from open iEEG.org recordings.

## Setup
```
uv sync
```
In `config.yaml`, set your iEEG.org username, the path to your password `.bin` file, and the dataset name.

## Run
```
uv run python scripts/01_metadata.py     # channels, sampling rate, annotations
uv run python scripts/02_features.py     # band power per 2-min window (resumable)
```
Then run the notebooks in order:

| notebook | what it does | saves |
|---|---|---|
| `01_data_audit_eda` | data audit, channel QC, artifact windows, train/validation/test days | `qc.json` |
| `02_stationarity_structure` | drift and memory checks (training day) | |
| `03_univariate_baselines` | baselines and per-channel AR; picks detrending and lags (validation day) | `choices.json` |
| `04_multichannel_models` | VAR, LSSM and AR + state; picks k, freezes the test plan (validation day) | `multichannel.json` |
| `05_final_test` | all models on the held-out test days | result tables (`test_*.csv`) |

Test days are only used in notebook 05. Outputs go to `outputs/<dataset>/`; no raw data are stored.

## Tests
```
uv run pytest -q     # simulated data, no network
```
Includes a timing check: no forecast changes when later data change.
