# latent-ieeg

Course project (ML for Time Series, topic 07): **when is a low-dimensional hidden state enough to forecast many slow iEEG feature series?**
Series = one slow feature (log band power in 2-minute windows) per channel, from continuous iEEG on iEEG.org.

## Setup
```
uv sync                      # installs dependencies, including ieegpy from GitHub
```
Edit `config.yaml`: your iEEG.org `username`, the path to your password `.bin` file, and a dataset name.

## Run
```
uv run python scripts/01_metadata.py            # channels, fs, duration, start time, ALL annotation layers
uv run python scripts/02_features.py --hours 1  # quick test: first hour only
uv run python scripts/02_features.py            # full run (resumable; one file per hour)
```
Then open the notebooks in order (each reads what the previous one saved):
- `notebooks/01_data_audit_eda.ipynb`: data audit table, annotations and seizures, the analysis span and its days (train / validation / held-out test), channel QC, artifact windows, first look and shared structure (training + validation days only). Saves `qc.json`.
- `notebooks/02_stationarity_structure.ipynb`: training day only. Level and difference plots, rolling mean/SD, ADF/KPSS, ACF/PACF and lag plots for each candidate transformation (raw, differences, trailing levels, EWMA levels), noise fraction, seasonality.
- `notebooks/03_univariate_baselines.ipynb`: fit on the training day, score on the validation day. Task spec, simple baselines (mean, naive, drift, seasonal naive, levels), per-channel AR for every transformation x number of lags (aligned targets, RMSE/MAE), selection, residual diagnostics, coefficients, hand-checked timing and a worked forecast reconstructed to levels, seasonality check. Freezes the spec to `choices.json`.
- `04` (next): multivariate development on the validation day (PCA factors, VAR, Kalman dynamic factor model).
- `05_final_test_v1`: the frozen first test run (spec v1). Kept as a record; do not rerun.
- `06_preseizure_quick_look.ipynb`: exploratory.

Test days are never loaded in notebooks 02–04.

Outputs go to `outputs/<dataset>/`: `metadata.json`, `annotations.csv`, `qc.json`, `choices.json`, `features/hour_XXXX.npz`
(F [windows, features, channels], t_s, labels, feature_names). No raw data are kept.

## Test (no network needed)
```
uv run pytest -q          # fake dataset end to end, plus a synthetic check of the forecasting models
```
