"""Time-series checks for the slow-feature panel (windows x channels): channel QC, local level, ACF/PACF,
noise fraction, AR residual tests. Used on the TRAINING data to make modeling choices before any test-day scoring."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats


# ---------- QC ----------
def channel_qc(X, labels, max_nan=0.2, z_thresh=4.0, spike_mad=6.0, min_spike=0.02):
    """Per channel: missing fraction, overall SD and 'spikiness' (fraction of windows > spike_mad robust SDs from
    the channel median). Flags channels whose missing fraction > max_nan, or whose log-SD or spikiness is a robust
    outlier (|robust z| > z_thresh) relative to other channels. Spikiness must ALSO exceed min_spike in absolute terms:
    most channels have ~0 spike windows, so the robust spread is ~0 and a relative rule alone flags almost any channel
    with a few spikes. X: raw feature, windows x channels (may contain NaN)."""
    nan = np.isnan(X).mean(0)
    med = np.nanmedian(X, 0)
    mad = 1.4826 * np.nanmedian(np.abs(X - med), 0)
    spikes = np.nanmean(np.abs(X - med) > spike_mad * mad, 0)
    lsd = np.log(np.nanstd(X, 0))
    rz = lambda v: np.clip((v - np.nanmedian(v)) / (1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))) + 1e-12), -99, 99)
    df = pd.DataFrame(dict(nan_frac=nan, log_sd=lsd, spike_frac=spikes, z_log_sd=rz(lsd), z_spike=rz(spikes)),
                      index=labels)
    df["flag"] = (df.nan_frac > max_nan) | (df.z_log_sd.abs() > z_thresh) | ((df.z_spike > z_thresh) & (df.spike_frac > min_spike))
    return df


def artifact_windows(F, ref_rows, z=6.0, frac=0.5, pad=2, local_win=30):
    """Model-free, causal artifact windows. F: windows x features x channels.
    Each value is compared with the median of the PREVIOUS `local_win` windows of the same channel and feature
    (a trailing reference, so a flag never depends on later data and slow drift is ignored). The jump is
    robust-z-scored with the MAD of jumps in ref_rows (e.g. the training day). A window is an artifact if, for ANY
    feature, more than `frac` of channels jump by more than `z` robust SDs at once. Flags are widened by `pad`
    windows on each side (the widening looks `pad` windows ahead; that only affects which windows are excluded).
    local_win=None compares with the median of ref_rows instead (no trailing reference).
    Returns (boolean mask over windows, fraction-of-channels score per window = max over features)."""
    T = F.shape[0]
    if local_win:
        flat = pd.DataFrame(F.reshape(T, -1))
        base = flat.rolling(local_win, min_periods=5).median().shift(1).to_numpy().reshape(F.shape)
        D = F - base
    else:
        D = F - np.nanmedian(F[ref_rows], 0)
    ref = D[ref_rows]
    med = np.nanmedian(ref, 0)
    mad = 1.4826 * np.nanmedian(np.abs(ref - med), 0) + 1e-12
    with np.errstate(invalid="ignore"):
        Rz = np.abs(D - med) / mad
        score = np.nanmax(np.nanmean(Rz > z, 2), 1)
    score = np.nan_to_num(score)
    core = score > frac
    mask = core.copy()
    for k in range(1, pad + 1):
        mask[k:] |= core[:-k]; mask[:-k] |= core[k:]
    return mask, score


def local_level(X, win):
    """Trailing (causal) mean over the last `win` windows, including the current one."""
    return pd.DataFrame(X).rolling(win, min_periods=1).mean().to_numpy()


# ---------- autocorrelation ----------
def acf(X, max_lag):
    """ACF per column (lags 0..max_lag), via FFT on the mean-removed series. X: T x n (no NaN)."""
    X = np.asarray(X, float)
    X = X - X.mean(0)
    T = len(X)
    nfft = 1 << int(np.ceil(np.log2(2 * T)))
    f = np.fft.rfft(X, nfft, axis=0)
    r = np.fft.irfft(f * np.conj(f), nfft, axis=0)[:max_lag + 1]
    return r / r[0]


def pacf_from_acf(r):
    """PACF (lags 0..len(r)-1) from an ACF vector, Durbin-Levinson."""
    m = len(r) - 1
    out = np.zeros(m + 1); out[0] = 1
    phi = np.zeros(m + 1)
    for k in range(1, m + 1):
        num = r[k] - phi[1:k] @ r[1:k][::-1]
        den = 1 - phi[1:k] @ r[1:k]
        a = num / den
        phi_new = phi.copy(); phi_new[k] = a
        phi_new[1:k] = phi[1:k] - a * phi[1:k][::-1]
        phi = phi_new; out[k] = a
    return out


def decorrelation_time(r, thresh=np.exp(-1)):
    """First lag where the ACF falls below thresh (per column); NaN if never within the computed lags."""
    below = r < thresh
    first = below.argmax(0).astype(float)
    first[~below.any(0)] = np.nan
    return first


def signal_fraction(r):
    """If each series = slow AR(1)-like signal + independent window-to-window noise, then acf(1) = s*phi and
    acf(2) = s*phi^2, so s = acf(1)^2 / acf(2) is the fraction of variance that is 'signal'. It is also roughly the
    ceiling on R² for any forecast. Approximate: assumes the signal decays geometrically over 2 lags."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = r[1] ** 2 / r[2]
    return np.clip(s, 0, 1)


# ---------- stationarity ----------
def unit_root_table(X, labels, maxlag=30):
    """ADF (H0: unit root) and KPSS (H0: level-stationary) p-values per channel. Needs statsmodels."""
    from statsmodels.tsa.stattools import adfuller, kpss
    rows = []
    for i, lab in enumerate(labels):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_p = adfuller(X[:, i], maxlag=maxlag, autolag="AIC")[1]
            kpss_p = kpss(X[:, i], regression="c", nlags="auto")[1]      # statsmodels truncates to [0.01, 0.1]
        rows.append(dict(ch=lab, adf_p=adf_p, kpss_p=kpss_p))
    return pd.DataFrame(rows).set_index("ch")


# ---------- AR residual tests ----------
def ar_residuals(Z, p):
    """In-sample one-step residuals of a per-channel AR(p) with intercept (least squares). Z: T x n.
    Returns residuals (T x n, first p rows NaN) and the lag-1 design (for later cross-checks)."""
    T, n = Z.shape
    E = np.full((T, n), np.nan)
    for i in range(n):
        A = np.column_stack([np.ones(T - p)] + [Z[p - j - 1:T - j - 1, i] for j in range(p)])
        y = Z[p:, i]
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        E[p:, i] = y - A @ b
    return E


def ljung_box(E, lags=(10, 30), fitted=0):
    """Ljung-Box per column (H0: residuals are white up to that lag). Returns p-values, columns x lags."""
    E = E[~np.isnan(E).any(1)]
    T = len(E)
    r = acf(E, max(lags))
    out = {}
    for m in lags:
        Q = T * (T + 2) * (r[1:m + 1] ** 2 / (T - np.arange(1, m + 1))[:, None]).sum(0)
        out[f"p_lag{m}"] = stats.chi2.sf(Q, max(m - fitted, 1))
    return pd.DataFrame(out)


def offdiag(C):
    return C[np.triu_indices_from(C, 1)]


def residual_sharing(E, Z, pc1, p):
    """'Shared surprises' vs 'predictive coupling', from per-channel AR(p) residuals E (T x n):
    - same-time correlation between channels' residuals (shared surprises: nobody's past predicted them);
    - correlation of each channel's residual at t with OTHER channels' values at t-1, and with PC1 at t-1
      (information in other channels' past that the channel's own past missed = what a VAR/factor model could use).
    Returns a dict of medians and the per-pair / per-channel arrays."""
    ok = ~np.isnan(E).any(1)
    ok[:p] = False
    idx = np.where(ok)[0]
    idx = idx[idx >= 1]
    Et, Zl, Pl = E[idx], Z[idx - 1], pc1[idx - 1]
    zs = lambda a: (a - a.mean(0)) / a.std(0)
    Et, Zl, Pl = zs(Et), zs(Zl), (Pl - Pl.mean()) / Pl.std()
    same_time = offdiag(np.corrcoef(Et.T))
    lagged = (Et.T @ Zl) / len(idx)                     # [i, j]: corr(e_i[t], z_j[t-1])
    np.fill_diagonal(lagged, np.nan)
    pc1_lag = (Et * Pl[:, None]).mean(0)
    return dict(same_time=same_time, lagged_other=lagged[~np.isnan(lagged)], pc1_lag=pc1_lag,
                n=len(idx))


# ---------- shared structure over time (e.g. before seizures) ----------
METRICS = {
    "pc1_share": "variance explained by PC1",
    "ac1_channels": "lag-1 autocorrelation, channels (median)",
    "ac1_pc1": "lag-1 autocorrelation, PC1",
    "log_var": "log variance, channels (median)",
    "shared_surprise": "same-time corr of AR(1) residuals (median pair)",
}


def rolling_metrics(X, t_s, win, step, bad=None, max_bad=0.2):
    """Shared-structure metrics in sliding blocks of `win` windows, every `step` windows.
    X: windows x channels (prepared: no NaN). Blocks that span a time gap, or with > max_bad of `bad` windows, are NaN.
    Each block is demeaned per channel (so slow drift between blocks doesn't count). Returns a DataFrame with the
    block start/end/centre in hours and the METRICS columns."""
    T, n = X.shape
    bad = np.zeros(T, bool) if bad is None else np.asarray(bad, bool)
    dt = np.median(np.diff(t_s))
    rows = []
    for a in range(0, T - win + 1, step):
        b = a + win
        r = dict(start_h=t_s[a] / 3600, end_h=(t_s[b - 1] + dt) / 3600)
        r["center_h"] = (r["start_h"] + r["end_h"]) / 2
        if not np.allclose(np.diff(t_s[a:b]), dt) or bad[a:b].mean() > max_bad:
            rows.append({**r, **{k: np.nan for k in METRICS}}); continue
        Y = X[a:b]
        r["log_var"] = np.median(np.log(Y.var(0)))
        Z = (Y - Y.mean(0)) / Y.std(0)
        U, s, _ = np.linalg.svd(Z, full_matrices=False)
        r["pc1_share"] = s[0] ** 2 / (s ** 2).sum()
        pc = U[:, 0] * s[0]
        r["ac1_pc1"] = np.corrcoef(pc[:-1], pc[1:])[0, 1]
        ac1 = (Z[:-1] * Z[1:]).mean(0)
        r["ac1_channels"] = np.median(ac1)
        E = Z[1:] - ac1 * Z[:-1]                          # AR(1) residuals per channel
        r["shared_surprise"] = np.median(offdiag(np.corrcoef(E.T)))
        rows.append(r)
    return pd.DataFrame(rows)
