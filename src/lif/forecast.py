"""Topic 07: when is a low-dimensional hidden state enough? Direct h-step forecasts of one slow feature
across channels with simple baselines, per-channel AR, ridge VAR and k-factor models, all with time-of-day terms,
relative to a choice of 'level' (fixed mean, trailing mean, EWMA, or first differences).

Conventions
- Z: windows x channels, regularly spaced (one row per 2-min window), z-scored on the TRAINING rows only.
- Direct forecasting: a separate regression for each horizon h, predicting Z[t+h] from data up to t.
- Every model gets the same time-of-day terms (24 h and 12 h sin/cos) at the target time.
- Ridge penalty: chosen per model and horizon on the last 25% of the training origins, then refit on all.
"""
import numpy as np
import pandas as pd

ALPHAS = (0.1, 1, 10, 100, 1e3, 1e4, 1e5)   # ridge penalties tried; chosen within the training data


# ---------- data preparation ----------
def prepare(X, max_nan_ch=0.2, rows=None):
    """Keep channels with <= max_nan_ch missing (counted on `rows`, e.g. the training day; default all rows);
    fill remaining gaps with the last good value (causal), then the first good value for leading gaps.
    For the forecasting notebooks use prep.load_series, which also builds the live / retrospective masks."""
    rows = slice(None) if rows is None else rows
    ch_ok = np.isnan(X[rows]).mean(0) <= max_nan_ch
    X = pd.DataFrame(X[:, ch_ok]).ffill().bfill().to_numpy()
    return X, ch_ok


def tod(clock_h):
    w = 2 * np.pi * np.asarray(clock_h) / 24
    return np.column_stack([np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


def lagged(Z, p):
    """Row t = [Z[t], Z[t-1], ..., Z[t-p+1]] (NaN for t < p-1). Shape T x (n*p), lag-major blocks."""
    T, n = Z.shape
    L = np.full((T, n * p), np.nan)
    for j in range(p):
        L[j:, j * n:(j + 1) * n] = Z[:T - j]
    return L


# ---------- ridge ----------
def ridge_fit(X, Y, alpha):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    B = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ Yc)
    return B, my - mx @ B


def ridge_pred(X, fit):
    B, c = fit
    return X @ B + c


def _select_alpha(build, tr, h, alphas):
    """build(origins) -> (X, Y) or list of per-channel (X, Y). Pick alpha on the last 25% of train origins."""
    cut = int(len(tr) * 0.75)
    fit_o, val_o = tr[:cut], tr[cut + h:]            # gap of h so validation targets are not in fit targets
    if len(val_o) < 5 or len(fit_o) < 10:
        return alphas[len(alphas) // 2]
    errs = []
    for a in alphas:
        e = 0.0
        for (Xf, Yf), (Xv, Yv) in zip(_as_list(build(fit_o)), _as_list(build(val_o))):
            e += ((ridge_pred(Xv, ridge_fit(Xf, Yf, a)) - Yv) ** 2).sum()
        errs.append(e)
    return alphas[int(np.argmin(errs))]


def _as_list(b):
    return b if isinstance(b, list) else [b]


def _fit_predict(build, tr, te, h, alphas, return_fits=False):
    a = _select_alpha(build, tr, h, alphas)
    btr, bte = build(tr), build(te)
    fits = [ridge_fit(Xf, Yf, a) for Xf, Yf in _as_list(btr)]
    out = [ridge_pred(Xt, f) for f, (Xt, _) in zip(fits, _as_list(bte))]
    pred = np.column_stack(out) if isinstance(btr, list) else out[0]
    return (pred, a, fits) if return_fits else (pred, a)


def level_and_input(Xraw, level):
    """The two pieces every model uses. M[t] = the 'level' each forecast is made relative to (the forecast of
    X[t+h] is M[t] + predicted deviation); R[t] = the series the models' lagged inputs are built from.
      None            M = 0,                  R = X              (raw values, fixed training mean)
      ('mean', w)     M = trailing mean of the last w windows (incl. t),   R = X - M
      ('ewm', hl)     M = exponentially weighted mean, half-life hl windows (causal), R = X - M
      ('diff',)       M = X[t] (the last value), R = X[t] - X[t-1]   (first differences; ARIMA-style d = 1)"""
    X = pd.DataFrame(Xraw)
    if level is None:
        M = np.zeros_like(Xraw); R = Xraw.copy()
    elif level[0] == "mean":
        M = X.rolling(int(level[1]), min_periods=1).mean().to_numpy(); R = Xraw - M
    elif level[0] == "ewm":
        M = X.ewm(halflife=float(level[1]), adjust=True).mean().to_numpy(); R = Xraw - M
    elif level[0] == "diff":
        M = Xraw.copy(); R = X.diff().fillna(0).to_numpy()
    else:
        raise ValueError(level)
    return M, R


def level_name(level):
    if level is None:
        return "none (fixed mean)"
    if level[0] == "diff":
        return "first differences"
    return f"trailing mean {level[1]} windows" if level[0] == "mean" else f"EWMA half-life {level[1]} windows"


# ---------- one experiment ----------
def run(Xraw, clock_h, train, test, horizons=(1, 5, 15, 30), ks=(0, 1, 2, 3, 5, 10, 20), p=3,
        bad=None, alphas=ALPHAS, labels=None, use_tod=True, level_win=None, level=None, keep_preds=False,
        univariate_only=False, bad_retro=None):
    """Fit on windows in `train` (slice), score on targets in `test` (slice).
    Xraw: windows x channels (already prepared). clock_h: clock time (h) of each window.
    bad: boolean per window known in real time (the 'live' mask: artifacts, windows after them, missing values).
        Forecast origins in the test period whose lags are bad are skipped.
    bad_retro: optional, a superset of bad that also uses hindsight (e.g. windows just BEFORE an artifact). Used for
        everything that may look back: training windows (standardization, PCA, training origins and targets) and
        test-period TARGETS. Default: same as bad.
    use_tod: add time-of-day terms. Turn off when training covers < 24 h (a daily cycle can't be estimated).
    level: how the non-stationary part is removed (see level_and_input): None, ('mean', w), ('ewm', hl), ('diff',).
        level_win=w is shorthand for level=('mean', w). Models see lags of R and forecast X[t+h] - M[t];
        M[t] is added back. All transformations are causal (use data up to t only).
    univariate_only: fit only the baselines and the per-channel AR (fast; for choosing the transformation and P).
    keep_preds: also return the forecasts, info['preds'][h] = dict(te=origins, Y=actual, models={(model, k): forecast}),
        and the per-channel AR fits, info['ar_fits'][h] = list of (B, c) in model units, plus mu, sd, M for
        reconstructing a forecast by hand.
    Scores are always on the original feature values: r2 (vs. the scored period's mean), mse (in units of the
    channel's training variance), mse_raw and mae (in the feature's own units).
    Returns (scores DataFrame, info dict)."""
    T, n = Xraw.shape
    if level is None and level_win:
        level = ("mean", level_win)
    M, R = level_and_input(Xraw, level)
    bad = np.zeros(T, bool) if bad is None else np.asarray(bad, bool)
    retro = bad.copy() if bad_retro is None else (np.asarray(bad_retro, bool) | bad)
    tr_rows = np.arange(train.start, train.stop)
    tr_rows = tr_rows[~retro[tr_rows]]               # standardization and PCA ignore bad (e.g. artifact) windows
    mu, sd = R[tr_rows].mean(0), R[tr_rows].std(0)
    Z = (R - mu) / sd                               # model inputs, standardized
    L = lagged(Z, p)
    D = tod(clock_h) if use_tod else np.zeros((T, 1))   # a constant column = no time-of-day information
    span = p + (1 if level is not None and level[0] == "diff" else 0)   # a difference also uses the window before
    lagmask = lambda b: np.convolve(b.astype(float), np.ones(span), mode="full")[:T] > 0
    bad_lag, retro_lag = lagmask(bad), lagmask(retro)
    labels = list(range(n)) if labels is None else list(labels)

    if not univariate_only:
        # PCA on training rows: loadings V (channels x components), singular values s
        _, s, Vt = np.linalg.svd(Z[tr_rows], full_matrices=False)
        V = Vt.T
        Fall = Z @ V                                   # factor scores, all windows
        f_sd = Fall[tr_rows].std(0)
        Fall = Fall / f_sd                              # unit variance on train so ridge treats them fairly
        FL = lagged(Fall, p)                            # lag-major: block j holds all components at lag j
        ncomp = V.shape[1]
        communality = {k: (V[:, :k] ** 2 * s[:k] ** 2).sum(1) / (Z[tr_rows] ** 2).sum(0) for k in ks if k > 0}
    else:
        s = V = None; communality = {}

    def factor_cols(k):                             # columns of FL for the first k components, all lags
        return np.concatenate([np.arange(j * ncomp, j * ncomp + k) for j in range(p)])

    rows, kept, ar_fits = [], {}, {}
    for h in horizons:
        o = np.arange(span - 1, T - h)
        o_tr = o[~retro_lag[o] & ~retro[o + h]]          # training: hindsight allowed
        o_te = o[~bad_lag[o] & ~retro[o + h]]            # test: inputs as known live; targets judged in hindsight
        tr = o_tr[(o_tr + h >= train.start) & (o_tr + h < train.stop) & (o_tr >= train.start + span - 1)]
        te = o_te[(o_te + h >= test.start) & (o_te + h < test.stop)]
        if len(tr) < 20 or len(te) < 5:
            continue
        tgt = lambda oo: (Xraw[oo + h] - M[oo] - mu) / sd    # target in model units
        preds = {}

        # baselines: time-of-day only; persistence; local level (= the level itself, deviation 0)
        preds[("time of day", 0)] = _fit_predict(lambda oo: (D[oo + h], tgt(oo)), tr, te, h, alphas)
        preds[("persistence", 0)] = ((Xraw[te] - M[te] - mu) / sd, np.nan)
        if level is not None and level[0] in ("mean", "ewm"):
            preds[("local level", 0)] = (np.broadcast_to(-mu / sd, (len(te), n)), np.nan)

        # per-channel AR(p) = factor+AR with k=0
        def ar_build(oo, k=0, cols=None):
            out = []
            for i in range(n):
                parts = [L[oo][:, i::n], D[oo + h]]
                if k:
                    parts.insert(1, FL[oo][:, cols])
                out.append((np.column_stack(parts), tgt(oo)[:, i]))
            return out
        pa, aa, fa = _fit_predict(ar_build, tr, te, h, alphas, return_fits=True)
        preds[("AR", 0)] = (pa, aa)
        ar_fits[h] = dict(fits=fa, alpha=aa)

        if not univariate_only:
            # ridge VAR(p): every channel's lags
            preds[("VAR", n)] = _fit_predict(lambda oo: (np.column_stack([L[oo], D[oo + h]]), tgt(oo)),
                                             tr, te, h, alphas)
            for k in ks:
                if k == 0 or k > min(ncomp, len(tr) - 1):
                    continue
                cols = factor_cols(k)
                # shared factors + each channel's own history
                preds[("factor+AR", k)] = _fit_predict(lambda oo: ar_build(oo, k, cols), tr, te, h, alphas)
                # factors only: forecast k factors, map back through loadings (no channel-specific part)
                def fo_build(oo):
                    return np.column_stack([FL[oo][:, cols], D[oo + h]]), (tgt(oo) @ V[:, :k]) / f_sd[:k]
                fh, a = _fit_predict(fo_build, tr, te, h, alphas)
                preds[("factor only", k)] = ((fh * f_sd[:k]) @ V[:, :k].T, a)

        Y = Xraw[te + h]                                     # score on the original values
        ss = ((Y - Y.mean(0)) ** 2).sum(0)
        if keep_preds:
            kept[h] = dict(te=te, Y=Y, models={})
        for (model, k), (Yh, a) in preds.items():
            Xh = Yh * sd + mu + M[te]
            if keep_preds:
                kept[h]['models'][(model, k)] = Xh
            err = Xh - Y
            sse = (err ** 2).sum(0)
            mae = np.abs(err).mean(0)
            for i in range(n):
                rows.append(dict(horizon=h, model=model, k=k, ch=labels[i], r2=1 - sse[i] / ss[i],
                                 mse=sse[i] / len(te) / Xraw[tr_rows, i].var(), mse_raw=sse[i] / len(te),
                                 mae=mae[i], n=len(te), alpha=a))
    info = dict(communality=communality, sv=s, loadings=V, n_train=train.stop - train.start, preds=kept,
                ar_fits=ar_fits if keep_preds else {}, mu=mu, sd=sd, M=M if keep_preds else None,
                level=level, p=p, use_tod=use_tod)
    return pd.DataFrame(rows), info


# ---------- is one model really better? ----------
def dm_test(Y, pred_a, pred_b, lag):
    """Diebold-Mariano test, A vs B, on the loss averaged over channels at each test time.
    Each channel's squared error is divided by its test-day variance (= the 1 - R² scale), so channels weigh
    equally and the mean loss difference is in R² units (positive = A better).
    Forecast errors are autocorrelated over time (overlapping horizons, slow drift), so the standard error uses
    Newey-West (Bartlett weights) with `lag` windows. Returns mean gain, 95% CI, z, two-sided p."""
    from scipy.stats import norm
    v = Y.var(0)
    d = (((pred_b - Y) ** 2 - (pred_a - Y) ** 2) / v).mean(1)       # per time: loss(B) - loss(A)
    T, dc = len(d), d - d.mean()
    var = dc @ dc / T
    for j in range(1, lag + 1):
        var += 2 * (1 - j / (lag + 1)) * (dc[j:] @ dc[:-j]) / T
    se = np.sqrt(var / T)
    z = d.mean() / se
    return dict(gain=d.mean(), ci_lo=d.mean() - 1.96 * se, ci_hi=d.mean() + 1.96 * se, z=z, p=2 * norm.sf(abs(z)))
