"""One fit-and-forecast run of every model in the multichannel comparison, on one training period and one
scored period. Used by notebook 05 (final test); reproduces notebook 04's validation-day numbers.

Models (all on the same EWMA deviations, same origins, same targets):
  naive (persistence), EWMA level (no dynamics), AR(P), VAR(P) (ridge)  -- via forecast.run (frozen pipeline)
  LSSM(k)              forecasts from k shared states only (iterated, C A^h x[t|t])
  AR(P) + state(k)     each channel's own P lags + k filtered states, ridge per channel and horizon
"""
import numpy as np

from . import forecast, lssm


def origins(T, h, P, live, retro, part, train):
    """Forecast origins for targets in `part` (a slice). Same rule as forecast.run: in the training period, lags and
    target must be clean in hindsight (retro); in a scored period, lags must be clean as known live and the target
    clean in hindsight. For the training part, the first P-1 windows of the slice are skipped."""
    lagmask = lambda b: np.convolve(b.astype(float), np.ones(P), mode="full")[:T] > 0
    o = np.arange(P - 1, T - h)
    lag_bad = lagmask(retro) if part == train else lagmask(live)
    o = o[~lag_bad[o] & ~retro[o + h]]
    keep = (o + h >= part.start) & (o + h < part.stop)
    if part == train:
        keep &= o >= train.start + P - 1
    return o[keep]


def fit_and_forecast(X, clock_h, live, retro, train, test, horizons, P, level, k_lssm, k_ar_state, em, labels=None,
                     check_ar=True):
    """X: windows x channels (from prep.load_series). live, retro: the real-time and hindsight masks (see prep).
    train, test: slices of rows (test after train).
    k_lssm, k_ar_state: lists of k values to fit. em: dict for lssm.fit_em.
    Returns dict with, per horizon h: TE[h] origins, Y[h] actual values, FC[h][model] forecasts (original units),
    COV[h][k] 90%-interval coverage of the LSSM; and fits[k] (LSSM params, EM log-lik, filtered states)."""
    assert level[0] == "ewm", "expects the EWMA level"
    T, n = X.shape
    live = np.asarray(live, bool)
    retro = np.asarray(retro, bool) | live
    horizons = tuple(horizons)
    _, info = forecast.run(X, clock_h, train, test, horizons=horizons, ks=(0,), p=P, bad=live, bad_retro=retro,
                           labels=labels, level=tuple(level), keep_preds=True, use_tod=False)
    M, R = forecast.level_and_input(X, tuple(level))
    mu, sd = info["mu"], info["sd"]
    Z = (R - mu) / sd
    L = forecast.lagged(Z, P)
    tr_rows = np.arange(train.start, train.stop)
    tr_rows = tr_rows[~retro[tr_rows]]

    # LSSMs: fit on the training rows; filter straight through training + scored period (filtered = causal).
    # The filter skips windows bad in hindsight during training, and windows bad as known live afterwards.
    fits = {}
    span = slice(train.start, test.stop)
    obs = ~live.copy()
    obs[train] = ~retro[train]
    for k in sorted(set(k_lssm) | set(k_ar_state)):
        p, lls = lssm.fit_em(Z[train], ~retro[train], k, **em)
        f = lssm.kalman_filter(Z[span], obs[span], p)
        xf = np.full((T, k), np.nan); Pf = np.full((T, k, k), np.nan)
        xf[span], Pf[span] = f["xf"], f["Pf"]
        fits[k] = dict(p=p, lls=lls, xf=xf, Pf=Pf, ll_span=f["ll"])

    TE, TR, Y, FC, COV = {}, {}, {}, {}, {}
    for h in horizons:
        te, tr = origins(T, h, P, live, retro, test, train), origins(T, h, P, live, retro, train, train)
        assert np.array_equal(te, info["preds"][h]["te"]), "origins differ from forecast.run"
        TE[h], TR[h], Y[h] = te, tr, X[te + h]
        pm = info["preds"][h]["models"]
        FC[h] = {"naive (persistence)": pm[("persistence", 0)], "EWMA level (no dynamics)": pm[("local level", 0)],
                 f"AR({P})": pm[("AR", 0)], f"VAR({P})": pm[("VAR", n)]}
        tgt = lambda oo: (X[oo + h] - M[oo] - mu) / sd
        COV[h] = {}
        for k in k_lssm:
            means, vars_ = lssm.forecast_paths(fits[k]["p"], fits[k]["xf"][te], fits[k]["Pf"][te], h)
            FC[h][f"LSSM({k})"] = M[te] + lssm.deviation_to_target(means * sd + mu, level[1])
            COV[h][k] = float(np.mean(np.abs(Z[te + h] - means[:, -1]) <= 1.645 * np.sqrt(vars_[:, -1])))
        for k in k_ar_state:
            S = fits[k]["xf"] / np.nanstd(fits[k]["xf"][tr_rows], 0)
            build = lambda oo, S=S: [(np.column_stack([L[oo][:, i::n], S[oo]]), tgt(oo)[:, i]) for i in range(n)]
            pz, _ = forecast._fit_predict(build, tr, te, h, forecast.ALPHAS)
            FC[h][f"AR({P}) + state({k})"] = pz * sd + mu + M[te]
        if check_ar:     # with no states, AR + state is exactly the frozen AR
            pz, _ = forecast._fit_predict(lambda oo: [(L[oo][:, i::n], tgt(oo)[:, i]) for i in range(n)],
                                          tr, te, h, forecast.ALPHAS)
            assert np.allclose(pz * sd + mu + M[te], FC[h][f"AR({P})"]), "AR + state (k = 0) should equal the AR"
    return dict(TE=TE, TR=TR, Y=Y, FC=FC, COV=COV, fits=fits, Z=Z, M=M, mu=mu, sd=sd, info=info, obs=obs)


def stouffer(z):
    """Combine z-scores from independent tests (e.g. test days): sum / sqrt(number). Returns (z, two-sided p)."""
    from scipy.stats import norm
    z = np.asarray(z, float)
    zc = z.sum() / np.sqrt(len(z))
    return zc, 2 * norm.sf(abs(zc))


def error_lag_corr(E, tg, lags=range(6)):
    """E: forecast errors (targets x channels) at target windows tg. For each lag L: median correlation of a channel's
    error at t with its own error at t-L ('own') and with other channels' errors at t-L ('other'; at L = 0 this is
    the same-time 'shared surprise'). Only pairs where both windows were scored are used."""
    import pandas as pd
    from .tsdiag import offdiag
    n = E.shape[1]
    pos = pd.Series(np.arange(len(tg)), index=tg)
    zs = lambda A: (A - A.mean(0)) / A.std(0)
    rows = []
    for lag in lags:
        a = pos.reindex(np.asarray(tg) - lag).to_numpy()
        ok = ~np.isnan(a)
        Cm = zs(E[ok]).T @ zs(E[a[ok].astype(int)]) / ok.sum()
        rows.append(dict(lag=lag, own=np.nan if lag == 0 else np.median(np.diag(Cm)),
                         other=np.median(offdiag(Cm) if lag == 0 else Cm[~np.eye(n, dtype=bool)]),
                         band=1.96 / np.sqrt(ok.sum()), n=int(ok.sum())))
    return pd.DataFrame(rows)
