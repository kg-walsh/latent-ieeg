"""Linear latent state-space model (LSSM) for many channels with a few shared states.

    x[t+1] = A x[t] + w,   w ~ N(0, Q)          k shared latent states
    z[t]   = C x[t] + d + v, v ~ N(0, diag(R))  n channels; R diagonal = each channel's private (white) noise

All cross-channel structure and all dynamics live in the k states. Fit by EM (Kalman filter + RTS smoother),
started from PCA. Windows marked missing (e.g. artifacts) are skipped by the filter: the state is predicted
through them but not updated.

Also: iterated h-step forecasts with predictive variances, state time constants, and past-future canonical
correlations (the core step of subspace identification) as a check on how many shared directions predict the future.
"""
import numpy as np

LOG2PI = np.log(2 * np.pi)


def _sym(M):
    return (M + M.T) / 2


# ---------- Kalman filter / smoother ----------
def kalman_filter(Z, obs, p):
    """Z: T x n (rows with obs=False are ignored). p: dict A, Q, C, d, R, m0, P0.
    Returns filtered means/covs (xf, Pf = x[t | data up to t]), one-step predictions (xp, Pp = x[t | up to t-1]),
    and the log-likelihood of the observed rows. Uses the information form, so only k x k matrices are inverted."""
    A, Q, C, d, R = p["A"], p["Q"], p["C"], p["d"], p["R"]
    T, k = len(Z), A.shape[0]
    CtRi = C.T / R                                  # k x n
    G = CtRi @ C                                    # k x k
    xf, xp = np.zeros((T, k)), np.zeros((T, k))
    Pf, Pp = np.zeros((T, k, k)), np.zeros((T, k, k))
    x, P = p["m0"].copy(), p["P0"].copy()
    ll, const = 0.0, -0.5 * (Z.shape[1] * LOG2PI + np.log(R).sum())
    for t in range(T):
        xp[t], Pp[t] = x, P
        if obs[t]:
            e = Z[t] - C @ x - d
            Pinv = np.linalg.inv(P)
            Pn = _sym(np.linalg.inv(Pinv + G))
            u = CtRi @ e
            x = x + Pn @ u
            ll += const - 0.5 * (np.linalg.slogdet(P)[1] - np.linalg.slogdet(Pn)[1] + e @ (e / R) - u @ Pn @ u)
            P = Pn
        xf[t], Pf[t] = x, P
        x, P = A @ x, _sym(A @ P @ A.T + Q)
    return dict(xf=xf, Pf=Pf, xp=xp, Pp=Pp, ll=ll)


def rts_smoother(f, p):
    """Smoothed means/covs x[t | all data] and lag-one cross-covariances Cov(x[t+1], x[t] | all data)."""
    A = p["A"]
    xf, Pf, xp, Pp = f["xf"], f["Pf"], f["xp"], f["Pp"]
    T, k = xf.shape
    xs, Ps, Pc = xf.copy(), Pf.copy(), np.zeros((T - 1, k, k))
    for t in range(T - 2, -1, -1):
        J = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + J @ (xs[t + 1] - xp[t + 1])
        Ps[t] = _sym(Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T)
        Pc[t] = Ps[t + 1] @ J.T
    return xs, Ps, Pc


# ---------- fitting ----------
def init_pca(Z, obs, k):
    """Starting values: C from the top-k principal components, A and Q from a regression of the PC scores
    on their previous values, R = leftover variance per channel."""
    Zo = Z[obs]
    d = Zo.mean(0)
    U, s, Vt = np.linalg.svd(Zo - d, full_matrices=False)
    N = len(Zo)
    C = Vt[:k].T * s[:k] / np.sqrt(N)
    X = np.full((len(Z), k), np.nan)
    X[obs] = U[:, :k] * np.sqrt(N)
    pair = obs[1:] & obs[:-1]
    X0, X1 = X[:-1][pair], X[1:][pair]
    A = np.linalg.lstsq(X0, X1, rcond=None)[0].T
    Q = _sym(np.cov((X1 - X0 @ A.T).T).reshape(k, k)) + 1e-6 * np.eye(k)
    R = np.maximum(((Zo - d - X[obs] @ C.T) ** 2).mean(0), 1e-3)
    return dict(A=A, Q=Q, C=C, d=d, R=R, m0=np.zeros(k), P0=np.eye(k))


def fit_em(Z, obs, k, n_iter=300, tol=1e-6, init=None, r_floor=1e-3, verbose=False):
    """EM for the LSSM on rows of Z (T x n); obs marks usable rows. Stops when the relative change in
    log-likelihood is below tol. Returns (params, log-likelihood per iteration)."""
    p = init_pca(Z, obs, k) if init is None else {a: b.copy() for a, b in init.items()}
    Zo, T = Z[obs], len(Z)
    lls = []
    for it in range(n_iter):
        f = kalman_filter(Z, obs, p)
        lls.append(f["ll"])
        if it > 0 and abs(lls[-1] - lls[-2]) < tol * abs(lls[-2]):
            break
        xs, Ps, Pc = rts_smoother(f, p)
        Exx = Ps + np.einsum("ti,tj->tij", xs, xs)
        # observation side (observed rows only)
        xo = np.column_stack([xs[obs], np.ones(obs.sum())])
        Sxx = np.zeros((k + 1, k + 1))
        Sxx[:k, :k] = Exx[obs].sum(0)
        Sxx[:k, k] = Sxx[k, :k] = xs[obs].sum(0)
        Sxx[k, k] = obs.sum()
        Szx = Zo.T @ xo
        Cd = np.linalg.solve(Sxx, Szx.T).T
        C, d = Cd[:, :k], Cd[:, k]
        R = np.maximum(((Zo ** 2).sum(0) - (Cd * Szx).sum(1)) / obs.sum(), r_floor)
        # dynamics (all time points)
        S00, S11 = Exx[:-1].sum(0), Exx[1:].sum(0)
        S10 = Pc.sum(0) + xs[1:].T @ xs[:-1]
        A = np.linalg.solve(S00, S10.T).T
        Q = _sym((S11 - A @ S10.T) / (T - 1)) + 1e-9 * np.eye(k)
        p = dict(A=A, Q=Q, C=C, d=d, R=R, m0=xs[0].copy(), P0=Ps[0] + 1e-9 * np.eye(k))
        if verbose and it % 25 == 0:
            print(it, lls[-1])
    return p, np.array(lls)


# ---------- forecasting ----------
def forecast_paths(p, xf, Pf, h):
    """Iterated forecasts from filtered states: for each origin t and j = 1..h, the mean C A^j x[t|t] + d
    and the predictive variance per channel. Returns means (T x h x n) and variances (T x h x n)."""
    A, Q, C, d, R = p["A"], p["Q"], p["C"], p["d"], p["R"]
    T, k = xf.shape
    means = np.zeros((T, h, C.shape[0]))
    vars_ = np.zeros_like(means)
    x, S = xf.copy(), Pf.copy()
    for j in range(h):
        x = x @ A.T
        S = np.einsum("ij,tjk,lk->til", A, S, A) + Q
        means[:, j] = x @ C.T + d
        vars_[:, j] = np.einsum("nk,tkl,nl->tn", C, S, C) + R
    return means, vars_


def ewm_alpha(halflife):
    """Smoothing weight of an EWMA with this half-life (pandas convention)."""
    return 1 - np.exp(-np.log(2) / halflife)


def deviation_to_target(Rpath, halflife):
    """Convert forecasts of the detrended series R[t+1..t+h] (deviations from the EWMA level at each future time)
    into a forecast of X[t+h] - M[t] (deviation from the level known at the origin), which is what the direct
    models predict. Uses M[t+j] - M[t+j-1] = a/(1-a) * R[t+j] for an EWMA with weight a.
    Rpath: (..., h, n) -> (..., n)."""
    a = ewm_alpha(halflife)
    return Rpath[..., -1, :] + a / (1 - a) * Rpath.sum(-2)


# ---------- summaries ----------
def time_constants(A, dt_min):
    """Eigenvalues of A as time constants (minutes for the state's memory to fall to 1/e) and,
    for complex pairs, the oscillation period. Sorted slowest first."""
    lam = np.linalg.eigvals(A)
    tau = -dt_min / np.log(np.clip(np.abs(lam), 1e-12, 1 - 1e-12))
    ang = np.abs(np.angle(lam))
    period = np.where(ang > 1e-6, 2 * np.pi * dt_min / np.maximum(ang, 1e-12), np.inf)
    o = np.argsort(-tau)
    return lam[o], tau[o], period[o]


def past_future_cancorr(Z, good, L=2, shrink=0.1):
    """Canonical correlations between the past (L windows, all channels) and the future (L windows) — the core
    step of subspace identification. Uses origins whose 2L windows are all good. Covariances are shrunk toward
    their diagonal (shrink) because past/future have 2 x n x L dimensions. Returns correlations, largest first."""
    T, n = Z.shape
    ok = np.array([good[t - L:t + L].all() for t in range(L, T - L + 1)])
    ts = np.arange(L, T - L + 1)[ok]
    Pm = np.column_stack([Z[ts - j - 1] for j in range(L)])
    Fm = np.column_stack([Z[ts + j] for j in range(L)])
    Pm, Fm = Pm - Pm.mean(0), Fm - Fm.mean(0)

    def whiten(M):
        S = M.T @ M / len(M)
        S = S + shrink * np.diag(np.diag(S))       # ridge: keeps correlations <= 1, shrinks them a little
        w, V = np.linalg.eigh(S)
        return M @ V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-12))) @ V.T
    s = np.linalg.svd(whiten(Pm).T @ whiten(Fm) / len(ts), compute_uv=False)
    return np.clip(s, 0, 1)


def circular_shift(Z, rng, min_shift=None):
    """Shift each channel's series by its own random circular offset: keeps every channel's own dynamics,
    destroys the timing alignment between channels (a null with no shared structure)."""
    T = len(Z)
    min_shift = T // 10 if min_shift is None else min_shift
    out = np.empty_like(Z)
    for i in range(Z.shape[1]):
        out[:, i] = np.roll(Z[:, i], rng.integers(min_shift, T - min_shift))
    return out
