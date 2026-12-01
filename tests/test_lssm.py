"""Checks for the latent state-space model on simulated data with a known answer."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lif import lssm


def simulate(T=2000, n=20, k=2, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.95, 0.0], [0.0, 0.7]])[:k, :k]
    C = rng.normal(size=(n, k))
    x = np.zeros((T, k))
    for t in range(1, T):
        x[t] = A @ x[t - 1] + rng.normal(size=k)
    Z = x @ C.T + rng.normal(scale=1.0, size=(T, n))
    return Z, x, A, C


def dense_loglik(Z, obs, p):
    """Plain Kalman filter with n x n innovation covariances (slow, but obviously correct)."""
    A, Q, C, d, R = p["A"], p["Q"], p["C"], p["d"], np.diag(p["R"])
    x, P, ll = p["m0"], p["P0"], 0.0
    for t in range(len(Z)):
        if obs[t]:
            S = C @ P @ C.T + R
            e = Z[t] - C @ x - d
            ll += -0.5 * (len(e) * np.log(2 * np.pi) + np.linalg.slogdet(S)[1] + e @ np.linalg.solve(S, e))
            K = P @ C.T @ np.linalg.inv(S)
            x, P = x + K @ e, P - K @ C @ P
        x, P = A @ x, A @ P @ A.T + Q
    return ll


def test_filter_loglik_matches_dense():
    Z, *_ = simulate(T=200, n=8)
    obs = np.ones(len(Z), bool); obs[[10, 11, 50]] = False
    p = lssm.init_pca(Z, obs, 2)
    assert np.isclose(lssm.kalman_filter(Z, obs, p)["ll"], dense_loglik(Z, obs, p))


def test_em_increases_loglik_and_recovers_dynamics():
    Z, x, A, C = simulate()
    obs = np.ones(len(Z), bool); obs[300:310] = False          # a gap, like an artifact
    p, lls = lssm.fit_em(Z, obs, 2, n_iter=200)
    assert np.all(np.diff(lls) > -1e-6 * abs(lls[-1]))         # EM never decreases the likelihood
    lam = np.sort(np.abs(np.linalg.eigvals(p["A"])))
    assert np.allclose(lam, [0.7, 0.95], atol=0.06)
    # the loadings span the true subspace (small principal angles)
    Qe, _ = np.linalg.qr(p["C"]); Qt, _ = np.linalg.qr(C)
    assert np.linalg.svd(Qe.T @ Qt, compute_uv=False).min() > 0.98
    # filtered state tracks the true state up to a linear map
    f = lssm.kalman_filter(Z, obs, p)
    B = np.linalg.lstsq(f["xf"], x, rcond=None)[0]
    r2 = 1 - ((x - f["xf"] @ B) ** 2).sum(0) / ((x - x.mean(0)) ** 2).sum(0)
    assert r2.min() > 0.8


def test_iterated_forecast_matches_matrix_power():
    Z, *_ = simulate(T=300)
    obs = np.ones(len(Z), bool)
    p, _ = lssm.fit_em(Z, obs, 2, n_iter=30)
    f = lssm.kalman_filter(Z, obs, p)
    m, v = lssm.forecast_paths(p, f["xf"], f["Pf"], 5)
    t = 100
    assert np.allclose(m[t, 4], p["C"] @ np.linalg.matrix_power(p["A"], 5) @ f["xf"][t] + p["d"])
    assert np.all(v[t, 4] > v[t, 0])                             # uncertainty grows with horizon


def test_deviation_to_target_matches_ewma():
    rng = np.random.default_rng(1)
    X = np.cumsum(rng.normal(size=(3000, 3)), 0) * 0.1 + rng.normal(size=(3000, 3))
    hl, h, t = 30, 15, 2500
    M = pd.DataFrame(X).ewm(halflife=hl, adjust=True).mean().to_numpy()
    R = X - M
    got = lssm.deviation_to_target(R[t + 1:t + h + 1], hl)
    assert np.allclose(got, X[t + h] - M[t], atol=1e-8)


def test_cancorr_shared_state_stands_out():
    """A shared state concentrates predictability into one direction that stands above the rest; with no sharing
    (or after shifting channels apart) predictability is spread evenly over many directions."""
    rng = np.random.default_rng(2)
    T, n = 1500, 30
    f = np.zeros(T); e = np.zeros((T, n))
    for t in range(1, T):
        f[t] = 0.95 * f[t - 1] + rng.normal()
        e[t] = 0.6 * e[t - 1] + rng.normal(size=n)
    good = np.ones(T, bool)
    gap = lambda s: s[0] - np.median(s[5:20])
    shared = f[:, None] * 0.5 + e
    g_real = gap(lssm.past_future_cancorr(shared, good))
    g_null = gap(lssm.past_future_cancorr(lssm.circular_shift(shared, rng), good))
    assert g_real > g_null + 0.1
    assert gap(lssm.past_future_cancorr(e, good)) < g_real - 0.1      # private dynamics alone: no standout


def test_time_constants():
    lam, tau, period = lssm.time_constants(np.diag([0.5, 0.9]), dt_min=2)
    assert np.allclose(tau, [-2 / np.log(0.9), -2 / np.log(0.5)])
    assert np.all(np.isinf(period))
