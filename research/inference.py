"""Shared regressions and joint null bootstrap in monthly percentage points."""

import numpy as np
import pandas as pd

if __package__:
    from .config import NW_LAGS, SEED
else:
    from config import NW_LAGS, SEED


def ols_nw(y, X, lags=NW_LAGS):
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        G = Xu[L:].T @ Xu[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = XtX @ S @ XtX
    return b, b / np.sqrt(np.diag(V)), u


def nw(y, F=None):
    d = pd.concat([y.rename("y")] + ([F] if F is not None else []), axis=1).dropna()
    if len(d) < 12:
        return np.nan, np.nan
    X = np.column_stack([np.ones(len(d))] + ([d[F.columns].values] if F is not None else []))
    b, t, _ = ols_nw(d["y"].values.astype(float), X.astype(float))
    return float(b[0]), float(t[0])


def intercept_stats(x, y, hac=False):
    """Fit multiple spreads on common regressors. Return intercepts and signed t."""
    n, k = x.shape
    inv = np.linalg.inv(x.T @ x)
    coefficients = inv @ x.T @ y
    residual = y - x @ coefficients
    if hac:
        # Project score vectors onto the intercept before summing Bartlett terms.
        z = (x @ inv[0])[:, None] * residual
        variance = (z**2).sum(0)
        for lag in range(1, NW_LAGS + 1):
            variance += 2 * (1 - lag / (NW_LAGS + 1)) * (z[lag:] * z[:-lag]).sum(0)
    else:
        variance = (residual**2).sum(0) / (n - k) * inv[0, 0]
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Undefined intercept variance. Check the return panel.")
    return coefficients[0], coefficients[0] / np.sqrt(variance)


def bootstrap(L, F, cols, n_boot, seed=SEED, *, block=1, hac=False):
    """Resample months jointly under zero alpha. Circular blocks preserve local dependence."""
    if not L.index.equals(F.index) or not L.index.is_unique or not L.index.is_monotonic_increasing:
        raise ValueError("Returns and factors need the same ordered, unique months")
    n = len(L)
    if not 1 <= block <= n or n_boot < 1 or n <= len(cols) + 1 or L.empty:
        raise ValueError("Invalid sample, block length or draw count")
    Y = L.to_numpy(float)
    X = np.column_stack([np.ones(n), F[cols].to_numpy(float)])
    if not np.isfinite(Y).all() or not np.isfinite(X).all():
        raise ValueError("Bootstrap requires complete series")
    alpha, observed = intercept_stats(X, Y, hac)
    null = Y - alpha
    rng = np.random.default_rng(seed)
    maxt, cnt = np.empty(n_boot), np.empty(n_boot, dtype=int)
    offsets = np.arange(block)
    for i in range(n_boot):
        starts = rng.integers(n, size=((n + block - 1) // block, 1))
        idx = (starts + offsets).ravel()[:n] % n
        _, t = intercept_stats(X[idx], null[idx], hac)
        maxt[i], cnt[i] = np.abs(t).max(), (np.abs(t) > 1.96).sum()
    return observed, maxt, cnt
