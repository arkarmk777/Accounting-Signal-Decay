"""Portfolio returns are monthly percentage points with constant gross exposure."""

import numpy as np
import pandas as pd


def wealth_path(returns):
    """Compounded wealth and percentage drawdown from a pre-sample NAV of 1."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or (r < -100).any():
        raise ValueError("Need finite monthly returns of at least -100%")
    wealth = np.cumprod(1 + r / 100)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return pd.DataFrame(
        {"wealth": wealth, "drawdown_pct": 100 * (wealth / peak - 1)},
        index=returns.index if isinstance(returns, pd.Series) else None,
    )


def ratio(returns):
    """Annualized mean/volatility of an already self-financing spread."""
    sd = returns.std(ddof=1)
    return np.sqrt(12) * returns.mean() / sd if sd > 0 else np.nan


def risk_summary(returns):
    """Historical one-month losses, reported as positive numbers for losses."""
    path = wealth_path(returns)
    cutoff = returns.quantile(0.05)
    return dict(
        months=len(returns),
        mean_pct=returns.mean(),
        vol_ann_pct=returns.std() * np.sqrt(12),
        sharpe_ann=ratio(returns),
        worst_pct=returns.min(),
        drawdown_pct=path.drawdown_pct.min(),
        var95_pct=-cutoff,
        es95_pct=-returns[returns <= cutoff].mean(),
        end_wealth=path.wealth.iloc[-1],
    )


def rolling(returns, factors):
    """Trailing Carhart intercepts in percentage points, using only the window's months."""
    if not returns.index.equals(factors.index) or not np.isfinite(factors.to_numpy()).all():
        raise ValueError("Check rolling factor alignment")
    path = wealth_path(returns)
    design = np.column_stack((np.ones(len(returns)), factors.to_numpy()))
    for w in (12, 36):
        intercepts = np.full(len(returns), np.nan)
        for end in range(w, len(returns) + 1):
            span = slice(end - w, end)
            coef, _, rank, _ = np.linalg.lstsq(
                design[span], returns.iloc[span].to_numpy(), rcond=None
            )
            if rank == design.shape[1]:
                intercepts[end - 1] = coef[0]
        path[f"alpha_{w}"] = intercepts
        sd = returns.rolling(w).std()
        path[f"vol_{w}"] = sd * np.sqrt(12)
        path[f"sharpe_{w}"] = np.sqrt(12) * returns.rolling(w).mean() / sd.where(sd > 0)
    return path
