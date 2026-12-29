"""Borrow-cost stress tests with hypothetical fees and availability at the security level."""

import numpy as np
import pandas as pd

if __package__:
    from .implementation import leg_positions, net
    from .inference import nw
    from .risk import wealth_path
else:
    from implementation import leg_positions, net
    from inference import nw
    from risk import wealth_path

# Annual fee in percent for the smallest quartile. None means unavailable.
SCENARIOS = {"flat": 0.5, "expensive": 5.0, "severe": 12.0, "unavailable": None}
NORMAL_FEE_PCT = 0.5
ONE_WAY = 0.005


def small_names(holdings):
    """Rank the short leg once at June formation. Keep market-cap ties together."""
    short = holdings.loc[holdings.decile.eq(1)]
    keys = ["formation_year", "permno"]
    cap = short.me_june_musd
    if (
        short.empty
        or short.duplicated(keys).any()
        or not np.isfinite(cap).all()
        or (cap <= 0).any()
    ):
        raise ValueError("Need unique short holdings with positive June equity values")
    cutoff = short.groupby("formation_year").me_june_musd.transform("quantile", q=0.25)
    return short.assign(small=cap <= cutoff).set_index(keys).small


def apply_constraints(target, returns, prior, available, fees):
    """Restrict the opening allocation, then drift the executed weights for turnover."""
    for x in [returns, available, fees]:
        if not target.index.equals(x.index) or x.isna().any():
            raise ValueError("Need all short weights, returns, availability and fee assumptions")
    if not np.isfinite(fees).all() or (fees < 0).any() or not pd.api.types.is_bool_dtype(available):
        raise ValueError("Expected non-negative annual fee percentages and Boolean availability")
    possible = target.where(available, 0.0)
    if possible.sum() <= 0:
        raise ValueError("No borrowable stocks in the short leg")
    weights = possible / possible.sum()
    turnover = weights.subtract(prior, fill_value=0).abs().sum()
    charged = float(weights @ fees)
    short_return = 100 * float(weights @ returns)
    grown = weights * (1 + returns)
    if grown.sum() <= 0:
        raise ValueError("Cannot drift a depleted short basket")
    return grown / grown.sum(), short_return, turnover, charged


def stress_tests(hold, rets, factors, long_returns, long_turnover):
    """Hold the long leg fixed and recompute the short leg in each counterfactual."""
    months = factors.index
    if not all(
        s.index.equals(months) and np.isfinite(s).all() for s in [long_returns, long_turnover]
    ):
        raise ValueError("Long leg must match the full factor panel")
    flags = small_names(hold)
    positions = list(leg_positions(rets, hold, 1, months, False))
    if [m for m, *_ in positions] != list(months):
        raise ValueError("Incomplete short-leg history")
    rows = []
    for name, rate in SCENARIOS.items():
        prior = pd.Series(dtype=float)
        monthly = []
        for m, opening, r, _ in positions:
            year = m.year - int(m.month < 7)
            small = flags.loc[year].loc[opening.index]
            available = ~small if rate is None else pd.Series(True, index=opening.index)
            fees = pd.Series(NORMAL_FEE_PCT, index=opening.index)
            if rate is not None:
                fees.loc[small] = rate
            prior, short, turnover, fee = apply_constraints(opening, r, prior, available, fees)
            monthly.append([short, turnover, fee, opening[small].sum(), opening[~available].sum()])
        panel = pd.DataFrame(
            monthly, index=months, columns=["short", "turnover", "fee", "target", "excluded"]
        )
        spread = net(
            long_returns - panel.short, long_turnover, panel.turnover, ONE_WAY, panel.fee / 100
        )
        alpha, t = nw(spread, factors)
        rows.append(
            dict(
                scenario=name,
                months=len(months),
                targeted_pct=100 * panel.target.mean(),
                omitted_pct=100 * panel.excluded.mean(),
                weighted_fee_pct=panel.fee.mean(),
                turnover_pct=1200 * (panel.turnover + long_turnover).iloc[1:].mean(),
                alpha=alpha,
                nw_t=t,
                drawdown_pct=wealth_path(spread).drawdown_pct.min(),
            )
        )
    return pd.DataFrame(rows)
