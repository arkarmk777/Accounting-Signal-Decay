"""Drifting positions and cost arithmetic. Returns are percentage points."""

import numpy as np
import pandas as pd


def leg_positions(rets, hold, decile, months, monthly_rebal):
    """Yield month, opening weights, decimal stock returns and absolute turnover. Equal weights at formation; with
    monthly_rebal=False weights drift with returns until the next July."""
    c = rets.assign(
        formation_year=np.where(
            rets["month"].dt.month >= 7, rets["month"].dt.year, rets["month"].dt.year - 1
        )
    )
    members = hold.loc[hold["decile"] == decile, ["permno", "formation_year"]]
    c = c.merge(members, on=["permno", "formation_year"])
    by_month = {m: g.set_index("permno")["ret"] for m, g in c.groupby("month")}
    w_prev = pd.Series(dtype=float)
    for m in months:
        g = by_month.get(m)
        if g is None or g.empty:
            continue
        if monthly_rebal or m.month == 7 or w_prev.empty:
            target = pd.Series(1 / len(g), index=g.index)
        else:
            target = w_prev.reindex(g.index).fillna(0)
            target = (
                target / target.sum() if target.sum() > 0 else pd.Series(1 / len(g), index=g.index)
            )
        allid = target.index.union(w_prev.index)
        dw = (target.reindex(allid, fill_value=0) - w_prev.reindex(allid, fill_value=0)).abs()
        yield m, target, g, (dw.sum() if not w_prev.empty else 1.0)
        grown = target * (1 + g)
        w_prev = grown / grown.sum()


def leg_returns(rets, hold, decile, months, monthly_rebal):
    """Summarize the same beginning weights used to evaluate securities lending."""
    r_out, t_out = {}, {}
    for m, target, g, turnover in leg_positions(rets, hold, decile, months, monthly_rebal):
        t_out[m] = turnover
        r_out[m] = float((target * g).sum())
    return pd.Series(r_out) * 100, pd.Series(t_out)


def net(gross, tl, ts, one_way, borrow):
    return gross - 100 * one_way * (tl + ts) - 100 * borrow / 12
