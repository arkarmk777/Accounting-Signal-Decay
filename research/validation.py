"""Retrospective sensitivity analysis on private monthly panels. Export aggregates only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import risk as risk
    from .config import START, END, SELECTION_END, MODELS, MAIN, SGN, DRAWS, SEED
    from .inference import nw, bootstrap
else:
    import risk as risk
    from config import START, END, SELECTION_END, MODELS, MAIN, SGN, DRAWS, SEED
    from inference import nw, bootstrap

MONTHS = pd.period_range(START, END, freq="M")
C4 = MODELS["c4"]
SPLIT = SELECTION_END + 1


def read_months(path):
    data = pd.read_csv(path, index_col="month")
    data.index = pd.PeriodIndex(data.index, freq="M")
    if not data.index.equals(MONTHS):
        raise ValueError(f"Expected 144 unique ordered monthly observations in {path}")
    return data


def selection(base, factors):
    """Select by aligned alpha in the training interval, then evaluate the same ID."""
    if not base.index.equals(factors.index) or base.isna().any().any():
        raise ValueError("Selection requires complete aligned panels")
    train = base.loc[base.index < SPLIT]
    winner = max(sorted(train.columns), key=lambda c: nw(train[c], factors.loc[train.index])[0])
    others = base.drop(columns=winner)
    rows = []
    for label, frame in [
        ("selection", train),
        ("subsequent", base.loc[base.index >= SPLIT]),
        ("full", base),
    ]:
        f = factors.loc[frame.index]
        alphas = frame.apply(lambda r: nw(r, f)[0])
        rank = int(alphas.rank(ascending=False, method="min")[winner])
        for name, series in [
            ("winner", frame[winner]),
            ("composite", frame.mean(axis=1)),
            ("excluding_winner", others.loc[frame.index].mean(axis=1)),
        ]:
            a, t = nw(series, f)
            rows.append(
                dict(
                    period=label,
                    start=str(frame.index[0]),
                    end=str(frame.index[-1]),
                    months=len(frame),
                    portfolio=name,
                    selected=winner,
                    rank=rank if name == "winner" else None,
                    alpha=a,
                    nw_t=t,
                )
            )
    return pd.DataFrame(rows)


def sensitivity(panels, factors, draws=DRAWS):
    """Each row tests S08 against the joint maximum within its stated family."""
    rows = []

    def trial(panel, target, family, block=1, hac=False):
        f = factors.loc[panel.index]
        actual, maxima, _ = bootstrap(panel, f, C4, draws, seed=SEED, block=block, hac=hac)
        t = actual[panel.columns.get_loc(target)]
        a, nw_t = nw(panel[target], f)
        rows.append(
            dict(
                target=target,
                family=family,
                series=panel.shape[1],
                start=str(panel.index[0]),
                end=str(panel.index[-1]),
                months=len(panel),
                statistic="NW4" if hac else "OLS",
                block_months=block,
                draws=draws,
                seed=SEED,
                alpha=a,
                nw_t=nw_t,
                observed_t=t,
                adjusted_p=np.mean(maxima >= abs(t)),
            )
        )

    base = panels["r2000", "ew"]
    for start in ("2014-01", "2017-01"):
        for block in (1, 3, 6, 12):
            trial(base.loc[start:], "s08", "proxy_ew", block)
    for block in (1, 6):
        trial(base, "s08", "proxy_ew", block, True)
    trial(panels["r2000", "vw"], "s08", "proxy_vw")
    trial(panels["r2000", "vw"].loc["2017-01":], "s08", "proxy_vw")
    for family in ("proxy_both", "all_both"):
        joint = pd.concat(
            [
                panel.add_prefix(f"{u}_{w}_")
                for (u, w), panel in panels.items()
                if family == "all_both" or u == "r2000"
            ],
            axis=1,
        ).dropna(axis=1)
        trial(joint, "r2000_ew_s08", family)
    return pd.DataFrame(rows)


def coverage(panels, factors):
    rows = []
    for (u, w), panel in panels.items():
        fixed = panel.dropna(axis=1)
        counts = panel.count(axis=1)
        a, t = nw(fixed.mean(axis=1), factors)
        rows.append(
            dict(
                universe=u,
                weight=w,
                min_active=counts.min(),
                max_active=counts.max(),
                incomplete_months=(counts < panel.shape[1]).sum(),
                fixed_count=fixed.shape[1],
                fixed_alpha=a,
                fixed_t=t,
            )
        )
    return pd.DataFrame(rows)


def evaluate(work, data):
    factors = read_months(work / "inputs/factors_monthly_pct.csv")[C4]
    panels = {}
    for universe in ("r2000", "r1000", "micro", "all"):
        for weight in ("ew", "vw"):
            ls = read_months(work / f"signals/longshort_{weight}_{universe}.csv")[MAIN]
            panels[universe, weight] = ls.mul(SGN[MAIN], axis=1)
    base = panels["r2000", "ew"]
    costs = read_months(work / "costs/7_monthly_series.csv")
    if not np.allclose(base.s08, costs.gross_ls_monthly_rebal_pct):
        raise ValueError("Signals and cost panels do not describe the same monthly strategy")
    proxy = pd.read_csv(data / "r2000_proxy_index_monthly.csv", parse_dates=["date"])
    proxy.index = proxy.date.dt.to_period("M")
    proxy = proxy.loc[MONTHS, ["proxy_vw", "iwm"]]
    if len(proxy) != len(MONTHS) or proxy.isna().any().any():
        raise ValueError("Incomplete IWM or proxy series")
    benchmark = pd.DataFrame(
        [
            dict(
                months=len(proxy),
                correlation=proxy.proxy_vw.corr(proxy.iwm),
                tracking_error_ann_pct=(proxy.proxy_vw - proxy.iwm).std() * np.sqrt(12) * 100,
            )
        ]
    )
    rates = pd.read_csv(data / "fred_TB3MS.csv", index_col=0)["TB3MS"]
    rates.index = pd.PeriodIndex(rates.index, freq="M")
    rates = rates.reindex(pd.period_range(MONTHS[0] - 13, MONTHS[-1], freq="M"))
    change = rates.diff(12).shift().loc[MONTHS]
    if change.isna().any():
        raise ValueError("Incomplete trailing bill-rate data")
    net = costs.net_050_borrow05_pct
    paths = risk.rolling(net, factors).rename_axis("month").reset_index()
    # Each window starts at NAV 1. Disconnected regime months are summarized separately.
    windows = []
    for name, col in [
        ("gross", "gross_ls_pct"),
        ("net", "net_050_borrow05_pct"),
        ("higher_borrow", "net_050_borrow2_pct"),
    ]:
        for label, start in (("full", MONTHS[0]), ("subsequent", SPLIT)):
            r = costs.loc[start:, col]
            a, t = nw(r, factors.loc[r.index])
            windows.append(
                dict(scenario=name, period=label, alpha=a, nw_t=t, **risk.risk_summary(r))
            )
    states = []
    for name, mask in [
        ("Rising rates", change > 0),
        ("Other rates", change <= 0),
        ("Market excess down", factors.mktrf < 0),
        ("Market excess flat or up", factors.mktrf >= 0),
    ]:
        r = net.loc[mask]
        states.append(
            dict(
                state=name,
                months=len(r),
                mean_pct=r.mean(),
                worst_pct=r.min(),
                vol_ann_pct=r.std() * np.sqrt(12),
            )
        )
    return {
        "selection": selection(base, factors),
        "coverage": coverage(panels, factors),
        "sensitivity": sensitivity(panels, factors),
        "risk": pd.DataFrame(windows),
        "risk_path": paths,
        "risk_states": pd.DataFrame(states),
        "benchmark": benchmark,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    dest = Path("validation")
    dest.mkdir(exist_ok=True)
    for name, frame in evaluate(Path.cwd(), args.data).items():
        frame.to_csv(dest / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} rows")
