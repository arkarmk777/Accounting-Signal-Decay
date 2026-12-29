"""
tcost_report.py  -  Reproduces every number in the report
                    "Is DPACT/PPENT tradable? Net-of-cost test in the Russell 2000"
-----------------------------------------------------------------------------------
Two ways to run:

  1) From the previously generated local inputs:
         python research/tcost_report.py --inputs inputs --out results

  2) Rebuilding the portfolios from the full data pull (r2000_data.zip,
     unzipped), which also rewrites the slim inputs:
         python research/tcost_report.py --full path/to/r2000_data --inputs inputs --out results

Strategy: inside the Russell 2000 proxy, each June buy decile 10 and short decile 1
of DPACT/PPENT (fiscal year t-1 data), hold July-June, Jan 2014 - Dec 2025.
Legs are built exactly as in r2000_yz.py (ties share a group, each leg >= 5% of
stocks; paper screens: no financials, price >= $1, 2 years on Compustat).

Costs are ASSUMED: a one-way cost per dollar traded, charged on measured turnover,
plus an annual borrow fee on the short leg (charged monthly as fee / 12).
Alphas: Carhart four-factor (official Ken French factors), Newey-West t, 4 lags.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

START, END = pd.Period("2014-01", "M"), pd.Period("2025-12", "M")
C4 = ["mktrf", "smb", "hml", "umd"]
ONE_WAY = {
    "0.10%": 0.0010,
    "0.25%": 0.0025,
    "0.38% (NMV low)": 0.0038,
    "0.50%": 0.0050,
    "0.82% (NMV high)": 0.0082,
    "1.00%": 0.0100,
}
BORROW_MAIN = {"0.5%/yr": 0.005, "2%/yr": 0.02}
BORROW_GRID = [0.005, 0.02, 0.05, 0.08]
BASE_ONE_WAY, BASE_BORROW = 0.005, 0.005


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def ols_nw(y, X, lags=4):
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        G = Xu[L:].T @ Xu[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = XtX @ S @ XtX
    return b, b / np.sqrt(np.diag(V))


def nw(y, F=None):
    d = pd.concat([y.rename("y")] + ([F] if F is not None else []), axis=1).dropna()
    X = np.column_stack([np.ones(len(d))] + ([d[F.columns].values] if F is not None else []))
    b, t = ols_nw(d["y"].values.astype(float), X.astype(float))
    return float(b[0]), float(t[0])


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def build_inputs(full, inputs):
    """Rebuild legs from the full data with r2000_yz.py and save slim inputs."""
    import r2000_yz as R

    os.makedirs(inputs, exist_ok=True)
    crsp = R.load_crsp(full)
    sig = pd.read_csv(
        os.path.join(full, "signals_annual.csv"), dtype={"gvkey": str}, parse_dates=["datadate"]
    )
    lab = R.legs(R.panel(crsp, sig, "r2000"), "s08")
    if lab is None:
        raise ValueError("No feasible S08 portfolios for cost estimation")
    lab = lab[lab["dec"].isin([1, 10])]
    june = crsp[crsp["month"].dt.month == 6][["permno", "month", "me", "prc"]]
    june = june.assign(t=june["month"].dt.year).drop(columns="month")
    hold = lab.merge(june, on=["permno", "t"], how="left")
    hold = hold.rename(
        columns={"t": "formation_year", "dec": "decile", "me": "me_june_musd", "prc": "prc_june"}
    )
    hold["leg"] = np.where(hold["decile"] == 10, "long (old assets)", "short (young assets)")
    hold.sort_values(["formation_year", "decile", "permno"]).to_csv(
        os.path.join(inputs, "leg_holdings.csv"), index=False
    )

    c = crsp[["permno", "month", "ret"]].dropna()
    c = c.assign(
        formation_year=np.where(
            c["month"].dt.month >= 7, c["month"].dt.year, c["month"].dt.year - 1
        )
    )
    c = c.merge(
        hold[["permno", "formation_year"]].drop_duplicates(), on=["permno", "formation_year"]
    )
    c = c[(c["month"] >= START) & (c["month"] <= END)]
    c["month"] = c["month"].astype(str)
    c[["permno", "month", "ret"]].sort_values(["month", "permno"]).to_csv(
        os.path.join(inputs, "leg_stock_returns_monthly.csv"), index=False
    )

    F = R.load_factors(full)
    F.index = F.index.astype(str)
    F.to_csv(os.path.join(inputs, "factors_monthly_pct.csv"), index_label="month")
    etf = pd.read_csv(os.path.join(full, "etf_benchmarks_monthly.csv"), parse_dates=["date"])
    iwm = etf[etf["ticker"] == "IWM"].assign(month=lambda x: x["date"].dt.to_period("M"))
    iwm = iwm.groupby("month")["ret"].first() * 100
    iwm = iwm[(iwm.index >= START) & (iwm.index <= END)]
    iwm.index = iwm.index.astype(str)
    iwm.rename("iwm_ret_pct").to_csv(
        os.path.join(inputs, "iwm_monthly_pct.csv"), index_label="month"
    )
    print(f"Inputs written to {inputs}/: {len(hold):,} leg holdings, {len(c):,} stock-months")


def load_inputs(inputs):
    hold = pd.read_csv(os.path.join(inputs, "leg_holdings.csv"))
    rets = pd.read_csv(os.path.join(inputs, "leg_stock_returns_monthly.csv"))
    rets["month"] = pd.PeriodIndex(rets["month"], freq="M")
    F = pd.read_csv(os.path.join(inputs, "factors_monthly_pct.csv"), index_col="month")
    F.index = pd.PeriodIndex(F.index, freq="M")
    iwm = pd.read_csv(os.path.join(inputs, "iwm_monthly_pct.csv"), index_col="month")
    iwm.index = pd.PeriodIndex(iwm.index, freq="M")
    return hold, rets, F, iwm["iwm_ret_pct"].reindex(F.index)


# ---------------------------------------------------------------------------
# Portfolio returns and turnover
# ---------------------------------------------------------------------------
def leg_returns(rets, hold, decile, months, monthly_rebal):
    """Monthly leg return (%) and turnover (sum of |weight changes|, buys +
    sells, as a fraction of the leg). Equal weights at formation; with
    monthly_rebal=False weights drift with returns until the next July."""
    c = rets.assign(
        formation_year=np.where(
            rets["month"].dt.month >= 7, rets["month"].dt.year, rets["month"].dt.year - 1
        )
    )
    members = hold.loc[hold["decile"] == decile, ["permno", "formation_year"]]
    c = c.merge(members, on=["permno", "formation_year"])
    by_month = {m: g.set_index("permno")["ret"] for m, g in c.groupby("month")}
    r_out, t_out = {}, {}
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
        t_out[m] = dw.sum() if not w_prev.empty else 1.0  # first month: build the leg
        r_out[m] = float((target * g).sum())
        grown = target * (1 + g)
        w_prev = grown / grown.sum()
    return pd.Series(r_out) * 100, pd.Series(t_out)


def net(gross, tl, ts, one_way, borrow):
    return gross - 100 * one_way * (tl + ts) - 100 * borrow / 12


def breakeven(f, lo=0.0, hi=0.5):
    """Smallest cost x in [lo, hi] at which f(x) (an alpha) reaches zero."""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", help="unzipped r2000_data folder (rebuilds inputs)")
    ap.add_argument("--inputs", default="inputs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.full:
        build_inputs(a.full, a.inputs)
    hold, rets, F, iwm = load_inputs(a.inputs)
    os.makedirs(a.out, exist_ok=True)
    months = list(F.index)
    yrs = (len(F) - 1) / 12  # turnover per year excludes the initial build

    series = {}
    trading, be_rows, turn_rows = [], [], []
    for impl, monthly in [("annual rebalance", False), ("monthly rebalance", True)]:
        rl, tl = leg_returns(rets, hold, 10, months, monthly)
        rs, ts = leg_returns(rets, hold, 1, months, monthly)
        rl, rs, tl, ts = [x.reindex(F.index) for x in (rl, rs, tl, ts)]
        gross = rl - rs
        series[impl] = dict(rl=rl, rs=rs, tl=tl, ts=ts, gross=gross)
        a0, t0 = nw(gross, F[C4])
        trading.append(
            {
                "implementation": impl,
                "one_way_cost": "none (gross)",
                "borrow_fee": "none",
                "mean_ret_pct_m": gross.mean(),
                "c4_alpha_pct_m": a0,
                "t": t0,
                "share_of_gross_alpha": 1.0,
            }
        )
        for cname, c in ONE_WAY.items():
            for bname, b in BORROW_MAIN.items():
                n = net(gross, tl, ts, c, b)
                a_, t_ = nw(n, F[C4])
                trading.append(
                    {
                        "implementation": impl,
                        "one_way_cost": cname,
                        "borrow_fee": bname,
                        "mean_ret_pct_m": n.mean(),
                        "c4_alpha_pct_m": a_,
                        "t": t_,
                        "share_of_gross_alpha": a_ / a0,
                    }
                )
        be = breakeven(lambda x: nw(net(gross, tl, ts, x, BASE_BORROW), F[C4])[0])
        be_rows.append(
            {
                "implementation": impl,
                "measure": "break-even one-way cost",
                "held_fixed": "borrow 0.5%/yr",
                "value_pct": 100 * be,
            }
        )
        turn_rows.append(
            {
                "implementation": impl,
                "long_leg_turnover_pct_yr": 100 * tl.iloc[1:].sum() / yrs,
                "short_leg_turnover_pct_yr": 100 * ts.iloc[1:].sum() / yrs,
                "both_legs_pct_yr": 100 * (tl.iloc[1:].sum() + ts.iloc[1:].sum()) / yrs,
            }
        )

    A = series["annual rebalance"]
    # borrow-fee sensitivity at 0.50% one-way (the report's chart)
    borrow_rows = []
    for b in BORROW_GRID:
        a_, t_ = nw(net(A["gross"], A["tl"], A["ts"], BASE_ONE_WAY, b), F[C4])
        borrow_rows.append(
            {"borrow_fee_pct_yr": 100 * b, "one_way_cost_pct": 0.5, "c4_alpha_pct_m": a_, "t": t_}
        )
    beb = breakeven(lambda x: nw(net(A["gross"], A["tl"], A["ts"], BASE_ONE_WAY, x), F[C4])[0])
    be_rows.append(
        {
            "implementation": "annual rebalance",
            "measure": "break-even borrow fee",
            "held_fixed": "one-way cost 0.50%",
            "value_pct": 100 * beb,
        }
    )

    # leg split (gross, annual rebalance)
    june = hold.groupby("decile").agg(
        median_me_musd=("me_june_musd", "median"),
        share_price_under_5=("prc_june", lambda x: (x < 5).mean()),
        share_me_under_300m=("me_june_musd", lambda x: (x < 300).mean()),
        avg_stocks_per_year=("permno", lambda x: len(x) / hold["formation_year"].nunique()),
    )
    legs = []
    for name, dec, y in [
        ("long (decile 10, old assets)", 10, A["rl"] - F["rf"]),
        ("short (decile 1, young assets)", 1, A["rs"] - F["rf"]),
        ("long-short", None, A["gross"]),
    ]:
        a_, t_ = nw(y, F[C4])
        row = {"leg": name, "c4_alpha_pct_m": a_, "t": t_}
        if dec is not None:
            row.update(june.loc[dec].to_dict())
        legs.append(row)

    # long-only vs IWM (annual rebalance)
    lo_rows = []
    for cname, c in [("none (gross)", 0.0), ("0.25%", 0.0025), ("0.50%", 0.0050)]:
        nl = A["rl"] - 100 * c * A["tl"]
        ex = (nl - iwm).dropna()
        a_, t_ = nw(nl - F["rf"], F[C4])
        lo_rows.append(
            {
                "one_way_cost": cname,
                "mean_ret_pct_m": nl.mean(),
                "c4_alpha_pct_m": a_,
                "t": t_,
                "excess_vs_iwm_pct_m": ex.mean(),
                "t_vs_iwm": nw(ex)[1],
            }
        )

    # monthly series
    ms = pd.DataFrame(
        {
            "long_ret_pct": A["rl"],
            "short_ret_pct": A["rs"],
            "gross_ls_pct": A["gross"],
            "long_turnover": A["tl"],
            "short_turnover": A["ts"],
            "net_050_borrow05_pct": net(A["gross"], A["tl"], A["ts"], 0.005, 0.005),
            "net_050_borrow2_pct": net(A["gross"], A["tl"], A["ts"], 0.005, 0.02),
            "gross_ls_monthly_rebal_pct": series["monthly rebalance"]["gross"],
            "iwm_pct": iwm,
            "rf_pct": F["rf"],
        }
    )
    ms.index = ms.index.astype(str)

    outs = {
        "1_trading_costs.csv": pd.DataFrame(trading),
        "2_break_even.csv": pd.DataFrame(be_rows),
        "3_borrow_sensitivity.csv": pd.DataFrame(borrow_rows),
        "4_leg_split.csv": pd.DataFrame(legs),
        "5_long_only_vs_iwm.csv": pd.DataFrame(lo_rows),
        "6_turnover.csv": pd.DataFrame(turn_rows),
    }
    for fname, df in outs.items():
        df.to_csv(os.path.join(a.out, fname), index=False)
    ms.to_csv(os.path.join(a.out, "7_monthly_series.csv"), index_label="month")

    pd.set_option("display.width", 200)
    for fname, df in outs.items():
        print(f"\n== {fname}")
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
