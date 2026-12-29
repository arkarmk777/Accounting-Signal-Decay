"""
signal_regime_scan.py - run every signal through the regime-conditional model
=============================================================================
Uses the long-short returns written by signal_macro_link.py
(tables/S0_signal_longshort_returns.csv) and reports, for each of the 20
signals (equal- and value-weighted):
    Carhart alpha (step 1), macro-adjusted alpha (step 2),
    alpha when rates are / are not rising and the difference (step 3),
plus Holm-adjusted p-values across the 20 signals (family-wise 5%) and the
Benjamini-Hochberg false-discovery rate.

Usage (next to macro_model.py and signal_macro_link.py):
    python signal_regime_scan.py r2000_data.zip --returns results_signal_macro --out results_scan
    (add --drop-covid to drop Mar-2020..Jan-2021)
"""

import argparse
import os

import numpy as np
import pandas as pd

if __package__:
    from . import signal_macro_link as sml
    from .macro_model import COVID
else:
    import signal_macro_link as sml
    from macro_model import COVID


def holm(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.empty(n)
    run = 0
    for i, k in enumerate(o):
        run = max(run, (n - i) * p[k])
        adj[k] = min(1, run)
    return adj


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty(n)
    run = 1
    for i, k in enumerate(o):
        run = min(run, p[k] * n / (n - i))
        adj[k] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--returns", default="results_signal_macro")
    ap.add_argument("--out", default="results_scan")
    ap.add_argument("--drop-covid", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    folder = sml.resolve(a.data, a.out)
    ls = pd.read_csv(os.path.join(a.returns, "tables", "S0_signal_longshort_returns.csv"))
    ls.index = pd.PeriodIndex(ls.pop("month"), freq="M")
    months = pd.period_range("2012-01", sml.END, freq="M")
    car, X, R = sml.load_factors(folder, months)
    car, X, D = (
        car.loc[sml.START : sml.END],
        X.loc[sml.START : sml.END],
        R["RateRising"].loc[sml.START : sml.END],
    )
    if a.drop_covid:
        ls.loc[(ls.index >= COVID[0]) & (ls.index <= COVID[1])] = np.nan
    mask = (ls.index >= sml.START) & (ls.index <= sml.END)
    from scipy.stats import norm

    rows = []
    for w in ("ew", "vw"):
        for s in sml.SIGNALS:
            res, _, _ = sml.fit_steps(ls[f"{s}_{w}"], car, X, D, mask)
            r = res.set_index("step")
            rows.append(
                {
                    "weight": w.upper(),
                    "signal": s,
                    "a1": r.loc[1, "alpha"],
                    "t1": r.loc[1, "t_alpha"],
                    "a2": r.loc[2, "alpha"],
                    "t2": r.loc[2, "t_alpha"],
                    "macro_p": r.loc[2, "wald_p_macro"],
                    "a_not": r.loc[3, "alpha_not_rising"],
                    "t_not": r.loc[3, "t_alpha"],
                    "a_rise": r.loc[3, "alpha_rising"],
                    "t_rise": r.loc[3, "t_alpha_rising"],
                    "diff": r.loc[3, "alpha_diff"],
                    "t_diff": r.loc[3, "t_alpha_diff"],
                }
            )
    df = pd.DataFrame(rows)
    for c in ["t1", "t2", "t_not", "t_rise", "t_diff"]:
        df["p_" + c] = 2 * norm.sf(df[c].abs())
    for w, g in df.groupby("weight"):
        for c in ["t2", "t_not", "t_rise", "t_diff"]:
            df.loc[g.index, "holm_" + c] = holm(g["p_" + c])
            df.loc[g.index, "bh_" + c] = bh(g["p_" + c])
    df.to_csv(os.path.join(a.out, "scan_all_signals.csv"), index=False)
    pd.set_option("display.width", 250)
    for w in ("EW", "VW"):
        g = df[df.weight == w].sort_values("t2", ascending=False)
        print(f"\n=== {w} (COVID dropped: {a.drop_covid}) ===")
        print(
            g[
                [
                    "signal",
                    "a1",
                    "t1",
                    "a2",
                    "t2",
                    "holm_t2",
                    "a_not",
                    "t_not",
                    "a_rise",
                    "t_rise",
                    "diff",
                    "t_diff",
                    "holm_t_diff",
                    "bh_t_diff",
                ]
            ]
            .round(2)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
