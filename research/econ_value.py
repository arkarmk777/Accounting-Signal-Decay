"""
econ_value.py  -  QF600 macro-factor study: economic value of the forecasts
============================================================================
Turns the real-time forecasts of Model B (next-month returns) into tradeable
strategies so their economic value and alpha can be compared with
anomaly-style long-short results (e.g. the Yan & Zheng / Russell 2000 signal
comparison).

Model A is NOT evaluated here: it needs same-month factor changes, which are
known only after the month ends, so it cannot be traded.

Forecasts (all real time: month t uses only data up to the end of t-1)
    mean        historical-average benchmark (training mean)
    B           Model B: r_t on X_{t-1}
    B+rates     Model B with the rising-rate regime (intercept and dRate,
                dVIX, dCredit slopes shift when the T-bill is above its level
                12 months earlier, known at end of t-1)

Strategies
    1. Market timing (Campbell & Thompson 2008): hold w_t = f_t / (gamma * s2)
       of the market, w in [0, 1.5], rest in T-bills. s2 = variance of market
       excess returns up to t-1. Compared with the same rule using the
       historical mean, and with buy-and-hold.
    2. Rotation long-short: each month rank the 22 portfolios (10 size deciles,
       12 industries) by forecast; long the top 4, short the bottom 4, equal
       weights. This is the closest analogue to a signal long-short portfolio.

Evaluation windows
    frozen     coefficients estimated once on the training sample, test period
               as in macro_model.py (default train 2014-2022, test 2023-2025)
    expanding  re-estimated every month on 2014-01..t-1, evaluated from
               --expanding-from (default 2017-01) to the end of the data

Alphas: CAPM (Mkt-RF) and Mkt-RF + a size factor built from our own size
deciles (avg Size 1-3 minus avg Size 8-10). If ff_factors_monthly.csv also
contains smb and hml (and umd), FF3 (and Carhart) alphas are added
automatically. Newey-West t-stats, 4 lags.

Usage (next to macro_model.py):
    python econ_value.py project_data.zip --out results_econ
    python econ_value.py project_data.zip --out results_econ --train-end 2023-12 \
        --test-start 2024-01 --drop-covid --gamma 3 --expanding-from 2017-01
"""

import argparse
import os

import numpy as np
import pandas as pd

if __package__:
    from . import macro_model as mm
    from .macro_model import C, COVID, REGIME_FACTORS, plt
else:
    import macro_model as mm
    from macro_model import C, COVID, REGIME_FACTORS, plt


N_LEG = 4  # portfolios per leg in the rotation strategy
W_BOUNDS = (0.0, 1.5)  # market-timing weight bounds


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(data, out, drop_covid):
    folder = mm.resolve_input(data, out)
    crsp = mm.load_crsp(folder)
    ret_raw, _ = mm.build_portfolios(crsp)
    months = pd.period_range(ret_raw.index.min(), ret_raw.index.max(), freq="M")
    X, levels, tb_m, _ = mm.build_factors(folder, months)
    rf, ff = mm.risk_free(folder, tb_m, months)
    ret = ret_raw.reindex(months).sub(rf, axis=0)
    last = ret.dropna(how="all").index.max()
    ret, X, levels, rf = ret.loc[:last], X.loc[:last], levels.loc[:last], rf.loc[:last]
    rate_lvl, _ = mm.regime_rate_level(folder, tb_m)
    R = mm.build_regimes(levels, rate_lvl, ret.index)

    # factor returns for alphas (% per month)
    fac = pd.DataFrame(index=ret.index)
    fac["MKT"] = ret["Market"]
    small = [c for c in ret.columns if c.startswith(("Size 1 ", "Size 2", "Size 3"))]
    big = [c for c in ret.columns if c.startswith(("Size 8", "Size 9", "Size 10"))]
    fac["SIZE"] = ret[small].mean(axis=1) - ret[big].mean(axis=1)
    p = mm.find_file(folder, "ff_factors_monthly.csv")
    if p is not None:
        f = pd.read_csv(p)
        f.columns = [c.lower() for c in f.columns]
        f.index = pd.to_datetime(f["date"]).dt.to_period("M")
        scale = 100 if f["rf"].abs().max() < 0.1 else 1
        for col in ["smb", "hml", "umd", "mom"]:
            if col in f.columns:
                fac[col.upper().replace("MOM", "UMD")] = (f[col] * scale).reindex(ret.index)

    fit_ret = ret.copy()
    if drop_covid:
        fit_ret.loc[(ret.index >= COVID[0]) & (ret.index <= COVID[1])] = np.nan
    return ret, fit_ret, X, R, rf, fac


# ---------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------
def designs(X, R):
    Xm = X.shift(1)  # row t holds X_{t-1}
    D = R["RateRising"]  # row t: regime known at end of t-1
    Zr = Xm.copy()
    Zr["D"] = D
    for f in REGIME_FACTORS:
        Zr[f"D_x_{f}"] = D * Xm[f]
    return {"B": Xm, "B+rates": Zr}


def _ols_predict(y, Z, z_new):
    ok = y.notna().to_numpy() & Z.notna().all(axis=1).to_numpy()
    A = np.column_stack([np.ones(ok.sum()), Z.to_numpy()[ok]])
    b = np.linalg.lstsq(A, y.to_numpy()[ok], rcond=None)[0]
    return np.column_stack([np.ones(len(z_new)), z_new]) @ b


def forecasts(fit_ret, X, R, train_start, train_end, eval_idx, expanding):
    """Returns {name: DataFrame(eval months x portfolios)} of forecasts."""
    D = designs(X, R)
    out = {
        k: pd.DataFrame(index=eval_idx, columns=fit_ret.columns, dtype=float)
        for k in ["mean"] + list(D)
    }
    idx = fit_ret.index
    if not expanding:
        tr = (idx >= train_start) & (idx <= train_end)
        for p in fit_ret.columns:
            y = fit_ret[p]
            out["mean"][p] = y[tr].mean()
            for k, Z in D.items():
                out[k][p] = _ols_predict(y[tr], Z[tr], Z.loc[eval_idx].to_numpy())
        return out
    for t in eval_idx:
        hist = (idx >= train_start) & (idx < t)
        for p in fit_ret.columns:
            y = fit_ret[p]
            out["mean"].loc[t, p] = y[hist].mean()
            for k, Z in D.items():
                out[k].loc[t, p] = _ols_predict(y[hist], Z[hist], Z.loc[[t]].to_numpy())[0]
    return out


# ---------------------------------------------------------------------------
# Strategies and evaluation
# ---------------------------------------------------------------------------
def timing_returns(fc, ret, fit_ret, train_start, eval_idx, gamma):
    """Excess returns (%) of the market-timing rule for each forecast."""
    m = ret["Market"]
    res, weights = {}, {}
    for k, f in fc.items():
        w = pd.Series(index=eval_idx, dtype=float)
        for t in eval_idx:
            hist = (fit_ret.index >= train_start) & (fit_ret.index < t)
            s2 = fit_ret["Market"][hist].var() / 1e4  # decimal variance
            w[t] = np.clip((f.loc[t, "Market"] / 100) / (gamma * s2), *W_BOUNDS)
        res[k] = w * m.loc[eval_idx]
        weights[k] = w
    res["buy-and-hold"] = m.loc[eval_idx]
    return pd.DataFrame(res), pd.DataFrame(weights)


def rotation_returns(fc, ret, eval_idx):
    """Long top N_LEG minus short bottom N_LEG of the 22 portfolios."""
    univ = [c for c in ret.columns if c != "Market"]
    res = {}
    for k, f in fc.items():
        r = []
        for t in eval_idx:
            s = f.loc[t, univ].astype(float).sort_values()
            r.append(ret.loc[t, s.index[-N_LEG:]].mean() - ret.loc[t, s.index[:N_LEG]].mean())
        res[k] = pd.Series(r, index=eval_idx)
    return pd.DataFrame(res)


def alpha(y, fac, cols):
    m = mm.ols_hac(y, fac[cols])
    return m.params["const"], m.tvalues["const"]


def evaluate(strat, fac, rf, gamma, kind):
    models = [("CAPM", ["MKT"]), ("Mkt+Size", ["MKT", "SIZE"])]
    if {"SMB", "HML"} <= set(fac.columns) and fac[["SMB", "HML"]].notna().all().all():
        models.append(("FF3", ["MKT", "SMB", "HML"]))
        if "UMD" in fac.columns and fac["UMD"].notna().all():
            models.append(("Carhart", ["MKT", "SMB", "HML", "UMD"]))
    rows = []
    for k in strat.columns:
        y = strat[k].dropna()
        f = fac.loc[y.index]
        mean, sd = y.mean(), y.std()
        t_mean = float(mm.ols_hac(y, pd.DataFrame(index=y.index)).tvalues["const"])
        row = {
            "strategy": kind,
            "forecast": k,
            "months": len(y),
            "mean_%_month": mean,
            "t_mean": t_mean,
            "ann_return_%": 12 * mean,
            "ann_vol_%": np.sqrt(12) * sd,
            "sharpe_ann": np.sqrt(12) * mean / sd if sd > 0 else np.nan,
        }
        if kind == "timing":
            # certainty-equivalent return on total returns, annualised %
            tot = (y + rf.loc[y.index]) / 100
            row["CER_ann_%"] = 1200 * (tot.mean() - 0.5 * gamma * tot.var())
        for name, cols in models:
            if k == "buy-and-hold":  # the market itself: alpha is 0 by construction
                row[f"alpha_{name}_%"], row[f"t_{name}"] = np.nan, np.nan
                continue
            a, t = alpha(y, f, cols)
            row[f"alpha_{name}_%"] = a
            row[f"t_{name}"] = t
        rows.append(row)
    df = pd.DataFrame(rows)
    if kind == "timing":
        base = df.set_index("forecast").loc["mean", "CER_ann_%"]
        df["CER_gain_vs_mean_ann_%"] = df["CER_ann_%"] - base
    return df


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def fig_cum(tim, rot, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {"buy-and-hold": C["muted"], "mean": C["ink2"], "B": C["s1"], "B+rates": C["s2"]}
    for ax, df, ttl in [
        (axes[0], tim, "A. Market timing (excess return)"),
        (axes[1], rot, "B. Rotation long-short (top 4 minus bottom 4)"),
    ]:
        t = df.index.to_timestamp()
        for k in df.columns:
            ax.plot(t, df[k].fillna(0).cumsum(), lw=1.4, color=colors.get(k, C["s3"]), label=k)
        ax.axhline(0, color=C["axis"], lw=0.8)
        ax.set_title(ttl, loc="left", fontsize=9)
        ax.set_ylabel("Cumulative return, % (sum)")
        ax.legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=C["ink"])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default="results_econ")
    ap.add_argument("--train-start", default="2014-01")
    ap.add_argument("--train-end", default="2022-12")
    ap.add_argument("--test-start", default="2023-01")
    ap.add_argument("--drop-covid", action="store_true")
    ap.add_argument("--expanding-from", default="2017-01")
    ap.add_argument("--gamma", type=float, default=3.0, help="risk aversion for timing / CER")
    a = ap.parse_args()
    ts, te_end, tst = (
        pd.Period(a.train_start, "M"),
        pd.Period(a.train_end, "M"),
        pd.Period(a.test_start, "M"),
    )
    tdir, cdir = os.path.join(a.out, "tables"), os.path.join(a.out, "charts")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)

    ret, fit_ret, X, R, rf, fac = load(a.data, a.out, a.drop_covid)
    last = ret.index.max()
    windows = {
        "frozen": (pd.period_range(tst, last, freq="M"), False),
        "expanding": (pd.period_range(pd.Period(a.expanding_from, "M"), last, freq="M"), True),
    }
    alpha_models = [c for c in fac.columns]
    print("Factor data for alphas:", ", ".join(alpha_models))

    allres = []
    for wname, (eidx, expanding) in windows.items():
        print(f"Forecasting: {wname} window {eidx[0]}..{eidx[-1]}")
        fc = forecasts(fit_ret, X, R, ts, te_end, eidx, expanding)
        tim, w = timing_returns(fc, ret, fit_ret, ts, eidx, a.gamma)
        rot = rotation_returns(fc, ret, eidx)
        e1 = evaluate(tim, fac, rf, a.gamma, "timing")
        e2 = evaluate(rot, fac, rf, a.gamma, "rotation")
        for e in (e1, e2):
            e.insert(0, "window", f"{wname} {eidx[0]}..{eidx[-1]}")
        allres += [e1, e2]
        tim.index = tim.index.astype(str)
        rot.index = rot.index.astype(str)
        w.index = w.index.astype(str)
        tim.to_csv(os.path.join(tdir, f"E_{wname}_timing_returns.csv"), index_label="month")
        w.to_csv(os.path.join(tdir, f"E_{wname}_timing_weights.csv"), index_label="month")
        rot.to_csv(os.path.join(tdir, f"E_{wname}_rotation_returns.csv"), index_label="month")
        tim.index = pd.PeriodIndex(tim.index, freq="M")
        rot.index = pd.PeriodIndex(rot.index, freq="M")
        fig_cum(
            tim,
            rot,
            f"Figure E. Strategy returns, {wname} window ({eidx[0]}..{eidx[-1]})",
            os.path.join(cdir, f"figE_{wname}.png"),
        )

    res = pd.concat(allres, ignore_index=True)
    res.to_csv(os.path.join(tdir, "E_strategy_performance.csv"), index=False)

    # ---- summary
    acols = [c for c in res.columns if c.startswith("alpha_")]
    L = [
        "# Economic value of the macro forecasts",
        "",
        f"- Training from {ts}; frozen fit ends {te_end}; COVID dropped: {a.drop_covid}; "
        f"risk aversion = {a.gamma}",
        f"- Alpha models: {', '.join(c.replace('alpha_', '').replace('_%', '') for c in acols)} "
        "(Newey-West t in brackets). FF3/Carhart appear only if smb/hml/umd are in "
        "ff_factors_monthly.csv.",
        "",
    ]
    for kind, title in [("timing", "Market timing"), ("rotation", "Rotation long-short")]:
        L += [f"## {title}", ""]
        hdr = ["Window", "Forecast", "Mean %/m (t)", "Sharpe (ann.)"]
        if kind == "timing":
            hdr += ["CER gain vs mean (ann. %)"]
        hdr += [c.replace("alpha_", "α ").replace("_%", " %/m (t)") for c in acols]
        L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for _, r in res[res.strategy == kind].iterrows():
            cells = [
                r.window,
                r.forecast,
                f"{r['mean_%_month']:.2f} ({r.t_mean:.2f})",
                f"{r.sharpe_ann:.2f}",
            ]
            if kind == "timing":
                cells.append(f"{r['CER_gain_vs_mean_ann_%']:.2f}")
            for c in acols:
                t = c.replace("alpha_", "t_").replace("_%", "")
                cells.append("—" if pd.isna(r[c]) else f"{r[c]:.2f} ({r[t]:.2f})")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    with open(os.path.join(a.out, "summary_econ.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
