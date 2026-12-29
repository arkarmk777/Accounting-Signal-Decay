"""
r2000_yz.py  -  Yan & Zheng (2017) signals in a Russell 2000 proxy, 2014-2025
-------------------------------------------------------------------------------
Input: r2000_data.zip (from pull_r2000_data.py) or its unzipped folder.

Design (follows Yan & Zheng 2017, Section 1):
  - Each June t, take the stocks in the Russell 2000 proxy for year t (company
    ranks 1001-3000 by total market cap at the end of May t). For comparison the
    same run is done on all NYSE/AMEX/NASDAQ common stocks.
  - Paper screens: financials (SIC 6xxx) excluded, price >= $1 at the end of
    June t, >= 2 years on Compustat.
  - Sort into deciles on each signal from the fiscal year ending in t-1 (tied
    values share a group, SAS TIES=MEAN; each leg holds >= 5% of stocks);
    hold July t - June t+1; long-short = decile 10 minus decile 1.
  - Equal- and value-weighted (prior-month market cap).
  - Alphas: CAPM, FF3, Carhart (main, as in the paper's Table 6), FF5 and
    FF5+UMD, with official Ken French factors; Newey-West t (4 lags).
  - Multiple testing: Fama-French (2010) / Kosowski et al. (2006) cross-sectional
    bootstrap over months, alpha set to zero, 10,000 runs.
Sample: Jan 2014 - Dec 2025.

Usage:  python r2000_yz.py r2000_data.zip [--out r2000_results] [--boot 10000]
"""

import argparse
import os
import zipfile
from tempfile import mkdtemp
import warnings

if __package__:
    from .market import total_returns
else:
    from market import total_returns

import numpy as np
import pandas as pd

START, END = pd.Period("2014-01", "M"), pd.Period("2025-12", "M")
HALF = pd.Period("2020-01", "M")
SPLIT = pd.Period("2024-01", "M")  # macro model train/test split
NW_LAGS = 4
MIN_STOCKS = 50
MIN_LEG = 0.05

PAPER = pd.DataFrame(
    [
        ("s01", "ΔLT / LAG AT", "Liabilities and debt", 1, -8.91, -0.74),
        ("s02", "ΔLT / LAG ICAPT", "Liabilities and debt", 2, -8.76, -0.74),
        ("s03", "ΔLCT / LAG AT", "Liabilities and debt", 3, -8.75, -0.67),
        ("s05", "DLC / SALE", "Liabilities and debt", 5, -8.58, -0.66),
        ("s20", "%Δ LT", "Liabilities and debt", 20, -7.91, -0.66),
        ("s21", "DLTIS / PPENT", "Liabilities and debt", 21, -7.83, -0.65),
        ("s24", "ΔLCT / LAG ACT", "Liabilities and debt", 24, -7.76, -0.58),
        ("s25", "NP / SALE", "Liabilities and debt", 25, -7.76, -0.52),
        ("s33", "ΔDLTT / LAG AT", "Liabilities and debt", 33, -7.62, -0.53),
        ("s06", "ΔXINT / LAG AT", "Interest expense", 6, -8.57, -0.65),
        ("s17", "ΔXINT / LAG LT", "Interest expense", 17, -8.01, -0.57),
        ("s31", "%Δ XINT", "Interest expense", 31, -7.63, -0.50),
        ("s08", "DPACT / PPENT", "Fixed assets", 8, 8.38, 0.89),
        ("s10", "%Δ PPENT", "Fixed assets", 10, -8.36, -0.83),
        ("s39", "ΔPPENT / LAG LT", "Fixed assets", 39, -7.54, -0.72),
        ("s07", "CEQT / MKTCAP", "Equity valuation", 7, 8.46, 0.85),
        ("s22", "ΔCSTK / LAG XSGA", "Equity financing", 22, -7.78, -0.53),
        ("s26", "CEQ / MKTCAP", "Equity valuation", 26, 7.71, 0.82),
        ("s13", "ΔINVT / LAG SALE", "Inventory", 13, -8.16, -0.74),
        ("s30", "AQS / SALE", "Acquisitions", 30, -7.65, -0.47),
        ("sub_s23", "ΔLT / LAG PPENT", "Substitute", 23, -7.77, -0.67),
        ("sub_s34", "ΔINVT / LAG COGS", "Substitute", 34, -7.61, -0.70),
    ],
    columns=["signal", "formula", "category", "paper_rank", "paper_t", "paper_alpha"],
)
MAIN = [s for s in PAPER["signal"] if not s.startswith("sub_")]
SGN = np.sign(PAPER.set_index("signal")["paper_alpha"])
MODELS = {
    "capm": ["mktrf"],
    "ff3": ["mktrf", "smb", "hml"],
    "c4": ["mktrf", "smb", "hml", "umd"],
    "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
    "ff5m": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
}


# ---------------------------------------------------------------------------
def resolve(path, out):
    if path.lower().endswith(".zip"):
        root_dir = os.path.join(out, "_data")
        os.makedirs(root_dir, exist_ok=True)
        dest = mkdtemp(dir=root_dir)
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
        for root, _, files in os.walk(dest):
            if "crsp_monthly.csv" in files:
                return root
        return dest
    return path


def load_crsp(folder):
    cols = ["permno", "permco", "date", "ret", "prc", "me", "siccd", "eligible", "common"]
    df = pd.read_csv(
        os.path.join(folder, "crsp_monthly.csv"),
        usecols=lambda c: c in cols + ["ret_raw", "dlret"],
        low_memory=False,
    )
    df["ret"] = total_returns(df)
    df = df[df["eligible"].astype(str).str.lower().eq("true")]
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    for c in ["ret", "prc", "me", "siccd"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["prc"] = df["prc"].abs()
    df = df.sort_values(["permno", "month"]).drop_duplicates(["permno", "month"])
    mi = df["month"].dt.year * 12 + df["month"].dt.month
    consec = mi.groupby(df["permno"]).diff().eq(1)
    df["me_lag"] = df.groupby("permno")["me"].shift(1).where(consec)
    return df[["permno", "permco", "month", "ret", "prc", "me", "me_lag", "siccd", "common"]]


def size_groups(crsp):
    """Same ranking as the Russell proxy (company market cap at the end of May,
    price >= $1): R1000 = ranks 1-1000, R2000 = 1001-3000, Micro = beyond 3000."""
    d = crsp[(crsp["month"].dt.month == 5) & (crsp["prc"] >= 1)]
    out = []
    for t, g in d.groupby(d["month"].dt.year):
        co = g.groupby("permco")["me"].sum()
        co = co[co > 0].rank(ascending=False, method="first")
        grp = pd.cut(co, [0, 1000, 3000, np.inf], labels=["r1000", "r2000rank", "micro"])
        out.append(
            g[["permno", "permco"]].assign(
                formation_year=t, size_group=g["permco"].map(grp).astype(str)
            )
        )
    return pd.concat(out)[["permno", "formation_year", "size_group"]]


def load_factors(folder):
    c4 = pd.read_csv(os.path.join(folder, "french_carhart_monthly.csv"))
    c4.index = pd.to_datetime(c4["date"]).dt.to_period("M")
    f5 = pd.read_csv(os.path.join(folder, "french_ff5_monthly.csv"))
    f5.index = pd.to_datetime(f5["date"]).dt.to_period("M")
    F = c4[["mktrf", "smb", "hml", "rf", "umd"]].join(f5[["rmw", "cma"]], how="left")
    return F[(F.index >= START) & (F.index <= END)]


def panel(crsp, sig, universe, sizes=None):
    s = sig.copy()
    s = s.sort_values("datadate").drop_duplicates(["permno", "formation_year"], keep="last")
    s = s[s["comp_years"] >= 2]
    if universe == "r2000":
        s = s[s["in_r2000_proxy"].astype(str).str.lower().eq("true")]
    elif universe in ("r1000", "micro"):
        s = s.merge(
            sizes[sizes["size_group"] == universe][["permno", "formation_year"]],
            on=["permno", "formation_year"],
        )
    june = crsp[crsp["month"].dt.month == 6][["permno", "month", "prc", "siccd", "common"]]
    june = june.assign(formation_year=june["month"].dt.year).drop(columns="month")
    p = s.merge(june, on=["permno", "formation_year"])
    sic = p["siccd"].fillna(pd.to_numeric(p["sich"], errors="coerce"))
    p = p[~sic.between(6000, 6999) & (p["prc"] >= 1)]
    if universe != "r2000":
        p = p[p["common"].astype(str).str.lower().eq("true")]
    return p.rename(columns={"formation_year": "t"})


def legs(panel_, signal, min_stocks=MIN_STOCKS):
    p = panel_[["permno", "t", signal]].dropna()
    out = []
    for t, g in p.groupby("t"):
        if len(g) < min_stocks:
            continue
        r = g[signal].rank(method="average")
        dec = np.floor(r * 10 / (len(g) + 1)).astype(int) + 1
        cnt = dec.value_counts().sort_index()
        need = MIN_LEG * len(g)
        low = cnt.index[np.argmax(cnt.cumsum().values >= need)]
        high = cnt.index[::-1][np.argmax(cnt[::-1].cumsum().values >= need)]
        if low >= high:
            warnings.warn(
                f"Skipping {signal} in {t}: tied values prevent disjoint 5% legs", RuntimeWarning
            )
            continue
        d = dec.clip(2, 9)
        d[dec <= low] = 1
        d[dec >= high] = 10
        out.append(pd.DataFrame({"permno": g["permno"], "t": t, "dec": d}))
    return pd.concat(out) if out else None


def port_returns(crsp, lab):
    c = crsp.dropna(subset=["ret"])
    c = c.assign(t=np.where(c["month"].dt.month >= 7, c["month"].dt.year, c["month"].dt.year - 1))
    c = c.merge(lab, on=["permno", "t"])
    ew = c.groupby(["month", "dec"])["ret"].mean().unstack() * 100
    cv = c[c["me_lag"] > 0].assign(rw=lambda x: x["ret"] * x["me_lag"])
    g = cv.groupby(["month", "dec"])
    vw = (g["rw"].sum() / g["me_lag"].sum()).unstack() * 100
    return ew, vw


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


def bootstrap(L, F, cols, n_boot, seed=0, *, block=1, hac=False):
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


def run_universe(crsp, sig, F, universe, out, sizes=None):
    p = panel(crsp, sig, universe, sizes)
    rows, LE, LV, DEC = [], {}, {}, {}
    for s in PAPER["signal"]:
        lab = legs(p, s)
        if lab is None:
            continue
        ew, vw = port_returns(crsp, lab)
        ew, vw = ew.reindex(F.index), vw.reindex(F.index)
        LE[s], LV[s] = ew[10] - ew[1], vw[10] - vw[1]
        DEC[s] = ew.mean()
        n = lab.groupby("t").size()
        legn = lab[lab["dec"].isin([1, 10])].groupby(["t", "dec"]).size()
        r = {"signal": s, "avg_stocks": float(n.mean()), "avg_leg": float(legn.mean())}
        for w, ls in [("ew", LE[s]), ("vw", LV[s])]:
            r[f"{w}_months"] = int(ls.count())
            r[f"{w}_mean"], r[f"{w}_t_mean"] = nw(ls)
            for m, cols in MODELS.items():
                r[f"{w}_a_{m}"], r[f"{w}_t_{m}"] = nw(ls, F[cols])
        for lab_, mask in [
            ("1419", F.index < HALF),
            ("2025", F.index >= HALF),
            ("train", F.index < SPLIT),
            ("test", F.index >= SPLIT),
        ]:
            r[f"ew_c4_{lab_}"], r[f"ew_tc4_{lab_}"] = nw(LE[s][mask], F.loc[mask, MODELS["c4"]])
        r["ew_monotonic"] = pd.Series(DEC[s].values).corr(
            pd.Series(range(1, 11)), method="spearman"
        )
        rows.append(r)
    res = PAPER.merge(pd.DataFrame(rows), on="signal")
    sg = np.sign(res["paper_alpha"])
    for w in ["ew", "vw"]:
        res[f"{w}_c4_aligned"] = res[f"{w}_a_c4"] * sg
        res[f"{w}_tc4_aligned"] = res[f"{w}_t_c4"] * sg
    res["retention_pct"] = 100 * res["ew_c4_aligned"] / res["paper_alpha"].abs()
    res.to_csv(os.path.join(out, f"signals_{universe}.csv"), index=False)
    pd.DataFrame(LE).to_csv(os.path.join(out, f"longshort_ew_{universe}.csv"), index_label="month")
    pd.DataFrame(LV).to_csv(os.path.join(out, f"longshort_vw_{universe}.csv"), index_label="month")
    pd.DataFrame(DEC).T.to_csv(os.path.join(out, f"decile_means_ew_{universe}.csv"))
    return res, pd.DataFrame(LE), pd.DataFrame(LV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default="r2000_results")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    folder = resolve(a.data, a.out)

    crsp = load_crsp(folder)
    sig = pd.read_csv(
        os.path.join(folder, "signals_annual.csv"), dtype={"gvkey": str}, parse_dates=["datadate"]
    )
    F = load_factors(folder)
    if (
        not F.index.equals(pd.period_range(START, END, freq="M"))
        or not np.isfinite(F.to_numpy()).all()
    ):
        raise ValueError("Expected complete monthly factor coverage for 2014–2025")
    print(f"Factors: {F.index.min()}..{F.index.max()}, {len(F)} months")

    sizes = size_groups(crsp)
    summary = []
    for uni in ["r2000", "all", "r1000", "micro"]:
        res, LE, LV = run_universe(crsp, sig, F, uni, a.out, sizes)
        m = res[res["signal"].isin(MAIN)]
        # composite: average of the 20 long-shorts, each in the paper's direction
        for w, L in [("ew", LE), ("vw", LV)]:
            comp = L[MAIN].mul(SGN[MAIN], axis=1).mean(axis=1)
            comp.to_csv(os.path.join(a.out, f"composite_{w}_{uni}.csv"), header=["ret"])
            for plab, mask in [
                ("2014-2025", np.ones(len(F), bool)),
                ("2014-2019", F.index < HALF),
                ("2020-2025", F.index >= HALF),
                ("2014-2023", F.index < SPLIT),
                ("2024-2025", F.index >= SPLIT),
            ]:
                mn, tm = nw(comp[mask])
                a4, t4 = nw(comp[mask], F.loc[mask, MODELS["c4"]])
                a5, t5 = nw(comp[mask], F.loc[mask, MODELS["ff5m"]])
                summary.append(
                    {
                        "universe": uni,
                        "weight": w,
                        "period": plab,
                        "months": int(mask.sum()),
                        "mean": mn,
                        "t_mean": tm,
                        "c4_alpha": a4,
                        "c4_t": t4,
                        "ff5m_alpha": a5,
                        "ff5m_t": t5,
                    }
                )
        # bootstrap on the 20 (EW and VW, Carhart)
        boot = {}
        for w, L in [("ew", LE), ("vw", LV)]:
            # signals with a full 144-month history (thin samples can miss months)
            ok = [s for s in MAIN if s in L and L[s].notna().all()]
            t_act, maxt, cnt = bootstrap(L[ok], F, MODELS["c4"], a.boot)
            n_sig = int((np.abs(t_act) > 1.96).sum())
            boot[w] = {
                "n_signals": len(ok),
                "n_sig_actual": n_sig,
                "p_count": float((cnt >= n_sig).mean()),
                "max_t_actual": float(np.abs(t_act).max()),
                "p_max": float((maxt >= np.abs(t_act).max()).mean()),
                "maxt_95": float(np.quantile(maxt, 0.95)),
            }
            for s, x in zip(ok, t_act):
                res.loc[res["signal"] == s, f"{w}_p_fwer"] = float((maxt >= abs(x)).mean())
        res.to_csv(os.path.join(a.out, f"signals_{uni}.csv"), index=False)
        pd.DataFrame(boot).T.to_csv(os.path.join(a.out, f"bootstrap_{uni}.csv"))
        corr = LE[MAIN].corr()
        eig = np.linalg.eigvalsh(corr.values)
        corr.to_csv(os.path.join(a.out, f"longshort_corr_ew_{uni}.csv"))
        sa = m["ew_c4_aligned"]
        print(
            f"\n=== {uni}: avg stocks {m['avg_stocks'].mean():.0f}, avg leg "
            f"{m['avg_leg'].mean():.0f}"
        )
        print(
            f"same sign {int((sa > 0).sum())}/20; significant right sign "
            f"{int(((m['ew_tc4_aligned']) > 1.96).sum())}; mean aligned alpha "
            f"{sa.mean():.3f} vs paper {m['paper_alpha'].abs().mean():.3f} "
            f"(ratio {sa.mean() / m['paper_alpha'].abs().mean():.2f}); "
            f"rank corr with paper order "
            f"{pd.Series(-m['paper_rank'].values).corr(pd.Series(sa.values), method='spearman'):.2f}; "
            f"effective N {eig.sum() ** 2 / (eig**2).sum():.1f}"
        )
        print("bootstrap:", boot)
        print(
            res[
                [
                    "signal",
                    "paper_alpha",
                    "ew_mean",
                    "ew_a_c4",
                    "ew_t_c4",
                    "ew_a_ff5m",
                    "ew_t_ff5m",
                    "vw_a_c4",
                    "vw_t_c4",
                    "ew_c4_1419",
                    "ew_c4_2025",
                    "ew_p_fwer",
                    "avg_stocks",
                ]
            ]
            .round(2)
            .to_string()
        )
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(a.out, "composite_summary.csv"), index=False)
    print(S.round(2).to_string())


if __name__ == "__main__":
    main()
