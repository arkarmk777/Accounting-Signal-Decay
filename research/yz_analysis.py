"""
yz_analysis.py - Replicate Yan & Zheng (2017) for 20 selected signals and test them
by size group (R1000 / Russell 2000 band / micro-caps), Jul 1963 - Dec 2013.

Design (paper Sections 1.1-1.4):
  - universe: CRSP common stocks (CIZ: ACOR/CORP; = share codes 10/11), NYSE/AMEX/NASDAQ,
    no financials (one-digit SIC 6), price >= $1 at end of June, >= 2 years on Compustat
  - June t: sort on fiscal-year t-1 accounting data; hold July t - June t+1
  - long the top decile, short the bottom decile; equal- and value-weighted
  - CAPM, FF3, Carhart alphas (OLS t, as in the paper; Newey-West 4 lags as a check),
    FF5 + UMD as a robustness check
  - Fama-French (2010) cross-sectional bootstrap across the 20 signals, 10,000 runs
Extreme legs: values <= 10th percentile / >= 90th percentile, so tied values share a leg.
Size groups: sorts are done WITHIN each group (a strategy run inside that group).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261026)

# Paper Table 6: EW Carhart alpha (% per month) and t, D10 - D1, Jul 1963 - Dec 2013
PAPER = {
    "s01": ("dLT / lag AT", "Liability growth", -0.74, -8.91),
    "s02": ("dLT / lag ICAPT", "Liability growth", -0.74, -8.76),
    "s03": ("dLCT / lag AT", "Liability growth", -0.67, -8.75),
    "s05": ("DLC / SALE", "Short-term debt", -0.66, -8.58),
    "s06": ("dXINT / lag AT", "Interest growth", -0.65, -8.57),
    "s07": ("CEQT / MKTCAP", "Valuation", 0.85, 8.46),
    "s08": ("DPACT / PPENT", "PPE age", 0.89, 8.38),
    "s10": ("%d PPENT", "Investment", -0.83, -8.36),
    "s13": ("dINVT / lag SALE", "Investment", -0.74, -8.16),
    "s17": ("dXINT / lag LT", "Interest growth", -0.57, -8.01),
    "s20": ("%d LT", "Liability growth", -0.66, -7.91),
    "s21": ("DLTIS / PPENT", "Issuance", -0.65, -7.83),
    "s22": ("dCSTK / lag XSGA", "Issuance", -0.53, -7.78),
    "s24": ("dLCT / lag ACT", "Liability growth", -0.58, -7.76),
    "s25": ("NP / SALE", "Short-term debt", -0.52, -7.76),
    "s26": ("CEQ / MKTCAP", "Valuation", 0.82, 7.71),
    "s30": ("AQS / SALE", "Acquisitions", -0.47, -7.65),
    "s31": ("%d XINT", "Interest growth", -0.50, -7.63),
    "s33": ("dDLTT / lag AT", "Liability growth", -0.53, -7.62),
    "s39": ("dPPENT / lag LT", "Investment", -0.72, -7.54),
}
SIG = list(PAPER)
SIGN = {s: np.sign(PAPER[s][2]) for s in SIG}
FIRST, LAST = 1963, 2013
GROUP_FIRST = 1973  # first ranking with NASDAQ in CRSP
END = pd.Period("2013-12", "M")

# ---------------------------------------------------------------- load
print("loading CRSP")
crsp = pd.read_csv(
    f"{D}/crsp_monthly.csv",
    usecols=["permno", "date", "ret", "prc", "me", "common", "financial"],
    parse_dates=["date"],
)
crsp["ym"] = crsp["date"].dt.to_period("M")
crsp = crsp.sort_values(["permno", "ym"]).drop_duplicates(["permno", "ym"], keep="last")
prev_ym = crsp.groupby("permno")["ym"].shift(1)
crsp["me_lag"] = crsp.groupby("permno")["me"].shift(1).where(prev_ym == crsp["ym"] - 1)

# formation-date screens: end of June of year t
june = crsp[crsp["ym"].dt.month == 6].copy()
june["formation_year"] = june["ym"].dt.year
june = june[june["common"] & ~june["financial"] & (june["prc"] >= 1) & (june["me"] > 0)]
june = june[(june["formation_year"] >= FIRST) & (june["formation_year"] <= LAST)]
june = june[["permno", "formation_year", "me"]].rename(columns={"me": "me_june"})

print("loading signals")
sig = pd.read_csv(
    f"{D}/signals_annual.csv",
    usecols=["permno", "datadate", "formation_year", "comp_years"] + SIG,
    parse_dates=["datadate"],
)
sig = (
    sig[sig["comp_years"] >= 2]
    .sort_values(["permno", "formation_year", "datadate"])
    .drop_duplicates(["permno", "formation_year"], keep="last")
)
grp = (
    pd.read_csv(f"{D}/size_groups.csv", usecols=["permno", "rank_year", "size_group"])
    .drop_duplicates(["permno", "rank_year"])
    .rename(columns={"rank_year": "formation_year"})
)

uni = june.merge(sig, on=["permno", "formation_year"]).merge(
    grp, on=["permno", "formation_year"], how="left"
)
print(
    f"formation universe: {len(uni):,} stock-years, "
    f"{uni.groupby('formation_year').size().mean():,.0f} a year"
)

# monthly holding returns: July t .. June t+1
hold = crsp[["permno", "ym", "ret", "me_lag"]].dropna(subset=["ret"]).copy()
hold = hold[(hold["ym"] >= pd.Period("1963-07", "M")) & (hold["ym"] <= END)]
hold["formation_year"] = np.where(
    hold["ym"].dt.month >= 7, hold["ym"].dt.year, hold["ym"].dt.year - 1
)

# factors (percent -> decimal)
ff = pd.read_csv(f"{D}/french_carhart_monthly.csv", parse_dates=["date"])
f5 = pd.read_csv(f"{D}/french_ff5_monthly.csv", parse_dates=["date"])
ff["ym"] = ff["date"].dt.to_period("M")
f5["ym"] = f5["date"].dt.to_period("M")
fac = ff.drop(columns="date").merge(f5[["ym", "rmw", "cma"]], on="ym", how="left")
fac = fac.set_index("ym")
fac[["mktrf", "smb", "hml", "rf", "umd", "rmw", "cma"]] /= 100
MODELS = {
    "capm": ["mktrf"],
    "ff3": ["mktrf", "smb", "hml"],
    "carhart": ["mktrf", "smb", "hml", "umd"],
    "ff5umd": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
}


# ---------------------------------------------------------------- portfolios
def legs(df, col):
    """+1 top leg (>= 90th pct), -1 bottom leg (<= 10th pct), per formation year."""
    x = df[col]
    lo = df.groupby("formation_year")[col].transform(lambda v: v.quantile(0.10))
    hi = df.groupby("formation_year")[col].transform(lambda v: v.quantile(0.90))
    leg = pd.Series(0, index=df.index, dtype="int8")
    leg[(x >= hi) & x.notna()] = 1
    leg[(x <= lo) & x.notna()] = -1
    leg[(lo >= hi)] = 0  # degenerate year
    return leg


def long_short(u, label):
    """Monthly EW and VW long-short returns for every signal in universe u."""
    out, legsize = [], []
    for s in SIG:
        u2 = u.loc[u[s].notna(), ["permno", "formation_year", s]].copy()
        u2["leg"] = legs(u2, s)
        u2 = u2[u2["leg"] != 0]
        n = u2.groupby(["formation_year", "leg"]).size().unstack()
        tot = u.loc[u[s].notna()].groupby("formation_year").size()
        legsize.append(
            {
                "universe": label,
                "signal": s,
                "short_share": (n.get(-1) / tot).mean(),
                "long_share": (n.get(1) / tot).mean(),
                "stocks_per_year": tot.mean(),
            }
        )
        h = hold.merge(u2[["permno", "formation_year", "leg"]], on=["permno", "formation_year"])
        h = h.assign(rw=h["ret"] * h["me_lag"])
        g = h.groupby(["ym", "leg"])
        ew = g["ret"].mean().unstack()
        hv = h.dropna(subset=["me_lag"])
        hv = hv[hv["me_lag"] > 0]
        gv = hv.groupby(["ym", "leg"])
        vw = (gv["rw"].sum() / gv["me_lag"].sum()).unstack()
        r = pd.DataFrame({"ew": ew[1] - ew[-1], "vw": vw[1] - vw[-1]})
        r["signal"], r["universe"] = s, label
        out.append(r.reset_index())
    return pd.concat(out), pd.DataFrame(legsize)


def regress(y, X, nw_lags=4):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    t_ols = b[0] / np.sqrt((e @ e / (n - k)) * XtXi[0, 0])
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, nw_lags + 1):
        w = 1 - L / (nw_lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return b[0], t_ols, b[0] / np.sqrt(V[0, 0])


def alphas(ls, start, end):
    rows = []
    sub = ls[(ls["ym"] >= start) & (ls["ym"] <= end)]
    for (u, s), d in sub.groupby(["universe", "signal"]):
        d = d.set_index("ym").join(fac, how="inner")
        for w in ["ew", "vw"]:
            dd = d.dropna(subset=[w])
            row = {
                "universe": u,
                "signal": s,
                "weight": w,
                "months": len(dd),
                "mean": dd[w].mean() * 100,
            }
            for m, cols in MODELS.items():
                ok = dd.dropna(subset=cols)
                a, t, tnw = regress(ok[w].values, ok[cols].values)
                row[f"{m}_a"], row[f"{m}_t"], row[f"{m}_tnw"] = a * 100, t, tnw
            rows.append(row)
    r = pd.DataFrame(rows)
    sgn = r["signal"].map(SIGN)
    for c in [c for c in r.columns if c.endswith(("_a", "_t", "_tnw"))] + ["mean"]:
        r[c + "_al"] = r[c] * sgn
    return r


# ---------------------------------------------------------------- bootstrap
def bootstrap(ls, universe, weight, start, end, model="carhart", runs=10000):
    """Fama-French (2010): zero-alpha returns, months resampled jointly across signals.
    Each signal keeps its own available months (missing months are masked)."""
    d = ls[(ls["universe"] == universe) & (ls["ym"] >= start) & (ls["ym"] <= end)]
    Y = d.pivot(index="ym", columns="signal", values=weight).reindex(columns=SIG)
    Y = Y.join(fac[MODELS[model]], how="inner").dropna(subset=MODELS[model])
    X = np.column_stack([np.ones(len(Y)), Y[MODELS[model]].values])
    Yv = Y[SIG].values
    M = ~np.isnan(Yv)
    Yz = np.where(M, Yv, 0.0)
    k = X.shape[1]

    def fit(Xb, Yb, Mb):
        XtX = np.einsum("tj,tk,tl->jkl", Mb, Xb, Xb)  # per signal
        XtY = np.einsum("tj,tk,tj->jk", Mb, Xb, Yb)
        B = np.linalg.solve(XtX, XtY[..., None])[..., 0]  # j x k
        E = (Yb - Xb @ B.T) * Mb
        n = Mb.sum(0)
        inv00 = np.linalg.inv(XtX)[:, 0, 0]
        se = np.sqrt((E**2).sum(0) / (n - k) * inv00)
        return B, B[:, 0] / se

    B, t_raw = fit(X, Yz, M)
    t_act = t_raw * np.array([SIGN[s] for s in SIG])
    Y0 = np.where(M, Yv - B[:, 0], 0.0)  # impose zero alpha
    n = len(Y)
    max_sim, cnt_sim = np.empty(runs), np.empty(runs)
    for i in range(runs):
        idx = rng.integers(0, n, n)
        _, tb = fit(X[idx], Y0[idx], M[idx])
        max_sim[i] = np.abs(tb).max()
        cnt_sim[i] = (np.abs(tb) > 1.96).sum()
    crit = np.quantile(max_sim, 0.95)
    return {
        "universe": universe,
        "weight": weight,
        "months": n,
        "n_sig_aligned": int((t_act > 1.96).sum()),
        "n_sig_any": int((np.abs(t_act) > 1.96).sum()),
        "p_count": (cnt_sim >= (np.abs(t_act) > 1.96).sum()).mean(),
        "max_abs_t": np.abs(t_act).max(),
        "max_signal": SIG[int(np.abs(t_act).argmax())],
        "p_max": (max_sim >= np.abs(t_act).max()).mean(),
        "crit95_max": crit,
        "n_above_crit": int((t_act > crit).sum()),
        "signals_above_crit": " ".join(s for s, t in zip(SIG, t_act) if t > crit),
    }


# ---------------------------------------------------------------- run
print("long-short returns: all stocks")
ls_all, leg_all = long_short(uni, "All stocks")
parts, legparts = [ls_all], [leg_all]
ug = uni[uni["formation_year"] >= GROUP_FIRST]
ls73, leg73 = long_short(ug, "All stocks 1973+")
parts.append(ls73)
legparts.append(leg73)
for gname in ["R1000", "R2000", "micro"]:
    print("long-short returns:", gname)
    group_returns, lg = long_short(ug[ug["size_group"] == gname], gname)
    parts.append(group_returns)
    legparts.append(lg)
ls = pd.concat(parts, ignore_index=True)
legsz = pd.concat(legparts, ignore_index=True)
ls.to_csv(f"{OUT}/long_short_monthly.csv", index=False)
legsz.to_csv(f"{OUT}/leg_sizes.csv", index=False)

# composite: equal-weighted average of the 20 aligned long-short returns
comp = (
    ls.assign(ew=ls["ew"] * ls["signal"].map(SIGN), vw=ls["vw"] * ls["signal"].map(SIGN))
    .groupby(["universe", "ym"])[["ew", "vw"]]
    .mean()
    .reset_index()
)
comp["signal"] = "composite"
SIGN["composite"] = 1.0

P = pd.Period
full = alphas(pd.concat([ls, comp]), P("1963-07", "M"), END)
full.to_csv(f"{OUT}/alphas_full.csv", index=False)
sub1 = alphas(pd.concat([ls, comp]), P("1963-07", "M"), P("1987-12", "M"))
sub2 = alphas(pd.concat([ls, comp]), P("1988-01", "M"), END)
sub1["period"], sub2["period"] = "1963-1987", "1988-2013"
pd.concat([sub1, sub2]).to_csv(f"{OUT}/alphas_subperiods.csv", index=False)
g1 = alphas(pd.concat([ls, comp]), P("1973-07", "M"), P("1992-12", "M"))
g2 = alphas(pd.concat([ls, comp]), P("1993-01", "M"), END)
g1["period"], g2["period"] = "1973-1992", "1993-2013"
pd.concat([g1, g2]).to_csv(f"{OUT}/alphas_group_subperiods.csv", index=False)

print("bootstrap")
boots = []
for u, a in [
    ("All stocks", "1963-07"),
    ("All stocks 1973+", "1973-07"),
    ("R1000", "1973-07"),
    ("R2000", "1973-07"),
    ("micro", "1973-07"),
]:
    for w in ["ew", "vw"]:
        boots.append(bootstrap(ls, u, w, P(a, "M"), END))
bt = pd.DataFrame(boots)
bt.to_csv(f"{OUT}/bootstrap.csv", index=False)

# ---------------------------------------------------------------- summaries
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
c = full[
    (full["weight"] == "ew") & (full["universe"] == "All stocks") & (full["signal"] != "composite")
].copy()
c["paper_a"] = c["signal"].map(lambda s: PAPER[s][2])
c["paper_t"] = c["signal"].map(lambda s: PAPER[s][3])
print("\nREPLICATION (EW Carhart, all stocks, 1963-2013)")
print(
    c[
        [
            "signal",
            "months",
            "paper_a",
            "paper_t",
            "carhart_a",
            "carhart_t",
            "carhart_tnw",
            "ff3_a",
            "capm_a",
        ]
    ]
    .round(2)
    .to_string(index=False)
)
print(
    "corr alpha",
    np.corrcoef(c["paper_a"], c["carhart_a"])[0, 1].round(3),
    "| spearman t",
    stats.spearmanr(c["paper_t"].abs(), c["carhart_t_al"]),
)
print(
    "mean |paper a|",
    c["paper_a"].abs().mean().round(3),
    "mean aligned ours",
    c["carhart_a_al"].mean().round(3),
    "median ratio",
    (c["carhart_a_al"] / c["paper_a"].abs()).median().round(3),
)

piv = full[full["weight"] == "ew"].pivot(index="signal", columns="universe", values="carhart_a_al")
pivt = full[full["weight"] == "ew"].pivot(index="signal", columns="universe", values="carhart_t_al")
print("\nEW Carhart aligned alpha by universe\n", piv.round(2))
print("\nEW Carhart aligned t by universe\n", pivt.round(2))
pivv = full[full["weight"] == "vw"].pivot(index="signal", columns="universe", values="carhart_a_al")
pivvt = full[full["weight"] == "vw"].pivot(
    index="signal", columns="universe", values="carhart_t_al"
)
print("\nVW Carhart aligned alpha\n", pivv.round(2), "\n", pivvt.round(2))
print(
    "\nleg sizes\n",
    legsz.pivot(index="signal", columns="universe", values="stocks_per_year").round(0),
)
print(legsz[(legsz["short_share"] > 0.15) | (legsz["long_share"] > 0.15)].round(2))
print("\nbootstrap\n", bt.round(3).to_string(index=False))
