"""Stock screens, formation, lagged weights and monthly portfolio returns."""

import os
import warnings
import numpy as np
import pandas as pd

if __package__:
    from .config import START, END, MIN_STOCKS, MIN_LEG
    from .market import total_returns
else:
    from config import START, END, MIN_STOCKS, MIN_LEG
    from market import total_returns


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
