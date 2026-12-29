"""
macro_model.py  -  QF600 macro-factor study
=============================================
Do five macro factors explain / predict U.S. stock portfolio returns?

    Y : monthly value-weighted excess returns (CRSP, %), for
          - the whole market
          - 10 size deciles (NYSE breakpoints, prior-month market cap)
          - 12 Fama-French industries (from SIC codes)
    X : 1. dRate      change in 3M T-bill rate (pp)               TB3MS
        2. dVIX       change in month-end VIX (points)            VIXCLS
        3. dCredit    change in Baa-Aaa spread (pp)               BAA, AAA
        4. InvGrowth  real nonres. fixed investment growth, QoQ % PNFIC1
        5. GDPGrowth  real GDP growth, QoQ %                      GDPC1
        Quarterly series enter only once released: quarter q's advance
        estimate comes out at the end of the month after q ends, so it
        becomes usable from that month (no look-ahead).

    Model A (contemporaneous / exposure):  r_t     = a + b'X_t + e_t
    Model B (predictive / forecast):       r_{t+1} = a + b'X_t + e_{t+1}

    Train : 2014-01 .. 2023-12      Test : 2024-01 .. latest month available
    OLS with Newey-West (HAC) standard errors. Out-of-sample R2 against the
    training-mean forecast (Campbell & Thompson 2008), Clark-West test,
    expanding-window refit, and a COVID-exclusion robustness check.

    Regime extension (relaxes the constant-beta assumption):
      1. Observed regimes. A dummy D_{t-1}, built only from levels known at
         the end of the previous month, shifts the intercept and the
         dRate / dVIX / dCredit betas:
             r_t = a + d*D_{t-1} + b'X_t + g'(D_{t-1} * X_t) + e_t
         Regimes: rising rates (12-month change in the T-bill > 0), zero
         lower bound (T-bill < 0.25%), high VIX and wide credit spread
         (lagged level above its training median). HAC Wald test of g = 0.
      2. Hamilton (1989) Markov switching for the market, Model A. Intercept,
         dVIX and dCredit betas and the residual variance switch between
         two hidden states; dRate and the growth block do not. Estimated by
         maximum likelihood (Hamilton filter, Kim smoother), many random
         starts, regime 1 = high-variance state. Out of sample the
         parameters are frozen and only real-time probabilities
         P(s_t | data to t-1) are used, so there is no look-ahead.
      3. The market's real-time high-volatility probability is then used as
         a common regime variable for all 23 portfolios, and as an extra
         predictor in Model B (Hamilton's own forecasting test).

Usage:
    python macro_model.py project_data.zip          (or the unzipped folder)
    python macro_model.py project_data --out results
    python macro_model.py project_data --no-markov  (skip the Markov model)
    python macro_model.py project_data --ms-starts 100

Requires: pandas, numpy, scipy, statsmodels, matplotlib.
Optional input: fred_DTB3.csv (daily 3M T-bill). If present, the rate
regime uses the month-end rate instead of the TB3MS monthly average.

Input files (names as written by pull_data.py):
    crsp_monthly.csv, ff_factors_monthly.csv (optional),
    fred_TB3MS.csv, fred_VIXCLS.csv, fred_BAA.csv, fred_AAA.csv,
    fred_BAA10Y.csv (backup), fred_GDPC1.csv, fred_PNFIC1.csv
"""

import argparse
import os
import warnings
import zipfile

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import minimize
from scipy.stats import norm
from statsmodels.stats.outliers_influence import variance_inflation_factor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
TRAIN_START, TRAIN_END = pd.Period("2014-01", "M"), pd.Period("2023-12", "M")
TEST_START = pd.Period("2024-01", "M")
NW_LAGS = 4  # Newey-West lags: floor(4*(T/100)^(2/9)) = 4 for T=120
COVID = (pd.Period("2020-03", "M"), pd.Period("2021-01", "M"))
MIN_STOCKS = 5  # minimum stocks for a portfolio-month to count

FACTORS = ["dRate", "dVIX", "dCredit", "InvGrowth", "GDPGrowth"]
FACTOR_LABELS = {
    "dRate": "Rate direction (dT-bill, pp)",
    "dVIX": "Volatility (dVIX, pts)",
    "dCredit": "Credit spread (dBaa-Aaa, pp)",
    "InvGrowth": "Investment growth (QoQ %)",
    "GDPGrowth": "GDP growth (QoQ %)",
}

# Regime extension
REGIME_FACTORS = ["dRate", "dVIX", "dCredit"]  # betas allowed to differ by regime
ZLB_CUTOFF = 0.25  # T-bill below this (%) = zero-lower-bound regime
MIN_REGIME_MONTHS = 30  # flag a regime with fewer training months than this
MS_SWITCHING = ["dVIX", "dCredit"]  # Markov model: these betas switch (plus intercept, variance)
MS_STARTS = 40  # random starting values for the Markov likelihood
MS_SEED = 600
# Guards against degenerate likelihood spikes (a "state" that fits a handful of
# months almost exactly): each state's residual s.d. must lie within these
# multiples of the OLS residual s.d., and regimes must be persistent.
MS_SIGMA_RANGE = (0.25, 4.0)
MS_MIN_STAY = 0.5  # stay probabilities p00, p11 >= this
REGIME_LABELS = {
    "RateRising": "Rising rates (12-m change in T-bill > 0)",
    "ZLB": f"Zero lower bound (T-bill < {ZLB_CUTOFF}%)",
    "HighVIX": "High VIX (above training median)",
    "HighCredit": "Wide credit spread (above training median)",
    "MS_HighVol": "Markov high-vol state (real-time prob.)",
}

# Fama-French 12-industry SIC definitions
FF12 = {
    "Cons. NonDurables": [
        (100, 999),
        (2000, 2399),
        (2700, 2749),
        (2770, 2799),
        (3100, 3199),
        (3940, 3989),
    ],
    "Cons. Durables": [
        (2500, 2519),
        (2590, 2599),
        (3630, 3659),
        (3710, 3711),
        (3714, 3714),
        (3716, 3716),
        (3750, 3751),
        (3792, 3792),
        (3900, 3939),
        (3990, 3999),
    ],
    "Manufacturing": [
        (2520, 2589),
        (2600, 2699),
        (2750, 2769),
        (3000, 3099),
        (3200, 3569),
        (3580, 3629),
        (3700, 3709),
        (3712, 3713),
        (3715, 3715),
        (3717, 3749),
        (3752, 3791),
        (3793, 3799),
        (3830, 3839),
        (3860, 3899),
    ],
    "Energy": [(1200, 1399), (2900, 2999)],
    "Chemicals": [(2800, 2829), (2840, 2899)],
    "Business Equip.": [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
    "Telecom": [(4800, 4899)],
    "Utilities": [(4900, 4949)],
    "Shops": [(5000, 5999), (7200, 7299), (7600, 7699)],
    "Healthcare": [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],
    "Finance": [(6000, 6999)],
}

# Chart styling (reference palette, light mode)
C = {
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "s1": "#2a78d6",
    "s2": "#eb6834",
    "s3": "#1baf7a",
}
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#b52e2e", "#e34948", "#f3b3b2", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"]
)
plt.rcParams.update(
    {
        "figure.facecolor": C["surface"],
        "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"],
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.edgecolor": C["axis"],
        "axes.labelcolor": C["ink2"],
        "axes.titlecolor": C["ink"],
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "xtick.color": C["muted"],
        "ytick.color": C["muted"],
        "axes.grid": True,
        "grid.color": C["grid"],
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def resolve_input(path, out):
    if path.lower().endswith(".zip"):
        dest = os.path.join(out, "_data")
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
        # the zip may contain a folder level
        for root, _, files in os.walk(dest):
            if any(f.lower().startswith("crsp") for f in files):
                return root
        return dest
    return path


def find_file(folder, *names):
    lower = {f.lower(): f for f in os.listdir(folder)}
    for n in names:
        if n.lower() in lower:
            return os.path.join(folder, lower[n.lower()])
    return None


def read_fred(folder, sid):
    p = find_file(folder, f"fred_{sid}.csv", f"{sid}.csv")
    if p is None:
        return None
    df = pd.read_csv(p)
    df = df.iloc[:, :2]
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().set_index("date")["value"]


def to_monthly(s, how="last"):
    """Daily or monthly FRED series -> PeriodIndex('M')."""
    g = s.groupby(s.index.to_period("M"))
    return g.last() if how == "last" else g.mean()


def load_crsp(folder):
    p = find_file(folder, "crsp_monthly.csv")
    if p is None:
        raise FileNotFoundError("crsp_monthly.csv not found in " + folder)
    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    n0 = len(df)

    if "mthcaldt" in df.columns:  # CRSP CIZ format
        fmt = "CIZ"
        df = df.rename(columns={"mthcaldt": "date", "mthret": "ret", "mthprc": "prc"})
        keep = pd.Series(True, index=df.index)
        rules = {
            "sharetype": ["NS"],
            "securitytype": ["EQTY"],
            "securitysubtype": ["COM"],
            "usincflg": ["Y"],
            "issuertype": ["ACOR", "CORP"],
            "primaryexch": ["N", "A", "Q"],
        }
        for col, ok in rules.items():
            if col in df.columns:
                keep &= df[col].astype("string").str.strip().isin(ok).fillna(False)
        df = df[keep].copy()
        df["nyse"] = (
            df["primaryexch"].astype("string").str.strip().eq("N").fillna(False)
            if "primaryexch" in df.columns
            else True
        )
        df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
    else:  # legacy SIZ format
        fmt = "legacy"
        df = df[df["shrcd"].isin([10, 11]) & df["exchcd"].isin([1, 2, 3])].copy()
        df["nyse"] = df["exchcd"].eq(1)
        df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
        dl = pd.to_numeric(df.get("dlret"), errors="coerce") if "dlret" in df else np.nan
        both = df["ret"].notna() & pd.notna(dl)
        df.loc[both, "ret"] = (1 + df.loc[both, "ret"]) * (1 + dl[both]) - 1
        only_dl = df["ret"].isna() & pd.notna(dl)
        df.loc[only_dl, "ret"] = dl[only_dl]

    dt = pd.to_datetime(df["date"])
    df["month"] = dt.dt.to_period("M")
    df["mi"] = dt.dt.year * 12 + dt.dt.month  # integer month for gap checks
    df["prc"] = pd.to_numeric(df["prc"], errors="coerce")
    df["shrout"] = pd.to_numeric(df["shrout"], errors="coerce")
    df["me"] = df["prc"].abs() * df["shrout"]
    df = df.sort_values(["permno", "mi"]).drop_duplicates(["permno", "mi"], keep="first")

    consecutive = (df["mi"] - df.groupby("permno")["mi"].shift(1)).eq(1)
    df["me_lag"] = df.groupby("permno")["me"].shift(1).where(consecutive)
    df["siccd"] = pd.to_numeric(df.get("siccd"), errors="coerce") if "siccd" in df else np.nan

    df = df[df["ret"].notna() & (df["me_lag"] > 0)]
    print(
        f"CRSP ({fmt}): {n0:,} raw rows -> {len(df):,} usable stock-months, "
        f"{df['permno'].nunique():,} stocks, {df['month'].min()} to {df['month'].max()}"
    )
    return df[["permno", "month", "ret", "me_lag", "nyse", "siccd"]]


# ---------------------------------------------------------------------------
# 2. Portfolios
# ---------------------------------------------------------------------------
def vw_returns(df, group_col):
    d = df.assign(rw=df["ret"] * df["me_lag"])
    g = d.groupby(["month", group_col])
    out = (g["rw"].sum() / g["me_lag"].sum()).unstack()
    n = g.size().unstack()
    return out.where(n >= MIN_STOCKS), n


def ff12_name(sic):
    if pd.isna(sic):
        return np.nan
    s = int(sic)
    for name, ranges in FF12.items():
        if any(lo <= s <= hi for lo, hi in ranges):
            return name
    return "Other"


def build_portfolios(crsp):
    ports, counts = {}, {}

    d = crsp.assign(all="Market")
    r, n = vw_returns(d, "all")
    ports["Market"], counts["Market"] = r["Market"], n["Market"]

    # Size deciles on prior-month ME, NYSE breakpoints (all stocks if NYSE too thin)
    parts = []
    for m, g in crsp.groupby("month"):
        base = g.loc[g["nyse"], "me_lag"]
        if len(base) < 20:
            base = g["me_lag"]
        bps = np.quantile(base, np.linspace(0.1, 0.9, 9))
        parts.append(pd.Series(np.searchsorted(bps, g["me_lag"], side="right") + 1, index=g.index))
    d = crsp.assign(size_dec=pd.concat(parts))
    r, n = vw_returns(d, "size_dec")
    for k in range(1, 11):
        lab = f"Size {k}" + (" (small)" if k == 1 else " (big)" if k == 10 else "")
        if k in r:
            ports[lab], counts[lab] = r[k], n[k]

    # Industries
    if crsp["siccd"].notna().mean() > 0.5:
        sic_map = {s: ff12_name(s) for s in crsp["siccd"].dropna().unique()}
        d = crsp.assign(ind=crsp["siccd"].map(sic_map)).dropna(subset=["ind"])
        r, n = vw_returns(d, "ind")
        for name in list(FF12) + ["Other"]:
            if name in r:
                ports[name], counts[name] = r[name], n[name]
    else:
        print("WARNING: SIC codes missing - industry portfolios skipped")

    ret = pd.DataFrame(ports) * 100  # percent
    nstk = pd.DataFrame(counts)
    return ret, nstk


# ---------------------------------------------------------------------------
# 3. Macro factors (release-aware)
# ---------------------------------------------------------------------------
def quarterly_growth_available(s, months):
    """Quarterly level series -> QoQ log growth (%) placed in the month it is
    first public: advance estimate at end of month (quarter-end + 1)."""
    q = s.copy()
    q.index = q.index.to_period("Q")
    q = q.groupby(level=0).last()
    growth = 100 * np.log(q).diff()
    avail = growth.copy()
    avail.index = pd.PeriodIndex([p.asfreq("M", "end") + 1 for p in growth.index], freq="M")
    full = avail.reindex(months.union(avail.index)).sort_index().ffill()
    return full.reindex(months)


def build_factors(folder, months):
    X = pd.DataFrame(index=months)
    notes = []

    tb = read_fred(folder, "TB3MS")
    if tb is None:
        raise FileNotFoundError("fred_TB3MS.csv is required")
    tb_m = to_monthly(tb, "mean")
    X["dRate"] = tb_m.diff().reindex(months)

    vix = read_fred(folder, "VIXCLS")
    X["dVIX"] = to_monthly(vix, "last").diff().reindex(months)

    baa, aaa = read_fred(folder, "BAA"), read_fred(folder, "AAA")
    if baa is not None and aaa is not None:
        spread = to_monthly(baa, "mean") - to_monthly(aaa, "mean")
        notes.append("Credit spread: Moody's Baa - Aaa (monthly averages)")
    else:
        spread = to_monthly(read_fred(folder, "BAA10Y"), "last")
        notes.append("Credit spread: BAA10Y backup (Baa - 10y Treasury, month-end)")
    X["dCredit"] = spread.diff().reindex(months)

    X["InvGrowth"] = quarterly_growth_available(read_fred(folder, "PNFIC1"), months)
    X["GDPGrowth"] = quarterly_growth_available(read_fred(folder, "GDPC1"), months)

    levels = pd.DataFrame(
        {"TB3MS": tb_m, "VIX": to_monthly(vix, "last"), "CreditSpread": spread}
    ).reindex(months)
    return X, levels, tb_m, notes


def risk_free(folder, tb_m, months):
    rf_tb = (tb_m.shift(1) / 12).reindex(months)  # % per month
    p = find_file(folder, "ff_factors_monthly.csv")
    ff = None
    if p is not None:
        ff = pd.read_csv(p)
        ff.columns = [c.lower() for c in ff.columns]
        ff.index = pd.to_datetime(ff["date"]).dt.to_period("M")
        scale = 100 if ff["rf"].abs().max() < 0.1 else 1  # decimal vs percent
        ff = ff[["mktrf", "rf"]] * scale
        rf = ff["rf"].reindex(months).combine_first(rf_tb)
        return rf, ff
    return rf_tb, ff


# ---------------------------------------------------------------------------
# 4. Regressions and evaluation
# ---------------------------------------------------------------------------
def ols_hac(y, X):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    m = sm.OLS(d["y"], sm.add_constant(d[X.columns])).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_LAGS}
    )
    return m


def joint_test(m):
    k = len(m.params)
    R = np.eye(k)[1:]
    ft = m.f_test(R)
    return float(np.squeeze(ft.fvalue)), float(np.squeeze(ft.pvalue))


def clark_west(y, f_bench, f_model):
    f = (y - f_bench) ** 2 - ((y - f_model) ** 2 - (f_bench - f_model) ** 2)
    if len(f) < 6:
        return np.nan, np.nan
    m = sm.OLS(f.values, np.ones(len(f))).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
    t = float(m.tvalues[0])
    return t, 1 - norm.cdf(t)


def oos_stats(y, yhat, ybench):
    ok = y.notna() & yhat.notna()
    y, yhat, ybench = y[ok], yhat[ok], ybench[ok]
    sse_m, sse_b = ((y - yhat) ** 2).sum(), ((y - ybench) ** 2).sum()
    return {
        "n_test": int(ok.sum()),
        "R2_OOS_%": 100 * (1 - sse_m / sse_b) if sse_b > 0 else np.nan,
        "RMSE_model": np.sqrt(((y - yhat) ** 2).mean()),
        "RMSE_mean_bench": np.sqrt(((y - ybench) ** 2).mean()),
        "hit_rate_%": 100 * (np.sign(yhat) == np.sign(y)).mean(),
    }


def run_model(ret, X, kind):
    """kind = 'contemp': r_t on X_t ;  'predict': r_{t+1} on X_t."""
    Xm = X if kind == "contemp" else X.shift(1)  # row t holds X_{t-1} for predict
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    te = idx >= TEST_START

    coef_rows, fit_rows, fitted = [], [], {}
    for p in ret.columns:
        y = ret[p]
        m = ols_hac(y[tr], Xm[tr])
        F, Fp = joint_test(m)
        for term in m.params.index:
            coef_rows.append(
                {
                    "portfolio": p,
                    "term": term,
                    "coef": m.params[term],
                    "t_stat": m.tvalues[term],
                    "p_value": m.pvalues[term],
                }
            )

        # fixed-parameter out-of-sample
        y_te, X_te = y[te], Xm[te]
        yhat = pd.Series(m.predict(sm.add_constant(X_te, has_constant="add")), index=X_te.index)
        bench = pd.Series(y[tr].mean(), index=y_te.index)
        row = {
            "portfolio": p,
            "n_train": int(m.nobs),
            "R2": m.rsquared,
            "adj_R2": m.rsquared_adj,
            "joint_F": F,
            "joint_p": Fp,
        }
        row.update(oos_stats(y_te, yhat, bench))
        ok = y_te.notna() & yhat.notna()
        row["CW_t"], row["CW_p"] = clark_west(y_te[ok], bench[ok], yhat[ok])

        # expanding-window refit (predictive model only: a true real-time forecast)
        if kind == "predict":
            preds, bvals = {}, {}
            for t in y_te.index:
                hist = (idx >= TRAIN_START) & (idx < t)
                mt = sm.OLS(y[hist], sm.add_constant(Xm[hist]), missing="drop").fit()
                xt = Xm.loc[[t]]
                if xt.notna().all(axis=None):
                    preds[t] = float(mt.predict(sm.add_constant(xt, has_constant="add")).iloc[0])
                    bvals[t] = y[hist].mean()
            ph, pb = pd.Series(preds), pd.Series(bvals)
            s = oos_stats(y_te.reindex(ph.index), ph, pb)
            row["R2_OOS_expanding_%"] = s["R2_OOS_%"]
            yy = y_te.reindex(ph.index)
            okk = yy.notna()
            row["CW_t_expanding"], row["CW_p_expanding"] = clark_west(yy[okk], pb[okk], ph[okk])

        fit_rows.append(row)
        in_fit = pd.Series(m.fittedvalues, name="fitted")
        fitted[p] = pd.concat([in_fit, yhat]).sort_index()

    return pd.DataFrame(coef_rows), pd.DataFrame(fit_rows), fitted, Xm


def covid_robustness(ret, X):
    rows = []
    for kind in ["contemp", "predict"]:
        Xm = X if kind == "contemp" else X.shift(1)
        idx = ret.index
        tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
        no_covid = tr & ~((idx >= COVID[0]) & (idx <= COVID[1]))
        for label, mask in [("full training", tr), ("excl. Mar-2020..Jan-2021", no_covid)]:
            m = ols_hac(ret["Market"][mask], Xm[mask])
            r = {"model": kind, "sample": label, "n": int(m.nobs), "adj_R2": m.rsquared_adj}
            for f in FACTORS:
                r[f"{f}_coef"], r[f"{f}_t"] = m.params[f], m.tvalues[f]
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4b. Regimes: observed regime dummies
# ---------------------------------------------------------------------------
def regime_rate_level(folder, tb_m):
    """Rate level for the rate regimes: month-end DTB3 if supplied, else the
    TB3MS monthly average (same series the factor uses)."""
    dtb3 = read_fred(folder, "DTB3")
    if dtb3 is not None:
        return to_monthly(dtb3, "last"), "Rate regimes: month-end DTB3"
    return tb_m, "Rate regimes: TB3MS monthly average (add fred_DTB3.csv for month-end)"


def build_regimes(levels, rate_lvl, months):
    """Observed regime dummies. Row t uses only levels known at the end of
    month t-1, so a regime is never defined by the same-month shock it is
    meant to condition on. Medians are training-sample medians (frozen)."""
    R = pd.DataFrame(index=months)
    r12 = (rate_lvl.shift(1) - rate_lvl.shift(13)).reindex(months)
    r1 = rate_lvl.shift(1).reindex(months)
    R["RateRising"] = (r12 > 0).astype(float).where(r12.notna())
    R["ZLB"] = (r1 < ZLB_CUTOFF).astype(float).where(r1.notna())
    lag = levels.shift(1)
    tr = (months >= TRAIN_START) & (months <= TRAIN_END)
    for col, name in [("VIX", "HighVIX"), ("CreditSpread", "HighCredit")]:
        med = lag.loc[tr, col].median()
        R[name] = (lag[col] > med).astype(float).where(lag[col].notna())
    return R


def regime_design(Xm, D):
    """[X, D, D*X_f for the regime factors]. D may be a 0/1 dummy or a
    probability in [0, 1]."""
    Z = Xm.copy()
    Z["D"] = D
    for f in REGIME_FACTORS:
        Z[f"D_x_{f}"] = D * Xm[f]
    return Z


def wald(m, terms):
    names = list(m.params.index)
    Rm = np.zeros((len(terms), len(names)))
    for i, t in enumerate(terms):
        Rm[i, names.index(t)] = 1.0
    ft = m.f_test(Rm)
    return float(np.squeeze(ft.fvalue)), float(np.squeeze(ft.pvalue))


def run_regime_models(ret, X, R, base_fitted):
    """Interaction regressions for every portfolio x regime x model.
    base_fitted = {'contemp': fitted_c, 'predict': fitted_p} from run_model,
    used to compare the regime model with the constant-beta model OOS."""
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    te = idx >= TEST_START
    beta_rows, fit_rows, count_rows = [], [], []

    for reg in R.columns:
        D = R[reg]
        count_rows.append(
            {
                "regime": reg,
                "label": REGIME_LABELS.get(reg, reg),
                "train_months_regime1": float((D[tr] > 0.5).sum()),
                "train_months_regime0": float((D[tr] <= 0.5).sum()),
                "test_months_regime1": float((D[te] > 0.5).sum()),
                "test_months_regime0": float((D[te] <= 0.5).sum()),
                "train_mean_D": float(D[tr].mean()),
                "test_mean_D": float(D[te].mean()),
            }
        )
        n1, n0 = (D[tr] > 0.5).sum(), (D[tr] <= 0.5).sum()
        thin = min(n1, n0) < MIN_REGIME_MONTHS

        for kind in ["contemp", "predict"]:
            Xm = X if kind == "contemp" else X.shift(1)
            Z = regime_design(Xm, D)
            inter = [f"D_x_{f}" for f in REGIME_FACTORS]
            for p in ret.columns:
                y = ret[p]
                m = ols_hac(y[tr], Z[tr])
                Fg, pg = wald(m, inter)
                Fall, pall = wald(m, ["D"] + inter)
                V = m.cov_params()
                for f in FACTORS:
                    b0, se0 = m.params[f], np.sqrt(V.loc[f, f])
                    row = {
                        "portfolio": p,
                        "model": kind,
                        "regime": reg,
                        "factor": f,
                        "beta_regime0": b0,
                        "t_regime0": b0 / se0,
                    }
                    if f in REGIME_FACTORS:
                        g = f"D_x_{f}"
                        b1 = b0 + m.params[g]
                        se1 = np.sqrt(V.loc[f, f] + V.loc[g, g] + 2 * V.loc[f, g])
                        row.update(
                            {
                                "beta_regime1": b1,
                                "t_regime1": b1 / se1,
                                "difference": m.params[g],
                                "t_difference": m.tvalues[g],
                                "p_difference": m.pvalues[g],
                            }
                        )
                    beta_rows.append(row)

                # out of sample, frozen coefficients
                y_te, Z_te = y[te], Z[te]
                yhat = pd.Series(
                    m.predict(sm.add_constant(Z_te, has_constant="add")), index=Z_te.index
                )
                bench = pd.Series(y[tr].mean(), index=y_te.index)
                base = base_fitted[kind][p].reindex(y_te.index)
                s = oos_stats(y_te, yhat, bench)
                ok = y_te.notna() & yhat.notna() & base.notna()
                sse_r = ((y_te[ok] - yhat[ok]) ** 2).sum()
                sse_b = ((y_te[ok] - base[ok]) ** 2).sum()
                cw_t, cw_p = clark_west(y_te[ok], base[ok], yhat[ok])
                fit_rows.append(
                    {
                        "portfolio": p,
                        "model": kind,
                        "regime": reg,
                        "n_train": int(m.nobs),
                        "thin_regime_flag": bool(thin),
                        "adj_R2": m.rsquared_adj,
                        "wald_F_betas": Fg,
                        "wald_p_betas": pg,
                        "wald_F_all": Fall,
                        "wald_p_all": pall,
                        "R2_OOS_vs_mean_%": s["R2_OOS_%"],
                        "R2_OOS_vs_constant_beta_%": 100 * (1 - sse_r / sse_b)
                        if sse_b > 0
                        else np.nan,
                        "CW_t_vs_constant_beta": cw_t,
                        "CW_p_vs_constant_beta": cw_p,
                        "RMSE_model": s["RMSE_model"],
                    }
                )
    return pd.DataFrame(beta_rows), pd.DataFrame(fit_rows), pd.DataFrame(count_rows)


# ---------------------------------------------------------------------------
# 4c. Regimes: Hamilton (1989) two-state Markov-switching regression
#     r_t = a_s + b_s' X_sw,t + c' X_ns,t + e_t,  e_t ~ N(0, sigma_s^2)
#     Pr(s_t = j | s_{t-1} = i) = P[i, j],  p00 = P[0,0], p11 = P[1,1]
# ---------------------------------------------------------------------------
def _ms_unpack(theta, k_sw, k_ns):
    """Unconstrained vector -> (a[2], b_sw[2,k_sw], c[k_ns], sigma[2], p[2])."""
    i = 0
    a = theta[0:2]
    i = 2
    bsw = theta[i : i + 2 * k_sw].reshape(2, k_sw)
    i += 2 * k_sw
    c = theta[i : i + k_ns]
    i += k_ns
    sig = np.exp(theta[i : i + 2])
    i += 2
    p = 1 / (1 + np.exp(-theta[i : i + 2]))
    return a, bsw, c, sig, p


def _ms_natural(theta, k_sw, k_ns):
    a, bsw, c, sig, p = _ms_unpack(theta, k_sw, k_ns)
    return np.concatenate([a, bsw.ravel(), c, sig, p])


def _ms_from_natural(phi, k_sw, k_ns):
    n = 2 + 2 * k_sw + k_ns
    sig, p = phi[n : n + 2], np.clip(phi[n + 2 : n + 4], 1e-10, 1 - 1e-10)
    return np.concatenate([phi[:n], np.log(sig), np.log(p / (1 - p))])


def ms_means(theta, Xsw, Xns):
    k_sw, k_ns = Xsw.shape[1], Xns.shape[1]
    a, bsw, c, sig, p = _ms_unpack(theta, k_sw, k_ns)
    common = Xns @ c
    mu = np.column_stack([a[s] + Xsw @ bsw[s] + common for s in (0, 1)])
    return mu, sig, p


def hamilton_filter(y, mu, sig, p):
    """Returns predicted P(s_t | t-1), filtered P(s_t | t), log-lik per obs,
    and the transition matrix. Starts from the ergodic probabilities.
    A missing y (NaN, e.g. a dropped COVID month) is skipped: the state
    probabilities are carried forward through it but not updated, and it adds
    nothing to the likelihood."""
    n = len(y)
    P = np.array([[p[0], 1 - p[0]], [1 - p[1], p[1]]])
    pi1 = (1 - p[0]) / (2 - p[0] - p[1])
    xi = np.array([1 - pi1, pi1])
    miss = ~np.isfinite(y)
    dens = norm.pdf(np.where(miss, 0.0, y)[:, None], mu, sig[None, :])
    pred, filt, ll = np.empty((n, 2)), np.empty((n, 2)), np.zeros(n)
    for t in range(n):
        pred[t] = xi
        if miss[t]:
            filt[t] = xi
            xi = filt[t] @ P
            continue
        j = xi * dens[t]
        lt = j.sum()
        if lt <= 0 or not np.isfinite(lt):
            ll[t], filt[t] = -1e10, xi
        else:
            ll[t], filt[t] = np.log(lt), j / lt
        xi = filt[t] @ P
    return pred, filt, ll, P


def kim_smoother(pred, filt, P):
    """Smoothed P(s_t | all data). In-sample description only (uses future data)."""
    sm_ = np.empty_like(filt)
    sm_[-1] = filt[-1]
    for t in range(len(filt) - 2, -1, -1):
        sm_[t] = filt[t] * (P @ (sm_[t + 1] / np.maximum(pred[t + 1], 1e-300)))
    return sm_


def _num_hessian(f, x):
    k = len(x)
    h = 1e-4 * np.maximum(np.abs(x), 1.0)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            H[i, j] = H[j, i] = (
                f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)
            ) / (4 * h[i] * h[j])
    return H


def fit_markov(y, Xsw, Xns, sw_names, ns_names, n_starts=MS_STARTS, seed=MS_SEED):
    """Maximum likelihood with random restarts (these likelihoods have local
    maxima). Regime 1 is labelled as the high-variance state."""
    k_sw, k_ns = Xsw.shape[1], Xns.shape[1]
    Xall = np.column_stack([np.ones(len(y)), Xsw, Xns])
    obs = np.isfinite(y)
    b = np.linalg.lstsq(Xall[obs], y[obs], rcond=None)[0]
    s = np.std(y[obs] - Xall[obs] @ b)

    def nll(theta):
        mu, sig, p = ms_means(theta, Xsw, Xns)
        return -hamilton_filter(y, mu, sig, p)[2].sum()

    k = 2 + 2 * k_sw + k_ns + 4
    lo_p = float(np.log(MS_MIN_STAY / (1 - MS_MIN_STAY)))
    bounds = (
        [(None, None)] * (k - 4)
        + [(np.log(MS_SIGMA_RANGE[0] * s), np.log(MS_SIGMA_RANGE[1] * s))] * 2
        + [(lo_p, 8.0)] * 2
    )
    rng = np.random.default_rng(seed)
    results = []
    for r in range(n_starts):
        a = np.array([b[0], b[0]])
        bsw = np.tile(b[1 : 1 + k_sw], (2, 1))
        c = b[1 + k_sw :].copy()
        ls = np.log([0.7 * s, 1.6 * s])
        lp = np.array([2.2, 2.2])
        if r > 0:
            a = a + rng.normal(0, 0.5 * s, 2)
            bsw = bsw * (1 + rng.normal(0, 0.5, bsw.shape))
            c = c * (1 + rng.normal(0, 0.3, c.shape))
            ls = ls + rng.normal(0, 0.4, 2)
            lp = rng.uniform(max(lo_p, 0.0), 4.0, 2)
        x0 = np.concatenate([a, bsw.ravel(), c, ls, lp])
        x0 = np.clip(
            x0,
            [lo if lo is not None else -np.inf for lo, _ in bounds],
            [hi if hi is not None else np.inf for _, hi in bounds],
        )
        try:
            res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
            if np.isfinite(res.fun):
                results.append(res)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    if not results:
        raise RuntimeError("Markov-switching estimation failed for every start")
    best = min(results, key=lambda z: z.fun)
    n_best = int(sum(abs(z.fun - best.fun) < 0.01 for z in results))
    theta = best.x.copy()
    on_bound = [
        i
        for i, (lo, hi) in enumerate(bounds[-4:], start=k - 4)
        if abs(theta[i] - lo) < 1e-4 or abs(theta[i] - hi) < 1e-4
    ]
    if on_bound:
        print("WARNING: Markov estimate sits on a variance/persistence bound; treat it as fragile.")

    # label: regime 1 = higher residual variance
    a, bsw, c, sig, p = _ms_unpack(theta, k_sw, k_ns)
    if sig[0] > sig[1]:
        theta = np.concatenate(
            [a[::-1], bsw[::-1].ravel(), c, np.log(sig[::-1]), np.log(p[::-1] / (1 - p[::-1]))]
        )

    # standard errors from the numerical Hessian in natural units
    phi = _ms_natural(theta, k_sw, k_ns)
    H = _num_hessian(lambda v: nll(_ms_from_natural(v, k_sw, k_ns)), phi)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    except np.linalg.LinAlgError:
        cov, se = None, np.full(len(phi), np.nan)

    names = (
        ["const_s0", "const_s1"]
        + [f"{f}_s{s_}" for s_ in (0, 1) for f in sw_names]
        + list(ns_names)
        + ["sigma_s0", "sigma_s1", "p00", "p11"]
    )
    llf = -best.fun
    n = int(obs.sum())
    return {
        "theta": theta,
        "names": names,
        "params": phi,
        "se": se,
        "cov": cov,
        "llf": llf,
        "k": k,
        "nobs": n,
        "aic": -2 * llf + 2 * k,
        "bic": -2 * llf + k * np.log(n),
        "n_starts_ok": len(results),
        "n_starts_at_best": n_best,
        "on_bound": bool(on_bound),
        "sw_names": list(sw_names),
        "ns_names": list(ns_names),
    }


def run_markov(ret, X, n_starts=MS_STARTS):
    """Two-state Markov-switching Model A for the market.
    Returns tables, the real-time high-vol probability for every month
    (used as a regime variable elsewhere) and filtered/smoothed series."""
    ns_names = [f for f in FACTORS if f not in MS_SWITCHING]
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    full = idx >= TRAIN_START
    d = pd.concat([ret["Market"].rename("y"), X], axis=1)
    dtr = d[tr]
    if dtr[FACTORS].isna().any().any():
        raise ValueError("Markov model needs factors for every training month")
    # returns may be missing in training (dropped months are skipped by the filter);
    # the full-sample filter runs until the first missing month in the test period
    dfull = d[full]
    bad = (
        dfull[FACTORS].isna().any(axis=1) | (dfull["y"].isna() & (dfull.index >= TEST_START))
    ).to_numpy()
    if bad.any():
        dfull = dfull.iloc[: int(np.argmax(bad))]

    res = fit_markov(
        dtr["y"].to_numpy(),
        dtr[MS_SWITCHING].to_numpy(),
        dtr[ns_names].to_numpy(),
        MS_SWITCHING,
        ns_names,
        n_starts=n_starts,
    )
    th = res["theta"]

    # in-sample filter/smoother on the training sample
    mu_tr, sig, p = ms_means(th, dtr[MS_SWITCHING].to_numpy(), dtr[ns_names].to_numpy())
    pred_tr, filt_tr, _, P = hamilton_filter(dtr["y"].to_numpy(), mu_tr, sig, p)
    smooth_tr = kim_smoother(pred_tr, filt_tr, P)

    # real-time filter over training + test with frozen parameters
    mu, _, _ = ms_means(th, dfull[MS_SWITCHING].to_numpy(), dfull[ns_names].to_numpy())
    yv = dfull["y"].to_numpy()
    pred, filt, _, _ = hamilton_filter(yv, mu, sig, p)
    yhat = (pred * mu).sum(axis=1)  # E[r_t | X_t, data to t-1]
    dens = (pred * norm.pdf(yv[:, None], mu, sig[None, :])).sum(axis=1)

    probs = pd.DataFrame(
        {
            "pred_prob_highvol": pred[:, 1],  # P(s_t = 1 | data to t-1): real time
            "filt_prob_highvol": filt[:, 1],  # P(s_t = 1 | data to t)
        },
        index=dfull.index,
    )
    probs["smooth_prob_highvol"] = pd.Series(smooth_tr[:, 1], index=dtr.index).where(
        dtr["y"].notna()
    )  # blank for dropped months
    probs["fitted_markov"] = yhat

    # constant-beta OLS benchmark (same regressors), Gaussian log-likelihood
    dobs = dtr.dropna()
    ols = sm.OLS(dobs["y"], sm.add_constant(dobs[FACTORS])).fit()
    s2 = float((ols.resid**2).mean())  # MLE variance
    ll_ols = -0.5 * len(dobs) * (np.log(2 * np.pi * s2) + 1)
    k_ols = len(FACTORS) + 2
    yhat_ols = pd.Series(
        ols.predict(sm.add_constant(dfull[FACTORS], has_constant="add")), index=dfull.index
    )

    te = dfull.index >= TEST_START
    y_te = dfull["y"][te]
    bench = pd.Series(dtr["y"].mean(), index=y_te.index)
    yhat_ms = pd.Series(yhat, index=dfull.index)[te]
    s_ms = oos_stats(y_te, yhat_ms, bench)
    s_ols = oos_stats(y_te, yhat_ols[te], bench)
    sse_ms, sse_ols = ((y_te - yhat_ms) ** 2).sum(), ((y_te - yhat_ols[te]) ** 2).sum()
    cw_t, cw_p = clark_west(y_te, yhat_ols[te], yhat_ms)
    logscore_ms = float(np.log(dens[te]).mean())
    logscore_ols = float(norm.logpdf(y_te, yhat_ols[te], np.sqrt(s2)).mean())
    ins = ~te & np.isfinite(yv)
    r2_ms_in = 1 - ((yv[ins] - yhat[ins]) ** 2).sum() / ((yv[ins] - yv[ins].mean()) ** 2).sum()

    pp = dict(zip(res["names"], res["params"]))
    params = pd.DataFrame({"param": res["names"], "estimate": res["params"], "se": res["se"]})
    params["t_stat"] = params["estimate"] / params["se"]
    params.loc[params["param"].isin(["p00", "p11", "sigma_s0", "sigma_s1"]), "t_stat"] = np.nan

    # Wald-type z-test that each switching beta differs across states
    diff_rows = []
    phi, cov = res["params"], res["cov"]
    for nm in ["const"] + MS_SWITCHING:
        i0, i1 = res["names"].index(f"{nm}_s0"), res["names"].index(f"{nm}_s1")
        dlt = phi[i1] - phi[i0]
        se_d = np.sqrt(cov[i0, i0] + cov[i1, i1] - 2 * cov[i0, i1]) if cov is not None else np.nan
        diff_rows.append(
            {"param": f"{nm}: state1 - state0", "estimate": dlt, "se": se_d, "t_stat": dlt / se_d}
        )
    params = pd.concat([params, pd.DataFrame(diff_rows)], ignore_index=True)

    fit = pd.DataFrame(
        [
            {
                "model": "Markov switching (2 states)",
                "nobs": res["nobs"],
                "k_params": res["k"],
                "loglik": res["llf"],
                "AIC": res["aic"],
                "BIC": res["bic"],
                "in_sample_R2_realtime_%": 100 * r2_ms_in,
                "R2_OOS_vs_mean_%": s_ms["R2_OOS_%"],
                "R2_OOS_vs_constant_beta_%": 100 * (1 - sse_ms / sse_ols),
                "CW_t_vs_constant_beta": cw_t,
                "CW_p_vs_constant_beta": cw_p,
                "RMSE_test": s_ms["RMSE_model"],
                "mean_log_score_test": logscore_ms,
                "duration_state0_months": 1 / (1 - pp["p00"]),
                "duration_state1_months": 1 / (1 - pp["p11"]),
                "share_train_smoothed_state1_%": 100 * float((smooth_tr[:, 1] > 0.5).mean()),
                "test_months_pred_state1": int((pred[te, 1] > 0.5).sum()),
                "starts_converged": res["n_starts_ok"],
                "starts_at_best_loglik": res["n_starts_at_best"],
            },
            {
                "model": "OLS constant betas",
                "nobs": len(dobs),
                "k_params": k_ols,
                "loglik": ll_ols,
                "AIC": -2 * ll_ols + 2 * k_ols,
                "BIC": -2 * ll_ols + k_ols * np.log(len(dobs)),
                "in_sample_R2_realtime_%": 100 * ols.rsquared,
                "R2_OOS_vs_mean_%": s_ols["R2_OOS_%"],
                "R2_OOS_vs_constant_beta_%": 0.0,
                "RMSE_test": s_ols["RMSE_model"],
                "mean_log_score_test": logscore_ols,
            },
        ]
    )
    return params, fit, probs


def markov_modelB_test(ret, X, ms_prob):
    """Hamilton-style forecasting test: does the real-time high-vol
    probability for month t+1 (known at the end of t) add to Model B?
    Row t holds X_{t-1} and P(s_t = 1 | data to t-1)."""
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    te = idx >= TEST_START
    Xm = X.shift(1)
    rows = []
    for p in ret.columns:
        y = ret[p]
        Z = Xm.assign(MS_prob=ms_prob)
        m = ols_hac(y[tr], Z[tr])
        m0 = ols_hac(y[tr], Xm[tr])
        yhat = pd.Series(m.predict(sm.add_constant(Z[te], has_constant="add")), index=y[te].index)
        y0 = pd.Series(m0.predict(sm.add_constant(Xm[te], has_constant="add")), index=y[te].index)
        ok = y[te].notna() & yhat.notna()
        sse, sse0 = ((y[te][ok] - yhat[ok]) ** 2).sum(), ((y[te][ok] - y0[ok]) ** 2).sum()
        cw_t, cw_p = clark_west(y[te][ok], y0[ok], yhat[ok])
        rows.append(
            {
                "portfolio": p,
                "coef_MS_prob": m.params["MS_prob"],
                "t_MS_prob": m.tvalues["MS_prob"],
                "p_MS_prob": m.pvalues["MS_prob"],
                "adj_R2": m.rsquared_adj,
                "adj_R2_without": m0.rsquared_adj,
                "R2_OOS_vs_ModelB_%": 100 * (1 - sse / sse0) if sse0 > 0 else np.nan,
                "CW_t_vs_ModelB": cw_t,
                "CW_p_vs_ModelB": cw_p,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Charts
# ---------------------------------------------------------------------------
def shade_split(ax):
    ax.axvspan(
        TEST_START.to_timestamp(), ax.get_xlim()[1], color=C["grid"], alpha=0.5, lw=0, zorder=0
    )


def fig_factors(X, path):
    fig, axes = plt.subplots(5, 1, figsize=(8, 9), sharex=True)
    Xp = X[(X.index >= TRAIN_START)]
    t = Xp.index.to_timestamp()
    for ax, f in zip(axes, FACTORS):
        ax.plot(t, Xp[f], color=C["s1"], lw=1.4)
        ax.axhline(0, color=C["axis"], lw=0.8)
        ax.set_title(FACTOR_LABELS[f], loc="left", fontsize=9)
        ax.axvspan(TEST_START.to_timestamp(), t.max(), color=C["grid"], alpha=0.5, lw=0)
    axes[0].text(
        TEST_START.to_timestamp(),
        axes[0].get_ylim()[1],
        "  test period",
        va="top",
        color=C["ink2"],
        fontsize=8,
    )
    fig.suptitle(
        "Figure 1. Macro factors, monthly (as known at each month-end)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_heat(mat, title, path, fmt="{:.2f}", vlim=None, cbar_label=""):
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * mat.shape[1], 0.9 + 0.32 * mat.shape[0]))
    v = vlim or np.nanmax(np.abs(mat.values))
    im = ax.imshow(mat.values, cmap=DIVERGING, vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=30, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.values[i, j]
            if np.isnan(val):
                continue
            ax.text(
                j,
                i,
                fmt.format(val),
                ha="center",
                va="center",
                fontsize=7.5,
                color="#ffffff" if abs(val) > 0.6 * v else C["ink"],
            )
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, color=C["ink2"])
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_fit(ret, fitted_c, fitted_p, path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    y = ret["Market"][ret.index >= TRAIN_START]
    t = y.index.to_timestamp()
    for ax, fit, title in [
        (axes[0], fitted_c["Market"], "A. Contemporaneous model: r(t) on X(t)"),
        (axes[1], fitted_p["Market"], "B. Predictive model: r(t+1) on X(t)"),
    ]:
        f = fit.reindex(y.index)
        ax.plot(t, y, color=C["s1"], lw=1.3, label="Actual")
        ax.plot(t, f, color=C["s2"], lw=1.3, label="Model")
        ax.axhline(0, color=C["axis"], lw=0.8)
        ax.axvspan(TEST_START.to_timestamp(), t.max(), color=C["grid"], alpha=0.5, lw=0)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel("Excess return, %/month")
    axes[0].legend(loc="lower left", ncol=2)
    axes[0].text(
        TEST_START.to_timestamp(),
        axes[0].get_ylim()[1],
        "  test period",
        va="top",
        color=C["ink2"],
        fontsize=8,
    )
    fig.suptitle(
        "Figure 4. Market excess return: actual vs model",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_oos(fit_c, fit_p, path):
    a = fit_c.set_index("portfolio")["R2_OOS_%"]
    b = fit_p.set_index("portfolio")["R2_OOS_%"]
    order = list(a.index)[::-1]
    yy = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 0.6 + 0.3 * len(order)))
    h = 0.38
    ax.barh(
        yy + h / 2,
        a[order],
        height=h,
        color=C["s1"],
        label="Contemporaneous",
        edgecolor=C["surface"],
        linewidth=0.8,
    )
    ax.barh(
        yy - h / 2,
        b[order],
        height=h,
        color=C["s2"],
        label="Predictive",
        edgecolor=C["surface"],
        linewidth=0.8,
    )
    ax.axvline(0, color=C["ink2"], lw=0.9)
    ax.set_yticks(yy, order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Out-of-sample R² vs training-mean benchmark (%)")
    ax.legend(loc="lower right")
    ax.set_title("Figure 5. Test-period performance by portfolio (> 0 beats the mean)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_regime_betas(betas, fits, path):
    """Market, Model A: beta in regime 0 vs regime 1, 95% CI, per factor."""
    b = betas[
        (betas.portfolio == "Market")
        & (betas.model == "contemp")
        & betas.factor.isin(REGIME_FACTORS)
    ]
    f = fits[(fits.portfolio == "Market") & (fits.model == "contemp")].set_index("regime")
    regs = list(dict.fromkeys(b["regime"]))
    yy = np.arange(len(regs))[::-1]
    fig, axes = plt.subplots(
        1, len(REGIME_FACTORS), figsize=(9.5, 0.9 + 0.55 * len(regs)), sharey=True
    )
    for ax, fac in zip(axes, REGIME_FACTORS):
        sub = b[b.factor == fac].set_index("regime").loc[regs]
        for col, tcol, off, color, lab in [
            ("beta_regime0", "t_regime0", 0.12, C["s1"], "Regime = 0"),
            ("beta_regime1", "t_regime1", -0.12, C["s2"], "Regime = 1"),
        ]:
            est = sub[col].to_numpy()
            se = np.abs(est / sub[tcol].to_numpy())
            ax.errorbar(
                est,
                yy + off,
                xerr=1.96 * se,
                fmt="o",
                color=color,
                ms=4,
                elinewidth=1.2,
                capsize=0,
                label=lab,
            )
        ax.axvline(0, color=C["ink2"], lw=0.8)
        ax.set_title(FACTOR_LABELS[fac], loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    labels = [
        f"{REGIME_LABELS.get(r, r)}\nWald p (betas equal) = {f.loc[r, 'wald_p_betas']:.3f}"
        for r in regs
    ]
    axes[0].set_yticks(yy, labels, fontsize=7.5)
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper right", ncol=2)
    fig.suptitle(
        "Figure 6. Market exposures by regime (Model A, 95% Newey-West CI)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_markov(ret, probs, path):
    fig, axes = plt.subplots(
        2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]}
    )
    t = probs.index.to_timestamp()
    y = ret["Market"].reindex(probs.index)
    axes[0].plot(t, y, color=C["s1"], lw=1.2)
    axes[0].axhline(0, color=C["axis"], lw=0.8)
    axes[0].set_ylabel("Excess return, %/month")
    axes[0].set_title("A. Market excess return", loc="left", fontsize=9)
    sm_ = probs["smooth_prob_highvol"]
    axes[1].fill_between(
        t,
        0,
        sm_.fillna(0),
        where=sm_.notna(),
        color=C["s2"],
        alpha=0.35,
        lw=0,
        label="Smoothed (uses all training data)",
    )
    axes[1].plot(
        t,
        probs["pred_prob_highvol"],
        color=C["s1"],
        lw=1.1,
        label="Real time, P(s_t | data to t-1)",
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Probability")
    axes[1].set_title(
        "B. Probability of state 1 (higher variance, stronger VIX exposure)", loc="left", fontsize=9
    )
    axes[1].legend(loc="upper left", ncol=2)
    for ax in axes:
        ax.axvspan(TEST_START.to_timestamp(), t.max(), color=C["grid"], alpha=0.5, lw=0)
    axes[0].text(
        TEST_START.to_timestamp(),
        axes[0].get_ylim()[1],
        "  test period",
        va="top",
        color=C["ink2"],
        fontsize=8,
    )
    fig.suptitle(
        "Figure 7. Two-state Markov-switching model for the market (Hamilton 1989)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    global TRAIN_START, TRAIN_END, TEST_START  # settable from the command line
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="project_data.zip or the unzipped folder")
    ap.add_argument("--out", default="results")
    ap.add_argument(
        "--no-markov",
        action="store_true",
        help="skip the Markov-switching model (observed regimes still run)",
    )
    ap.add_argument(
        "--ms-starts",
        type=int,
        default=MS_STARTS,
        help="random starting values for the Markov likelihood",
    )
    ap.add_argument("--train-start", default=str(TRAIN_START), help="first training month")
    ap.add_argument("--train-end", default=str(TRAIN_END), help="last training month")
    ap.add_argument("--test-start", default=str(TEST_START), help="first test month")
    ap.add_argument(
        "--drop-covid",
        action="store_true",
        help="drop the COVID window (setting COVID) from all training regressions",
    )
    a = ap.parse_args()

    TRAIN_START = pd.Period(a.train_start, "M")
    TRAIN_END = pd.Period(a.train_end, "M")
    TEST_START = pd.Period(a.test_start, "M")
    if TEST_START <= TRAIN_END:
        raise ValueError("--test-start must come after --train-end")

    out = a.out
    tdir, cdir = os.path.join(out, "tables"), os.path.join(out, "charts")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    folder = resolve_input(a.data, out)

    # ---- data
    crsp = load_crsp(folder)
    ret_raw, nstk = build_portfolios(crsp)
    months = pd.period_range(ret_raw.index.min(), ret_raw.index.max(), freq="M")
    X, levels, tb_m, notes = build_factors(folder, months)
    rf, ff = risk_free(folder, tb_m, months)
    ret = ret_raw.reindex(months).sub(rf, axis=0)

    last = ret.dropna(how="all").index.max()
    ret, X, levels = ret.loc[:last], X.loc[:last], levels.loc[:last]
    print(
        f"Sample: train {TRAIN_START}..{TRAIN_END}, test {TEST_START}..{last} "
        f"({(last - TEST_START).n + 1} months)"
    )

    dataset = pd.concat([ret.add_prefix("ret_"), X, levels, rf.rename("rf")], axis=1)
    dataset.index = dataset.index.astype(str)
    dataset.to_csv(os.path.join(out, "dataset_monthly.csv"), index_label="month")

    # Dropping the COVID window: those months' returns are set to missing, so
    # every regression skips them and the Markov filter treats them as
    # unobserved (it carries the regime probabilities through without
    # updating). Factor descriptives also exclude them.
    covid_months = (ret.index >= COVID[0]) & (ret.index <= COVID[1])
    if a.drop_covid:
        if (covid_months & (ret.index >= TEST_START)).any():
            raise ValueError("COVID window overlaps the test period")
        ret.loc[covid_months] = np.nan
        notes.append(
            f"COVID window {COVID[0]}..{COVID[1]} dropped from training "
            f"({int((covid_months & (ret.index >= TRAIN_START)).sum())} months)"
        )

    # ---- descriptives
    tr = (X.index >= TRAIN_START) & (X.index <= TRAIN_END)
    if a.drop_covid:
        tr = tr & ~covid_months
    Xtr = X[tr].dropna()
    desc = Xtr.describe().T[["mean", "std", "min", "max"]]
    desc["AR1"] = [Xtr[f].autocorr() for f in FACTORS]
    desc.to_csv(os.path.join(tdir, "01_factor_summary.csv"))
    corr = Xtr.corr()
    corr.to_csv(os.path.join(tdir, "02_factor_correlation.csv"))
    Xc = sm.add_constant(Xtr)
    vif = pd.Series(
        [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
        index=FACTORS,
        name="VIF",
    )
    vif.to_csv(os.path.join(tdir, "03_vif.csv"))

    psum = pd.DataFrame(
        {
            "mean_train": ret[tr].mean(),
            "sd_train": ret[tr].std(),
            "mean_test": ret[ret.index >= TEST_START].mean(),
            "sd_test": ret[ret.index >= TEST_START].std(),
            "avg_stocks": nstk.reindex(months)[ret.columns].mean(),
        }
    )
    psum.to_csv(os.path.join(tdir, "09_portfolio_summary.csv"))

    # ---- models
    coef_c, fit_c, fitted_c, _ = run_model(ret, X, "contemp")
    coef_p, fit_p, fitted_p, _ = run_model(ret, X, "predict")
    sd = Xtr.std()
    for coefs in (coef_c, coef_p):
        coefs["effect_of_1sd_move_%"] = coefs.apply(
            lambda r: r["coef"] * sd[r["term"]] if r["term"] in sd else np.nan, axis=1
        )
    coef_c.to_csv(os.path.join(tdir, "04_contemp_coefficients.csv"), index=False)
    fit_c.to_csv(os.path.join(tdir, "05_contemp_fit.csv"), index=False)
    coef_p.to_csv(os.path.join(tdir, "06_predictive_coefficients.csv"), index=False)
    fit_p.to_csv(os.path.join(tdir, "07_predictive_fit.csv"), index=False)
    rob = covid_robustness(ret, X)
    rob.to_csv(os.path.join(tdir, "08_covid_robustness.csv"), index=False)

    # out-of-sample forecasts, saved so different runs can be compared month by month
    rows = []
    te_idx = ret.index[ret.index >= TEST_START]
    trm = (ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)
    for kind, fitted in [("contemp", fitted_c), ("predict", fitted_p)]:
        for p in ret.columns:
            rows.append(
                pd.DataFrame(
                    {
                        "month": te_idx.astype(str),
                        "model": kind,
                        "portfolio": p,
                        "actual": ret[p].reindex(te_idx).to_numpy(),
                        "forecast": fitted[p].reindex(te_idx).to_numpy(),
                        "train_mean": ret[p][trm].mean(),
                    }
                )
            )
    pd.concat(rows).to_csv(os.path.join(tdir, "17_oos_forecasts.csv"), index=False)

    for kind, Xm in [("contemp", X), ("predict", X.shift(1))]:
        trm = (ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)
        m = ols_hac(ret["Market"][trm], Xm[trm])
        with open(os.path.join(tdir, f"regression_market_{kind}.txt"), "w") as fh:
            fh.write(m.summary().as_text())

    # ---- charts
    fig_factors(X, os.path.join(cdir, "fig1_macro_factors.png"))
    fig_heat(
        corr.rename(index=FACTOR_LABELS, columns=lambda c: c),
        "Figure 2. Factor correlations (training sample)",
        os.path.join(cdir, "fig2_correlation.png"),
        vlim=1,
        cbar_label="Correlation",
    )
    fig_fit(ret, fitted_c, fitted_p, os.path.join(cdir, "fig4_market_fit.png"))
    tmat = (
        coef_c[coef_c["term"].isin(FACTORS)]
        .pivot(index="portfolio", columns="term", values="t_stat")
        .loc[ret.columns, FACTORS]
    )
    fig_heat(
        tmat,
        "Figure 3. Contemporaneous exposures: Newey-West t-statistics",
        os.path.join(cdir, "fig3_tstat_heatmap.png"),
        vlim=max(4, float(np.nanmax(np.abs(tmat.values)))),
        cbar_label="t-stat",
    )
    fig_oos(fit_c, fit_p, os.path.join(cdir, "fig5_oos_r2.png"))

    # ---- regimes
    rate_lvl, rate_note = regime_rate_level(folder, tb_m)
    notes.append(rate_note)
    R = build_regimes(levels, rate_lvl, ret.index)
    ms_params = ms_fit = probs = mB = None
    if not a.no_markov:
        print(f"Estimating Markov-switching model ({a.ms_starts} starts, ~1 minute)...")
        ms_params, ms_fit, probs = run_markov(ret, X, n_starts=a.ms_starts)
        R["MS_HighVol"] = probs["pred_prob_highvol"].reindex(ret.index)
        ms_params.to_csv(os.path.join(tdir, "13_markov_market_params.csv"), index=False)
        ms_fit.to_csv(os.path.join(tdir, "14_markov_market_fit.csv"), index=False)
        pr = probs.copy()
        pr.index = pr.index.astype(str)
        pr.to_csv(os.path.join(tdir, "15_markov_probabilities.csv"), index_label="month")
        mB = markov_modelB_test(ret, X, R["MS_HighVol"])
        mB.to_csv(os.path.join(tdir, "16_markov_modelB_test.csv"), index=False)
        fig_markov(ret, probs, os.path.join(cdir, "fig7_markov_regimes.png"))

    print("Estimating regime-interaction models...")
    rbetas, rfits, rcounts = run_regime_models(
        ret, X, R, {"contemp": fitted_c, "predict": fitted_p}
    )
    rcounts.to_csv(os.path.join(tdir, "10_regime_counts.csv"), index=False)
    rbetas.to_csv(os.path.join(tdir, "11_regime_betas.csv"), index=False)
    rfits.to_csv(os.path.join(tdir, "12_regime_fit.csv"), index=False)
    fig_regime_betas(rbetas, rfits, os.path.join(cdir, "fig6_regime_betas.png"))
    Rout = R.copy()
    Rout.index = Rout.index.astype(str)
    Rout.to_csv(os.path.join(tdir, "10b_regime_series.csv"), index_label="month")

    # ---- summary
    mc = fit_c.set_index("portfolio").loc["Market"]
    mp = fit_p.set_index("portfolio").loc["Market"]
    cm = coef_c[coef_c.portfolio == "Market"].set_index("term")
    lines = [
        "# Results summary",
        "",
        f"- Sample: training {TRAIN_START} to {TRAIN_END} ({int(mc.n_train)} months), "
        f"test {TEST_START} to {last} ({int(mc.n_test)} months)",
        f"- Portfolios: {len(ret.columns)} ({', '.join(ret.columns)})",
        *[f"- {n}" for n in notes],
    ]
    if ff is not None:
        chk = pd.concat([ret["Market"], ff["mktrf"]], axis=1).dropna()
        lines.append(
            f"- Sanity check: correlation of our VW market excess return with "
            f"Fama-French Mkt-RF = {chk.corr().iloc[0, 1]:.3f} "
            f"({len(chk)} months)"
        )
    lines += [
        "",
        "## Market portfolio, contemporaneous model",
        f"- Adj. R² (train) = {mc.adj_R2:.3f}; joint test of the 5 factors: "
        f"F = {mc.joint_F:.2f}, p = {mc.joint_p:.4f}",
        f"- Out-of-sample R² = {mc['R2_OOS_%']:.1f}%, RMSE {mc.RMSE_model:.2f} vs "
        f"{mc.RMSE_mean_bench:.2f} for the mean benchmark, hit rate {mc['hit_rate_%']:.0f}%",
        "",
        "| Factor | Coef | NW t | Effect of 1-sd move (%/month) |",
        "|---|---|---|---|",
        *[
            f"| {FACTOR_LABELS[f]} | {cm.loc[f, 'coef']:.3f} | {cm.loc[f, 't_stat']:.2f} | "
            f"{cm.loc[f, 'effect_of_1sd_move_%']:.2f} |"
            for f in FACTORS
        ],
        "",
        "## Market portfolio, predictive model",
        f"- Adj. R² (train) = {mp.adj_R2:.3f}; joint F = {mp.joint_F:.2f}, p = {mp.joint_p:.4f}",
        f"- Out-of-sample R² = {mp['R2_OOS_%']:.1f}% (fixed), "
        f"{mp['R2_OOS_expanding_%']:.1f}% (expanding window); "
        f"Clark-West p = {mp.CW_p:.3f}",
        "",
        "## Collinearity (training)",
        f"- Max VIF = {vif.max():.2f} ({vif.idxmax()})",
        f"- Largest correlation: {corr.where(~np.eye(5, dtype=bool)).abs().stack().idxmax()} "
        f"= {corr.where(~np.eye(5, dtype=bool)).abs().stack().max():.2f}",
    ]

    # ---- regime summary
    rc = rcounts.set_index("regime")
    rfm = rfits[(rfits.portfolio == "Market")].set_index(["model", "regime"])
    rbm = rbetas[
        (rbetas.portfolio == "Market")
        & (rbetas.model == "contemp")
        & rbetas.factor.isin(REGIME_FACTORS)
    ]
    lines += [
        "",
        "## Regimes: observed (Model A, market)",
        "Regime dummy uses information known at the end of the previous month. "
        "Wald test: dRate, dVIX, dCredit betas equal across regimes.",
        "",
        "| Regime | Train months (1 / 0) | Test months in 1 | Wald p | Adj. R² | "
        "R²_OOS vs const. beta (%) |",
        "|---|---|---|---|---|---|",
    ]
    for reg in R.columns:
        f_ = rfm.loc[("contemp", reg)]
        flag = " (thin)" if f_.thin_regime_flag else ""
        lines.append(
            f"| {REGIME_LABELS.get(reg, reg)}{flag} | {rc.loc[reg, 'train_months_regime1']:.0f} / "
            f"{rc.loc[reg, 'train_months_regime0']:.0f} | {rc.loc[reg, 'test_months_regime1']:.0f} | "
            f"{f_.wald_p_betas:.3f} | {f_.adj_R2:.3f} | {f_['R2_OOS_vs_constant_beta_%']:.1f} |"
        )
    lines += [
        "",
        "| Regime | Factor | Beta, regime 0 (t) | Beta, regime 1 (t) | Difference t |",
        "|---|---|---|---|---|",
    ]
    for _, r in rbm.iterrows():
        lines.append(
            f"| {r.regime} | {r.factor} | {r.beta_regime0:.3f} ({r.t_regime0:.2f}) | "
            f"{r.beta_regime1:.3f} ({r.t_regime1:.2f}) | {r.t_difference:.2f} |"
        )
    nport = rfits.portfolio.nunique()
    lines += [
        "",
        "Portfolios (of %d) with Wald p < 0.05 for equal betas "
        "(about %.1f expected by chance):" % (nport, 0.05 * nport),
        "",
    ]
    for kind in ["contemp", "predict"]:
        cnt = (
            rfits[rfits.model == kind]
            .groupby("regime")["wald_p_betas"]
            .apply(lambda s: int((s < 0.05).sum()))
        )
        lines.append(
            f"- Model {'A' if kind == 'contemp' else 'B'}: "
            + ", ".join(f"{k} {v}" for k, v in cnt.items())
        )
    lines.append(
        "- Model B with regimes, market: "
        + ", ".join(
            f"{reg} R²_OOS vs mean {rfm.loc[('predict', reg), 'R2_OOS_vs_mean_%']:.1f}%"
            for reg in R.columns
        )
    )

    if ms_fit is not None:
        mf = ms_fit.set_index("model")
        msr, ols_r = mf.loc["Markov switching (2 states)"], mf.loc["OLS constant betas"]
        mp_ = ms_params.set_index("param")

        def pe(n):
            return f"{mp_.loc[n, 'estimate']:.3f} ({mp_.loc[n, 'se']:.3f})"

        lines += [
            "",
            "## Regimes: Markov switching (Model A, market)",
            f"Switching: intercept, {', '.join(MS_SWITCHING)}, residual variance. "
            "State 1 = high-variance state. Standard errors in brackets.",
            "",
            "| Parameter | State 0 | State 1 (higher variance) |",
            "|---|---|---|",
            f"| Intercept | {pe('const_s0')} | {pe('const_s1')} |",
            *[f"| {f} | {pe(f + '_s0')} | {pe(f + '_s1')} |" for f in MS_SWITCHING],
            f"| Residual s.d. | {pe('sigma_s0')} | {pe('sigma_s1')} |",
            f"| Stay probability | {pe('p00')} | {pe('p11')} |",
            f"| Expected duration (months) | {msr.duration_state0_months:.1f} | "
            f"{msr.duration_state1_months:.1f} |",
            "",
            "Non-switching: " + ", ".join(f"{f} {pe(f)}" for f in FACTORS if f not in MS_SWITCHING),
            "",
            "Difference tests (state 1 - state 0): "
            + "; ".join(
                f"{r.param.split(':')[0]} {r.estimate:.3f} (t {r.t_stat:.2f})"
                for r in ms_params[ms_params.param.str.contains("state1 - state0")].itertuples()
            ),
            "",
            "| | Markov switching | OLS constant betas |",
            "|---|---|---|",
            f"| Parameters | {msr.k_params:.0f} | {ols_r.k_params:.0f} |",
            f"| Log-likelihood | {msr.loglik:.1f} | {ols_r.loglik:.1f} |",
            f"| BIC (lower is better) | {msr.BIC:.1f} | {ols_r.BIC:.1f} |",
            f"| AIC | {msr.AIC:.1f} | {ols_r.AIC:.1f} |",
            f"| R²_OOS vs training mean (%) | {msr['R2_OOS_vs_mean_%']:.1f} | "
            f"{ols_r['R2_OOS_vs_mean_%']:.1f} |",
            f"| Mean predictive log score, test (higher is better) | "
            f"{msr.mean_log_score_test:.3f} | {ols_r.mean_log_score_test:.3f} |",
            "",
            f"- R²_OOS of Markov model vs constant-beta model: "
            f"{msr['R2_OOS_vs_constant_beta_%']:.1f}% (Clark-West p = {msr.CW_p_vs_constant_beta:.3f})",
            f"- Share of training months in state 1 (smoothed > 0.5): "
            f"{msr['share_train_smoothed_state1_%']:.0f}%; test months with real-time "
            f"prob. > 0.5: {msr.test_months_pred_state1:.0f} of {int(mc.n_test)}",
            f"- Likelihood: {msr.starts_converged:.0f} starts converged, "
            f"{msr.starts_at_best_loglik:.0f} reached the best value",
            "- Model comparison uses BIC and out-of-sample fit, not a likelihood-ratio test "
            "(transition probabilities are unidentified under one regime; Hamilton 1989).",
        ]
        mbm = mB.set_index("portfolio").loc["Market"]
        lines += [
            "",
            "## Hamilton-style test in Model B",
            f"- Market: coefficient on real-time high-vol probability = {mbm.coef_MS_prob:.3f} "
            f"(t {mbm.t_MS_prob:.2f}, p {mbm.p_MS_prob:.3f}); R²_OOS vs Model B "
            f"{mbm['R2_OOS_vs_ModelB_%']:.1f}%",
            f"- Portfolios with p < 0.05: {int((mB.p_MS_prob < 0.05).sum())} of {len(mB)}",
            "- Caveat: in the training sample the probability uses parameters estimated "
            "on the whole training sample; only the test period is fully real time.",
        ]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nAll outputs in ./{out}/")


if __name__ == "__main__":
    main()
