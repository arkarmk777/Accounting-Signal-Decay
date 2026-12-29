"""
signal_macro_link.py  -  QF600: do macro risk and the rate regime explain the
                         Yan & Zheng signal alpha in the Russell 2000?
==============================================================================
Links the two projects. The fundamental signals generate the alpha; the macro
model supplies the risk factors and the regime.

1. Rebuilds the signal long-short returns in the Russell 2000 proxy
   (same design as the "Yan & Zheng's 20 signals in the Russell 2000" doc):
     - formation year Y: proxy members (ranks 1,001-3,000 at end of May Y),
       no financials (SIC 6000-6999), price >= $1 at end of June Y,
       >= 2 years on Compustat, signal from fiscal year Y-1
     - deciles by signal value; ties share a leg (low leg = value <= 10th
       percentile, high leg = value >= 90th percentile)
     - hold July Y .. June Y+1; high leg minus low leg; equal and value
       weighted (value weights = previous month's market cap)
     - each signal signed in the paper's predicted direction ("aligned");
       the composite is the average of the 20 aligned long-short returns
2. Regime-conditional Carhart model with macro factors, 2014-2025:
     Step 1  r = a + b'(MKT, SMB, HML, UMD)
     Step 2  + c'(dVIX, dCredit, dRate)                 macro-adjusted alpha
     Step 3  + a1 * D(t-1)                               alpha by rate regime
     Step 4  + D(t-1) x (dVIX, dCredit)                  do macro exposures shift?
   D(t-1) = 1 when the 3M T-bill is above its level 12 months earlier
   (known at the end of the previous month). Macro factors are demeaned, so
   the intercept is the abnormal return after removing macro co-movement.
   OLS, Newey-West t (4 lags).
3. Out of sample: fit on 2014-2022, test 2023-2025:
     plain            the signal as is
     regime-scaled    position = training alpha in the current regime /
                      average training alpha, bounded [0, 2]
     macro-hedged     notional hedge: r - c_hat'(M - training mean of M).
                      Not directly tradeable (needs VIX futures and credit
                      index positions); shows how much risk macro exposure adds.

Usage (put next to macro_model.py):
    python signal_macro_link.py r2000_data.zip --out results_signal_macro
    python signal_macro_link.py r2000_data --out results_signal_macro --drop-covid
    # use the Section 5 long-short returns written by r2000_yz.py instead of the
    # rebuild here (same series as Table A1, so step 1 gives 1.13% for DPACT/PPENT):
    python signal_macro_link.py r2000_data.zip --out signal_macro_s5 --returns-from r2000_results

The rebuild in build_signal_returns() differs from r2000_yz.py in two rules:
ties use plain 10th/90th percentile cut-offs (r2000_yz.py ranks with TIES=MEAN and
forces each leg to hold >= 5% of stocks), and Compustat SICH takes priority over
the CRSP SIC code when screening out financials (r2000_yz.py uses CRSP SIC first).
Requires: pandas, numpy, scipy, statsmodels, matplotlib.
"""

import argparse
import os
import zipfile
from tempfile import mkdtemp

import numpy as np
import pandas as pd

if __package__:
    from . import macro_model as mm
    from .market import total_returns
    from .risk import wealth_path
else:
    import macro_model as mm
    from market import total_returns
    from risk import wealth_path

C, COVID, plt = mm.C, mm.COVID, mm.plt

SIGNALS = [
    "s01",
    "s02",
    "s03",
    "s05",
    "s06",
    "s07",
    "s08",
    "s10",
    "s13",
    "s17",
    "s20",
    "s21",
    "s22",
    "s24",
    "s25",
    "s26",
    "s30",
    "s31",
    "s33",
    "s39",
]
# paper's predicted direction: +1 = high values earn higher returns
DIRECTION = {s: -1 for s in SIGNALS}
DIRECTION.update({"s07": 1, "s08": 1, "s26": 1})
NAMES = {"s08": "DPACT/PPENT (asset age)", "composite": "Composite of 20 signals"}

START, END = pd.Period("2014-01", "M"), pd.Period("2025-12", "M")
TRAIN_END, TEST_START = pd.Period("2022-12", "M"), pd.Period("2023-01", "M")
CARHART = ["mktrf", "smb", "hml", "umd"]
MACRO = ["dVIX", "dCredit", "dRate"]
REGIME_INTER = ["dVIX", "dCredit"]


# ---------------------------------------------------------------------------
# 1. Signal long-short returns
# ---------------------------------------------------------------------------
def resolve(path, out):
    if path.lower().endswith(".zip"):
        root_dir = os.path.join(out, "_data")
        os.makedirs(root_dir, exist_ok=True)
        dest = mkdtemp(dir=root_dir)
        with zipfile.ZipFile(path) as z:
            z.extractall(dest)
        for root, _, files in os.walk(dest):
            if "signals_annual.csv" in files:
                return root
        return dest
    return path


def build_signal_returns(folder):
    print("Loading CRSP and signals...")
    crsp = pd.read_csv(
        os.path.join(folder, "crsp_monthly.csv"),
        usecols=lambda c: c in {"permno", "date", "ret", "prc", "me", "siccd", "ret_raw", "dlret"},
    )
    crsp["ret"] = total_returns(crsp)
    crsp["month"] = pd.to_datetime(crsp["date"]).dt.to_period("M")
    crsp = crsp.sort_values(["permno", "month"]).drop_duplicates(["permno", "month"])
    mi = crsp["month"].astype("int64")
    gap = mi - mi.groupby(crsp["permno"]).shift(1)
    crsp["me_lag"] = crsp.groupby("permno")["me"].shift(1).where(gap.eq(1))

    sig = pd.read_csv(os.path.join(folder, "signals_annual.csv"), dtype={"gvkey": str})
    sig = (
        sig[sig["in_r2000_proxy"].astype(str).eq("True")]
        .sort_values("datadate")
        .drop_duplicates(["permno", "formation_year"], keep="last")
    )

    rets = {f"{s}_{w}": [] for s in SIGNALS for w in ("ew", "vw")}
    legs = []
    for Y in sorted(sig["formation_year"].unique()):
        g = sig[sig["formation_year"] == Y].copy()
        june = crsp[crsp["month"] == pd.Period(f"{Y}-06", "M")].set_index("permno")
        g["prc_june"] = g["permno"].map(june["prc"]).abs()
        g["sic"] = g["sich"].fillna(g["permno"].map(june["siccd"]))
        g = g[(g["comp_years"] >= 2) & (g["prc_june"] >= 1) & ~g["sic"].between(6000, 6999)]
        hold = crsp[
            (crsp["month"] >= pd.Period(f"{Y}-07", "M"))
            & (crsp["month"] <= pd.Period(f"{Y + 1}-06", "M"))
            & crsp["ret"].notna()
        ]
        for s in SIGNALS:
            v = g.set_index("permno")[s].dropna()
            if len(v) < 50:
                continue
            lo, hi = v.quantile(0.1), v.quantile(0.9)
            if lo >= hi:
                continue
            low, high = v.index[v <= lo], v.index[v >= hi]
            legs.append(
                {
                    "signal": s,
                    "formation_year": Y,
                    "n": len(v),
                    "n_low": len(low),
                    "n_high": len(high),
                }
            )
            for w in ("ew", "vw"):

                def leg(ids):
                    h = hold[hold["permno"].isin(ids)]
                    if w == "ew":
                        return h.groupby("month")["ret"].mean()
                    h = h[h["me_lag"] > 0]
                    return (h["ret"] * h["me_lag"]).groupby(h["month"]).sum() / h.groupby("month")[
                        "me_lag"
                    ].sum()

                rets[f"{s}_{w}"].append(leg(high) - leg(low))
    out = pd.DataFrame({k: pd.concat(v) for k, v in rets.items() if v}) * 100
    for s in SIGNALS:  # align with the paper's direction
        for w in ("ew", "vw"):
            out[f"{s}_{w}"] *= DIRECTION[s]
    for w in ("ew", "vw"):
        out[f"composite_{w}"] = out[[f"{s}_{w}" for s in SIGNALS]].mean(axis=1)
    out = out.sort_index()
    return out.loc[START:END], pd.DataFrame(legs)


def load_section5_returns(folder):
    """Long-short returns from r2000_yz.py (longshort_<ew|vw>_r2000.csv, decile 10
    minus decile 1, % a month), aligned with the paper's direction."""
    out = {}
    for w in ("ew", "vw"):
        L = pd.read_csv(os.path.join(folder, f"longshort_{w}_r2000.csv"))
        L.index = pd.PeriodIndex(L.pop("month"), freq="M")
        for s in SIGNALS:
            out[f"{s}_{w}"] = L[s] * DIRECTION[s]
    out = pd.DataFrame(out)
    for w in ("ew", "vw"):
        out[f"composite_{w}"] = out[[f"{s}_{w}" for s in SIGNALS]].mean(axis=1)
    out = out.sort_index().loc[START:END]
    return out, pd.DataFrame(columns=["signal", "formation_year", "n", "n_low", "n_high"])


# ---------------------------------------------------------------------------
# 2. Factors and regime
# ---------------------------------------------------------------------------
def load_factors(folder, months):
    f = pd.read_csv(os.path.join(folder, "french_carhart_monthly.csv"))
    f.index = pd.to_datetime(f["date"]).dt.to_period("M")
    car = f[CARHART + ["rf"]].reindex(months)
    X, levels, tb_m, _ = mm.build_factors(folder, months)
    R = mm.build_regimes(levels, tb_m, months)
    return car, X, R


# ---------------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------------
def design(car, X, D, step, macro_mean):
    Z = car[CARHART].copy()
    if step >= 2:
        for m in MACRO:
            Z[m] = X[m] - macro_mean[m]
    if step >= 3:
        Z["D"] = D
    if step >= 4:
        for m in REGIME_INTER:
            Z[f"D_x_{m}"] = D * (X[m] - macro_mean[m])
    return Z


def fit_steps(y, car, X, D, mask):
    macro_mean = X.loc[mask, MACRO].mean()
    rows, models = [], {}
    for step in (1, 2, 3, 4):
        Z = design(car, X, D, step, macro_mean)
        m = mm.ols_hac(y[mask], Z[mask])
        models[step] = m
        r = {
            "step": step,
            "n": int(m.nobs),
            "adj_R2": m.rsquared_adj,
            "alpha": m.params["const"],
            "t_alpha": m.tvalues["const"],
        }
        if step >= 2:
            for k in MACRO:
                r[f"c_{k}"], r[f"t_{k}"] = m.params[k], m.tvalues[k]
            F, p = mm.wald(m, MACRO)
            r["wald_p_macro"] = p
        if step >= 3:
            V = m.cov_params()
            a1 = m.params["D"]
            r["alpha_not_rising"] = m.params["const"]
            r["alpha_rising"] = m.params["const"] + a1
            r["t_alpha_rising"] = r["alpha_rising"] / np.sqrt(
                V.loc["const", "const"] + V.loc["D", "D"] + 2 * V.loc["const", "D"]
            )
            r["alpha_diff"], r["t_alpha_diff"] = a1, m.tvalues["D"]
        if step >= 4:
            F, p = mm.wald(m, [f"D_x_{k}" for k in REGIME_INTER])
            r["wald_p_exposure_shift"] = p
            for k in REGIME_INTER:
                r[f"shift_{k}"], r[f"t_shift_{k}"] = m.params[f"D_x_{k}"], m.tvalues[f"D_x_{k}"]
        rows.append(r)
    return pd.DataFrame(rows), models, macro_mean


def perf(r, car):
    r = r.dropna()
    m = mm.ols_hac(r, car.loc[r.index, CARHART])
    path = wealth_path(r)
    resid_sd = np.std(m.resid, ddof=len(m.params))
    return {
        "months": len(r),
        "mean_%": r.mean(),
        "vol_ann_%": np.sqrt(12) * r.std(),
        "sharpe_ann": np.sqrt(12) * r.mean() / r.std(),
        "carhart_alpha_%": m.params["const"],
        "t_alpha": m.tvalues["const"],
        "info_ratio_ann": np.sqrt(12) * m.params["const"] / resid_sd,
        "max_drawdown_%": float(path["drawdown_pct"].min()),
    }


def out_of_sample(y, car, X, D):
    idx = y.index
    tr = (idx >= START) & (idx <= TRAIN_END)
    te = idx >= TEST_START
    res, models, mmean = fit_steps(y, car, X, D, tr)
    m3, m2 = models[3], models[2]
    a0, a1 = m3.params["const"], m3.params["D"]
    a_bar = (a0 + a1 * D[tr]).mean()
    w = ((a0 + a1 * D[te]) / a_bar).clip(0, 2) if a_bar > 0 else pd.Series(1.0, index=idx[te])
    hedge = sum(m2.params[k] * (X.loc[te, k] - mmean[k]) for k in MACRO)
    strategies = {"plain": y[te], "regime-scaled": w * y[te], "macro-hedged": y[te] - hedge}
    rows = []
    for k, r in strategies.items():
        p = perf(r, car)
        p["strategy"] = k
        rows.append(p)
    return pd.DataFrame(rows), w, pd.DataFrame(strategies)


# ---------------------------------------------------------------------------
# 4. Charts
# ---------------------------------------------------------------------------
def fig_regime_alpha(steps_all, path):
    labs = list(steps_all)
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.6 * len(labs)))
    yy = np.arange(len(labs))[::-1]
    for off, col, tcol, color, lab in [
        (0.12, "alpha_not_rising", None, C["s1"], "Rates not rising"),
        (-0.12, "alpha_rising", "t_alpha_rising", C["s2"], "Rates rising"),
    ]:
        est, se = [], []
        for k in labs:
            r = steps_all[k].set_index("step").loc[3]
            est.append(r[col])
            t = r["t_alpha"] if tcol is None else r[tcol]
            se.append(abs(r[col] / t))
        ax.errorbar(
            est,
            yy + off,
            xerr=1.96 * np.array(se),
            fmt="o",
            color=color,
            ms=5,
            elinewidth=1.2,
            label=lab,
        )
    ax.axvline(0, color=C["ink2"], lw=0.8)
    ax.set_yticks(yy, labs)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Alpha after Carhart and macro factors, % per month (95% CI)")
    ax.legend(loc="lower right")
    ax.set_title("Figure S1. Signal alpha by rate regime, 2014-2025", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_oos(strats, path):
    keys = list(strats)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    colors = {"plain": C["ink2"], "regime-scaled": C["s2"], "macro-hedged": C["s1"]}
    for ax, k in zip(axes, keys):
        df = strats[k]
        t = df.index.to_timestamp()
        for c in df.columns:
            ax.plot(t, (wealth_path(df[c])["wealth"] - 1) * 100, lw=1.4, color=colors[c], label=c)
        ax.axhline(0, color=C["axis"], lw=0.8)
        ax.set_title(k, loc="left", fontsize=9)
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Compounded return, %")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "Figure S2. Out of sample 2023-2025 (fitted on 2014-2022)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="r2000_data.zip or the unzipped folder")
    ap.add_argument("--out", default="results_signal_macro")
    ap.add_argument(
        "--drop-covid", action="store_true", help="drop Mar-2020..Jan-2021 from the regressions"
    )
    ap.add_argument(
        "--returns-from",
        default=None,
        help="folder with r2000_yz.py output: use its long-short returns "
        "(Section 5 series) instead of rebuilding them here",
    )
    a = ap.parse_args()
    tdir, cdir = os.path.join(a.out, "tables"), os.path.join(a.out, "charts")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    folder = resolve(a.data, a.out)

    if a.returns_from:
        ls, legs = load_section5_returns(a.returns_from)
    else:
        ls, legs = build_signal_returns(folder)
    o = ls.copy()
    o.index = o.index.astype(str)
    o.to_csv(os.path.join(tdir, "S0_signal_longshort_returns.csv"), index_label="month")
    legs.to_csv(os.path.join(tdir, "S0_leg_sizes.csv"), index=False)

    months = pd.period_range("2012-01", END, freq="M")
    car, X, R = load_factors(folder, months)
    car, X, D = car.loc[START:END], X.loc[START:END], R["RateRising"].loc[START:END]
    if a.drop_covid:
        ls.loc[(ls.index >= COVID[0]) & (ls.index <= COVID[1])] = np.nan

    # validation against the Russell 2000 doc (Carhart alpha, full period)
    val = []
    for k in ls.columns:
        m = mm.ols_hac(ls[k], car[CARHART])
        val.append(
            {
                "strategy": k,
                "mean_%": ls[k].mean(),
                "carhart_alpha_%": m.params["const"],
                "t": m.tvalues["const"],
            }
        )
    val = pd.DataFrame(val)
    val.to_csv(os.path.join(tdir, "S1_carhart_alpha_all_signals.csv"), index=False)

    targets = {
        "s08 EW": "s08_ew",
        "s08 VW": "s08_vw",
        "Composite EW": "composite_ew",
        "Composite VW": "composite_vw",
    }
    full_mask = (ls.index >= START) & (ls.index <= END)
    steps_all, oos_all, oos_strats, weights = {}, [], {}, {}
    for lab, col in targets.items():
        res, _, _ = fit_steps(ls[col], car, X, D, full_mask)
        res.insert(0, "strategy", lab)
        steps_all[lab] = res
        o_, w, s_ = out_of_sample(ls[col], car, X, D)
        o_.insert(0, "signal", lab)
        oos_all.append(o_)
        oos_strats[lab] = s_
        weights[lab] = w
    steps = pd.concat(steps_all.values(), ignore_index=True)
    steps.to_csv(os.path.join(tdir, "S2_model_steps_2014_2025.csv"), index=False)
    oos = pd.concat(oos_all, ignore_index=True)
    oos.to_csv(os.path.join(tdir, "S3_out_of_sample_2023_2025.csv"), index=False)
    pd.DataFrame(weights).rename(index=str).to_csv(
        os.path.join(tdir, "S3_regime_scaled_weights.csv"), index_label="month"
    )

    fig_regime_alpha(steps_all, os.path.join(cdir, "figS1_alpha_by_regime.png"))
    fig_oos(
        {k: oos_strats[k] for k in ["s08 EW", "Composite EW"]},
        os.path.join(cdir, "figS2_oos_2023_2025.png"),
    )

    # ---- summary
    v = val.set_index("strategy")
    L = [
        "# Signal alpha and the macro regime",
        "",
        f"Russell 2000 proxy, {START}..{END}; COVID dropped: {a.drop_covid}; "
        f"returns: {'r2000_yz.py (Section 5)' if a.returns_from else 'rebuilt here'}. "
        "Alphas in % per month, Newey-West t in brackets.",
        "",
        "## Check against the Russell 2000 doc (Carhart alpha)",
        "",
        "| Strategy | Ours | Doc |",
        "|---|---|---|",
        f"| s08 EW | {v.loc['s08_ew', 'carhart_alpha_%']:.2f} ({v.loc['s08_ew', 't']:.2f}) | 1.13 (3.16) |",
        f"| s08 VW | {v.loc['s08_vw', 'carhart_alpha_%']:.2f} ({v.loc['s08_vw', 't']:.2f}) | 0.99 (2.69) |",
        f"| Composite EW | {v.loc['composite_ew', 'carhart_alpha_%']:.2f} ({v.loc['composite_ew', 't']:.2f}) | 0.23 (2.04) |",
        f"| Composite VW | {v.loc['composite_vw', 'carhart_alpha_%']:.2f} ({v.loc['composite_vw', 't']:.2f}) | 0.04 (0.27) |",
        "",
        "## Steps 1-4, 2014-2025",
        "",
    ]
    for lab, res in steps_all.items():
        r = res.set_index("step")
        L += [
            f"### {lab}",
            "",
            "| Step | Alpha | Adj. R² | Notes |",
            "|---|---|---|---|",
            f"| 1 Carhart | {r.loc[1, 'alpha']:.2f} ({r.loc[1, 't_alpha']:.2f}) | {r.loc[1, 'adj_R2']:.3f} | |",
            f"| 2 + macro | {r.loc[2, 'alpha']:.2f} ({r.loc[2, 't_alpha']:.2f}) | {r.loc[2, 'adj_R2']:.3f} | "
            + ", ".join(f"{k} {r.loc[2, 'c_' + k]:.2f} ({r.loc[2, 't_' + k]:.2f})" for k in MACRO)
            + f"; macro jointly p = {r.loc[2, 'wald_p_macro']:.3f} |",
            f"| 3 + regime | not rising {r.loc[3, 'alpha_not_rising']:.2f} ({r.loc[3, 't_alpha']:.2f}); "
            f"rising {r.loc[3, 'alpha_rising']:.2f} ({r.loc[3, 't_alpha_rising']:.2f}) | {r.loc[3, 'adj_R2']:.3f} | "
            f"difference {r.loc[3, 'alpha_diff']:.2f} (t {r.loc[3, 't_alpha_diff']:.2f}) |",
            f"| 4 + regime x macro | {r.loc[4, 'alpha']:.2f} ({r.loc[4, 't_alpha']:.2f}) | {r.loc[4, 'adj_R2']:.3f} | "
            f"exposures shift jointly p = {r.loc[4, 'wald_p_exposure_shift']:.3f}: "
            + ", ".join(
                f"{k} {r.loc[4, 'shift_' + k]:.2f} ({r.loc[4, 't_shift_' + k]:.2f})"
                for k in REGIME_INTER
            )
            + " |",
            "",
        ]
    L += [
        "## Out of sample 2023-2025 (fitted on 2014-2022, 36 months)",
        "",
        "| Signal | Strategy | Mean %/m | Sharpe | Carhart α (t) | Info ratio | Max drawdown % |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in oos.iterrows():
        L.append(
            f"| {r.signal} | {r.strategy} | {r['mean_%']:.2f} | {r.sharpe_ann:.2f} | "
            f"{r['carhart_alpha_%']:.2f} ({r.t_alpha:.2f}) | {r.info_ratio_ann:.2f} | "
            f"{r['max_drawdown_%']:.1f} |"
        )
    L += [
        "",
        "Regime-scaled position: training alpha in the current regime divided by the "
        "average training alpha, bounded [0, 2]. Macro-hedged is a notional hedge.",
        f"Test months in the rising-rate regime: {int(D.loc[TEST_START:].sum())} of "
        f"{len(D.loc[TEST_START:])}.",
    ]
    with open(os.path.join(a.out, "summary_signal_macro.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
