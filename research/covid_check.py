"""
covid_check.py  -  QF600 macro-factor study: COVID-exclusion check for the
                   regime extension
==========================================================================
Re-runs the regime results with the COVID months (Mar-2020 .. Jan-2021, the
COVID window set in macro_model.py) removed from the TRAINING sample, and
compares every key number with the full-sample version. The test period
(2024-01 onwards) is unchanged.

What is re-estimated without the COVID months:
  1. Markov-switching Model A for the market. The Hamilton filter skips the
     COVID months: it still moves the state probabilities forward through
     them (the regime chain stays continuous) but those returns do not enter
     the likelihood or update the probabilities.
  2. Model B + the real-time high-volatility probability (the main thing to
     check). Two versions:
        a) probability from the full-sample Markov model, COVID months
           dropped from the Model B regression only;
        b) probability from the COVID-excluded Markov model (fully clean).
  3. Observed-regime interaction models (rising rates, ZLB, high VIX, wide
     credit, Markov state), Model A and Model B, all 23 portfolios. The
     constant-beta comparison model is also re-estimated without COVID.

Usage (put this file next to macro_model.py):
    python covid_check.py project_data.zip --out results_covid
    python covid_check.py project_data --out results_covid --ms-starts 40

Requires: pandas, numpy, scipy, statsmodels, matplotlib (same as macro_model.py).
Runtime ~2-3 minutes (two Markov estimations).
"""

import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

if __package__:
    from . import macro_model as mm
    from .macro_model import (
        C,
        COVID,
        FACTORS,
        MS_SWITCHING,
        REGIME_LABELS,
        TEST_START,
        TRAIN_END,
        TRAIN_START,
        plt,
    )
else:
    import macro_model as mm
    from macro_model import (
        C,
        COVID,
        FACTORS,
        MS_SWITCHING,
        REGIME_LABELS,
        TEST_START,
        TRAIN_END,
        TRAIN_START,
        plt,
    )


FULL, EXCL = "Full training", "Excl. COVID"


# ---------------------------------------------------------------------------
# Data (same steps as macro_model.main)
# ---------------------------------------------------------------------------
def load_all(data, out):
    folder = mm.resolve_input(data, out)
    crsp = mm.load_crsp(folder)
    ret_raw, _ = mm.build_portfolios(crsp)
    months = pd.period_range(ret_raw.index.min(), ret_raw.index.max(), freq="M")
    X, levels, tb_m, _ = mm.build_factors(folder, months)
    rf, _ = mm.risk_free(folder, tb_m, months)
    ret = ret_raw.reindex(months).sub(rf, axis=0)
    last = ret.dropna(how="all").index.max()
    ret, X, levels = ret.loc[:last], X.loc[:last], levels.loc[:last]
    rate_lvl, _ = mm.regime_rate_level(folder, tb_m)
    R = mm.build_regimes(levels, rate_lvl, ret.index)
    return ret, X, R


def covid_mask(idx):
    return (idx >= COVID[0]) & (idx <= COVID[1])


# ---------------------------------------------------------------------------
# Markov model with skipped months
# ---------------------------------------------------------------------------
_ORIG_FILTER = mm.hamilton_filter


def make_skipping_filter(skip):
    """skip: boolean array aligned with the sample starting at TRAIN_START.
    The training and the full (train+test) arrays both start there, so the
    first len(y) entries always line up."""

    def filt(y, mu, sig, p):
        n = len(y)
        s = skip[:n]
        P = np.array([[p[0], 1 - p[0]], [1 - p[1], p[1]]])
        pi1 = (1 - p[0]) / (2 - p[0] - p[1])
        xi = np.array([1 - pi1, pi1])
        dens = norm.pdf(y[:, None], mu, sig[None, :])
        pred, fil, ll = np.empty((n, 2)), np.empty((n, 2)), np.zeros(n)
        for t in range(n):
            pred[t] = xi
            if s[t]:  # skipped month: predict only
                fil[t] = xi
            else:
                j = xi * dens[t]
                lt = j.sum()
                if lt <= 0 or not np.isfinite(lt):
                    ll[t], fil[t] = -1e10, xi
                else:
                    ll[t], fil[t] = np.log(lt), j / lt
            xi = fil[t] @ P
        return pred, fil, ll, P

    return filt


def markov(ret, X, n_starts, skip_covid):
    """Fit the market Markov Model A; return params table, fit row,
    probabilities (full sample, real time) and the constant-beta comparison."""
    ns_names = [f for f in FACTORS if f not in MS_SWITCHING]
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    full = idx >= TRAIN_START
    d = pd.concat([ret["Market"].rename("y"), X], axis=1)
    dtr, dfull = d[tr], d[full]
    skip = covid_mask(dfull.index) if skip_covid else np.zeros(len(dfull), bool)
    skip = np.asarray(skip)
    mm.hamilton_filter = make_skipping_filter(skip)
    try:
        res = mm.fit_markov(
            dtr["y"].to_numpy(),
            dtr[MS_SWITCHING].to_numpy(),
            dtr[ns_names].to_numpy(),
            MS_SWITCHING,
            ns_names,
            n_starts=n_starts,
        )
        th = res["theta"]
        mu_tr, sig, p = mm.ms_means(th, dtr[MS_SWITCHING].to_numpy(), dtr[ns_names].to_numpy())
        pred_tr, filt_tr, _, P = mm.hamilton_filter(dtr["y"].to_numpy(), mu_tr, sig, p)
        smooth_tr = mm.kim_smoother(pred_tr, filt_tr, P)
        mu, _, _ = mm.ms_means(th, dfull[MS_SWITCHING].to_numpy(), dfull[ns_names].to_numpy())
        yv = dfull["y"].to_numpy()
        pred, _, _, _ = mm.hamilton_filter(yv, mu, sig, p)
    finally:
        mm.hamilton_filter = _ORIG_FILTER

    n_used = int((~skip[: len(dtr)]).sum())
    k = res["k"]
    llf = res["llf"]
    yhat = (pred * mu).sum(axis=1)
    dens = (pred * norm.pdf(yv[:, None], mu, sig[None, :])).sum(axis=1)

    # constant-beta OLS on the same training months
    use = ~skip[: len(dtr)]
    ols = sm.OLS(dtr["y"][use], sm.add_constant(dtr[FACTORS][use])).fit()
    s2 = float((ols.resid**2).mean())
    ll_ols = -0.5 * n_used * (np.log(2 * np.pi * s2) + 1)
    k_ols = len(FACTORS) + 2
    yhat_ols = ols.predict(sm.add_constant(dfull[FACTORS], has_constant="add")).to_numpy()

    te = np.asarray(dfull.index >= TEST_START)
    y_te = pd.Series(yv[te], index=dfull.index[te])
    bench = pd.Series(dtr["y"][use].mean(), index=y_te.index)
    f_ms = pd.Series(yhat[te], index=y_te.index)
    f_ols = pd.Series(yhat_ols[te], index=y_te.index)
    s_ms, s_ols = mm.oos_stats(y_te, f_ms, bench), mm.oos_stats(y_te, f_ols, bench)
    cw_t, cw_p = mm.clark_west(y_te, f_ols, f_ms)
    pp = dict(zip(res["names"], res["params"]))

    params = pd.DataFrame({"param": res["names"], "estimate": res["params"], "se": res["se"]})
    params["t_stat"] = params["estimate"] / params["se"]
    cov = res["cov"]
    rows = []
    for nm in ["const"] + MS_SWITCHING:
        i0, i1 = res["names"].index(f"{nm}_s0"), res["names"].index(f"{nm}_s1")
        dlt = res["params"][i1] - res["params"][i0]
        se = np.sqrt(cov[i0, i0] + cov[i1, i1] - 2 * cov[i0, i1]) if cov is not None else np.nan
        rows.append(
            {"param": f"{nm}: state1 - state0", "estimate": dlt, "se": se, "t_stat": dlt / se}
        )
    params = pd.concat([params, pd.DataFrame(rows)], ignore_index=True)

    fit = {
        "n_train_used": n_used,
        "k_MS": k,
        "loglik_MS": llf,
        "AIC_MS": -2 * llf + 2 * k,
        "BIC_MS": -2 * llf + k * np.log(n_used),
        "loglik_OLS": ll_ols,
        "AIC_OLS": -2 * ll_ols + 2 * k_ols,
        "BIC_OLS": -2 * ll_ols + k_ols * np.log(n_used),
        "R2_OOS_vs_mean_MS_%": s_ms["R2_OOS_%"],
        "R2_OOS_vs_mean_OLS_%": s_ols["R2_OOS_%"],
        "R2_OOS_MS_vs_constant_beta_%": 100
        * (1 - ((y_te - f_ms) ** 2).sum() / ((y_te - f_ols) ** 2).sum()),
        "CW_p_MS_vs_constant_beta": cw_p,
        "log_score_test_MS": float(np.log(dens[te]).mean()),
        "log_score_test_OLS": float(norm.logpdf(y_te, f_ols, np.sqrt(s2)).mean()),
        "duration_state0": 1 / (1 - pp["p00"]),
        "duration_state1": 1 / (1 - pp["p11"]),
        "test_months_state1": int((pred[te, 1] > 0.5).sum()),
        "starts_at_best": res["n_starts_at_best"],
        "estimate_on_bound": int(res["on_bound"]),
    }
    probs = pd.DataFrame({"pred_prob_highvol": pred[:, 1]}, index=dfull.index)
    probs["smooth_prob_highvol"] = pd.Series(smooth_tr[:, 1], index=dtr.index)
    if skip_covid:
        probs.loc[covid_mask(probs.index), "smooth_prob_highvol"] = np.nan
    return params, fit, probs


# ---------------------------------------------------------------------------
# Model B + regime probability, with optional COVID exclusion
# ---------------------------------------------------------------------------
def modelB_prob(ret, X, prob, version):
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    te = idx >= TEST_START
    Xm = X.shift(1)
    Z = Xm.assign(MS_prob=prob)
    rows = []
    for p in ret.columns:
        y = ret[p]
        m = mm.ols_hac(y[tr], Z[tr])
        m0 = mm.ols_hac(y[tr], Xm[tr])
        y_te = y[te]
        f1 = pd.Series(m.predict(sm.add_constant(Z[te], has_constant="add")), index=y_te.index)
        f0 = pd.Series(m0.predict(sm.add_constant(Xm[te], has_constant="add")), index=y_te.index)
        bench = pd.Series(y[tr].mean(), index=y_te.index)
        ok = y_te.notna() & f1.notna() & f0.notna()
        sse1 = ((y_te[ok] - f1[ok]) ** 2).sum()
        sse0 = ((y_te[ok] - f0[ok]) ** 2).sum()
        sseb = ((y_te[ok] - bench[ok]) ** 2).sum()
        cw_t, cw_p = mm.clark_west(y_te[ok], f0[ok], f1[ok])
        cwm_t, cwm_p = mm.clark_west(y_te[ok], bench[ok], f1[ok])
        _, cw0_p = mm.clark_west(y_te[ok], bench[ok], f0[ok])
        rows.append(
            {
                "version": version,
                "portfolio": p,
                "n_train": int(m.nobs),
                "coef_MS_prob": m.params["MS_prob"],
                "t_MS_prob": m.tvalues["MS_prob"],
                "p_MS_prob": m.pvalues["MS_prob"],
                "adj_R2": m.rsquared_adj,
                "adj_R2_ModelB": m0.rsquared_adj,
                "R2_OOS_vs_ModelB_%": 100 * (1 - sse1 / sse0),
                "CW_p_vs_ModelB": cw_p,
                "R2_OOS_vs_mean_%": 100 * (1 - sse1 / sseb),
                "CW_p_vs_mean": cwm_p,
                "R2_OOS_ModelB_vs_mean_%": 100 * (1 - sse0 / sseb),
                "CW_p_ModelB_vs_mean": cw0_p,
            }
        )
    return pd.DataFrame(rows)


def modelB_drop_one(ret, X, label):
    """Plain Model B, market: out-of-sample R² vs the training mean when each
    factor is left out in turn (shows which factor carries the forecast)."""
    idx = ret.index
    tr = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    te = idx >= TEST_START
    y = ret["Market"]
    y_te = y[te]
    bench = pd.Series(y[tr].mean(), index=y_te.index)
    sseb = ((y_te - bench) ** 2).sum()
    rows = []
    for drop in [None] + FACTORS:
        cols = [f for f in FACTORS if f != drop]
        Xm = X[cols].shift(1)
        m = mm.ols_hac(y[tr], Xm[tr])
        f = pd.Series(m.predict(sm.add_constant(Xm[te], has_constant="add")), index=y_te.index)
        rows.append(
            {
                "sample": label,
                "factor_dropped": drop or "(none)",
                "R2_OOS_vs_mean_%": 100 * (1 - ((y_te - f) ** 2).sum() / sseb),
            }
        )
    return pd.DataFrame(rows)


def regime_block(ret, X, R, label):
    _, _, fc, _ = mm.run_model(ret, X, "contemp")
    _, _, fp, _ = mm.run_model(ret, X, "predict")
    b, f, c = mm.run_regime_models(ret, X, R, {"contemp": fc, "predict": fp})
    for df in (b, f, c):
        df.insert(0, "sample", label)
    return b, f, c


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def fig_probs(pf, pe, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t = pf.index.to_timestamp()
    ax.plot(t, pf["pred_prob_highvol"], color=C["s1"], lw=1.2, label=f"{FULL} model")
    ax.plot(
        t, pe["pred_prob_highvol"].reindex(pf.index), color=C["s2"], lw=1.2, label=f"{EXCL} model"
    )
    ax.axvspan(
        COVID[0].to_timestamp(),
        COVID[1].to_timestamp(),
        color=C["s3"],
        alpha=0.15,
        lw=0,
        label="Excluded window",
    )
    ax.axvspan(TEST_START.to_timestamp(), t.max(), color=C["grid"], alpha=0.5, lw=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(state 1 | data to t-1)")
    ax.legend(loc="upper left", ncol=3)
    ax.set_title(
        "Figure C1. Real-time probability of state 1: full vs COVID-excluded model", loc="left"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_modelB(mb, path):
    piv = mb.pivot(index="portfolio", columns="version", values="t_MS_prob")
    order = list(dict.fromkeys(mb["portfolio"]))[::-1]
    piv = piv.loc[order]
    versions = list(dict.fromkeys(mb["version"]))
    colors = [C["s1"], C["s2"], C["s3"]]
    yy = np.arange(len(order))
    h = 0.8 / len(versions)
    fig, ax = plt.subplots(figsize=(7.5, 0.8 + 0.32 * len(order)))
    for i, (v, col) in enumerate(zip(versions, colors)):
        ax.barh(
            yy + (len(versions) / 2 - i - 0.5) * h,
            piv[v],
            height=h,
            color=col,
            label=v,
            edgecolor=C["surface"],
            linewidth=0.6,
        )
    lo = min(0.0, float(np.nanmin(piv.values))) - 0.3
    for x in (-1.96, 1.96):
        if x > lo:
            ax.axvline(x, color=C["ink2"], lw=0.8, ls="--")
    ax.axvline(0, color=C["ink2"], lw=0.9)
    ax.set_xlim(lo, None)
    ax.set_yticks(yy, order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Newey-West t-stat on the regime probability in Model B (dashed = 1.96)")
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper left", ncol=1, fontsize=7, bbox_to_anchor=(0.01, 0.965))
    fig.suptitle(
        "Figure C2. Does the regime probability predict next-month returns?",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="project_data.zip or the unzipped folder")
    ap.add_argument("--out", default="results_covid")
    ap.add_argument("--ms-starts", type=int, default=mm.MS_STARTS)
    a = ap.parse_args()
    out = a.out
    tdir, cdir = os.path.join(out, "tables"), os.path.join(out, "charts")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)

    ret, X, R = load_all(a.data, out)
    cov = covid_mask(ret.index)
    ret_nc = ret.copy()
    ret_nc.loc[cov] = np.nan  # drops COVID months from every training regression
    n_cov = int((cov & (ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)).sum())
    print(f"COVID window {COVID[0]}..{COVID[1]}: {n_cov} training months excluded")

    # ---- Markov models
    print("Markov model, full training sample...")
    par_f, fit_f, pr_f = markov(ret, X, a.ms_starts, skip_covid=False)
    print("Markov model, COVID months skipped...")
    par_e, fit_e, pr_e = markov(ret, X, a.ms_starts, skip_covid=True)
    par = par_f.rename(columns=lambda c: c if c == "param" else f"{c}_full").merge(
        par_e.rename(columns=lambda c: c if c == "param" else f"{c}_exclCOVID"), on="param"
    )
    par.to_csv(os.path.join(tdir, "C2_markov_params_full_vs_excl.csv"), index=False)
    fits = pd.DataFrame([fit_f, fit_e], index=[FULL, EXCL]).T
    fits.to_csv(os.path.join(tdir, "C3_markov_fit_full_vs_excl.csv"), index_label="metric")
    probs = pd.concat([pr_f.add_suffix("_full"), pr_e.add_suffix("_exclCOVID")], axis=1)
    pout = probs.copy()
    pout.index = pout.index.astype(str)
    pout.to_csv(os.path.join(tdir, "C6_markov_probabilities_full_vs_excl.csv"), index_label="month")

    prob_f = pr_f["pred_prob_highvol"].reindex(ret.index)
    prob_e = pr_e["pred_prob_highvol"].reindex(ret.index)

    # ---- Model B + regime probability (the key check)
    v1 = "Full sample"
    v2 = "Excl. COVID (full-sample prob.)"
    v3 = "Excl. COVID (COVID-excluded prob.)"
    mb = pd.concat(
        [
            modelB_prob(ret, X, prob_f, v1),
            modelB_prob(ret_nc, X, prob_f, v2),
            modelB_prob(ret_nc, X, prob_e, v3),
        ],
        ignore_index=True,
    )
    mb.to_csv(os.path.join(tdir, "C1_modelB_regime_prob_full_vs_excl.csv"), index=False)
    d1 = pd.concat([modelB_drop_one(ret, X, FULL), modelB_drop_one(ret_nc, X, EXCL)])
    d1 = d1.pivot(index="factor_dropped", columns="sample", values="R2_OOS_vs_mean_%")
    d1 = d1.loc[["(none)"] + FACTORS, [FULL, EXCL]]
    d1.to_csv(os.path.join(tdir, "C7_modelB_market_drop_one_factor.csv"))
    pB = mm.ols_hac(
        ret_nc["Market"][(ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)],
        X.shift(1)[(ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)],
    )
    pB_full = mm.ols_hac(
        ret["Market"][(ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)],
        X.shift(1)[(ret.index >= TRAIN_START) & (ret.index <= TRAIN_END)],
    )
    coefB = pd.DataFrame(
        {
            "coef_full": pB_full.params,
            "t_full": pB_full.tvalues,
            "coef_exclCOVID": pB.params,
            "t_exclCOVID": pB.tvalues,
        }
    )
    coefB.to_csv(
        os.path.join(tdir, "C8_modelB_market_coefficients_full_vs_excl.csv"), index_label="term"
    )

    # ---- observed regimes (+ Markov state as a regime)
    print("Regime-interaction models, full and COVID-excluded...")
    Rf = R.assign(MS_HighVol=prob_f)
    Re = R.assign(MS_HighVol=prob_e)
    bf, ff, cf = regime_block(ret, X, Rf, FULL)
    be, fe, ce = regime_block(ret_nc, X, Re, EXCL)
    betas = pd.concat([bf, be], ignore_index=True)
    rfit = pd.concat([ff, fe], ignore_index=True)
    betas.to_csv(os.path.join(tdir, "C5_regime_betas_full_vs_excl.csv"), index=False)
    rfit.to_csv(os.path.join(tdir, "C4_regime_fit_full_vs_excl.csv"), index=False)

    # ---- charts
    fig_probs(pr_f, pr_e, os.path.join(cdir, "figC1_markov_probs_full_vs_excl.png"))
    fig_modelB(mb, os.path.join(cdir, "figC2_modelB_regime_prob_tstats.png"))

    # ---- summary
    L = [
        "# COVID-exclusion check for the regime extension",
        "",
        f"Training months {COVID[0]}..{COVID[1]} ({n_cov} months) removed; "
        f"test period {TEST_START} onwards unchanged.",
        "",
    ]

    # 1. Model B
    L += [
        "## 1. Model B + real-time regime probability",
        "",
        "| Version | Market coef (t) | Portfolios p < 0.05 | Market R²_OOS: plain Model B "
        "vs mean | Market R²_OOS: + prob. vs mean | Market gain vs Model B | "
        "Portfolios beating mean: plain / + prob. | Portfolios where prob. beats Model B "
        "(CW p < 0.05) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in [v1, v2, v3]:
        s = mb[mb.version == v]
        mk = s.set_index("portfolio").loc["Market"]
        L.append(
            f"| {v} | {mk.coef_MS_prob:.2f} ({mk.t_MS_prob:.2f}) | "
            f"{int((s.p_MS_prob < 0.05).sum())} of {len(s)} | "
            f"{mk['R2_OOS_ModelB_vs_mean_%']:.1f}% | {mk['R2_OOS_vs_mean_%']:.1f}% | "
            f"{mk['R2_OOS_vs_ModelB_%']:.1f}% | "
            f"{int((s['R2_OOS_ModelB_vs_mean_%'] > 0).sum())} / "
            f"{int((s['R2_OOS_vs_mean_%'] > 0).sum())} | "
            f"{int((s.CW_p_vs_ModelB < 0.05).sum())} |"
        )
    L += [
        "",
        "Plain Model B (no regime probability), market:",
        "",
        f"| Term | Coef (t), {FULL} | Coef (t), {EXCL} |",
        "|---|---|---|",
    ]
    for term, r in coefB.iterrows():
        L.append(
            f"| {term} | {r.coef_full:.3f} ({r.t_full:.2f}) | "
            f"{r.coef_exclCOVID:.3f} ({r.t_exclCOVID:.2f}) |"
        )
    for v in [v1, v2]:
        s = mb[mb.version == v]
        L.append("")
        L.append(
            f"- {v}: plain Model B beats the mean (Clark-West p < 0.05) in "
            f"{int((s.CW_p_ModelB_vs_mean < 0.05).sum())} of {len(s)} portfolios; "
            f"market CW p = {s.set_index('portfolio').loc['Market', 'CW_p_ModelB_vs_mean']:.3f}"
        )
    L += [
        "",
        "Market R²_OOS vs mean (%) when one factor is dropped from plain Model B:",
        "",
        f"| Factor dropped | {FULL} | {EXCL} |",
        "|---|---|---|",
    ]
    for fct, r in d1.iterrows():
        L.append(f"| {fct} | {r[FULL]:.1f} | {r[EXCL]:.1f} |")
    L += [""]

    # 2. Markov parameters
    pm = par.set_index("param")

    def two(n):
        return (
            f"{pm.loc[n, 'estimate_full']:.3f} ({pm.loc[n, 'se_full']:.3f}) | "
            f"{pm.loc[n, 'estimate_exclCOVID']:.3f} ({pm.loc[n, 'se_exclCOVID']:.3f})"
        )

    L += [
        "## 2. Markov-switching Model A (market)",
        "",
        f"| Parameter | {FULL} | {EXCL} |",
        "|---|---|---|",
    ]
    for n in par["param"]:
        L.append(f"| {n} | {two(n)} |")
    L += ["", f"| Metric | {FULL} | {EXCL} |", "|---|---|---|"]
    for mname, fmt in [
        ("n_train_used", "{:.0f}"),
        ("BIC_MS", "{:.1f}"),
        ("BIC_OLS", "{:.1f}"),
        ("AIC_MS", "{:.1f}"),
        ("AIC_OLS", "{:.1f}"),
        ("R2_OOS_vs_mean_MS_%", "{:.1f}"),
        ("R2_OOS_vs_mean_OLS_%", "{:.1f}"),
        ("R2_OOS_MS_vs_constant_beta_%", "{:.1f}"),
        ("CW_p_MS_vs_constant_beta", "{:.3f}"),
        ("log_score_test_MS", "{:.3f}"),
        ("log_score_test_OLS", "{:.3f}"),
        ("duration_state0", "{:.1f}"),
        ("duration_state1", "{:.1f}"),
        ("test_months_state1", "{:.0f}"),
        ("starts_at_best", "{:.0f}"),
    ]:
        L.append(
            f"| {mname} | {fmt.format(fits.loc[mname, FULL])} | "
            f"{fmt.format(fits.loc[mname, EXCL])} |"
        )
    corr = (
        probs[["pred_prob_highvol_full", "pred_prob_highvol_exclCOVID"]].dropna().corr().iloc[0, 1]
    )
    L += ["", f"Correlation of the two real-time probability series: {corr:.3f}", ""]

    # 3. Observed regimes
    L += [
        "## 3. Regime-interaction models",
        "",
        "Market, Wald p-value that dRate/dVIX/dCredit betas are equal across regimes:",
        "",
        f"| Model | Regime | {FULL} | {EXCL} | Market R²_OOS vs const. beta, full | excl. |",
        "|---|---|---|---|---|---|",
    ]
    mf = rfit[rfit.portfolio == "Market"].set_index(["sample", "model", "regime"])
    for kind in ["contemp", "predict"]:
        for reg in Rf.columns:
            a_, b_ = mf.loc[(FULL, kind, reg)], mf.loc[(EXCL, kind, reg)]
            L.append(
                f"| {'A' if kind == 'contemp' else 'B'} | {REGIME_LABELS[reg]} | "
                f"{a_.wald_p_betas:.3f} | {b_.wald_p_betas:.3f} | "
                f"{a_['R2_OOS_vs_constant_beta_%']:.1f} | "
                f"{b_['R2_OOS_vs_constant_beta_%']:.1f} |"
            )
    L += [
        "",
        "Portfolios (of 23) with Wald p < 0.05:",
        "",
        f"| Model | Regime | {FULL} | {EXCL} |",
        "|---|---|---|---|",
    ]
    cnt = (
        rfit.groupby(["model", "regime", "sample"])["wald_p_betas"]
        .apply(lambda s: int((s < 0.05).sum()))
        .unstack()
    )
    for kind in ["contemp", "predict"]:
        for reg in Rf.columns:
            L.append(
                f"| {'A' if kind == 'contemp' else 'B'} | {reg} | "
                f"{cnt.loc[(kind, reg), FULL]} | {cnt.loc[(kind, reg), EXCL]} |"
            )
    bm = betas[
        (betas.portfolio == "Market")
        & (betas.model == "contemp")
        & betas.factor.isin(mm.REGIME_FACTORS)
    ].set_index(["sample", "regime", "factor"])
    L += [
        "",
        "Market betas, Model A (regime 0 / regime 1):",
        "",
        f"| Regime | Factor | {FULL} | {EXCL} |",
        "|---|---|---|---|",
    ]
    for reg in Rf.columns:
        for f in mm.REGIME_FACTORS:
            a_, b_ = bm.loc[(FULL, reg, f)], bm.loc[(EXCL, reg, f)]
            L.append(
                f"| {reg} | {f} | {a_.beta_regime0:.3f} / {a_.beta_regime1:.3f} | "
                f"{b_.beta_regime0:.3f} / {b_.beta_regime1:.3f} |"
            )
    rc = ce.set_index("regime")
    L += [
        "",
        "Training months in regime 1 after exclusion: "
        + ", ".join(f"{r} {rc.loc[r, 'train_months_regime1']:.0f}" for r in rc.index)
        + " (counts still include the excluded months; regressions drop them).",
    ]

    with open(os.path.join(out, "summary_covid.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nAll outputs in ./{out}/")


if __name__ == "__main__":
    main()
