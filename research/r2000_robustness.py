"""
r2000_robustness.py  -  extra checks on the Russell 2000 results (report Sections 5.3-5.5)
-----------------------------------------------------------------------------------------
Runs after r2000_yz.py and reuses its rules (panel, legs, port_returns, nw).

  1. DPACT/PPENT under FF5 + momentum (read from signals_r2000.csv).
  2. Industry-neutral DPACT/PPENT: the same decile rule (TIES=MEAN, each leg
     >= 5% of stocks) applied within each Fama-French 12 industry every June;
     long the within-industry top decile, short the within-industry bottom
     decile, reducing differences in industry weights. Industries with fewer
     than 20 stocks in a year are skipped. Also reports which industries fill
     the short leg of the ordinary (pooled) sort.
  3. Post-sample vs post-publication. Yan & Zheng's sample ends in December
     2013 and the paper was published in 2017, so 2014-2016 is out of sample
     but before publication, and 2017-2025 is after publication. Carhart
     alphas for the composite and DPACT/PPENT in each window.
  4. Leg sizes: average number of stocks per leg for each signal; zero ties
     make some legs much larger than a decile.

Usage:
    python r2000_robustness.py r2000_data.zip --results r2000_results --out r2000_robustness
"""

import argparse
import os

import numpy as np
import pandas as pd

import r2000_yz as yz

FF12 = [  # Ken French Siccodes12
    (
        1,
        "NoDur",
        [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
    ),
    (
        2,
        "Durbl",
        [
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
    ),
    (
        3,
        "Manuf",
        [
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
    ),
    (4, "Enrgy", [(1200, 1399), (2900, 2999)]),
    (5, "Chems", [(2800, 2829), (2840, 2899)]),
    (6, "BusEq", [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)]),
    (7, "Telcm", [(4800, 4899)]),
    (8, "Utils", [(4900, 4949)]),
    (9, "Shops", [(5000, 5999), (7200, 7299), (7600, 7699)]),
    (10, "Hlth", [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)]),
    (11, "Money", [(6000, 6999)]),
]
MIN_IND = 20
POST_PUB = pd.Period("2017-01", "M")


def ff12(sic):
    out = pd.Series("Other", index=sic.index)
    for _, name, ranges in FF12:
        for lo, hi in ranges:
            out[sic.between(lo, hi)] = name
    return out


def detail(sic):
    """Finer labels for the short-leg breakdown."""
    lab = pd.Series("Other", index=sic.index)
    lab[sic.between(2830, 2839) | sic.eq(8731)] = "Pharma and biotech (SIC 283x, 8731)"
    lab[sic.between(1300, 1399) | sic.between(2900, 2999)] = "Oil and gas (SIC 13xx, 29xx)"
    lab[sic.between(4900, 4949)] = "Utilities (SIC 4900-4949)"
    return lab


def industry_neutral_legs(p, signal):
    out = []
    for ind, g in p.groupby("ind"):
        if ind == "Money":
            continue
        g = g[["permno", "t", signal]].dropna()
        for t, gt in g.groupby("t"):
            if len(gt) < MIN_IND:
                continue
            lab = _legs_one(gt, signal)
            out.append(lab.assign(t=t))
    return pd.concat(out)


def _legs_one(g, signal):
    """r2000_yz.legs for a single year without its 50-stock minimum."""
    r = g[signal].rank(method="average")
    dec = np.floor(r * 10 / (len(g) + 1)).astype(int) + 1
    cnt = dec.value_counts().sort_index()
    need = yz.MIN_LEG * len(g)
    low = cnt.index[np.argmax(cnt.cumsum().values >= need)]
    high = cnt.index[::-1][np.argmax(cnt[::-1].cumsum().values >= need)]
    d = dec.clip(2, 9)
    d[dec <= low] = 1
    d[dec >= high] = 10
    return pd.DataFrame({"permno": g["permno"].values, "dec": d.values})


def alpha_row(label, y, F):
    r = {"strategy": label, "months": int(y.notna().sum())}
    for m in ["c4", "ff5m"]:
        r[f"{m}_alpha"], r[f"{m}_t"] = yz.nw(y, F[yz.MODELS[m]])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--results", default="r2000_results", help="output folder of r2000_yz.py")
    ap.add_argument("--out", default="r2000_robustness")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    folder = yz.resolve(a.data, a.out)

    crsp = yz.load_crsp(folder)
    sig = pd.read_csv(
        os.path.join(folder, "signals_annual.csv"), dtype={"gvkey": str}, parse_dates=["datadate"]
    )
    F = yz.load_factors(folder)
    p = yz.panel(crsp, sig, "r2000")
    sic = p["siccd"].fillna(pd.to_numeric(p["sich"], errors="coerce"))
    p = p.assign(sic=sic, ind=ff12(sic))

    # 1 + 2: DPACT/PPENT pooled vs industry-neutral -------------------------------
    pooled = yz.legs(p, "s08")
    ew, _ = yz.port_returns(crsp, pooled)
    ls_pooled = (ew[10] - ew[1]).reindex(F.index)
    neutral = industry_neutral_legs(p, "s08")
    ewn, _ = yz.port_returns(crsp, neutral)
    ls_neutral = (ewn[10] - ewn[1]).reindex(F.index)
    rows = [
        alpha_row("DPACT/PPENT, pooled sort (Section 5)", ls_pooled, F),
        alpha_row("DPACT/PPENT, industry-neutral (FF12)", ls_neutral, F),
    ]
    nl = neutral[neutral["dec"].isin([1, 10])].groupby(["t", "dec"]).size()
    rows[1]["avg_leg"] = float(nl.mean())
    rows[0]["avg_leg"] = float(
        pooled[pooled["dec"].isin([1, 10])].groupby(["t", "dec"]).size().mean()
    )
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "1_dpact_industry_neutral.csv"), index=False)

    short = pooled[pooled["dec"] == 1].merge(p[["permno", "t", "sic", "ind"]], on=["permno", "t"])
    long_ = pooled[pooled["dec"] == 10].merge(p[["permno", "t", "sic", "ind"]], on=["permno", "t"])
    comp = pd.DataFrame(
        {
            "short_leg_share": short["ind"].value_counts(normalize=True),
            "long_leg_share": long_["ind"].value_counts(normalize=True),
        }
    ).fillna(0)
    comp.index.name = "ff12_industry"
    comp.sort_values("short_leg_share", ascending=False).to_csv(
        os.path.join(a.out, "2_dpact_leg_industries_ff12.csv")
    )
    det = pd.DataFrame(
        {
            "short_leg_share": detail(short["sic"]).value_counts(normalize=True),
            "long_leg_share": detail(long_["sic"]).value_counts(normalize=True),
        }
    ).fillna(0)
    det.index.name = "group"
    det.to_csv(os.path.join(a.out, "2b_dpact_leg_industries_detail.csv"))

    # 3: post-sample (2014-2016) vs post-publication (2017-2025) -----------------
    comp_ew = pd.read_csv(os.path.join(a.results, "composite_ew_r2000.csv"), index_col=0)
    comp_ew.index = pd.PeriodIndex(comp_ew.index, freq="M")
    lse = pd.read_csv(os.path.join(a.results, "longshort_ew_r2000.csv"), index_col=0)
    lse.index = pd.PeriodIndex(lse.index, freq="M")
    series = {"Composite EW (Russell 2000 proxy)": comp_ew["ret"], "DPACT/PPENT EW": lse["s08"]}
    rows = []
    for lab, y in series.items():
        y = y.reindex(F.index)
        for per, mask in [
            ("2014-2025", np.ones(len(F), bool)),
            ("2014-2016 (post-sample, pre-publication)", F.index < POST_PUB),
            ("2017-2025 (post-publication)", F.index >= POST_PUB),
        ]:
            a4, t4 = yz.nw(y[mask], F.loc[mask, yz.MODELS["c4"]])
            rows.append(
                {
                    "strategy": lab,
                    "period": per,
                    "months": int(mask.sum()),
                    "c4_alpha": a4,
                    "c4_t": t4,
                }
            )
    pd.DataFrame(rows).to_csv(
        os.path.join(a.out, "3_post_sample_vs_post_publication.csv"), index=False
    )

    # 4: leg sizes ------------------------------------------------------------------
    s = pd.read_csv(os.path.join(a.results, "signals_r2000.csv"))
    s = s[s["signal"].isin(yz.MAIN)][["signal", "formula", "avg_stocks", "avg_leg"]]
    s["leg_share_pct"] = 100 * s["avg_leg"] / s["avg_stocks"]
    s.sort_values("avg_leg", ascending=False).to_csv(
        os.path.join(a.out, "4_leg_sizes_r2000.csv"), index=False
    )

    pd.set_option("display.width", 200)
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".csv"):
            print(
                f"\n== {f}\n", pd.read_csv(os.path.join(a.out, f)).round(3).to_string(index=False)
            )


if __name__ == "__main__":
    main()
