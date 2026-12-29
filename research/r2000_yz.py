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

import numpy as np
import pandas as pd

if __package__:
    from .config import START, END, HALF, SPLIT, MAIN, SGN, PAPER, MODELS, DRAWS
    from .portfolios import load_crsp, size_groups, load_factors, panel, legs, port_returns
    from .inference import bootstrap, nw, ols_nw, intercept_stats
else:
    from config import START, END, HALF, SPLIT, MAIN, SGN, PAPER, MODELS, DRAWS
    from portfolios import load_crsp, size_groups, load_factors, panel, legs, port_returns
    from inference import bootstrap, nw, ols_nw, intercept_stats

__all__ = [
    "START",
    "END",
    "HALF",
    "SPLIT",
    "MAIN",
    "SGN",
    "PAPER",
    "MODELS",
    "load_crsp",
    "size_groups",
    "load_factors",
    "panel",
    "legs",
    "port_returns",
    "bootstrap",
    "nw",
    "ols_nw",
    "intercept_stats",
    "resolve",
    "run_universe",
    "main",
]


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
    ap.add_argument("--boot", type=int, default=DRAWS)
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
