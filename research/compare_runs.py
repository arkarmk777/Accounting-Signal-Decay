"""
compare_runs.py  -  compare two macro_model.py runs side by side
=================================================================
Typical use (put next to macro_model.py):

    python macro_model.py project_data.zip --out results
    python macro_model.py project_data.zip --out results_new_spec \
        --train-end 2022-12 --test-start 2023-01 --drop-covid
    python compare_runs.py results results_new_spec --out comparison

Reads the CSV tables both runs wrote and produces, in --out:
    summary_comparison.md                 the readable comparison
    tables/K1_market_coefficients.csv     Model A and B market coefficients
    tables/K2_fit_by_portfolio.csv        in-sample and out-of-sample fit, all portfolios
    tables/K3_common_window_oos.csv       OOS on the months both test periods share
    tables/K4_factor_significance_counts.csv
    tables/K5_markov_params.csv / K6_markov_fit.csv / K7_regime_wald_counts.csv
    charts/figK1_oos_r2_old_vs_new.png
Requires: pandas, numpy, matplotlib, statsmodels (for the Clark-West test).
"""

import argparse
import os

import numpy as np
import pandas as pd

if __package__:
    from .macro_model import C, FACTORS, clark_west, plt
else:
    from macro_model import C, FACTORS, clark_west, plt


def read(run, name):
    p = os.path.join(run, "tables", name)
    return pd.read_csv(p) if os.path.exists(p) else None


def sample_line(run):
    with open(os.path.join(run, "summary.md")) as fh:
        for line in fh:
            if line.startswith("- Sample:"):
                return line[2:].strip()
    return "?"


def notes(run):
    with open(os.path.join(run, "summary.md")) as fh:
        return [ln[2:].strip() for ln in fh if "dropped from training" in ln]


def r2(y, f, b):
    return 100 * (1 - ((y - f) ** 2).sum() / ((y - b) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old", help="results folder of the original run")
    ap.add_argument("new", help="results folder of the new run")
    ap.add_argument("--out", default="comparison")
    ap.add_argument("--old-label", default="Original")
    ap.add_argument("--new-label", default="New")
    a = ap.parse_args()
    old_label, new_label = a.old_label, a.new_label
    tdir, cdir = os.path.join(a.out, "tables"), os.path.join(a.out, "charts")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)

    # ---- K1: market coefficients
    k1 = []
    for kind, fname in [
        ("A", "04_contemp_coefficients.csv"),
        ("B", "06_predictive_coefficients.csv"),
    ]:
        o = read(a.old, fname).query("portfolio == 'Market'").set_index("term")
        n = read(a.new, fname).query("portfolio == 'Market'").set_index("term")
        for term in o.index:
            k1.append(
                {
                    "model": kind,
                    "term": term,
                    f"coef_{old_label}": o.loc[term, "coef"],
                    f"t_{old_label}": o.loc[term, "t_stat"],
                    f"coef_{new_label}": n.loc[term, "coef"],
                    f"t_{new_label}": n.loc[term, "t_stat"],
                    f"1sd_effect_{old_label}": o.loc[term, "effect_of_1sd_move_%"],
                    f"1sd_effect_{new_label}": n.loc[term, "effect_of_1sd_move_%"],
                }
            )
    k1 = pd.DataFrame(k1)
    k1.to_csv(os.path.join(tdir, "K1_market_coefficients.csv"), index=False)

    # ---- K2: fit by portfolio
    cols = ["n_train", "adj_R2", "joint_p", "n_test", "R2_OOS_%", "CW_p", "hit_rate_%"]
    k2 = []
    for kind, fname in [("A", "05_contemp_fit.csv"), ("B", "07_predictive_fit.csv")]:
        o = read(a.old, fname).set_index("portfolio")
        n = read(a.new, fname).set_index("portfolio")
        extra = ["R2_OOS_expanding_%"] if kind == "B" else []
        d = pd.concat(
            [
                o[cols + extra].add_suffix(f"_{old_label}"),
                n[cols + extra].add_suffix(f"_{new_label}"),
            ],
            axis=1,
        )
        d.insert(0, "model", kind)
        k2.append(d)
    k2 = pd.concat(k2).reset_index()
    k2.to_csv(os.path.join(tdir, "K2_fit_by_portfolio.csv"), index=False)

    # ---- K3: common test window (months in both test periods)
    fo, fn = read(a.old, "17_oos_forecasts.csv"), read(a.new, "17_oos_forecasts.csv")
    k3 = []
    if fo is not None and fn is not None:
        common = sorted(set(fo.month) & set(fn.month))
        only_new = sorted(set(fn.month) - set(fo.month))
        for kind in ["contemp", "predict"]:
            for p in fo.portfolio.unique():
                row = {"model": "A" if kind == "contemp" else "B", "portfolio": p}
                for lab, f, months in [
                    (old_label, fo, common),
                    (new_label, fn, common),
                    (f"{new_label}_extra_months", fn, only_new),
                ]:
                    s = f[(f.model == kind) & (f.portfolio == p) & f.month.isin(months)].dropna()
                    if len(s) < 3:
                        continue
                    row[f"R2_OOS_{lab}_%"] = r2(s.actual, s.forecast, s.train_mean)
                    row[f"CW_p_{lab}"] = clark_west(
                        s.actual.reset_index(drop=True),
                        s.train_mean.reset_index(drop=True),
                        s.forecast.reset_index(drop=True),
                    )[1]
                k3.append(row)
        k3 = pd.DataFrame(k3)
        k3.to_csv(os.path.join(tdir, "K3_common_window_oos.csv"), index=False)
    else:
        common, only_new, k3 = [], [], pd.DataFrame()

    # ---- K4: how many portfolios each factor is significant in
    k4 = []
    for kind, fname in [
        ("A", "04_contemp_coefficients.csv"),
        ("B", "06_predictive_coefficients.csv"),
    ]:
        for lab, run in [(old_label, a.old), (new_label, a.new)]:
            c = read(run, fname)
            c = c[c.term.isin(FACTORS)]
            cnt = c.groupby("term")["p_value"].apply(lambda s: int((s < 0.05).sum()))
            for t, v in cnt.items():
                k4.append({"model": kind, "factor": t, "run": lab, "n_sig_5%": v})
    k4 = (
        pd.DataFrame(k4)
        .pivot_table(index=["model", "factor"], columns="run", values="n_sig_5%")
        .reset_index()[["model", "factor", old_label, new_label]]
    )
    k4.to_csv(os.path.join(tdir, "K4_factor_significance_counts.csv"), index=False)

    # ---- K5-K7: regime extension
    mo, mn = read(a.old, "13_markov_market_params.csv"), read(a.new, "13_markov_market_params.csv")
    k5 = k6 = k7 = None
    if mo is not None and mn is not None:
        k5 = mo.merge(mn, on="param", suffixes=(f"_{old_label}", f"_{new_label}"))
        k5.to_csv(os.path.join(tdir, "K5_markov_params.csv"), index=False)
        k6 = pd.concat(
            [
                read(a.old, "14_markov_market_fit.csv").assign(run=old_label),
                read(a.new, "14_markov_market_fit.csv").assign(run=new_label),
            ]
        )
        k6.to_csv(os.path.join(tdir, "K6_markov_fit.csv"), index=False)
    ro, rn = read(a.old, "12_regime_fit.csv"), read(a.new, "12_regime_fit.csv")
    if ro is not None and rn is not None:

        def cnt(df, lab):
            g = df.groupby(["model", "regime"])
            return pd.DataFrame(
                {
                    f"wald_sig_{lab}": g["wald_p_betas"].apply(lambda s: int((s < 0.05).sum())),
                    f"beats_const_beta_{lab}": g["R2_OOS_vs_constant_beta_%"].apply(
                        lambda s: int((s > 0).sum())
                    ),
                    f"market_R2_OOS_vs_const_{lab}": g.apply(
                        lambda x: x.set_index("portfolio").loc[
                            "Market", "R2_OOS_vs_constant_beta_%"
                        ]
                    ),
                }
            )

        k7 = pd.concat([cnt(ro, old_label), cnt(rn, new_label)], axis=1).reset_index()
        k7.to_csv(os.path.join(tdir, "K7_regime_wald_counts.csv"), index=False)
    bo, bn = read(a.old, "16_markov_modelB_test.csv"), read(a.new, "16_markov_modelB_test.csv")

    # ---- chart
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.5), sharey=True)
    for ax, kind, title in [
        (axes[0], "A", "A. Model A (exposure)"),
        (axes[1], "B", "B. Model B (forecast)"),
    ]:
        d = k2[k2.model == kind].set_index("portfolio")
        order = list(d.index)[::-1]
        yy = np.arange(len(order))
        h = 0.38
        ax.barh(
            yy + h / 2,
            d.loc[order, f"R2_OOS_%_{old_label}"],
            height=h,
            color=C["s1"],
            label=old_label,
            edgecolor=C["surface"],
            linewidth=0.6,
        )
        ax.barh(
            yy - h / 2,
            d.loc[order, f"R2_OOS_%_{new_label}"],
            height=h,
            color=C["s2"],
            label=new_label,
            edgecolor=C["surface"],
            linewidth=0.6,
        )
        ax.axvline(0, color=C["ink2"], lw=0.9)
        ax.set_yticks(yy, order)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Out-of-sample R² vs training mean (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper right", ncol=2)
    fig.suptitle(
        "Figure K1. Out-of-sample R² by portfolio: original vs new specification",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=C["ink"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(cdir, "figK1_oos_r2_old_vs_new.png"), dpi=200)
    plt.close(fig)

    # ---- summary
    L = [
        "# Comparison of two runs",
        "",
        f"- **{old_label}:** {sample_line(a.old)}",
        *[f"  - {x}" for x in notes(a.old)],
        f"- **{new_label}:** {sample_line(a.new)}",
        *[f"  - {x}" for x in notes(a.new)],
        "",
    ]

    for kind, name in [
        ("A", "Model A (same-month exposure)"),
        ("B", "Model B (next-month forecast)"),
    ]:
        d = k2[k2.model == kind].set_index("portfolio")
        mk = d.loc["Market"]
        L += [
            f"## {name}",
            "",
            f"| Market | {old_label} | {new_label} |",
            "|---|---|---|",
            f"| Training months | {mk[f'n_train_{old_label}']:.0f} | {mk[f'n_train_{new_label}']:.0f} |",
            f"| Adj. R² (train) | {mk[f'adj_R2_{old_label}']:.3f} | {mk[f'adj_R2_{new_label}']:.3f} |",
            f"| Joint F p-value | {mk[f'joint_p_{old_label}']:.4f} | {mk[f'joint_p_{new_label}']:.4f} |",
            f"| Test months | {mk[f'n_test_{old_label}']:.0f} | {mk[f'n_test_{new_label}']:.0f} |",
            f"| R²_OOS vs mean (own test period) | {mk[f'R2_OOS_%_{old_label}']:.1f}% | "
            f"{mk[f'R2_OOS_%_{new_label}']:.1f}% |",
            f"| Clark-West p | {mk[f'CW_p_{old_label}']:.3f} | {mk[f'CW_p_{new_label}']:.3f} |",
            f"| Hit rate | {mk[f'hit_rate_%_{old_label}']:.0f}% | {mk[f'hit_rate_%_{new_label}']:.0f}% |",
        ]
        if kind == "B":
            L.append(
                f"| R²_OOS, expanding window | {mk[f'R2_OOS_expanding_%_{old_label}']:.1f}% | "
                f"{mk[f'R2_OOS_expanding_%_{new_label}']:.1f}% |"
            )
        L += [
            "",
            f"| All 23 portfolios | {old_label} | {new_label} |",
            "|---|---|---|",
            f"| Beat the mean out of sample | {(d[f'R2_OOS_%_{old_label}'] > 0).sum()} | "
            f"{(d[f'R2_OOS_%_{new_label}'] > 0).sum()} |",
            f"| ... significantly (CW p < 0.05) | {(d[f'CW_p_{old_label}'] < 0.05).sum()} | "
            f"{(d[f'CW_p_{new_label}'] < 0.05).sum()} |",
            f"| Median R²_OOS | {d[f'R2_OOS_%_{old_label}'].median():.1f}% | "
            f"{d[f'R2_OOS_%_{new_label}'].median():.1f}% |",
            f"| Median adj. R² (train) | {d[f'adj_R2_{old_label}'].median():.3f} | "
            f"{d[f'adj_R2_{new_label}'].median():.3f} |",
        ]
        if len(k3):
            c = k3[k3.model == kind].set_index("portfolio")
            L += [
                f"| Common window {common[0]}..{common[-1]}: beat the mean | "
                f"{(c[f'R2_OOS_{old_label}_%'] > 0).sum()} | {(c[f'R2_OOS_{new_label}_%'] > 0).sum()} |",
                f"| Common window: market R²_OOS | {c.loc['Market', f'R2_OOS_{old_label}_%']:.1f}% | "
                f"{c.loc['Market', f'R2_OOS_{new_label}_%']:.1f}% |",
            ]
            if only_new and f"R2_OOS_{new_label}_extra_months_%" in c:
                L.append(
                    f"| {new_label} only, months {only_new[0]}..{only_new[-1]}: beat the mean / "
                    f"market R²_OOS | — | "
                    f"{(c[f'R2_OOS_{new_label}_extra_months_%'] > 0).sum()} / "
                    f"{c.loc['Market', f'R2_OOS_{new_label}_extra_months_%']:.1f}% |"
                )
        L += [
            "",
            "Market coefficients (NW t):",
            "",
            f"| Term | {old_label} | {new_label} | 1-s.d. effect {old_label} | 1-s.d. effect {new_label} |",
            "|---|---|---|---|---|",
        ]
        for _, r in k1[k1.model == kind].iterrows():
            e_o = (
                ""
                if pd.isna(r[f"1sd_effect_{old_label}"])
                else f"{r[f'1sd_effect_{old_label}']:.2f}"
            )
            e_n = (
                ""
                if pd.isna(r[f"1sd_effect_{new_label}"])
                else f"{r[f'1sd_effect_{new_label}']:.2f}"
            )
            L.append(
                f"| {r.term} | {r[f'coef_{old_label}']:.3f} ({r[f't_{old_label}']:.2f}) | "
                f"{r[f'coef_{new_label}']:.3f} ({r[f't_{new_label}']:.2f}) | {e_o} | {e_n} |"
            )
        L += [
            "",
            "Portfolios (of 23) where each factor is significant at 5%:",
            "",
            f"| Factor | {old_label} | {new_label} |",
            "|---|---|---|",
        ]
        for _, r in k4[k4.model == kind].iterrows():
            L.append(f"| {r.factor} | {r[old_label]:.0f} | {r[new_label]:.0f} |")
        L.append("")

    if k6 is not None:
        f6 = k6.set_index(["run", "model"])
        ms, ols = "Markov switching (2 states)", "OLS constant betas"
        p5 = k5.set_index("param")
        L += [
            "## Regime extension",
            "",
            f"| Markov model, market | {old_label} | {new_label} |",
            "|---|---|---|",
        ]
        for nm in ["dVIX_s0", "dVIX_s1", "dCredit_s0", "dCredit_s1", "p00", "p11"]:
            L.append(
                f"| {nm} | {p5.loc[nm, f'estimate_{old_label}']:.3f} ({p5.loc[nm, f'se_{old_label}']:.3f}) | "
                f"{p5.loc[nm, f'estimate_{new_label}']:.3f} ({p5.loc[nm, f'se_{new_label}']:.3f}) |"
            )
        dv = "dVIX: state1 - state0"
        L += [
            f"| dVIX difference t | {p5.loc[dv, f't_stat_{old_label}']:.2f} | {p5.loc[dv, f't_stat_{new_label}']:.2f} |",
            f"| BIC Markov / OLS | {f6.loc[(old_label, ms), 'BIC']:.1f} / {f6.loc[(old_label, ols), 'BIC']:.1f} | "
            f"{f6.loc[(new_label, ms), 'BIC']:.1f} / {f6.loc[(new_label, ols), 'BIC']:.1f} |",
            f"| R²_OOS Markov / OLS | {f6.loc[(old_label, ms), 'R2_OOS_vs_mean_%']:.1f}% / "
            f"{f6.loc[(old_label, ols), 'R2_OOS_vs_mean_%']:.1f}% | "
            f"{f6.loc[(new_label, ms), 'R2_OOS_vs_mean_%']:.1f}% / {f6.loc[(new_label, ols), 'R2_OOS_vs_mean_%']:.1f}% |",
            f"| Markov vs constant beta: R²_OOS gain (CW p) | "
            f"{f6.loc[(old_label, ms), 'R2_OOS_vs_constant_beta_%']:.1f}% ({f6.loc[(old_label, ms), 'CW_p_vs_constant_beta']:.3f}) | "
            f"{f6.loc[(new_label, ms), 'R2_OOS_vs_constant_beta_%']:.1f}% ({f6.loc[(new_label, ms), 'CW_p_vs_constant_beta']:.3f}) |",
        ]
        if bo is not None and bn is not None:
            mo_, mn_ = (
                bo.set_index("portfolio").loc["Market"],
                bn.set_index("portfolio").loc["Market"],
            )
            L += [
                f"| Model B + regime prob.: market coef (t) | {mo_.coef_MS_prob:.2f} "
                f"({mo_.t_MS_prob:.2f}) | {mn_.coef_MS_prob:.2f} ({mn_.t_MS_prob:.2f}) |",
                f"| ... portfolios with p < 0.05 | {(bo.p_MS_prob < 0.05).sum()} | "
                f"{(bn.p_MS_prob < 0.05).sum()} |",
                f"| ... market R²_OOS gain over Model B | {mo_['R2_OOS_vs_ModelB_%']:.1f}% | "
                f"{mn_['R2_OOS_vs_ModelB_%']:.1f}% |",
                f"| ... portfolios beating Model B (CW p < 0.05) | {(bo.CW_p_vs_ModelB < 0.05).sum()} | "
                f"{(bn.CW_p_vs_ModelB < 0.05).sum()} |",
            ]
        L.append("")
    if k7 is not None:
        L += [
            "Observed regimes (portfolios with Wald p < 0.05 / portfolios beating constant betas OOS):",
            "",
            f"| Model | Regime | {old_label} | {new_label} |",
            "|---|---|---|---|",
        ]
        for _, r in k7.iterrows():
            L.append(
                f"| {'A' if r.model == 'contemp' else 'B'} | {r.regime} | "
                f"{r[f'wald_sig_{old_label}']:.0f} / {r[f'beats_const_beta_{old_label}']:.0f} | "
                f"{r[f'wald_sig_{new_label}']:.0f} / {r[f'beats_const_beta_{new_label}']:.0f} |"
            )
    with open(os.path.join(a.out, "summary_comparison.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nAll outputs in ./{a.out}/")


if __name__ == "__main__":
    main()
