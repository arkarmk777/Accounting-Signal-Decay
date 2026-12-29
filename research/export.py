"""Project selected aggregate statistics into a small, reviewable release."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .inputs import fingerprint, verify
else:
    from inputs import fingerprint, verify

UNIVERSES = ["r2000", "r1000", "micro", "all"]


def export(work, out):
    for archive, stages in [
        ("r2000_data", ["signals", "costs", "validation", "regimes"]),
        ("project_data", ["macro"]),
        ("yz_data_paper", ["history"]),
    ]:
        digest = fingerprint(work / (archive + ".zip"))
        for stage in stages:
            verify(work, stage, digest)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, frame):
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")

    raw = pd.read_csv(work / "history/alphas_full.csv")
    history = raw.query("universe == 'All stocks' and weight == 'ew' and signal != 'composite'")
    history = history.set_index("signal").sort_index()
    if len(history) != 20 or not history.index.is_unique:
        raise ValueError("Expected 20 distinct Table 6 signals")
    scores, boots = [], []
    for universe in UNIVERSES:
        folder = work / "signals"
        current = (
            pd.read_csv(folder / f"signals_{universe}.csv").set_index("signal").loc[history.index]
        )
        if universe == "r2000":
            replication = current[["formula", "category", "paper_alpha"]].copy()
            replication["replica_alpha"] = history.carhart_a
            replication["months"] = history.months
            write("replication", replication.reset_index())
        for weight in ["ew", "vw"]:
            scores.append(
                pd.DataFrame(
                    {
                        "universe": universe,
                        "weight": weight,
                        "signal": current.index,
                        "months": current[f"{weight}_months"],
                        "alpha": current[f"{weight}_c4_aligned"],
                        "nw_t": current[f"{weight}_tc4_aligned"],
                        "adjusted_p": current[f"{weight}_p_fwer"],
                        "six_factor_alpha": current[f"{weight}_a_ff5m"]
                        * np.sign(current.paper_alpha),
                        "six_factor_t": current[f"{weight}_t_ff5m"] * np.sign(current.paper_alpha),
                    }
                )
            )
        boots.append(
            pd.read_csv(folder / f"bootstrap_{universe}.csv", index_col=0)
            .rename_axis("weight")
            .reset_index()
            .assign(universe=universe)
        )
    write("signals", pd.concat(scores))
    write("bootstrap", pd.concat(boots))
    comp = pd.read_csv(work / "signals/composite_summary.csv")
    write(
        "composites",
        comp.query("period == '2014-2025'")[
            ["universe", "weight", "months", "c4_alpha", "c4_t", "ff5m_alpha", "ff5m_t"]
        ],
    )
    write(
        "regimes",
        pd.concat(
            [
                pd.read_csv(
                    work / f"{folder}/scan_all_signals.csv",
                    usecols=[
                        "weight",
                        "signal",
                        "a2",
                        "t2",
                        "a_not",
                        "a_rise",
                        "t_diff",
                        "holm_t_diff",
                    ],
                ).assign(sample=folder)
                for folder in ["scan", "scan_no_covid"]
            ]
        ),
    )
    fits = []
    for model in ["05_contemp_fit", "07_predictive_fit"]:
        fit = pd.read_csv(work / f"S3/tables/{model}.csv")
        fits.append(
            fit[
                ["portfolio", "n_train", "n_test", "R2_OOS_%", "RMSE_model", "RMSE_mean_bench"]
            ].assign(model=model[3:-4])
        )
    write("macro", pd.concat(fits))
    # Only strategy-level diagnostics, with explicit column allowlists.
    columns_by_table = {
        "selection": "period start end months portfolio selected rank alpha nw_t",
        "coverage": "universe weight min_active max_active incomplete_months fixed_count fixed_alpha fixed_t",
        "sensitivity": "target family series start end months statistic block_months draws seed alpha nw_t observed_t adjusted_p",
        "benchmark": "months correlation tracking_error_ann_pct",
        "risk": "scenario period alpha nw_t months mean_pct vol_ann_pct sharpe_ann worst_pct drawdown_pct var95_pct es95_pct end_wealth",
        "risk_states": "state months mean_pct worst_pct vol_ann_pct",
        "risk_path": "month wealth drawdown_pct alpha_12 vol_12 sharpe_12 alpha_36 vol_36 sharpe_36",
    }
    for name, columns in columns_by_table.items():
        write(name, pd.read_csv(work / "validation" / (name + ".csv"))[columns.split()])
    for name, path, columns in [
        (
            "lending",
            "costs/8_lending_stress",
            "scenario months targeted_pct omitted_pct weighted_fee_pct turnover_pct alpha nw_t drawdown_pct",
        ),
        (
            "windows",
            "robustness/3_post_sample_vs_post_publication",
            "strategy period months c4_alpha c4_t",
        ),
        (
            "industry",
            "robustness/1_dpact_industry_neutral",
            "strategy months c4_alpha c4_t ff5m_alpha ff5m_t avg_leg",
        ),
        (
            "costs",
            "costs/1_trading_costs",
            "implementation one_way_cost borrow_fee c4_alpha_pct_m t",
        ),
        ("legs", "costs/4_leg_split", "leg c4_alpha_pct_m t avg_stocks_per_year"),
        (
            "turnover",
            "costs/6_turnover",
            "implementation long_leg_turnover_pct_yr short_leg_turnover_pct_yr both_legs_pct_yr",
        ),
        ("break_even", "costs/2_break_even", "implementation measure held_fixed value_pct"),
        (
            "borrow",
            "costs/3_borrow_sensitivity",
            "borrow_fee_pct_yr one_way_cost_pct c4_alpha_pct_m t",
        ),
    ]:
        write(name, pd.read_csv(work / (path + ".csv"))[columns.split()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("private"))
    parser.add_argument("--out", type=Path, default=Path("private/export"))
    args = parser.parse_args()
    export(args.work, args.out)
