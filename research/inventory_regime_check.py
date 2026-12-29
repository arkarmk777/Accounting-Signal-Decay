"""
inventory_regime_check.py - the Section 7.3 follow-up checks on inventory growth (s13)
=====================================================================================
Uses the long-short returns written by signal_macro_link.py
(tables/S0_signal_longshort_returns.csv) and reports:
  1. Out of sample, 2023-2025: Carhart model plus the rising-rate dummy fitted on
     the test months only, so the dummy is the regime difference in alpha after
     the 2014-2022 estimation window.
  2. Holding the signal only in rising-rate months (position = D(t-1)) against
     holding it throughout, mean return 2023-2025.
  3. The liability-growth group (s01, s02, s03, s20, s24, s33), equal-weighted
     average of the aligned returns, step 3 regime difference over 2014-2025.

Usage (next to macro_model.py and signal_macro_link.py):
    python inventory_regime_check.py r2000_data.zip --returns signal_macro --out inventory_check
"""

import argparse
import os

import numpy as np
import pandas as pd

if __package__:
    from . import macro_model as mm
    from . import signal_macro_link as sml
else:
    import macro_model as mm
    import signal_macro_link as sml


LIABILITY_GROWTH = ["s01", "s02", "s03", "s20", "s24", "s33"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--returns", default="signal_macro")
    ap.add_argument("--out", default="inventory_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    folder = sml.resolve(a.data, a.out)
    ls = pd.read_csv(os.path.join(a.returns, "tables", "S0_signal_longshort_returns.csv"))
    ls.index = pd.PeriodIndex(ls.pop("month"), freq="M")
    months = pd.period_range("2012-01", sml.END, freq="M")
    car, X, R = sml.load_factors(folder, months)
    car, X, D = (
        car.loc[sml.START : sml.END],
        X.loc[sml.START : sml.END],
        R["RateRising"].loc[sml.START : sml.END],
    )
    te = ls.index >= sml.TEST_START

    rows = []
    for w in ("ew", "vw"):
        y = ls[f"s13_{w}"]
        Z = car[sml.CARHART].copy()
        Z["D"] = D
        m = mm.ols_hac(y[te], Z[te])
        rows.append(
            {
                "check": "OOS 2023-2025 regime difference (Carhart + D)",
                "weight": w.upper(),
                "value": m.params["D"],
                "t": m.tvalues["D"],
                "months": int(m.nobs),
            }
        )
        rows.append(
            {
                "check": "Mean return 2023-2025, held only when rates rising",
                "weight": w.upper(),
                "value": (y[te] * D[te]).mean(),
                "t": np.nan,
                "months": int(te.sum()),
            }
        )
        rows.append(
            {
                "check": "Mean return 2023-2025, held throughout",
                "weight": w.upper(),
                "value": y[te].mean(),
                "t": np.nan,
                "months": int(te.sum()),
            }
        )
    g = ls[[f"{s}_ew" for s in LIABILITY_GROWTH]].mean(axis=1)
    res, _, _ = sml.fit_steps(g, car, X, D, np.ones(len(g), bool))
    r = res.set_index("step").loc[3]
    rows.append(
        {
            "check": "Liability-growth group, regime difference 2014-2025",
            "weight": "EW",
            "value": r["alpha_diff"],
            "t": r["t_alpha_diff"],
            "months": int(r["n"]),
        }
    )
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "inventory_regime_check.csv"), index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
