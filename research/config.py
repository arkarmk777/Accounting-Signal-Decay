"""Sample, signal registry, portfolio rules and inference defaults."""

import numpy as np
import pandas as pd

DRAWS = 10_000
SEED = 0
HISTORY_SEED = 20261026
SELECTION_END = pd.Period("2022-12", "M")
START, END = pd.Period("2014-01", "M"), pd.Period("2025-12", "M")
HALF = pd.Period("2020-01", "M")
SPLIT = pd.Period("2024-01", "M")  # supplementary split for the original signals report
NW_LAGS = 4
MIN_STOCKS = 50
MIN_LEG = 0.05

PAPER = pd.DataFrame(
    [
        ("s01", "ΔLT / LAG AT", "Liabilities and debt", 1, -8.91, -0.74),
        ("s02", "ΔLT / LAG ICAPT", "Liabilities and debt", 2, -8.76, -0.74),
        ("s03", "ΔLCT / LAG AT", "Liabilities and debt", 3, -8.75, -0.67),
        ("s05", "DLC / SALE", "Liabilities and debt", 5, -8.58, -0.66),
        ("s20", "%Δ LT", "Liabilities and debt", 20, -7.91, -0.66),
        ("s21", "DLTIS / PPENT", "Liabilities and debt", 21, -7.83, -0.65),
        ("s24", "ΔLCT / LAG ACT", "Liabilities and debt", 24, -7.76, -0.58),
        ("s25", "NP / SALE", "Liabilities and debt", 25, -7.76, -0.52),
        ("s33", "ΔDLTT / LAG AT", "Liabilities and debt", 33, -7.62, -0.53),
        ("s06", "ΔXINT / LAG AT", "Interest expense", 6, -8.57, -0.65),
        ("s17", "ΔXINT / LAG LT", "Interest expense", 17, -8.01, -0.57),
        ("s31", "%Δ XINT", "Interest expense", 31, -7.63, -0.50),
        ("s08", "DPACT / PPENT", "Fixed assets", 8, 8.38, 0.89),
        ("s10", "%Δ PPENT", "Fixed assets", 10, -8.36, -0.83),
        ("s39", "ΔPPENT / LAG LT", "Fixed assets", 39, -7.54, -0.72),
        ("s07", "CEQT / MKTCAP", "Equity valuation", 7, 8.46, 0.85),
        ("s22", "ΔCSTK / LAG XSGA", "Equity financing", 22, -7.78, -0.53),
        ("s26", "CEQ / MKTCAP", "Equity valuation", 26, 7.71, 0.82),
        ("s13", "ΔINVT / LAG SALE", "Inventory", 13, -8.16, -0.74),
        ("s30", "AQS / SALE", "Acquisitions", 30, -7.65, -0.47),
        ("sub_s23", "ΔLT / LAG PPENT", "Substitute", 23, -7.77, -0.67),
        ("sub_s34", "ΔINVT / LAG COGS", "Substitute", 34, -7.61, -0.70),
    ],
    columns=["signal", "formula", "category", "paper_rank", "paper_t", "paper_alpha"],
)
MAIN = [s for s in PAPER["signal"] if not s.startswith("sub_")]
SGN = np.sign(PAPER.set_index("signal")["paper_alpha"])
MODELS = {
    "capm": ["mktrf"],
    "ff3": ["mktrf", "smb", "hml"],
    "c4": ["mktrf", "smb", "hml", "umd"],
    "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
    "ff5m": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
}
