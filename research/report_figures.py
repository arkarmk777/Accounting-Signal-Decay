"""
report_figures.py - Figures 7 and 8 of the final report
=======================================================
Figure 7: DPACT/PPENT (EW) alpha through the steps of the link model.
Figure 8: inventory growth (s13) alpha by rate regime in the four scan versions.

Usage (after signal_macro_link.py and signal_regime_scan.py):
    python report_figures.py --link signal_macro --scan scan --scan-nocovid scan_noCOVID --out figures
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, GREY, ORANGE, INK, INK2, GRID = (
    "#2A78D6",
    "#B4B2AB",
    "#EB6834",
    "#111111",
    "#555555",
    "#E3E3E3",
)
plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
    }
)


def minus(x, fmt):
    return format(x, fmt).replace("-", "−")


def fig7(steps_csv, path):
    s = pd.read_csv(steps_csv)
    s = s[s["strategy"] == "s08 EW"].set_index("step")
    vals = [
        (s.loc[1, "alpha"], s.loc[1, "t_alpha"]),
        (s.loc[2, "alpha"], s.loc[2, "t_alpha"]),
        (s.loc[3, "alpha_not_rising"], s.loc[3, "t_alpha"]),
        (s.loc[3, "alpha_rising"], s.loc[3, "t_alpha_rising"]),
    ]
    labs = ["Carhart only", "+ macro factors", "Rates not rising", "Rates rising"]
    fig, ax = plt.subplots(figsize=(5.4, 2.925), dpi=200)
    ax.bar(range(4), [v[0] for v in vals], width=0.55, color=[BLUE, BLUE, GREY, ORANGE])
    for i, (a, t) in enumerate(vals):
        ax.text(
            i,
            a + 0.03,
            f"{a:.2f}  (t = {minus(t, '.2f')})",
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
        )
    ax.text(
        0.98,
        0.95,
        f"Regime difference {minus(s.loc[3, 'alpha_diff'], '.2f')} "
        f"(t = {minus(s.loc[3, 't_alpha_diff'], '.2f')})",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color=INK2,
    )
    ax.set_xticks(range(4), labs)
    ax.set_ylim(0, 1.75)
    ax.set_ylabel("Alpha, % per month")
    ax.set_title(
        "DPACT/PPENT alpha, equal-weighted, 2014–2025",
        loc="left",
        fontweight="bold",
        fontsize=11.5,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig8(scan_csv, scan_nocovid_csv, path):
    rows = []
    for f, tag in [(scan_csv, ""), (scan_nocovid_csv, ", no COVID")]:
        d = pd.read_csv(f)
        d = d[d["signal"] == "s13"].set_index("weight")
        for w in ["EW", "VW"]:
            rows.append((w + tag, d.loc[w, "a_not"], d.loc[w, "a_rise"], d.loc[w, "holm_t_diff"]))
    order = [rows[0], rows[1], rows[2], rows[3]]
    fig, ax = plt.subplots(figsize=(5.4, 3.175), dpi=200)
    x = range(len(order))
    ax.bar(
        [i - 0.19 for i in x],
        [r[1] for r in order],
        width=0.36,
        color=GREY,
        label="Rates not rising",
    )
    ax.bar(
        [i + 0.19 for i in x], [r[2] for r in order], width=0.36, color=ORANGE, label="Rates rising"
    )
    ax.axhline(0, color="#888888", lw=0.8)
    for i, r in enumerate(order):
        ax.text(i, 0.93, f"Holm p = {r[3]:.2f}", ha="center", va="top", fontsize=9.5, color=INK2)
    ax.set_xticks(list(x), [r[0] for r in order])
    ax.set_ylim(-1.35, 1.02)
    ax.set_ylabel("Alpha, % per month")
    ax.set_title(
        "Inventory growth: alpha by rate regime (suggestive)",
        loc="left",
        fontweight="bold",
        fontsize=11.5,
        color=INK,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", default="signal_macro")
    ap.add_argument("--scan", default="scan")
    ap.add_argument("--scan-nocovid", default="scan_noCOVID")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig7(
        os.path.join(a.link, "tables", "S2_model_steps_2014_2025.csv"),
        os.path.join(a.out, "fig7_dpact_link_steps.png"),
    )
    fig8(
        os.path.join(a.scan, "scan_all_signals.csv"),
        os.path.join(a.scan_nocovid, "scan_all_signals.csv"),
        os.path.join(a.out, "fig8_inventory_by_regime.png"),
    )
    print("written:", os.listdir(a.out))


if __name__ == "__main__":
    main()
