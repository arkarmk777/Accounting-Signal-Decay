"""Build a self-contained explorer and GitHub chart using only the standard library."""

import csv
from html import escape
import json
from pathlib import Path
from statistics import correlation, mean

ROOT = Path(__file__).resolve().parent


def read_table(name):
    with (ROOT / "evidence" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cost_model(implementation):
    """Carhart intercepts are linear in returns for a fixed design matrix."""
    rows = [row for row in read_table("costs") if row["implementation"] == implementation]
    gross = float(next(row["c4_alpha_pct_m"] for row in rows if row["borrow_fee"] == "none"))
    base = next(
        row for row in rows if row["one_way_cost"] == "0.50%" and row["borrow_fee"] == "0.5%/yr"
    )
    slope = (gross - float(base["c4_alpha_pct_m"]) - 0.5 / 12) / 0.5

    # With a fixed design, residuals are linear in one-way cost. The HAC
    # variance of the intercept is therefore quadratic. A constant borrow
    # fee only changes the intercept. Recover the curve at 0, 50, 100 bps.
    def variance(row):
        return (float(row["c4_alpha_pct_m"]) / float(row["t"])) ** 2

    v0 = variance(next(r for r in rows if r["borrow_fee"] == "none"))
    v50 = variance(base)
    v100 = variance(
        next(r for r in rows if r["one_way_cost"] == "1.00%" and r["borrow_fee"] == "0.5%/yr")
    )
    return dict(gross=gross, slope=slope, variance=[v0, v50, v100])


def chart(rows):
    """Sorted, sign-aligned equal-weight estimates in percentage points per month."""
    rows = sorted(rows, key=lambda r: float(r["alpha"]), reverse=True)
    ink, gray, green = "#142F40", "#486273", "#007866"
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 446" role="img">',
        "<title>Monthly Carhart alpha of 20 accounting signals</title>",
        '<rect width="1040" height="446" fill="#f6f9f8" rx="14"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, message, size=15, fill=ink, weight=400, anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{message}</text>'
        )

    names = {r["signal"]: r["formula"] for r in read_table("replication")}
    strongest = escape(names[rows[0]["signal"]])
    label(34, 39, f"{strongest} has the highest estimated alpha", 26, weight=700)
    label(
        34,
        68,
        "Monthly Carhart alpha   /   Russell 2000 proxy   /   Equal weights   /   Jan 2014 – Dec 2025",
        17,
        gray,
    )
    zero, scale = 311, 170
    for tick in [-0.2, 0, 0.4, 0.8, 1.2]:
        y = zero - tick * scale
        color = "#869ca5" if tick == 0 else "#dce5e5"
        items.append(f'<path d="M80 {y}H1010" stroke="{color}"/>')
        label(68, y + 5, f"{tick:.1f}%", 15, gray, anchor="end")
    for i, row in enumerate(rows):
        value = float(row["alpha"])
        x = 105 + 46 * i
        y = zero - scale * value
        fill = (
            green if float(row["adjusted_p"]) < 0.05 else ("#507891" if value >= 0 else "#b54d2e")
        )
        items.append(
            f'<rect x="{x - 15}" y="{min(zero, y):.2f}" width="30" height="{abs(value) * scale:.2f}" fill="{fill}" rx="2"/>'
        )
        label(x, 370, row["signal"].upper(), 15, fill, 700, "middle")
        if i == 0:
            label(x + 28, y + 21, f"{strongest}   {value:+.2f}%", 20, fill, 700)
            label(
                x + 28, y + 46, f"Bootstrap adjusted p = {float(row['adjusted_p']):.4f}", 16, gray
            )
    label(
        34,
        417,
        "Positive values follow the published direction. Green indicates a family-wise p-value below 0.05.",
        17,
        gray,
    )
    return "\n".join(items + ["</g></svg>", ""])


def risk_chart(rows):
    """Draw the annual rebalance case, starting both series before the first return."""
    from datetime import date

    wealth = [1.0] + [float(row["wealth"]) for row in rows]
    drawdown = [0.0] + [float(row["drawdown_pct"]) for row in rows]
    trough = drawdown.index(min(drawdown))
    month = date.fromisoformat(rows[trough - 1]["month"] + "-01").strftime("%b %Y")
    navy, green, red, gray = "#142f40", "#007866", "#ab492e", "#486273"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 452" role="img">',
        "<title>Net wealth and drawdown for the asset-age spread</title>",
        '<rect width="1040" height="452" rx="14" fill="#f6f9f8"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, content, color=gray, size=16, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{content}</text>'
        )

    text(34, 40, "Asset age after trading and borrowing costs", navy, 26, 700)
    text(
        34,
        69,
        "Annual rebalance   /   50 bps one-way   /   0.5% yearly borrow   /   Jan 2014 – Dec 2025",
        size=17,
    )

    def x(i):
        return 83 + 738 * i / len(rows)

    split = next(i for i, row in enumerate(rows) if row["month"] == "2023-01")
    svg.append(
        f'<rect x="{x(split)}" y="101" width="{821 - x(split)}" height="293" fill="#e5efee"/>'
    )
    text(x(split) + 10, 119, "Subsequent period", size=14)
    for i in range(0, len(rows) + 1, 24):
        text(x(i), 425, str(2014 + i // 12) if i < len(rows) else "End 2025", anchor="middle")
    for values, top, height, ticks, color in [
        (wealth, 127, 134, [1, 2, 3], green),
        (drawdown, 293, 101, [-20, -10, 0], red),
    ]:
        lo, hi = min(*values, *ticks), max(*values, *ticks)

        def y(v):
            return top + height * (hi - v) / (hi - lo)

        for tick in ticks:
            text(69, y(tick) + 5, f"${tick}" if values is wealth else f"{tick}%", anchor="end")
            svg.append(f'<path d="M83 {y(tick)}H821" stroke="#c5d6d5"/>')
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(values))
        if values is drawdown:
            svg.append(
                f'<polygon points="{points} 821,{top} 83,{top}" fill="{color}" opacity="0.12"/>'
            )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
        i = len(rows) if values is wealth else trough
        svg.append(f'<circle cx="{x(i)}" cy="{y(values[i])}" r="5" fill="{color}"/>')
    text(850, 161, "Ending wealth")
    text(850, 196, f"${wealth[-1]:.2f}", green, 30, 700)
    text(850, 219, "per $1 invested")
    text(850, 314, "Max drawdown")
    text(850, 349, f"{drawdown[trough]:.2f}%", red, 30, 700)
    text(850, 373, month)
    return "\n".join(svg + ["</g></svg>", ""])


def build():
    data = {
        name: read_table(name)
        for name in [
            "signals",
            "replication",
            "composites",
            "bootstrap",
            "coverage",
            "selection",
            "sensitivity",
            "risk",
            "risk_path",
            "risk_states",
            "industry",
            "regimes",
            "legs",
            "lending",
            "windows",
            "benchmark",
        ]
    }
    data["regimes"] = [
        r
        for r in data["regimes"]
        if r["weight"] == "EW" and r["signal"] == "s08" and r["sample"] == "scan"
    ]
    data["models"] = {k: cost_model(k + " rebalance") for k in ["annual", "monthly"]}
    paper = [float(r["paper_alpha"]) for r in data["replication"]]
    replica = [float(r["replica_alpha"]) for r in data["replication"]]
    print(f"Signed alpha correlation: {correlation(paper, replica):.3f}")
    print(f"Published mean absolute alpha: {mean(map(abs, paper)):.3f}%")
    rows = [r for r in data["signals"] if r["universe"] == "r2000" and r["weight"] == "ew"]
    print(f"Proxy mean aligned alpha: {mean(float(r['alpha']) for r in rows):.3f}%")
    print(
        f"Mean absolute replication error: {100 * mean(abs(a - b) for a, b in zip(paper, replica)):.2f} bps/month"
    )
    template = (ROOT / "presentation/explorer.html").read_text(encoding="utf-8")
    for marker, filename in [("__STYLE__", "explorer.css"), ("__SCRIPT__", "explorer.js")]:
        if template.count(marker) != 1:
            raise ValueError(f"Missing or duplicate placeholder {marker}")
        template = template.replace(
            marker, (ROOT / "presentation" / filename).read_text(encoding="utf-8")
        )
    data["fit"] = {
        "correlation": correlation(paper, replica),
        "error": 100 * mean(abs(a - b) for a, b in zip(paper, replica)),
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return {
        "docs/signal-alpha.svg": chart(rows),
        "docs/net-risk.svg": risk_chart(data["risk_path"]),
        "docs/index.html": template.replace("__DATA__", payload),
    }


if __name__ == "__main__":
    for file, content in build().items():
        (ROOT / file).write_text(content, encoding="utf-8")
        print(f"Built {file}")
