"""Build a self-contained explorer and GitHub chart using only the standard library."""

import csv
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
    return dict(gross=gross, slope=slope)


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

    label(34, 39, "The strongest signal is a measure of asset age", 26, weight=700)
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
            label(x + 28, y + 21, f"DPACT / PPENT   +{value:.2f}%", 20, green, 700)
            label(
                x + 28, y + 46, f"Bootstrap adjusted p = {float(row['adjusted_p']):.4f}", 16, gray
            )
    label(
        34,
        417,
        "Positive values follow the published direction. Only the green bar passes the 5% family-wise test.",
        17,
        gray,
    )
    return "\n".join(items + ["</g></svg>", ""])


def build():
    data = {
        name: read_table(name) for name in ["signals", "replication", "composites", "bootstrap"]
    }
    data["models"] = {k: cost_model(k + " rebalance") for k in ["annual", "monthly"]}
    paper = [float(r["paper_alpha"]) for r in data["replication"]]
    replica = [float(r["replica_alpha"]) for r in data["replication"]]
    print(f"Signed alpha correlation: {correlation(paper, replica):.3f}")
    print(f"Published mean absolute alpha: {mean(map(abs, paper)):.3f}%")
    rows = [r for r in data["signals"] if r["universe"] == "r2000" and r["weight"] == "ew"]
    print(f"Proxy mean aligned alpha: {mean(float(r['alpha']) for r in rows):.3f}%")
    template = (ROOT / "presentation/explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return {
        "docs/signal-alpha.svg": chart(rows),
        "docs/index.html": template.replace("__DATA__", payload),
    }


if __name__ == "__main__":
    for file, content in build().items():
        (ROOT / file).write_text(content, encoding="utf-8")
        print(f"Built {file}")
