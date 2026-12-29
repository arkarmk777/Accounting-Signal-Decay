"""Check published evidence, sign conventions and offline artifacts without WRDS."""

from statistics import correlation, mean
import unittest
import xml.etree.ElementTree as ET

import build


class ReleaseTests(unittest.TestCase):
    def test_replication(self):
        rows = build.read_table("replication")
        self.assertEqual(len({r["signal"] for r in rows}), 20)
        paper = [float(r["paper_alpha"]) for r in rows]
        replica = [float(r["replica_alpha"]) for r in rows]
        self.assertAlmostEqual(correlation(paper, replica), 0.998, places=3)
        self.assertAlmostEqual(mean(map(abs, replica)), 0.65503, places=5)

    def test_panel_and_bootstrap(self):
        rows = build.read_table("signals")
        self.assertEqual(len(rows), 160)
        for group in build.read_table("bootstrap"):
            series = [r for r in rows if all(r[k] == group[k] for k in ["universe", "weight"])]
            self.assertEqual(len({r["signal"] for r in series}), 20)
            tested = [float(r["adjusted_p"]) for r in series if r["adjusted_p"]]
            self.assertEqual(len(tested), int(group["n_signals"]))
            self.assertAlmostEqual(min(tested), float(group["p_max"]))
            self.assertTrue(all(0 <= p <= 1 for p in tested))

    def test_proxy_headline(self):
        rows = [
            r
            for r in build.read_table("signals")
            if r["universe"] == "r2000" and r["weight"] == "ew"
        ]
        self.assertEqual([r["signal"] for r in rows if float(r["adjusted_p"]) < 0.05], ["s08"])
        self.assertEqual(sum(float(r["alpha"]) > 0 for r in rows), 17)
        self.assertAlmostEqual(mean(float(r["alpha"]) for r in rows), 0.22591322)
        self.assertAlmostEqual(max(float(r["alpha"]) for r in rows), 1.13341218)

    def test_cost_calculator_matches_every_scenario(self):
        for r in build.read_table("costs"):
            model = build.cost_model(r["implementation"])
            trading = float(r["one_way_cost"].split("%")[0]) if "%" in r["one_way_cost"] else 0
            fee = float(r["borrow_fee"].split("%")[0]) if "%" in r["borrow_fee"] else 0
            expected = model["gross"] - trading * model["slope"] - fee / 12
            self.assertAlmostEqual(expected, float(r["c4_alpha_pct_m"]), places=7)
            v0, v50, v100 = model["variance"]
            z = trading / 0.5
            variance = v0 * (z - 1) * (z - 2) / 2 - v50 * z * (z - 2) + v100 * z * (z - 1) / 2
            self.assertAlmostEqual(expected / variance**0.5, float(r["t"]), places=7)

    def test_break_even(self):
        model = build.cost_model("annual rebalance")
        fee = 12 * (model["gross"] - 0.5 * model["slope"])
        self.assertAlmostEqual(fee, 11.584946, places=5)

    def test_generated_files_are_current(self):
        files = build.build()
        ET.fromstring(files["docs/signal-alpha.svg"])
        self.assertNotIn("__DATA__", files["docs/index.html"])
        for name, content in files.items():
            self.assertTrue((build.ROOT / name).read_text(encoding="utf-8") == content, name)

    def test_no_stock_level_columns(self):
        for file in (build.ROOT / "evidence").glob("*.csv"):
            fields = set(build.read_table(file.stem)[0])
            self.assertFalse(
                fields.intersection({"gvkey", "permno", "permco", "cusip", "ticker", "ret"})
            )

    def test_winner_labels_follow_the_data(self):
        rows = [
            r
            for r in build.read_table("signals")
            if r["universe"] == "r2000" and r["weight"] == "ew"
        ]
        next(r for r in rows if r["signal"] == "s30").update(alpha="1.21", adjusted_p="0.0123")
        chart = build.chart(rows)
        for label in ["AQS / SALE has the highest", "AQS / SALE   +1.21%", "adjusted p = 0.0123"]:
            self.assertIn(label, chart)
        self.assertNotIn("DPACT", chart)

    def test_sensitivity_designs(self):
        rows = build.read_table("sensitivity")
        self.assertEqual(len(rows), 13)
        self.assertEqual({(r["draws"], r["seed"]) for r in rows}, {("10000", "0")})
        pvals = {
            (r["family"], r["start"], r["statistic"], r["block_months"]): float(r["adjusted_p"])
            for r in rows
        }
        self.assertEqual(len(pvals), 13)
        self.assertEqual(pvals["proxy_ew", "2014-01", "OLS", "1"], 0.0134)
        self.assertEqual(pvals["proxy_ew", "2014-01", "NW4", "6"], 0.0811)
        self.assertEqual(pvals["proxy_ew", "2017-01", "OLS", "1"], 0.1897)
        self.assertEqual(pvals["all_both", "2014-01", "OLS", "1"], 0.092)
        for r in rows:
            if r["statistic"] == "NW4":
                self.assertAlmostEqual(float(r["observed_t"]), float(r["nw_t"]))

    def test_microcap_sample_counts(self):
        rows = [r for r in build.read_table("signals") if int(r["months"]) != 144]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(
                (row["universe"], row["signal"], row["months"], row["adjusted_p"]),
                ("micro", "s30", "102", ""),
            )
        for c in build.read_table("coverage"):
            self.assertEqual(int(c["fixed_count"]), 19 if c["universe"] == "micro" else 20)

    def test_retrospective_rank_and_coverage(self):
        winners = [r for r in build.read_table("selection") if r["portfolio"] == "winner"]
        self.assertEqual(
            [(r["selected"], r["months"], r["rank"]) for r in winners],
            [("s08", "108", "1"), ("s08", "36", "4"), ("s08", "144", "1")],
        )
        self.assertEqual(winners[0]["end"], "2022-12")
        self.assertEqual(winners[1]["start"], "2023-01")

    def test_risk_path_agrees_with_summary(self):
        rows = build.read_table("risk_path")
        self.assertEqual(
            [r["month"] for r in rows],
            [f"{y}-{m:02d}" for y in range(2014, 2026) for m in range(1, 13)],
        )
        net = next(
            r for r in build.read_table("risk") if r["scenario"] == "net" and r["period"] == "full"
        )
        self.assertEqual(net["end_wealth"], rows[-1]["wealth"])
        self.assertAlmostEqual(float(net["drawdown_pct"]), -20.39292126)
        peak = 1.0
        for row in rows:
            value = float(row["wealth"])
            peak = max(value, peak)
            self.assertAlmostEqual(float(row["drawdown_pct"]), 100 * (value / peak - 1), places=6)
        for window in [12, 36]:
            for key in ["alpha", "vol", "sharpe"]:
                self.assertEqual(sum(bool(r[f"{key}_{window}"]) for r in rows), 145 - window)
        ET.fromstring(build.risk_chart(rows))
