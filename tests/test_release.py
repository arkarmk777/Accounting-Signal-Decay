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
