"""Borrow assumptions are applied before the holding month's return."""

import unittest
import importlib
import pkgutil
import numpy as np
import pandas as pd

import build
import research
from research import lending, config, yz_analysis


class LendingTests(unittest.TestCase):
    def test_formation_ties_and_duplicate_ids(self):
        h = pd.DataFrame(
            dict(permno=range(4), formation_year=2020, decile=1, me_june_musd=[1, 1, 2, 3])
        )
        self.assertEqual(lending.small_names(h).tolist(), [True, True, False, False])
        with self.assertRaises(ValueError):
            lending.small_names(pd.concat([h, h]))

    def test_fees_precede_returns(self):
        weights = pd.Series([0.75, 0.25])
        next_weights, r, t, fee = lending.apply_constraints(
            weights,
            pd.Series([0.0, 1.0]),
            pd.Series(dtype=float),
            pd.Series([True, True]),
            pd.Series([0.5, 12.0]),
        )
        np.testing.assert_allclose(next_weights, [0.6, 0.4])
        self.assertEqual((r, t, fee), (25.0, 1.0, 3.375))

    def test_constraint_charges_both_sides_of_reallocation(self):
        w = pd.Series([0.75, 0.25])
        out = lending.apply_constraints(
            w, pd.Series([0.0, 1.0]), w, pd.Series([True, False]), pd.Series([0.5, 12.0])
        )
        self.assertEqual(out[1:], (0.0, 0.5, 0.5))
        np.testing.assert_allclose(out[0], [1, 0])

    def test_missing_and_unavailable_loans(self):
        w = pd.Series([0.75, 0.25])
        for obs, fees in [
            ([False, False], [0.5, 12]),
            ([True, True], [0.5, np.nan]),
            ([True, True], [-1, 0.5]),
        ]:
            with self.assertRaises(ValueError):
                lending.apply_constraints(w, w, w, pd.Series(obs), pd.Series(fees))

    def test_flat_fee_matches_main_cost_study(self):
        rows = {r["scenario"]: r for r in build.read_table("lending")}
        net = next(
            r for r in build.read_table("risk") if r["scenario"] == "net" and r["period"] == "full"
        )
        for field in ["alpha", "nw_t", "drawdown_pct", "months"]:
            self.assertAlmostEqual(float(net[field]), float(rows["flat"][field]))
        self.assertLess(float(rows["severe"]["alpha"]), float(rows["expensive"]["alpha"]))
        self.assertEqual(rows["unavailable"]["targeted_pct"], rows["unavailable"]["omitted_pct"])
        self.assertGreater(
            float(rows["unavailable"]["turnover_pct"]), float(rows["flat"]["turnover_pct"])
        )

    def test_research_modules_import_without_accounts(self):
        for mod in pkgutil.iter_modules(research.__path__):
            importlib.import_module("research." + mod.name)
        self.assertEqual(set(yz_analysis.SIG), set(config.MAIN))
