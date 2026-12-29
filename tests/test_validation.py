"""Exercise the research and reporting path with deterministic, unlicensed fixtures."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

import build
from research import inputs, market, risk, validation
from research import r2000_yz as yz


class PortfolioTests(unittest.TestCase):
    def test_legacy_delisting_and_reload(self):
        panel = pd.DataFrame(
            {"ret": [0.1, np.nan, 0.1, np.nan], "dlret": [-0.5, -0.4, np.nan, np.nan]}
        )
        for _ in range(2):
            market.normalize_legacy(panel)
            np.testing.assert_allclose(panel.ret, [-0.45, -0.4, 0.1, np.nan])

    def test_ciz_total_returns_remain_unchanged(self):
        panel = pd.DataFrame({"ret": [-0.45, 0.05, np.nan]})
        pd.testing.assert_series_equal(market.total_returns(panel), panel.ret)

    def test_impossible_ties_are_flagged(self):
        for values in [[1] * 100, [0] * 3 + [1] * 94 + [2] * 3]:
            panel = pd.DataFrame({"permno": range(100), "t": 2021, "x": values})
            with self.assertWarnsRegex(RuntimeWarning, "disjoint"):
                self.assertIsNone(yz.legs(panel, "x"))

    def test_legs_expand_and_remain_disjoint(self):
        x = [0] * 3 + [1] * 19 + list(range(2, 80))
        lab = yz.legs(pd.DataFrame({"permno": range(100), "t": 2021, "x": x}), "x")
        low, high = [set(lab[lab.dec == d].permno) for d in [1, 10]]
        self.assertTrue(min(len(low), len(high)) >= 5)
        self.assertTrue(low.isdisjoint(high))
        self.assertTrue(set(range(22)) <= low)

    def test_first_loss_and_recovery(self):
        path = risk.wealth_path([-20, 25, 10, -10])
        np.testing.assert_allclose(path.wealth, [0.8, 1, 1.1, 0.99])
        np.testing.assert_allclose(path.drawdown_pct, [-20, 0, 0, -10], atol=1e-10)
        for r in [[np.nan], [-101], []]:
            with self.assertRaises(ValueError):
                risk.wealth_path(r)

    def test_historical_tail_and_constant_ratio(self):
        row = risk.risk_summary(pd.Series(range(-10, 11)))
        self.assertAlmostEqual(row["var95_pct"], 9)
        self.assertAlmostEqual(row["es95_pct"], 9.5)
        self.assertTrue(np.isnan(risk.ratio(pd.Series([1.0, 1.0, 1.0]))))


class InferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(403)
        self.f = pd.DataFrame(
            rng.normal(size=(144, 4)), index=validation.MONTHS, columns=validation.C4
        )
        self.r = pd.DataFrame(rng.normal(size=(144, 2)), index=self.f.index, columns=["a", "b"])

    def test_trailing_windows_exclude_future_months(self):
        before = risk.rolling(self.r.a, self.f)
        self.r.iloc[-1, 0] += 10
        after = risk.rolling(self.r.a, self.f)
        pd.testing.assert_frame_equal(before.iloc[:-1], after.iloc[:-1])
        for w in (12, 36):
            key = f"alpha_{w}"
            self.assertEqual(before[key].isna().sum(), w - 1)
            self.assertAlmostEqual(after[key].iloc[-1], yz.nw(self.r.a.tail(w), self.f.tail(w))[0])
        with self.assertRaises(ValueError):
            risk.rolling(self.r.a, self.f.iloc[::-1])

    def test_joint_hac_equals_separate_fits(self):
        x = np.column_stack([np.ones(len(self.f)), self.f])
        a, t = yz.intercept_stats(x, self.r.values, hac=True)
        np.testing.assert_allclose(
            np.stack((a, t), axis=1), [yz.nw(self.r[c], self.f) for c in self.r]
        )

    def test_block_draws_preserve_dependence_and_seed(self):
        self.r["b"] = -self.r.a

        def draw():
            return yz.bootstrap(self.r, self.f, validation.C4, 50, block=6, hac=True, seed=80)

        obs, maxima, counts = draw()
        self.assertAlmostEqual(obs[0], -obs[1])
        self.assertTrue(set(counts) <= {0, 2})
        np.testing.assert_array_equal(maxima, draw()[1])

    def test_reject_bad_bootstrap_panels(self):
        for values in [self.r.iloc[::-1], self.r.shift(), self.r.iloc[:-1]]:
            with self.assertRaises(ValueError):
                yz.bootstrap(values, self.f, validation.C4, 5)
        for block in [0, 145]:
            with self.assertRaises(ValueError):
                yz.bootstrap(self.r, self.f, validation.C4, 5, block=block)

    def test_later_data_cannot_change_selection(self):
        self.r["a"] += 1
        initial = validation.selection(self.r, self.f)
        self.r.loc["2023-01":, "b"] += 10
        changed = validation.selection(self.r, self.f)
        pd.testing.assert_frame_equal(initial.iloc[:3], changed.iloc[:3])
        self.assertEqual(set(changed.selected), {"a"})
        later = changed.query("period == 'subsequent' and portfolio == 'winner'").iloc[0]
        self.assertEqual((later.months, later["rank"]), (36, 2))

    def test_synthetic_portfolios_to_chart(self):
        rng = np.random.default_rng(571)
        months = pd.period_range("2014-07", periods=48, freq="M")
        crsp = pd.DataFrame(
            {
                "month": months.repeat(100),
                "permno": np.tile(np.arange(100), 48),
                "ret": rng.normal(0, 0.01, 4800),
                "me_lag": 100,
            }
        )
        panel = pd.DataFrame(
            {"permno": np.tile(np.arange(100), 4), "t": np.repeat(np.arange(2014, 2018), 100)}
        )
        spreads = {}
        for signal in yz.MAIN:
            panel[signal] = rng.normal(size=len(panel))
            ew, _ = yz.port_returns(crsp, yz.legs(panel, signal))
            spreads[signal] = (ew[10] - ew[1]) * yz.SGN[signal]
        r = pd.DataFrame(spreads)
        f = self.f.loc[months]
        obs, maxima, _ = yz.bootstrap(r, f, validation.C4, 50)
        scores = pd.DataFrame(
            {
                "signal": r.columns,
                "alpha": [yz.nw(r[c], f)[0] for c in r],
                "adjusted_p": [np.mean(maxima >= abs(t)) for t in obs],
            }
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "signals.csv"
            scores.to_csv(path, index=False)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            chart = build.chart(rows)
        self.assertEqual(len(rows), 20)
        self.assertIn(f"{scores.alpha.max():+.2f}%", chart)


class ProvenanceTests(unittest.TestCase):
    def test_previous_archive_cannot_fill_new_input_gaps(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "project_data.zip"
            for index, skip in enumerate([set(), {"crsp_monthly.csv"}]):
                with ZipFile(archive, "w") as z:
                    for name in inputs.REQUIRED["project_data"] - skip:
                        z.writestr(name, "test")
                if not index:
                    inputs.extract(archive, root / "first")
                else:
                    with self.assertRaisesRegex(ValueError, "crsp_monthly"):
                        inputs.extract(archive, root / "first")

    def test_check_both_weights_vintage_and_months(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "signals").mkdir()
            frame = pd.DataFrame({"month": validation.MONTHS, "s08": 1})
            for path in inputs.stage_files(work, "signals"):
                frame.to_csv(path, index=False)
            (work / "signals.json").write_text(
                json.dumps(inputs.record(work, "signals", "original"))
            )
            inputs.verify(work, "signals", "original")
            with self.assertRaises(ValueError):
                inputs.verify(work, "signals", "different")
            for w in ["ew", "vw"]:
                path = work / f"signals/longshort_{w}_r2000.csv"
                for changed in [frame.assign(s08=2), frame.iloc[::-1], frame.iloc[1:]]:
                    changed.to_csv(path, index=False)
                    with self.assertRaises(ValueError):
                        inputs.verify(work, "signals", "original")
                frame.to_csv(path, index=False)
