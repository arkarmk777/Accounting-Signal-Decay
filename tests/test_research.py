"""Exercise the research engines on small, deterministic synthetic samples."""

import unittest
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research import r2000_yz as yz
from research import tcost_report as costs


class ResearchTests(unittest.TestCase):
    def test_tied_values_share_a_leg(self):
        panel = pd.DataFrame(
            {"permno": range(100), "t": 2020, "metric": [0] * 14 + list(range(1, 87))}
        )
        legs = yz.legs(panel, "metric")
        self.assertEqual(len(legs[legs.dec == 1]), 14)
        self.assertTrue((legs.loc[legs.permno < 14, "dec"] == 1).all())
        self.assertIsNone(yz.legs(panel.head(49), "metric"))

    def test_july_changes_membership_and_value_weights_use_lagged_cap(self):
        labels = pd.DataFrame(
            {"permno": [1, 2, 1, 2], "t": [2019, 2019, 2020, 2020], "dec": [1, 1, 10, 10]}
        )
        crsp = pd.DataFrame(
            {
                "permno": [1, 2, 1, 2],
                "ret": [0, 0.04, 0, 0.04],
                "me_lag": [1, 3, 1, 3],
                "month": pd.PeriodIndex(["2020-06"] * 2 + ["2020-07"] * 2, freq="M"),
            }
        )
        ew, vw = yz.port_returns(crsp, labels)
        self.assertAlmostEqual(ew.loc["2020-06", 1], 2)
        self.assertAlmostEqual(vw.loc["2020-07", 10], 3)
        self.assertTrue(pd.isna(ew.loc["2020-06", 10]))

    def test_newey_west_matches_statsmodels(self):
        rng = np.random.default_rng(48)
        x = sm.add_constant(rng.normal(size=(144, 4)))
        y = x @ np.arange(5) + rng.normal(size=len(x))
        fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
        b, t, _ = yz.ols_nw(y, x)
        np.testing.assert_allclose(b, fit.params)
        np.testing.assert_allclose(t, fit.tvalues)

    def test_bootstrap_preserves_identical_series(self):
        rng = np.random.default_rng(7)
        factors = pd.DataFrame({"x": rng.normal(size=100)})
        sample = rng.normal(size=100)
        returns = pd.DataFrame({"a": sample, "b": sample})
        _, maximum, count = yz.bootstrap(returns, factors, ["x"], 100)
        self.assertTrue(np.isfinite(maximum).all())
        self.assertTrue(set(count) <= {0, 2})
        np.testing.assert_equal(maximum, yz.bootstrap(returns, factors, ["x"], 100)[1])

    def test_cost_units_and_break_even(self):
        self.assertAlmostEqual(costs.net(1.5, 0.2, 0.3, 0.005, 0.06), 0.75)
        self.assertAlmostEqual(costs.breakeven(lambda fee: costs.net(1, 0, 0, 0, fee)), 0.12)

    def test_drifting_weights_and_rebalancing(self):
        months = pd.period_range("2019-07", periods=2, freq="M")
        holdings = pd.DataFrame({"permno": [1, 2], "decile": 10, "formation_year": 2019})
        rets = pd.DataFrame(
            {"permno": [1, 2, 1, 2], "month": months.repeat(2), "ret": [0.2, 0, 0.2, 0]}
        )
        annual, buy_hold = costs.leg_returns(rets, holdings, 10, months, False)
        monthly, turnover = costs.leg_returns(rets, holdings, 10, months, True)
        self.assertGreater(annual.iloc[1], monthly.iloc[1])
        self.assertAlmostEqual(buy_hold.iloc[1], 0)
        self.assertAlmostEqual(turnover.iloc[1], 1 / 11)
