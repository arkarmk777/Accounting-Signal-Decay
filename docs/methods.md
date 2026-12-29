# Research design

[Overview](../README.md) · [Reproduction guide](replication.md)

## 1. Verify the original sample

The benchmark consists of 20 selected rows from Table 6 of Yan & Zheng (2017). The signal IDs retain their paper ranks, so gaps are intentional. The [replication table](../evidence/replication.csv) stores both the paper and reconstructed high-minus-low Carhart alphas. Two additional candidate substitutions in the data scripts are excluded throughout the headline analysis.

From July 1963 to December 2013, I sorted eligible US common stocks at the 10th and 90th percentiles, kept tied values together and computed long–short returns. The signed alpha correlation was 0.998 across the 20 estimates. After orienting each trade in the published direction, the mean replicated alpha was 0.655% per month versus 0.666% in the paper. Correlation after sign alignment was 0.965. These are cross-sectional comparisons of estimates. Most series span 606 months, while debt issuance and acquisitions have shorter histories.

## 2. Build the small-cap test

1. Rank eligible companies at the end of May by the combined market capitalization of their share classes. Use ranks 1,001–3,000 for the proxy. Repeat the tests in the top 1,000, the microcap tail and the broad eligible universe.
2. Form portfolios in June using the prior calendar year's fiscal-year-end data. Exclude financial firms, June prices below $1 and firms with fewer than two years on Compustat.
3. Use average ranks to keep ties together, require at least 50 observations and expand the extreme groups to include at least 5% of the sample on each side. Hold from July through June. Equal weights reset monthly in the main study. Value weights use prior-month capitalization.
4. Multiply each high-minus-low return by the sign of the paper's alpha. A positive aligned alpha therefore supports the published direction. Average available aligned returns each month for the composite.

The early sample uses percentile cutoffs and the subsequent test uses ranks with a minimum leg size. Universe, dates and sorting conventions all change. The difference between historical and subsequent alphas cannot identify a causal effect of publication. January 2014 starts the post-sample test. January 2017 starts the publication-year sensitivity check.

## 3. Separate signal strength from multiple testing

The Carhart regression models the zero-investment spread using the market excess return, size, value and momentum. Alpha is the intercept in percentage points per month. The six-factor check adds profitability and investment to those regressors, retaining the three-factor size series. With this specification DPACT/PPENT earns an estimated 1.09% monthly alpha (t = 3.09).

The bootstrap removes each fitted intercept and resamples months jointly across the signal panel, keeping cross-signal dependence within a month. Sampling individual months does not preserve serial dependence. Each of 10,000 draws produces a count of absolute OLS t-statistics above 1.96 and the maximum absolute OLS t-statistic. The null comparisons answer different questions.

| Question for the equal-weighted small-cap proxy | Result |
|---|---|
| How often did random draws produce at least the observed count of one? | 53.29% |
| How often did the most extreme result reach the observed maximum absolute t of 3.465? | 1.34% |

A single nominal discovery was common under the null. A discovery that extreme was unusual. The family-wise adjustment covers these 20 signals separately for each universe and weighting. It excludes the broader search that led to their publication. The microcap bootstrap uses 19 complete histories because S30 has missing months. Its blank adjusted p-value indicates insufficient coverage.

## 4. Test alternative explanations

**Industry composition.** Repeat the S08 sorts within Fama–French 12 industries with at least 20 firms, excluding the financial industry. Pool the selected stocks on each side. Unequal group sizes and ties can leave residual industry exposure.

**Rates.** Add demeaned changes in the VIX, credit spread and short rate to the Carhart model. Flag rising-rate months when the prior month's three-month Treasury bill rate exceeds its level a year earlier. Test the change in intercept. DPACT/PPENT's macro-adjusted alpha is 1.21% (t = 3.71), while the regime difference is −0.25 percentage points (t = −0.38).

**Sensitivity to COVID.** Value-weighted inventory growth initially shows a regime shift (Holm-adjusted p = 0.040). Excluding March 2020 through January 2021 raises that p-value to 0.800. This sensitivity limits confidence in the result. The [scan](../evidence/regimes.csv) adjusts separately within each set of 20 tests.

**Prediction.** The separate macro exercise covers the market, ten size portfolios and twelve industries. Its main design fits January 2014–December 2022 and evaluates January 2023–December 2025. Compare same-month and predictive fits against a historical-mean benchmark. The same-month model uses information an investor would not have at the start of the month. Revised macro data and a short test window also limit what can be inferred about real-time forecasts.

## 5. Model implementation costs

For each leg, monthly turnover equals the sum of absolute changes from drifted weights to target weights. Opening the portfolio counts as 100% per leg. Annualized turnover summaries omit the initial build. Annual portfolios start at equal weights, then drift until July. The first partial year starts in January 2014.

With returns and fee rates expressed in percentage points and turnover as a fraction, the cost model is

```text
net spread = gross spread − one-way cost × (long turnover + short turnover) − annual borrow fee / 12
```

The [research engine](../research/tcost_report.py) fits the regression on each net return series. For a fixed sample and design matrix, the OLS intercept is linear in returns. The offline explorer recovers the trading-cost slope from the gross and 50-basis-point cases and subtracts the constant monthly borrow fee. Automated tests check all 26 saved scenarios. At 50 basis points one-way, the annual strategy's estimated alpha reaches zero at an 11.58% annual borrow fee. Statistical significance weakens much earlier.

Borrow fees are constant assumptions. The simulation omits hard-to-borrow constraints, recalls, capacity, financing, market impact and taxes. The strongest signal was selected using the test window itself. A credible next step is to freeze the rules and evaluate a fresh sample with stock-specific lending quotes and contemporaneous data vintages.
