# Research design

[Overview](../README.md) · [Reproduction guide](replication.md)

## 1. Verify the original sample

The benchmark consists of 20 selected rows from Table 6 of Yan & Zheng (2017). The signal IDs retain their paper ranks, so gaps are intentional. The [replication table](../evidence/replication.csv) stores both the paper and reconstructed high-minus-low Carhart alphas. Two additional candidate substitutions in the data scripts are excluded throughout the headline analysis.

From July 1963 to December 2013, I sorted eligible US common stocks at the 10th and 90th percentiles, kept tied values together and computed long–short returns. The signed alpha correlation was 0.998 across the 20 estimates. After orienting each trade in the published direction, the mean replicated alpha was 0.655% per month versus 0.666% in the paper. Correlation after sign alignment was 0.965. These are cross-sectional comparisons of estimates. Most series span 606 months, while debt issuance and acquisitions have shorter histories.

## 2. Build the small-cap test

1. Rank eligible companies at the end of May by the combined market capitalization of their share classes. Use ranks 1,001–3,000 for the proxy. Repeat the tests in the top 1,000, the microcap tail and the broad eligible universe.
2. Form portfolios in June using the prior calendar year's fiscal-year-end data. Exclude financial firms, June prices below $1 and firms with fewer than two years on Compustat.
3. Use average ranks to keep ties together, require at least 50 observations and expand the extreme groups to include at least 5% of the sample on each side. Skip a formation group with a warning when ties prevent two disjoint legs of the required size. Hold from July through June. Equal weights reset monthly in the main study. Value weights use prior-month capitalization.
4. Multiply each high-minus-low return by the sign of the paper's alpha. A positive aligned alpha therefore supports the published direction. Average available aligned returns each month for the composite.

Legacy CRSP returns compound the regular return with the delisting return when both exist. A delisting-only observation keeps that return. If neither exists, the observation stays missing. Legacy pulls preserve the regular return separately to avoid double counting. CIZ monthly total returns already include delistings.

The [proxy check](../evidence/benchmark.csv) compares monthly value-weighted proxy returns with IWM. Annualized tracking error is the sample standard deviation of the difference multiplied by the square root of 12. High correlation can coexist with differences in constituents and weights.

The early sample uses percentile cutoffs and the subsequent test uses ranks with a minimum leg size. Universe, dates and sorting conventions all change. The difference between historical and subsequent alphas cannot identify a causal effect of publication. January 2014 starts the post-sample test. January 2017 starts the publication-year sensitivity check.

## 3. Separate signal strength from multiple testing

The Carhart regression models the zero-investment spread using the market excess return, size, value and momentum. Alpha is the intercept in percentage points per month. The six-factor check adds profitability and investment to those regressors, retaining the three-factor size series. With this specification DPACT/PPENT earns an estimated 1.09% monthly alpha (t = 3.09).

The bootstrap removes each fitted intercept and resamples months jointly across the signal panel, keeping cross-signal dependence within a month. Sampling individual months does not preserve serial dependence. Each of 10,000 draws produces a count of absolute OLS t-statistics above 1.96 and the maximum absolute OLS t-statistic. The null comparisons answer different questions.

| Question for the equal-weighted small-cap proxy | Result |
|---|---|
| How often did random draws produce at least the observed count of one? | 53.29% |
| How often did the most extreme result reach the observed maximum absolute t of 3.465? | 1.34% |

A single nominal discovery was common under the null. A discovery that extreme was unusual. The family-wise adjustment covers these 20 signals separately for each universe and weighting. It excludes the broader search that led to their publication. The microcap bootstrap uses 19 complete histories because S30 has missing months. Its blank adjusted p-value indicates insufficient coverage. S30 has 102 observations in microcaps. The equal-weighted microcap composite averages 19 or 20 signals each month and earns 0.586% monthly alpha (t = 2.31). Holding [19 complete signals](../evidence/coverage.csv) throughout produces 0.542% (t = 2.15).

### How much does the test design matter?

The [sensitivity table](../evidence/sensitivity.csv) reports the fraction of null maxima at least as large as the absolute observed S08 statistic. Each design starts with seed 0 and takes 10,000 draws. The comparisons are exploratory and share the same observations.

- **Dependence over time.** Resample blocks of 1, 3, 6 or 12 consecutive months. Choose each starting month uniformly with replacement, wrap at the sample end and truncate to the original length. Each draw applies the same indices to the factors and all zero-alpha series. Repeat the OLS test from 2014 and from 2017.
- **Choice of statistic.** For individual months and six-month blocks, also use a four-lag Newey–West t-statistic in the observed sample and every simulated sample. The adjusted p-values increase to 0.0750 and 0.0811.
- **Size of the search.** Test the equal-weighted S08 estimate against the maximum across both weighting schemes in the proxy (40 series, p = 0.0292) and across all universes and weights (158 complete series, p = 0.0920). The separate value-weighted test changes the target and uses its own 20-series family (p = 0.1006).

None of these adjustments covers every choice made during the study or the original paper's signal search.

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

The [research engine](../research/tcost_report.py) fits the regression on each net return series. For a fixed sample and design matrix, the OLS intercept is linear in returns. The offline explorer recovers the trading-cost slope from the gross and 50-basis-point cases and subtracts the constant monthly borrow fee. With the same regressors, residuals vary linearly with trading costs and a constant borrow fee changes only the intercept. The Newey–West variance of the intercept is therefore quadratic in trading cost. The explorer recovers that curve from the 0, 50 and 100 basis point scenarios. Automated tests compare both alpha and t against all 26 saved scenarios. At 50 basis points one-way, the annual strategy's estimated alpha reaches zero at an 11.58% annual borrow fee. Statistical significance weakens much earlier.

Borrow fees are constant assumptions. The simulation omits hard-to-borrow constraints, recalls, capacity, financing, market impact and taxes. The strongest signal was selected using the test window itself. A credible next step is to freeze the rules and evaluate a fresh sample with stock-specific lending quotes and contemporaneous data vintages.

## 6. Check selection over time

[Rank the 20 signals](../evidence/selection.csv) by their sign-aligned monthly Carhart intercept in the equal-weighted proxy over January 2014–December 2022. Break exact ties by signal ID. Hold the selected rule fixed and evaluate it over January 2023–December 2025. The later rank describes how the original winner compared with the other 19 signals. No reselection takes place. Also compare the equal-weighted composite with and without this winner in each window.

This test uses gross monthly rebalancing. S08 ranked first during selection and fourth during the subsequent 36 months. The original research already examined all 144 months. This retrospective split cannot establish how a decision made in real time would have performed.

## 7. Measure portfolio risk

The [risk scenarios](../evidence/risk.csv) use annual S08 rebalancing. Compare gross returns with two net spreads at 50 basis points one-way and either 0.5% or 2% annual borrow. The later window slices the ongoing strategy and resets the starting wealth to $1. It carries the existing positions into January 2023 without charging another opening trade.

- **Capital.** Assume one dollar long and one dollar short per dollar of capital. Each leg resets its notional monthly at no extra cost while weights within the leg drift between annual resets. Multiply wealth by one plus the monthly spread in decimal units. Drawdown equals current wealth divided by the highest wealth so far, minus one. Include the starting balance in the peak.
- **Dispersion.** Annualized volatility equals the sample monthly standard deviation times the square root of 12. The Sharpe ratio uses the mean monthly spread divided by its standard deviation, multiplied by the square root of 12. The spread is already self-financing, so no additional cash return is deducted.
- **Tail losses.** Monthly historical 95% value at risk is the negative fifth percentile of returns. Expected shortfall is the negative average of returns at or below that percentile. The short window has very few observations in its tail.
- **Rolling estimates.** The [monthly path](../evidence/risk_path.csv) uses 0.5% annual borrow. Each estimate uses the trailing 12 or 36 observations through that month. Shorter histories stay blank. A 12-month Carhart regression estimates five parameters with only 12 observations, so individual points can be noisy.
- **Market conditions.** [State averages](../evidence/risk_states.csv) split the same months by the lagged bill-rate change and separately by the sign of contemporaneous market excess returns. These are descriptive comparisons. The market return becomes known only at month-end.

## 8. Vary borrowing conditions across stocks

The [lending scenarios](../evidence/lending.csv) apply hypothetical fees to individual stocks. The original data do not contain historical stock-loan quotes. The test asks how much the strategy depends on one part of the short portfolio. It does not estimate the true relationship between size and borrow cost.

1. Use June market equity at each formation date. Flag short-leg firms at or below the 25th percentile, keeping ties together. For January–June 2014 use the June 2013 formation. Do not use future company size to classify earlier trades.
2. Keep the long portfolio fixed. Set the annual fee on unflagged stocks to 0.5%. Test 0.5%, 5% and 12% on flagged stocks. Weight the fees by beginning-of-month short weights, then divide by 12 for the monthly charge.
3. In the unavailability scenario, remove flagged stocks and reallocate their weight proportionally among the remaining shorts. Charge turnover on the difference from the previous month's executed, drifted weights. Stop if no eligible stock remains.
4. Deduct 50 basis points per dollar traded on both legs. Include opening trades in returns and omit them from the annual turnover summary. Refit Carhart alpha and the four-lag Newey–West t-statistic on each 144-month net spread.

The weighted fee is the arithmetic mean of monthly portfolio-weighted annual rates. Exclusion removes 25.17% of the original short weight on average. Market impact, partial fills, recalls and changing intramonth availability remain outside the model. The 5% and 12% inputs are hypothetical stress levels.
