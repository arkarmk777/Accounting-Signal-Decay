# Accounting Signal Decay in US Small Caps

[![Research checks](https://github.com/arkarmk777/Accounting-Signal-Decay/actions/workflows/tests.yml/badge.svg)](https://github.com/arkarmk777/Accounting-Signal-Decay/actions/workflows/tests.yml) &nbsp; Python 3.12 · CRSP · Compustat · Empirical asset pricing

**[Open the live dashboard](https://arkarmk777.github.io/Accounting-Signal-Decay/)** · [Download the offline explorer](https://github.com/arkarmk777/Accounting-Signal-Decay/raw/refs/heads/main/docs/index.html) · [Research design](docs/methods.md) · [Reproduce the study](docs/replication.md) · [Aggregate data](evidence/)

## Does asset age still predict returns?

**In the equal-weighted small-cap proxy, 17 of 20 signals pointed in the published direction. Only asset age passed the original 5% multiple-testing threshold.** Its estimated monthly alpha stayed near 1% when I changed the stock weights or started in the publication year. Neither alternative cleared the same threshold.

I replicated 20 accounting signals from Yan & Zheng (2017) and built a Russell 2000 proxy from CRSP and Compustat. The strongest signal, S08, measures accumulated depreciation relative to net property, plant and equipment (DPACT/PPENT).

| Asset age in the small-cap proxy | Months | Gross monthly alpha | NW t | Adjusted p |
|---|---:|---:|---:|---:|
| Equal weight, 2014–2025 | 144 | 1.13% | 3.16 | **0.0134** |
| Value weight, 2014–2025 | 144 | 0.99% | 2.69 | 0.1006 |
| Equal weight, 2017–2025 | 108 | 0.97% | 2.33 | 0.1897 |
| Value weight, 2017–2025 | 108 | 0.74% | 1.72 | 0.6988 |

Each row uses monthly rebalancing and a Carhart four-factor regression. The t-statistics use Newey–West standard errors with four lags. The adjusted p-values use the maximum absolute OLS t-statistic across 20 signals in 10,000 joint bootstrap draws per row. [See all 14 sensitivity checks](evidence/sensitivity.csv).

**Try the comparison.** In [Overview](https://arkarmk777.github.io/Accounting-Signal-Decay/#overview), change the start date and stock weights. In [Costs](https://arkarmk777.github.io/Accounting-Signal-Decay/#case), compare charging a higher borrow fee with excluding smaller companies. All five views also run offline. Download the HTML file or [extract the full project](https://github.com/arkarmk777/Accounting-Signal-Decay/archive/refs/heads/main.zip) and open `docs/index.html`.

![Monthly Carhart alphas for the 20 equal-weighted signals in the Russell 2000 proxy. Asset age leads at 1.13%.](docs/signal-alpha.svg)

## How stable was the result?

- **Replication.** Across the [20 historical estimates](evidence/replication.csv), signed monthly alphas correlated 0.998 with the paper. Mean absolute error was 2.43 basis points per month. The [value-weighted proxy](evidence/benchmark.csv) tracked IWM with a 0.995 monthly return correlation and 2.21% annualized tracking error over 144 months.
- **Inference.** Resampling six-month blocks raised S08's adjusted p from 0.0134 to 0.0184. Using Newey–West t-statistics throughout that bootstrap raised it to 0.0811. Expanding the original OLS test to all 158 complete strategies across four universes and two weighting schemes gave 0.0920.
- **Selection.** I ranked the 20 signals by equal-weighted monthly alpha through 2022 and kept the winner. [S08 fell from first to fourth](evidence/selection.csv), with alpha declining from 1.17% (t = 2.89) in 2014–2022 to 0.65% (t = 1.03) in 2023–2025. I designed this split after seeing the full sample, so it measures historical stability.
- **Diversification.** Across 2014–2025, dropping S08 lowered composite alpha from 0.226% (t = 2.04) to 0.178% (t = 1.67). Sorting S08 [within industries](evidence/industry.csv) reduced its own alpha to 0.80% (t = 3.28).

## How much did implementation matter?

Higher DPACT/PPENT ratios can indicate older assets. The strategy buys the highest decile and shorts the lowest. With annual rebalancing, the [long leg](evidence/legs.csv) contributed 0.23 percentage points of monthly alpha and the short side contributed 0.83. This makes borrowing fees and availability central to the result.

| Annual rebalance | Gross | 0.5% annual borrow | 2% annual borrow | 5% annual borrow |
|---|---:|---:|---:|---:|
| [Monthly alpha](evidence/borrow.csv) | 1.06% | 0.92% | 0.80% | 0.55% |
| Newey–West t | 2.45 | 2.12 | 1.83 | 1.26 |

Net scenarios assume a 0.50% one-way trading cost. The headline 1.13% uses monthly rebalancing. Annual rebalancing lets portfolio weights drift and cuts [measured turnover](evidence/turnover.csv) across both legs from 476% to 243% per year.

At 0.5% annual borrow, the [modeled net spread](evidence/risk.csv) had 17.67% annualized volatility, a 0.50 Sharpe ratio and a worst month of −14.70%. Its largest drawdown reached −20.39% in September 2020. During 2023–2025, estimated monthly net alpha was 0.41% (t = 0.63) and compounded wealth fell 1.42%. Alpha adjusts for factor exposures, so it can be positive even when wealth falls.

![Compounded net wealth rose from $1 to $2.42 in 2014–2025. Drawdown reached 20.39% in September 2020.](docs/net-risk.svg)

The [wealth illustration](docs/methods.md#7-measure-portfolio-risk) assumes one dollar long and one dollar short per dollar of capital. It excludes margin constraints, financing, market impact and extra costs from resetting leg sizes.

### What if borrowing is expensive for only some stocks?

I flagged the smallest quarter of shorted companies by June market capitalization at formation. These stocks accounted for an average of 25.17% of short exposure. In the [stress tests](evidence/lending.csv), all other stocks cost 0.5% annually to borrow.

| Assumption for flagged stocks | Average annual fee across short leg | Monthly net alpha | NW t | Max drawdown |
|---|---:|---:|---:|---:|
| 0.5% annual fee | 0.50% | 0.92% | 2.12 | −20.39% |
| 5% annual fee | 1.63% | 0.83% | 1.90 | −21.17% |
| 12% annual fee | 3.39% | 0.68% | 1.57 | −22.36% |
| Unavailable, reallocate weight | 0.50% | 0.88% | 2.05 | −17.80% |

Exclusion changes holdings and raises annual turnover from 243.3% to 246.4%. Its smaller drawdown depends on which stocks remained. The scenarios use assumed borrowing conditions because historical fee and availability data were unavailable.

### Did macro conditions help?

The [macro model](evidence/macro.csv) explained 46.8% of market return variation relative to the historical-mean benchmark in the 2023–2025 test period when it used same-month information. With lagged predictors, out-of-sample R² fell to 0.74%. The [asset-age alpha difference](evidence/regimes.csv) between rising-rate and other months also had a small t-statistic of −0.38. These results give little support for timing the trade with rates.

## Run the project

Rebuild the charts and run the release checks using only the included tables and the Python 3.12 standard library.

```bash
python build.py
python -m unittest discover -s tests -p "test_release.py" -v
```

After installing the [numerical dependencies](requirements.txt), try the complete stock-to-alpha calculation on synthetic data.

```bash
python -m research demo
python -m research test
```

The [code guide](docs/architecture.md) traces the path from stock screens to the dashboard. The [reproduction guide](docs/replication.md) covers the full study. Raw market data, security-level returns and holdings stay outside the release.

## Scope

This is a QF600 empirical asset pricing project. The universe approximates Russell 2000 membership using May market-cap ranks 1,001–3,000. I selected DPACT/PPENT using the same 2014–2025 sample used to evaluate its costs. The estimates describe a historical backtest with assumed fees. A forward test would need new observations and measured borrowing costs.

**Reference** · Yan & Zheng (2017), *Fundamental Analysis and the Cross-Section of Stock Returns: A Data-Mining Approach*, Table 6. Data sources include CRSP and Compustat via WRDS, the Kenneth French Data Library and FRED.
