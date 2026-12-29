# Do accounting signals survive in small-cap stocks?

**17 of 20 signals pointed in the published direction. Only one passed a 5% multiple-testing threshold.** That gap is the central finding of this study of US small-cap equities from January 2014 through December 2025.

I replicated 20 accounting signals from Yan & Zheng (2017), built a Russell 2000 proxy from CRSP and Compustat, and tested whether the strongest result survived changes in weighting, industry composition, interest rates and trading costs.

![Monthly Carhart alphas for 20 signals in the equal-weighted Russell 2000 proxy. DPACT/PPENT leads at 1.13% with adjusted p of 0.0134.](docs/signal-alpha.svg)

**Explore the results.** Download the repository, extract it and open [docs/index.html](docs/index.html) in a browser. Switch from equal to market-value weights, then raise the annual borrow fee from 0.5% to 5%. The explorer runs offline without Python or a data subscription.

[Research design](docs/methods.md) · [Reproduction guide](docs/replication.md) · [Aggregate results](evidence/)

## What held up?

| Test | Estimate | Interpretation |
|---|---:|---|
| [Original sample, July 1963–December 2013](evidence/replication.csv) | 0.998 correlation | Signed monthly Carhart alphas closely tracked the paper's estimates across 20 selected signals. |
| [Small-cap composite, 2014–2025](evidence/composites.csv) | 0.23% monthly, t = 2.04 | Equal weighting produced a stronger estimate than value weighting at 0.04%, t = 0.27. |
| [Composite from publication year, 2017–2025](evidence/windows.csv) | 0.23% monthly, t = 1.71 | The point estimate barely changed. The shorter window offered weaker statistical evidence. |
| [Asset age, 2014–2025](evidence/signals.csv) | 1.13% monthly, t = 3.16 | DPACT/PPENT was the only equal-weighted small-cap signal to clear the bootstrap test, with adjusted p = 0.0134. |
| [Asset age sorted within industries](evidence/industry.csv) | 0.80% monthly, t = 3.28 | Industry composition explained part of the spread. |

Alphas are historical gross monthly Carhart intercepts. The reported t-statistics use Newey–West standard errors with four lags. The [10,000-draw bootstrap](evidence/bootstrap.csv) uses OLS t-statistics and adjusts for the selected signal family within each universe and weighting scheme.

### What did the strongest signal capture?

DPACT/PPENT divides accumulated depreciation by net property, plant and equipment. Higher ratios can indicate older assets. The strategy buys the highest decile and shorts the lowest. With annual rebalancing, [the long leg](evidence/legs.csv) contributed 0.23 percentage points of monthly alpha and shorting the low-ratio firms contributed 0.83. That makes borrow availability and fees central to interpreting the result.

| Annual rebalance | Gross | 0.5% annual borrow | 2% annual borrow | 5% annual borrow |
|---|---:|---:|---:|---:|
| [Monthly alpha](evidence/borrow.csv) | 1.06% | 0.92% | 0.80% | 0.55% |
| Newey–West t | 2.45 | 2.12 | 1.83 | 1.26 |

Net scenarios assume a 0.50% one-way trading cost. The headline 1.13% uses monthly rebalancing. Annual rebalancing lets portfolio weights drift and cuts [measured turnover](evidence/turnover.csv) across both legs from 476% to 243% per year.

### Did macro conditions help?

The [macro model](evidence/macro.csv) explained 46.8% of market return variation relative to the historical-mean benchmark in the 2023–2025 test period when it used same-month information. With lagged predictors, out-of-sample R² fell to 0.74%. The [asset-age alpha difference](evidence/regimes.csv) between rising-rate and other months also had a small t-statistic of −0.38. These results give little support for timing the trade with rates.

## Run the project

The included tables support the explorer and seven checks with the Python 3.12 standard library.

```bash
python build.py
python -m unittest discover -s tests -p "test_release.py" -v
```

For numerical tests and a full rebuild, see the [reproduction guide](docs/replication.md). The repository includes portfolio construction, factor regressions, bootstrapping, macro models and cost simulations in [research/](research/). Raw market data, security-level returns and holdings stay outside the release.

## Scope

This is a QF600 empirical asset pricing project. The universe approximates Russell 2000 membership using May market-cap ranks 1,001–3,000. I selected DPACT/PPENT using the same 2014–2025 sample used to evaluate its costs. The estimates describe a historical backtest with assumed fees. A forward test would need new observations and measured borrowing costs.

**Reference** · Yan & Zheng (2017), *Fundamental Analysis and the Cross-Section of Stock Returns: A Data-Mining Approach*, Table 6. Data sources include CRSP and Compustat via WRDS, the Kenneth French Data Library and FRED.
