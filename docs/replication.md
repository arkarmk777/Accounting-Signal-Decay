# Reproduction guide

[Overview](../README.md) · [Research design](methods.md)

## Explore without a data account

Use the [live dashboard](https://arkarmk777.github.io/Accounting-Signal-Decay/) or open [index.html](index.html) directly in a modern browser after extracting the repository. The entire explorer is embedded in that file. The [code guide](architecture.md) maps the source modules to the results. It makes no network requests. GitHub's file viewer displays the HTML source.

Run commands from the repository root with Python 3.12. To regenerate the explorer and both charts from the committed aggregate tables, use the standard library.

```bash
python build.py
python -m unittest discover -s tests -p "test_release.py" -v
```

The first command prints a signed alpha correlation of 0.998 and a mean aligned small-cap alpha of 0.226%. The release checks validate the tables, cost calculator and generated files.

## Run the numerical tests

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. Use `python -m research demo` to print a small synthetic example with 100 stocks, 48 months and 250 draws. It writes no files. Use `python -m research test` for the numerical and release checks. A separate browser check exercises all five dashboard views, filters and exported CSV content.

```bash
python -m pip install playwright==1.51.0
python -m playwright install chromium
python tests/explorer_browser.py
```

GitHub Actions runs the complete suite without WRDS credentials. A synthetic stock panel goes through annual sorts, portfolio returns, regressions, a seeded joint bootstrap, CSV output and chart generation. Other fixtures check legacy and CIZ returns, infeasible ties, lagged weights, Newey–West estimates against statsmodels, window boundaries, compounding and stale inputs.

## Rebuild the portfolios

Use a local working directory named `private/`. The full research run requires three licensed-data archives. Keep each ZIP intact, with CSV files at its root. Use a clean working directory for each new data vintage. Never commit this folder.

| Archive | Build script | Purpose |
|---|---|---|
| `yz_data_paper.zip` | [pull_yz_data.py](../research/pull_yz_data.py) | CRSP, CCM, Compustat, factors and size groups for the historical replication |
| `r2000_data.zip` | [pull_r2000_data.py](../research/pull_r2000_data.py) | Proxy membership, signals, prices, returns, factors, macro series and ETF benchmark |
| `project_data.zip` | [pull_data.py](../research/pull_data.py) | CRSP, market factors and FRED series for the separate 23-portfolio macro study |

If all three files are already available locally, skip the downloads. Otherwise, use an authorized WRDS account, a network connection and access to the relevant datasets. These commands run the data pulls from inside the ignored directory.

```bash
python -m pip install -r requirements-wrds.txt
mkdir -p private
cd private
python ../research/pull_yz_data.py --period paper
python ../research/pull_r2000_data.py
python ../research/pull_data.py
cd ..
```

Launch the pipeline and inspect the aggregate export.

```bash
python research/run.py
python research/export.py
git diff --no-index evidence private/export
```

The comparison returns status 1 if there are differences. The export uses ten significant digits and leaves the committed evidence untouched. The original project archives reproduced all 21 aggregate CSVs at this precision. Later database revisions, especially FRED vintages and return histories, can change estimates. The WRDS downloads require authentication and were not part of this offline verification.

Each pipeline run extracts the required archives into a fresh temporary directory. The pipeline checks required filenames and validates the order of all 144 months in both weighting panels for each universe, the factor file and the costs series. Local JSON manifests record the archive digest, relevant outputs and dependencies. Export verifies all six stages before writing the tables. If a file changes, repeat the affected stage and any dependent stages. Use a fresh working directory when changing the data vintage or research code.

For a partial rebuild, use `python research/run.py --stage signals` or replace `signals` with a stage below. Use `--work PATH` on both scripts to point to an alternative input directory. The export destination can be changed with `--out PATH`.

| Stage | Processing | Local output |
|---|---|---|
| `history` | Historical replication, size groups and bootstrap with seed 20261026 | `history/` |
| `signals` | Four stock universes, 10,000 draws with seed 0, industry and time splits | `signals/`, `robustness/` |
| `costs` | Rebuild both S08 legs, apply fees and test partial borrow restrictions | `inputs/`, `costs/` |
| `validation` | Reuse completed signals and costs for the bootstrap comparisons, chronological split, proxy check and portfolio risk | `validation/` |
| `regimes` | Reuse the completed signals stage and compare rate regimes with and without COVID | `link*/`, `scan*/`, `inventory/`, `figures/` |
| `macro` | Fit the 2014–2022 training design and evaluate 2023–2025 | `S3/` |

To also run the slower Markov-switching, alternative-sample and economic-value checks, use `python research/run.py --stage macro --extended`. S1 trains through December 2023. S2 drops the COVID window from that training sample. S3 trains through December 2022. S4 drops COVID from S3 training. The extended models are optional for the portfolio results. The optional [liquidity data pull](../research/pull_tcost_data.py) is separate from the assumed-cost analysis.

## Read the exported evidence

All alphas are percentage points per month. A value of 0.23 represents 23 basis points. EW means equal stock weights and VW means prior-month market-value weights.

| Tables | How to read them |
|---|---|
| [Replication](../evidence/replication.csv) | Original high-minus-low direction, paper rank ID, accounting formula and available months |
| [Signals](../evidence/signals.csv) · [Composites](../evidence/composites.csv) | Subsequent aligned alphas, Newey–West t-statistics and six-factor checks |
| [Bootstrap](../evidence/bootstrap.csv) | Counts, maximum absolute OLS t, empirical p-values and the simulated 95th percentile |
| [Windows](../evidence/windows.csv) · [Industry](../evidence/industry.csv) | Publication-year split and within-industry sorts |
| [Macro](../evidence/macro.csv) · [Regimes](../evidence/regimes.csv) | Test-set R² and RMSE, macro-adjusted alpha (a2), conditional alphas and Holm-adjusted differences |
| [Costs](../evidence/costs.csv) · [Borrow](../evidence/borrow.csv) · [Break-even](../evidence/break_even.csv) | Rebalance schedule, one-way fee, annual stock-loan fee and resulting alpha |
| [Legs](../evidence/legs.csv) · [Turnover](../evidence/turnover.csv) | Each leg's own alpha before shorting, average constituents and annual two-sided turnover |
| [Sensitivity](../evidence/sensitivity.csv) | Test family, target, sample, statistic, block size, seed, draw count and adjusted p |
| [Selection](../evidence/selection.csv) | Early winner, later rank and composite with and without that winner |
| [Coverage](../evidence/coverage.csv) · [Benchmark](../evidence/benchmark.csv) | Available signals, fixed-membership estimates and the proxy comparison with IWM |
| [Risk](../evidence/risk.csv) · [Monthly path](../evidence/risk_path.csv) · [States](../evidence/risk_states.csv) | Compounded wealth, drawdowns, trailing estimates, downside risk and conditional spread averages |
| [Lending](../evidence/lending.csv) | Size-based fee and availability assumptions, short weight affected, estimated implementation costs and risk |
