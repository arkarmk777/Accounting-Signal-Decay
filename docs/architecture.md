# From stock returns to the dashboard

[Overview](../README.md) · [Methods](methods.md) · [Reproduction](replication.md)

## Entry points

Run the commands from the repository root. The module interface wraps the existing scripts, so earlier reproduction commands still work.

| Command | Inputs | Output |
|---|---|---|
| `python -m research build` | Published tables and presentation source | Standalone HTML and two SVG charts |
| `python -m research demo` | Seeded synthetic panel | 20 illustrative estimates printed to the terminal |
| `python -m research test` | Fixtures and aggregate evidence | Numerical and release checks |
| `python -m research run --work private` | Three licensed archives | Local intermediate files and manifests |
| `python -m research export --work private` | Verified stage outputs | 21 aggregate CSVs in `private/export` |

## Where to inspect each decision

| Question | Source |
|---|---|
| Which signals, factor models, seeds and dates are used? | [Study configuration](../research/config.py) |
| How are delistings and formation ties handled? | [Return normalization](../research/market.py) and [portfolio construction](../research/portfolios.py) |
| How is the historical design different? | [Historical replication](../research/yz_analysis.py) uses percentile cutoffs and allows partial histories. [Recent tests](../research/r2000_yz.py) use average ranks and a minimum leg size. |
| Which calculations are shared across tests? | [Regression and bootstrap functions](../research/inference.py) and [validation experiments](../research/validation.py) |
| How does a stock affect portfolio costs? | [Opening weights and drift](../research/implementation.py), [lending constraints](../research/lending.py) and [cost reports](../research/tcost_report.py) |
| How are risk and wealth defined? | [Risk calculations](../research/risk.py) |
| Which data can enter the public release? | [Input checks](../research/inputs.py), [stage runner](../research/run.py) and [aggregate export](../research/export.py) |

Raw stock returns and the common cost function use decimal fractions. Regressions on the recent sample use monthly percentage points. The lending module converts annual percentage quotes to decimal fees before applying the common cost function. The historical model runs in decimal units and converts its intercepts to percentage points for reporting.

## Maintaining the presentation

Edit the [HTML](../presentation/explorer.html), [stylesheet](../presentation/explorer.css) or [dashboard behavior](../presentation/explorer.js). The [builder](../build.py) embeds all three alongside the selected tables so the downloadable file works offline. Rebuild and commit the generated files together. The [workflow](../.github/workflows/tests.yml) checks that builds are reproducible and exercises the interactive dashboard in Chromium.

The [public dashboard](https://arkarmk777.github.io/Accounting-Signal-Decay/) is a release snapshot on the `gh-pages` branch. Updates on `main` are tested independently before publication. To publish a reviewed release, start from a clean checkout of the tested main commit. The following commands copy only the self-contained HTML file to a temporary worktree for the existing publishing branch. Keep the branch's `.nojekyll` file.

```bash
git fetch origin gh-pages
git worktree add --detach ../signal-site origin/gh-pages
git show HEAD:docs/index.html > ../signal-site/index.html
git -C ../signal-site add index.html
git -C ../signal-site diff --cached --stat
git -C ../signal-site commit -m "Publish reviewed explorer"
git -C ../signal-site push origin HEAD:gh-pages
git worktree remove ../signal-site
```

Check the Pages deployment in Actions and open the live site after it succeeds. View-specific links use `#overview`, `#signals`, `#validation`, `#case` and `#risk`. Navigation and filters work without a server.
