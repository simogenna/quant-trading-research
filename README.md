# Quant Trading Research

![tests](https://github.com/simogenna/quant-trading-research/actions/workflows/tests.yml/badge.svg)
![research](https://github.com/simogenna/quant-trading-research/actions/workflows/research.yml/badge.svg)

This repository covers the core toolkit of a quant analyst or strategist:

- volatility models and Value at Risk
- regime detection
- statistical arbitrage
- machine learning for return prediction
- Bayesian portfolio construction

Every method is implemented from first principles in Python and tested on decades of real
market data. Each note answers a practical question for a risk desk or an investment
committee, and reports the answer even when it is "this does not work".

**Living research.** Every month on the 5th, GitHub Actions downloads the latest data from
Kenneth French's library and reruns every note. It then commits updated tables and charts.
No number in [`results/`](results) is typed by hand.

## Research notes

| # | Question | Methods | Note | Results |
|---|---|---|---|---|
| 001 | Which volatility model forecasts risk best, and which VaR survives backtesting from 1990 to 2026? | GJR-GARCH-t (MLE), EWMA, HAR, historical / parametric / filtered HS VaR, Monte Carlo 10-day VaR, Kupiec & Christoffersen tests | [note](notes/001-volatility-and-var.md) | [tables](results/001/summary.md) |
| 002 | Can a regime model, read in real time, keep an investor out of bear markets? | Gaussian hidden Markov model (Baum–Welch from scratch), filtered vs smoothed probabilities | [note](notes/002-hmm-regimes.md) | [tables](results/002/summary.md) |
| 003 | Does pairs trading earn a premium on industry portfolios? | Distance method, Engle–Granger cointegration, half-life, Gatev et al. trading rules | [note](notes/003-statistical-arbitrage.md) | [tables](results/003/summary.md) |
| 004 | Does machine learning beat a simple momentum rule in industry rotation? | Ridge, gradient boosting, walk-forward with embargo, rank IC, permutation importance | [note](notes/004-ml-industry-rotation.md) | [tables](results/004/summary.md) |
| 005 | Can Bayesian estimation rescue mean-variance optimisation? | Bayes-Stein means, Ledoit-Wolf shrinkage, Bayesian predictive covariance, 1/N benchmark | [note](notes/005-bayesian-portfolios.md) | [tables](results/005/summary.md) |

## Findings so far

### 001 · Asymmetric GARCH forecasts volatility best, but 99% VaR still fails
GJR-GARCH-t beats EWMA, GARCH, HAR and rolling windows; every Diebold–Mariano statistic is
above 6. Even so, no one-day 99% VaR model reaches the 1% exception rate: all of them give
about 1.5%. Filtered historical simulation adapts within days. In 2008 it had 4 exceptions,
against 22 for plain historical simulation.

![VaR exceptions](docs/001_var_exceptions.png)

### 002 · Regime models cut crash losses, not risk-adjusted returns
A two-state hidden Markov model, read in real time, limited the 2008 loss to −14%. Buy and
hold lost −45%. Its Sharpe ratio is no better than buy and hold, however, and a 40-week trend
rule does the same job.

![Regimes](docs/002_regimes.png)

### 003 · Pairs trading on industries loses money, even before costs
The Sharpe ratio is −0.37 over 1970-2026. Industries trend rather than revert, so statistical
arbitrage belongs at stock level.

![Pairs trading](docs/003_statarb.png)

### 004 · In industry rotation, the signal is momentum and ML adds risk control
Gradient boosting earns the same return as the momentum rule. Its Sharpe ratio is higher
(0.45 vs 0.38) because volatility and drawdowns are lower. Permutation importance confirms
momentum as the dominant feature.

![ML rotation](docs/004_ml_rotation.png)

### 005 · Bayesian estimators narrow the gap with 1/N but do not beat it
Over 90 years out of sample, shrinkage halves the Sharpe shortfall of plug-in mean-variance
and cuts turnover. Minimum variance gives the best certainty-equivalent return and the
smallest drawdown.

![Bayesian portfolios](docs/005_bayesian_portfolios.png)

## Research standards

1. **Out of sample only.** Models are re-estimated on past data with expanding or rolling
   windows. Regime probabilities are filtered, never smoothed. ML training labels are embargoed.
2. **Pre-specified primary test.** The main configuration is fixed in advance, and every
   variant tried is reported.
3. **Multiple testing.** The Deflated Sharpe Ratio (Bailey & López de Prado, 2014) discounts
   the best result for the number of variants tried.
4. **Costs.** Every strategy pays transaction costs on turnover.
5. **Statistical tests, not eyeballing.** The notes use these tests:
   - Kupiec and Christoffersen for VaR
   - Diebold–Mariano for forecasts
   - t-statistics on rank IC
   - results by sub-period
6. **Tests on known answers.** Unit tests check that each method recovers what was planted in
   simulated data:
   - GARCH parameters
   - hidden regimes
   - a cointegrated pair
   - a predictive signal

   They also check that the vectorised variance filter matches a plain loop.

## How AI is used

The code and notes were written with an AI coding assistant, under my direction. I chose
the questions, methods, benchmarks and standards, and I checked every result.

The safeguards are built into the process. Every number in the notes comes from files that
the pipeline generates. The tests check each method on simulated data with known answers.
Anything that looked too good was investigated before it was written up. This is how I use
AI in investment work: to move faster, never to replace verification.

## Code

| Module | What it does |
|---|---|
| `qtr.data` | Kenneth French downloader and parser (daily, weekly, monthly, industries) with local cache |
| `qtr.volatility` | EWMA, GARCH / GJR-GARCH with Student-t by maximum likelihood, HAR, QLIKE, Diebold–Mariano, VaR and backtests, Monte Carlo simulation |
| `qtr.regimes` | Gaussian HMM: Baum–Welch, filtered and smoothed probabilities, simulation |
| `qtr.statarb` | ADF and Engle–Granger tests, half-life, pair selection, pairs-trading backtest |
| `qtr.ml` | Feature panel, walk-forward training with embargo, long-short evaluation, permutation importance |
| `qtr.bayes` | Bayes-Stein, Ledoit-Wolf, Bayesian predictive covariance, mean-variance and minimum-variance weights |
| `qtr.stats` | Performance statistics, Probabilistic and Deflated Sharpe Ratio |
| `qtr.research` | One module per note; `qtr.pipeline` runs them all |

```bash
pip install -e ".[dev]"
pytest -q                     # offline tests, including a full pipeline run on synthetic data
python -m qtr.pipeline        # downloads public data and regenerates results/ and docs/
python -m qtr.pipeline 003    # one note only
```

## Data

All data are public and free, from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

- daily and monthly US market returns and the risk-free rate
- 10- and 49-industry portfolios

Raw downloads are cached in `data/`, which is git-ignored.

## References

- Bailey, D. & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio
  Management*, 40(5).
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review*,
  39(4).
- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of
  Financial Econometrics*, 7(2).
- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal Versus Naive Diversification.
  *Review of Financial Studies*, 22(5).
- Gatev, E., Goetzmann, W. & Rouwenhorst, K. G. (2006). Pairs Trading. *Review of Financial
  Studies*, 19(3).
- Glosten, L., Jagannathan, R. & Runkle, D. (1993). On the Relation between the Expected Value
  and the Volatility of the Nominal Excess Return on Stocks. *Journal of Finance*, 48(5).
- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of
  Financial Studies*, 33(5).
- Hamilton, J. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series.
  *Econometrica*, 57(2).
- Jorion, P. (1986). Bayes-Stein Estimation for Portfolio Analysis. *Journal of Financial and
  Quantitative Analysis*, 21(3).
- Ledoit, O. & Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *Journal of
  Portfolio Management*, 30(4).
- Moskowitz, T. & Grinblatt, M. (1999). Do Industries Explain Momentum? *Journal of Finance*,
  54(4).
- Patton, A. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies.
  *Journal of Econometrics*, 160(1).

## Author

**Simone Genna**, Investment Analyst, Private Markets & Quant ·
[LinkedIn](https://www.linkedin.com/in/simone-genna)
