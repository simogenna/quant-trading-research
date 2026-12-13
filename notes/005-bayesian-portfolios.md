# 005 · Can Bayesian estimation rescue mean-variance?

*Figures from the December 2026 run, monthly data 1926-2026. Live tables:
[`results/005`](../results/005/summary.md).*

## Question

DeMiguel, Garlappi & Uppal (2009) showed that estimated mean-variance portfolios rarely beat
equal weights out of sample. Do Bayesian and shrinkage estimators close the gap?

## Bottom line

**They narrow the gap but do not close it.** Over 90 years out of sample, no estimator beats 1/N
on Sharpe ratio.

- **Bayes-Stein shrinkage helps:** it halves the shortfall of plug-in mean-variance (from −0.05
  to −0.03) and cuts turnover.
- **Minimum variance does best on risk:** with Ledoit-Wolf covariance, it ignores expected
  returns altogether. It delivers the best certainty-equivalent return and the smallest
  drawdown.

The lesson: estimating means is the problem, so shrink them hard or leave them out.

## Method

- **Data:** 10 US industries, monthly, 1926-2026. Out of sample from July 1936 (1,084 months).
- **Portfolio rules:** rolling 120-month estimation window, monthly rebalancing, long-only,
  risk aversion 5, 10 bp costs.
- **Estimators:**
  - sample moments
  - Bayes-Stein means (Jorion, 1986)
  - Ledoit-Wolf covariance shrinkage towards constant correlation
  - Bayesian predictive covariance under a diffuse prior (Klein & Bawa, 1976)
  - minimum variance

## Results

| Portfolio | Sharpe | CEQ | Max drawdown | Turnover / month | Largest weight |
|---|---|---|---|---|---|
| Equal weight (1/N) | **0.58** | 3.0% | 52.6% | 0.02 | 10% |
| Sample mean-variance | 0.52 | 2.0% | 56.0% | 0.15 | 65% |
| Bayes-Stein means | 0.55 | 2.9% | 53.5% | 0.11 | 54% |
| Bayes-Stein + Ledoit-Wolf | 0.55 | 2.9% | 53.8% | 0.11 | 55% |
| Bayesian predictive | 0.53 | 2.1% | 55.4% | 0.15 | 63% |
| Minimum variance (Ledoit-Wolf) | 0.57 | **3.3%** | **49.8%** | 0.04 | 62% |

![Bayesian portfolios](../docs/005_bayesian_portfolios.png)

- **The data call for heavy shrinkage.** On average, Bayes-Stein moves 59% of the way to the
  common mean. Ledoit-Wolf moves 45% of the way to the structured covariance.
- **The predictive covariance changes little.** With 120 months and 10 assets, accounting for
  parameter uncertainty scales the covariance by about 11%, which barely moves the weights.

## What it means for portfolio construction

1. **Do not feed sample means to an optimiser.** Shrink them, or use risk-based portfolios.
2. **Covariance shrinkage is cheap and robust.** It pays off mainly through lower turnover and
   drawdowns.
3. **Concentration remains the weak spot.** Even the Bayesian portfolios put more than half the
   weight in one industry. Position limits or a Black-Litterman prior anchored on market
   weights are the practical fix.
