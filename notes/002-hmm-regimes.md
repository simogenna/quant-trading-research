# 002 · Market regimes with a hidden Markov model

*Figures from the December 2026 run, weekly data to October 2026. Live tables:
[`results/002`](../results/002/summary.md).*

## Question

Can a regime model keep an investor out of the worst equity markets without giving up too
much return? The model is estimated only on past data and read in real time.

## Bottom line

**A regime model is a risk tool, not a return engine.**

- **Crisis losses roughly halve:** −14% instead of −45% in 2007-09, and −12% instead of −25% in
  the Covid crash.
- **The cost is return:** the two-state HMM gives up about a third of the excess return, so its
  Sharpe ratio (0.53) is no better than buy and hold (0.55).
- **A simpler rule does as well:** a plain 40-week trend rule does the same job at least as well.

## Data and method

- **Data and estimation:** weekly US market excess returns from 1963. A Gaussian HMM, written
  from scratch with Baum–Welch estimation, is re-estimated every January from 1975 on all
  earlier weeks.
- **Real-time probabilities only.** Each week the *filtered* probability of the turbulent state
  decides next week's exposure: the market or T-bills. The filtered probability uses data up to
  that week only. The *smoothed* probabilities that most tutorials plot use future data: they
  look far better and cannot be traded (see the second chart).
- **Primary rule, fixed in advance:** two states, out of the market when the turbulent
  probability is above 50%.
- **Variants:** a 70% threshold and three states, both reported.
- **Costs:** every switch pays 5 bp.

## Results

| Strategy | Excess return | Volatility | Sharpe | Max drawdown | Time invested |
|---|---|---|---|---|---|
| Buy and hold | 9.1% | 16.4% | 0.55 | 58.7% | 100% |
| **HMM, 2 states (primary)** | 6.0% | 11.3% | 0.53 | 38.4% | 74% |
| HMM, 2 states, 70% | 6.6% | 12.4% | 0.54 | 42.6% | 82% |
| HMM, 3 states | 7.6% | 13.6% | 0.56 | 40.0% | 88% |
| Trend, 40-week average | 6.6% | 11.8% | 0.56 | 33.9% | 77% |
| Volatility target 15% | 8.2% | 15.4% | 0.53 | 46.2% | — |

| Episode | Buy and hold | HMM primary | Trend |
|---|---|---|---|
| 1987 crash | −24.4% | −11.7% | −13.2% |
| Dot-com bust | −41.0% | −32.6% | −22.7% |
| Global financial crisis | −44.9% | −14.4% | −9.2% |
| Covid crash | −25.4% | −12.5% | −12.5% |
| 2022 bear market | −18.8% | −12.1% | −8.7% |

![Regimes](../docs/002_regimes.png)
![Filtered vs smoothed](../docs/002_filtered_vs_smoothed.png)

The latest model finds two states:

| State | Annual volatility | Average duration |
|---|---|---|
| Calm | 11% | 39 weeks |
| Turbulent | 26% | 13 weeks |

The rule switches about four times a year. At the end of October 2026, the probability of the
turbulent state was 4%.

## What it means for allocation

- **Use regime probabilities to size risk**, through de-risking, hedging or rebalancing bands,
  not to predict returns.
- **Prefer the simplest rule that does the job.** Here trend is as effective as the HMM and
  easier to explain to a committee.

## Limits

- Gaussian emissions.
- All-or-nothing exposure.
- A one-week implementation lag.
