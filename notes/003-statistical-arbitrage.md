# 003 · Statistical arbitrage on industry portfolios

*Figures from the December 2026 run, daily data 1970-2026. Live tables:
[`results/003`](../results/003/summary.md).*

## Question

Does classic pairs trading (Gatev, Goetzmann & Rouwenhorst, 2006) earn a premium on US industry
portfolios after costs? Has it decayed?

## Bottom line

**No, and the reason is instructive.** Pairs trading on industries loses money even before
costs: −0.9% a year gross and −1.1% net, with a t-statistic of −2.8.

Industry spreads trend instead of reverting, because industries show momentum (Moskowitz &
Grinblatt, 1999). The mean reversion that pairs trading harvests lives in individual stocks,
through bid-ask bounce and liquidity shocks. Averaging stocks into industry portfolios removes
it.

## Method

- **Pair selection:**
  - Formation windows of 12 months, each followed by 6 months of trading, out of sample and
    non-overlapping.
  - In each formation window, all 1,176 pairs of the 49 industries are ranked by distance
    between normalised prices.
  - The 10 closest pairs that also pass an Engle–Granger cointegration test are kept.
- **Trading rule:**
  - Open a position when the spread is two standard deviations from its formation mean.
  - Close it when the spread crosses zero.
  - Each trade is dollar-neutral and costs 5 bp per leg.
- **Variants, all reported:** no cointegration filter, and an entry threshold of 1.5 standard
  deviations.
- **Code check:** a unit test plants a mean-reverting pair in simulated data. The strategy finds
  it and profits, so the negative result is not a sign error.

## Results

| Configuration | Return | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| **Cointegrated, entry 2.0 (primary)** | −1.1% | 3.0% | −0.37 | 48.6% |
| Cointegrated, entry 1.5 | −1.2% | 3.2% | −0.38 | 51.7% |
| Distance only, entry 2.0 | −0.7% | 2.4% | −0.31 | 36.4% |
| Distance only, entry 1.5 | −0.8% | 2.5% | −0.32 | 39.8% |

![Pairs trading](../docs/003_statarb.png)

- **By decade:** the only positive decade is the 2000s, with a Sharpe ratio of 0.14.
- **Cointegration filter:** the filter makes results worse, not better. Pairs that look
  cointegrated over 12 months do not stay so; Food and Aircraft is one example.
- **Market exposure:** the strategy is uncorrelated with the market (correlation 0.05), so its
  losses are not a hidden beta.

## What it means

1. **Pairs trading needs stock-level data and fast mean reversion.** The selected industry pairs
   have a median half-life of 9 days in the formation window, but that does not persist into
   the trading window.
2. **An in-sample statistical test is a weak guide out of sample.** Passing cointegration did not
   predict trading profits.
3. **Next step:** repeat at stock level within industries, with point-in-time constituents to
   avoid survivorship bias.
