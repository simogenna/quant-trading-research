# 001 · Volatility forecasting and Value at Risk

*Figures from the December 2026 run, daily data to October 2026. Live tables:
[`results/001`](../results/001/summary.md).*

## Question

Which volatility model forecasts US equity risk best? And which VaR method survives
regulatory-style backtests through 1990-2026, including 2008, 2020 and 2022?

## Bottom line

- **GJR-GARCH with Student-t shocks is the best volatility forecaster.** It is significantly
  better than EWMA, plain GARCH, HAR and a rolling window. Its edge comes from the leverage
  effect: falling markets raise volatility more than rising ones.
- **No one-day 99% VaR model passes the coverage test.** Every method produces about 1.5% of
  exceptions instead of 1%. Daily equity tails are fatter than even a t distribution allows.
- **Conditional models solve the clustering problem.** Historical simulation fails badly when
  volatility jumps, with 22 exceptions in 2008 alone. Filtered historical simulation cuts that
  to 4 and passes the independence test.

## Data and method

- **Data:** daily US market returns from Kenneth French's library, July 1963 to October 2026.
- **Estimation:** every model is re-estimated each January on all earlier data. Forecasts are
  one day ahead and out of sample from 1990, 9,276 days in all.
- **Forecast loss:** QLIKE (Patton, 2011), which is robust to noise in the squared-return proxy.
  Diebold–Mariano tests compare each model with GJR-GARCH-t.
- **VaR backtests:** Kupiec (is the exception rate right?) and Christoffersen (are exceptions
  independent?).
- **Ten-day VaR:** Monte Carlo simulation from the fitted GJR-GARCH-t, compared with
  square-root-of-time scaling.

## Results

| Volatility model | QLIKE | DM t-stat vs GJR |
|---|---|---|
| GJR-GARCH-t | **1.549** | — |
| GARCH-t | 1.578 | 7.0 |
| EWMA (λ = 0.94) | 1.601 | 7.7 |
| HAR | 1.601 | 6.4 |
| Rolling 22-day | 1.644 | 10.2 |

| 99% one-day VaR | Exceptions (93 expected) | Kupiec p | Christoffersen p | 2008 | 2020 |
|---|---|---|---|---|---|
| Historical simulation, 500 days | 144 | 0.000 | 0.000 | 22 | 11 |
| Normal, EWMA volatility | 183 | 0.000 | 0.014 | 7 | 12 |
| Student-t, GJR-GARCH | 147 | 0.000 | 0.306 | 5 | 6 |
| Filtered historical simulation | 140 | 0.000 | 0.560 | 4 | 6 |

![VaR exceptions](../docs/001_var_exceptions.png)
![Volatility forecasts](../docs/001_vol_forecasts.png)

**At 95%** the picture improves. Filtered historical simulation gives 513 exceptions against
464 expected: it is close to the target (Kupiec p = 0.02) and clearly independent
(p = 0.74).

**Over ten days**, Monte Carlo VaR from the GJR model gave 7 exceptions at 441 month-ends
(4.4 expected). Square-root-of-time scaling gave 10. Simulating the volatility path captures
how losses compound in a crisis.

The latest estimates show the asymmetry clearly. After a negative shock, the impact on
next-day variance is α + γ = 0.15; after a positive shock it is only α = 0.03. Persistence is
0.99.

## What it means for a risk desk

1. **Use conditional volatility (GJR or filtered historical simulation)** rather than a plain
   historical window. It reacts within days, not months.
2. **Add a tail model on top.** Extreme value theory on standardised residuals is the natural
   next step to fix 99% coverage.
3. **For horizons beyond one day, simulate.** Scaling one-day VaR by √10 understates risk when
   volatility is persistent.

## Limits

- **Coverage:** a single index, with daily closes only.
- **Variance proxy:** realised variance is proxied by squared daily returns, because free
  intraday data are not available.
