# 004 · Machine learning for industry rotation

*Figures from the December 2026 run, monthly data to October 2026. Live tables:
[`results/004`](../results/004/summary.md).*

## Question

Does a nonlinear model (gradient boosting) extract more from standard signals than a linear
model or the plain momentum rule?

## Bottom line

**The signal is momentum; machine learning mostly adds risk control.**

- **Same predictive power:** all three approaches predict next-month industry returns with a
  rank IC of about 0.05, which is highly significant (t ≈ 5).
- **No extra alpha from boosting:** gradient boosting earns the same return as the momentum rule
  (difference 0.0% a year, t = −0.03).
- **Lower risk instead:** boosting's higher Sharpe ratio (0.45 against 0.38) comes from lower
  volatility and drawdowns.
- **Linear is enough:** Ridge regression does as well as boosting.

## Method

- **Data:** 49 US industries, monthly, 1926-2026.
- **Features:** 12-1 month momentum, last-month reversal, 12-month volatility, 36-month beta and
  the volatility trend. All are ranked across industries every month.
- **Training:** walk-forward retraining every January from 1975. A one-month embargo makes sure
  no training label overlaps the test month.
- **Portfolio:** long the top 5 and short the bottom 5 industries. Costs are 10 bp on turnover.
- **Feature importance:** permutation importance. The model is trained before 2000 and tested on
  2000-2012.

## Results

| Model | Net return | Gross return | Volatility | Sharpe | Max drawdown | Rank IC (t) | Turnover / month |
|---|---|---|---|---|---|---|---|
| Ridge regression | 8.8% | 11.3% | 18.7% | 0.47 | 52.7% | 0.055 (5.2) | 2.1 |
| Gradient boosting | 8.2% | 10.9% | 18.2% | 0.45 | 50.9% | 0.050 (5.0) | 2.3 |
| Momentum rule | 8.2% | 9.5% | 21.6% | 0.38 | 68.2% | 0.050 (4.4) | 1.1 |

| Sharpe by period | 1975-1999 | 2000-2012 | 2013-today |
|---|---|---|---|
| Ridge regression | 0.65 | 0.13 | 0.57 |
| Gradient boosting | 0.74 | 0.11 | 0.37 |
| Momentum rule | 0.62 | 0.03 | 0.51 |

![ML rotation](../docs/004_ml_rotation.png)

- **Which signals matter:** shuffling momentum destroys most of the model's skill. Volatility
  trend and reversal add a little, and beta adds nothing.
- **The cost of trading:** the models trade twice as much as the momentum rule. Gross of costs
  they are 1.4-1.8 points a year ahead, and trading costs (2.5-2.7 points) eat all of it.
- **A weak period for everyone:** 2000-2012, which includes the 2009 momentum crash, is weak for
  every approach.

## What it means

1. **Start from the economic signal.** Use ML to combine and risk-manage signals, not to
   discover them.
2. **Judge models net of turnover.** A better gross IC can disappear in trading costs.
3. **Next steps:** add turnover penalties, and test on stock-level data and international
   industries.
