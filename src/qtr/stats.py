"""Performance statistics and tests that guard against data mining.

* Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012): probability
  that the true Sharpe exceeds a benchmark, given sample length, skewness
  and kurtosis.
* Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): the PSR against
  the Sharpe one would expect from the best of N tried variants by luck
  alone. Every note reports how many variants were tried.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649


def summary(r: pd.Series, periods: int = 12) -> dict[str, float]:
    """Annualised return, volatility, Sharpe, max drawdown and hit rate."""
    r = r.dropna()
    ann_ret = float(r.mean() * periods)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods))
    wealth = (1 + r).cumprod()
    mdd = float(-(wealth / wealth.cummax() - 1).min())
    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "max_drawdown": mdd,
        "hit_rate": float((r > 0).mean()),
        "months": len(r),
    }


def t_stat(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))))


def probabilistic_sharpe(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """PSR with per-period Sharpe ratios (not annualised)."""
    r = r.dropna()
    sr = r.mean() / r.std(ddof=1)
    g3 = skew(r)
    g4 = kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(len(r) - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected maximum of n_trials per-period Sharpe ratios under the null."""
    if n_trials <= 1:
        return 0.0
    return float(sr_std * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
                           + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(r: pd.Series, trial_sharpes: list[float]) -> float:
    """DSR of `r` given the per-period Sharpe ratios of all variants tried."""
    n = len(trial_sharpes)
    sr_std = float(np.std(trial_sharpes, ddof=1)) if n > 1 else 0.0
    return probabilistic_sharpe(r, expected_max_sharpe(n, sr_std))


def per_period_sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std(ddof=1))
