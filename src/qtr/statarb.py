"""Pairs trading (statistical arbitrage).

Method, after Gatev, Goetzmann & Rouwenhorst (2006), with a cointegration filter:
1. Formation window: normalise cumulative return indices to 1 and rank all
   pairs by the sum of squared distances (SSD); keep pairs whose spread also
   passes an Engle-Granger cointegration test.
2. Trading window: open when the spread's z-score (formation mean and
   standard deviation) exceeds the entry threshold, close when it crosses
   zero or the window ends. Long the cheap leg, short the rich one, equal
   dollar amounts, costs charged on every leg traded.
3. Roll forward: windows are non-overlapping, so every trade is out of sample.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

EG_CRITICAL_5PCT = -3.37   # Engle-Granger, two variables, constant (MacKinnon, 2010)


def adf_tstat(x: np.ndarray) -> float:
    """t-statistic of b in  dx_t = a + b x_{t-1} + e  (Dickey-Fuller, no lags)."""
    x = np.asarray(x, dtype=float)
    dx, lag = np.diff(x), x[:-1]
    X = np.column_stack([np.ones(len(lag)), lag])
    coef, *_ = np.linalg.lstsq(X, dx, rcond=None)
    resid = dx - X @ coef
    s2 = resid @ resid / (len(dx) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return float(coef[1] / se)


def engle_granger(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Hedge ratio from OLS of log y on log x, and ADF t-stat of the residual."""
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[1]), adf_tstat(y - X @ coef)


def half_life(spread: np.ndarray) -> float:
    """Mean-reversion half-life (days) from an AR(1) fit of the spread."""
    s = np.asarray(spread, dtype=float)
    X = np.column_stack([np.ones(len(s) - 1), s[:-1]])
    coef, *_ = np.linalg.lstsq(X, np.diff(s), rcond=None)
    b = coef[1]
    return float(-np.log(2) / np.log(1 + b)) if -1 < b < 0 else np.inf


def select_pairs(prices: pd.DataFrame, n_pairs: int = 10, coint: bool = True) -> list[tuple]:
    norm_p = prices / prices.iloc[0]
    logp = np.log(prices)
    scored = []
    for a, b in combinations(prices.columns, 2):
        ssd = float(((norm_p[a] - norm_p[b]) ** 2).sum())
        scored.append((ssd, a, b))
    scored.sort()
    chosen = []
    for ssd, a, b in scored:
        if coint:
            _, t = engle_granger(logp[a].to_numpy(), logp[b].to_numpy())
            if t > EG_CRITICAL_5PCT:
                continue
        chosen.append((a, b, ssd))
        if len(chosen) == n_pairs:
            break
    return chosen


def trade_pair(form: pd.DataFrame, trade: pd.DataFrame, a: str, b: str,
               entry: float = 2.0, cost_bps: float = 5.0) -> pd.Series:
    """Daily returns of one pair over the trading window (fully out of sample)."""
    nf = form[[a, b]] / form[[a, b]].iloc[0]
    spread_f = nf[a] - nf[b]
    mu, sd = spread_f.mean(), spread_f.std()
    # continue the normalised indices into the trading window
    rets = trade[[a, b]].pct_change().fillna(trade[[a, b]].iloc[0] / form[[a, b]].iloc[-1] - 1)
    idx = nf.iloc[-1] * (1 + rets).cumprod()
    z = ((idx[a] - idx[b]) - mu) / sd
    pos = np.zeros(len(z))           # +1: long a / short b; -1: short a / long b
    state = 0
    for i, zi in enumerate(z.to_numpy()):
        if state == 0:
            if zi > entry:
                state = -1
            elif zi < -entry:
                state = 1
        elif (state == 1 and zi >= 0) or (state == -1 and zi <= 0):
            state = 0
        pos[i] = state
    held = np.r_[0, pos[:-1]]        # signal at close t, position held over t+1
    pnl = held * (rets[a].to_numpy() - rets[b].to_numpy()) / 2   # $1 gross per pair, 0.5 per leg
    trades = np.abs(np.diff(np.r_[0, held, 0]))[:len(held)]
    pnl -= trades * 2 * 0.5 * cost_bps / 1e4
    return pd.Series(pnl, index=trade.index)


def backtest(prices: pd.DataFrame, formation: int = 252, trading: int = 126,
             n_pairs: int = 10, entry: float = 2.0, cost_bps: float = 5.0,
             coint: bool = True) -> pd.DataFrame:
    """Roll non-overlapping formation/trading windows; equal-weight committed capital."""
    out = []
    start = 0
    while start + formation + trading <= len(prices):
        form = prices.iloc[start:start + formation].dropna(axis=1)
        trade = prices.iloc[start + formation:start + formation + trading][form.columns].dropna(axis=1)
        form = form[trade.columns]
        pairs = select_pairs(form, n_pairs, coint)
        if pairs:
            pnl = pd.concat([trade_pair(form, trade, a, b, entry, cost_bps) for a, b, _ in pairs],
                            axis=1, sort=True)
            out.append(pd.DataFrame({"ret": pnl.mean(axis=1), "n_pairs": len(pairs),
                                     "active": (pnl != 0).mean(axis=1)}))
        start += trading
    return pd.concat(out) if out else pd.DataFrame(columns=["ret", "n_pairs", "active"])


def prices_from_returns(r: pd.DataFrame) -> pd.DataFrame:
    return (1 + r.fillna(0)).cumprod()
