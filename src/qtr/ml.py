"""Machine learning for cross-sectional return prediction (industry rotation).

Each month, every industry is described by signals known at month-end:
momentum (12-1 months), short-term reversal (last month), volatility (12
months), 36-month beta to the equal-weighted industry average, and the
trend in its volatility. All features are cross-sectionally ranked to [0, 1]
so models compare industries rather than levels. The target is next month's
return in excess of the cross-sectional mean.

Models are retrained every January on all earlier data, with a one-month
embargo so that no training label overlaps the test period. The strategy
buys the top-ranked industries and sells the bottom-ranked, equal weights.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

FEATURES = ["mom_12_1", "rev_1m", "vol_12m", "beta_36m", "vol_trend"]


def build_panel(returns: pd.DataFrame) -> pd.DataFrame:
    r = returns.astype(float)
    mkt = r.mean(axis=1)
    feats = {
        "mom_12_1": (1 + r).rolling(11).apply(np.prod, raw=True).shift(1) - 1,
        "rev_1m": r,
        "vol_12m": r.rolling(12).std(),
        "beta_36m": r.rolling(36).cov(mkt).div(mkt.rolling(36).var(), axis=0),
        "vol_trend": r.rolling(3).std() / r.rolling(12).std(),
    }
    target = r.shift(-1).sub(r.shift(-1).mean(axis=1), axis=0)
    frames = []
    for name, f in feats.items():
        frames.append(f.rank(axis=1, pct=True).stack(future_stack=True).rename(name))
    panel = pd.concat(frames, axis=1)
    panel["target"] = target.stack(future_stack=True)
    panel["fwd_ret"] = r.shift(-1).stack(future_stack=True)
    panel.index.names = ["date", "industry"]
    return panel.dropna(subset=FEATURES)


Model = Callable[[], object]
MODELS: dict[str, Model] = {
    "Ridge regression": lambda: Ridge(alpha=1.0),
    "Gradient boosting": lambda: HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=200, random_state=0),
}


def walk_forward(panel: pd.DataFrame, first_year: int = 1975, n_side: int = 5,
                 cost_bps: float = 10.0) -> dict[str, pd.DataFrame]:
    """Out-of-sample predictions and long-short returns for each model and the
    momentum benchmark (rank of mom_12_1, no estimation)."""
    dates = panel.index.get_level_values("date")
    years = sorted({d.year for d in dates if d.year >= first_year})
    preds = {name: [] for name in [*MODELS, "Momentum rule"]}
    for y in years:
        test = panel[dates.year == y]
        cutoff = pd.Timestamp(f"{y}-01-01") - pd.offsets.MonthEnd(2)   # one-month embargo
        train = panel[(dates <= cutoff)].dropna(subset=["target"])
        if len(train) < 2000 or test.empty:
            continue
        for name, make in MODELS.items():
            m = make().fit(train[FEATURES], train["target"])
            preds[name].append(pd.Series(m.predict(test[FEATURES]), index=test.index))
        preds["Momentum rule"].append(test["mom_12_1"])
    out = {}
    for name, parts in preds.items():
        p = pd.concat(parts).rename("pred")
        df = panel.loc[p.index, ["fwd_ret", "target"]].join(p).dropna(subset=["fwd_ret"])
        out[name] = _long_short(df, n_side, cost_bps)
    return out


def _long_short(df: pd.DataFrame, n_side: int, cost_bps: float) -> pd.DataFrame:
    rows, prev_w = [], None
    for date, g in df.groupby(level="date"):
        g = g.droplevel("date").sort_values("pred")
        w = pd.Series(0.0, index=g.index)
        w.iloc[-n_side:] = 1 / n_side
        w.iloc[:n_side] = -1 / n_side
        turnover = w.abs().sum() if prev_w is None else w.sub(prev_w, fill_value=0).abs().sum()
        gross = float((w * g["fwd_ret"]).sum())
        ic = spearmanr(g["pred"], g["target"]).statistic
        rows.append((date, gross - turnover * cost_bps / 1e4, gross, turnover, ic))
        prev_w = w
    res = pd.DataFrame(rows, columns=["date", "net", "gross", "turnover", "ic"]).set_index("date")
    res.index = res.index + pd.offsets.MonthEnd(1)   # returns are realised next month
    return res


def permutation_importance(panel: pd.DataFrame, train_end_year: int, test_years: int = 10,
                           seed: int = 0) -> pd.Series:
    """Drop in out-of-sample rank IC when each feature is shuffled (gradient boosting)."""
    dates = panel.index.get_level_values("date")
    train = panel[dates.year < train_end_year].dropna(subset=["target"])
    test = panel[(dates.year >= train_end_year) & (dates.year < train_end_year + test_years)]
    test = test.dropna(subset=["target"])
    m = MODELS["Gradient boosting"]().fit(train[FEATURES], train["target"])
    base = spearmanr(m.predict(test[FEATURES]), test["target"]).statistic
    rng = np.random.default_rng(seed)
    out = {}
    for f in FEATURES:
        X = test[FEATURES].copy()
        X[f] = rng.permutation(X[f].to_numpy())
        out[f] = base - spearmanr(m.predict(X), test["target"]).statistic
    return pd.Series(out).sort_values(ascending=False)
