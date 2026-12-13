"""Note 002: market regimes with a hidden Markov model.

Question: can a regime model, fitted only on past data and read in real
time, keep an investor out of the worst equity markets without giving up
too much return?

Weekly US market excess returns from July 1963. The HMM is re-estimated
every January on all earlier weeks; each week the filtered probability of
the turbulent state decides next week's exposure (market or T-bills).

Pre-specified primary rule: two states, out of the market when the
filtered probability of the turbulent state exceeds 50%. Variants (70%
threshold, three states) are reported and enter the Deflated Sharpe Ratio.
Benchmarks: buy and hold, a 40-week moving-average trend rule, and
volatility targeting.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtr import stats
from qtr.data import to_weekly
from qtr.regimes import filtered_probs, fit_hmm, smoothed_probs
from qtr.research.common import GREY, INK, ORANGE, PLUM, RED, TEAL, md_table, out_dirs, save, style

OOS_START = 1975


def weekly_returns(market: pd.DataFrame) -> pd.DataFrame:
    d = market.loc["1963-07-01":].copy()
    d["total"] = d["Mkt-RF"] + d["RF"]
    w = to_weekly(d[["total", "RF"]])
    w["excess"] = w["total"] - w["RF"]
    return w.dropna()


def regime_probs(x: pd.Series, k: int) -> tuple[pd.Series, dict]:
    """Out-of-sample filtered probability of the most volatile state."""
    p = pd.Series(np.nan, index=x.index)
    models = {}
    for y in sorted({d.year for d in x.index if d.year >= OOS_START}):
        train = x[x.index.year < y]
        m = fit_hmm(train.to_numpy(), k=k, n_starts=3, max_iter=150, seed=y)
        models[y] = m
        upto = x[x.index.year <= y]
        fp = filtered_probs(m, upto.to_numpy())[:, -1]
        sel = upto.index.year == y
        p.loc[upto.index[sel]] = fp[sel]
    return p.dropna(), models


def strategy(w: pd.DataFrame, in_market: pd.Series, cost_bps: float = 5.0) -> pd.Series:
    """Hold the market when in_market (decided at t) during week t+1, else T-bills."""
    pos = in_market.shift(1).reindex(w.index).dropna()
    r = w.loc[pos.index]
    turnover = pos.diff().abs().fillna(0)
    return pos * r["total"] + (1 - pos) * r["RF"] - turnover * cost_bps / 1e4 - r["RF"]


def run(market: pd.DataFrame, root=None) -> dict:
    res_dir, docs = out_dirs("002", Path(root or "."))
    w = weekly_returns(market)
    x = w["excess"]
    p2, m2 = regime_probs(x, 2)
    p3, _ = regime_probs(x, 3)
    oos = p2.index

    price = (1 + w["total"]).cumprod()
    trend = (price > price.rolling(40).mean()).astype(float)
    ew_vol = np.sqrt(x.pow(2).ewm(alpha=0.06).mean() * 52)
    vt_pos = (0.15 / ew_vol).clip(upper=1.5)

    strategies = {
        "Buy and hold": pd.Series(1.0, index=oos),
        "HMM 2 states, 50% (primary)": (p2 < 0.5).astype(float),
        "HMM 2 states, 70%": (p2 < 0.7).astype(float),
        "HMM 3 states, 50%": (p3.reindex(oos) < 0.5).astype(float),
        "Trend, 40-week average": trend.reindex(oos),
    }
    rets = {k: strategy(w, v) for k, v in strategies.items()}
    vt = vt_pos.shift(1).reindex(oos)
    rets["Volatility target 15%"] = (vt * w.loc[oos, "excess"]
                                     - vt.diff().abs().fillna(0) * 5 / 1e4)
    R = pd.DataFrame(rets).dropna()
    perf = pd.DataFrame({k: stats.summary(R[k], periods=52) for k in R}).T
    perf["time_in_market"] = [strategies[k].reindex(R.index).mean() if k in strategies else np.nan
                              for k in R]
    primary = "HMM 2 states, 50% (primary)"
    variants = ["HMM 2 states, 50% (primary)", "HMM 2 states, 70%", "HMM 3 states, 50%"]
    trial = [stats.per_period_sharpe(R[k]) for k in variants]
    crashes = {"1987 crash (Sep-Dec 1987)": ("1987-09-01", "1987-12-31"),
               "Dot-com bust (2000-2002)": ("2000-03-01", "2002-10-31"),
               "Global financial crisis (Oct 2007-Mar 2009)": ("2007-10-01", "2009-03-31"),
               "Covid crash (Feb-Mar 2020)": ("2020-02-15", "2020-03-31"),
               "2022 bear market": ("2022-01-01", "2022-10-31")}
    episode = pd.DataFrame({name: {k: float((1 + R.loc[a:b, k]).prod() - 1) for k in R}
                            for name, (a, b) in crashes.items()})
    m_last = m2[max(m2)]
    tests = {"primary": primary, "n_variants": len(variants),
             "dsr_primary": stats.deflated_sharpe(R[primary], trial),
             "psr_buy_hold": stats.probabilistic_sharpe(R["Buy and hold"]),
             "regime_switches_per_year": float(strategies[primary].diff().abs().sum()
                                               / (len(oos) / 52)),
             "latest_model": {"weekly_mean": m_last.mu.tolist(),
                              "annual_vol": (m_last.sigma * np.sqrt(52)).tolist(),
                              "expected_duration_weeks": m_last.expected_duration.tolist()},
             "latest_turbulent_prob": float(p2.iloc[-1]), "latest_week": str(p2.index[-1].date())}

    R.to_csv(res_dir / "strategy_returns.csv")
    perf.to_csv(res_dir / "performance.csv")
    episode.to_csv(res_dir / "drawdown_episodes.csv")
    pd.DataFrame({"p_turbulent_2state": p2, "p_turbulent_3state": p3}).to_csv(res_dir / "regime_probs.csv")

    # charts
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for k, c, lw in [("Buy and hold", GREY, 1.6), (primary, TEAL, 1.6),
                     ("Trend, 40-week average", ORANGE, 1.1), ("Volatility target 15%", PLUM, 1.1)]:
        ax1.plot((1 + R[k]).cumprod(), color=c, lw=lw, label=k)
    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of 1, excess of T-bills (log)")
    ax1.set_title("Regime-based market timing, out of sample from 1975, net of 5 bp", fontsize=10)
    style(ax1)
    ax1.legend(frameon=False, fontsize=8)
    ax2.fill_between(p2.index, p2, color=RED, alpha=0.5, lw=0)
    ax2.set_ylabel("P(turbulent)")
    ax2.set_ylim(0, 1)
    style(ax2)
    save(fig, docs / "002_regimes.png")

    full = fit_hmm(x.to_numpy(), k=2, n_starts=3, seed=0)
    sm = pd.Series(smoothed_probs(full, x.to_numpy())[:, -1], index=x.index)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(sm.loc["2007":"2010"], color=INK, lw=1, label="Smoothed (uses future data)")
    ax.plot(p2.loc["2007":"2010"], color=RED, lw=1, label="Filtered (real time)")
    ax.set_title("Why only filtered probabilities can be traded: smoothed ones look ahead", fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    save(fig, docs / "002_filtered_vs_smoothed.png")

    pct, two = "{:.1%}", "{:.2f}"
    md = ["# Note 002 results (generated by the pipeline)", "",
          (f"Weekly US market, out of sample {R.index[0]:%Y-%m-%d} to {R.index[-1]:%Y-%m-%d} "
          f"({len(R)} weeks). Returns in excess of T-bills, net of 5 bp per switch."), "",
          "## Performance", "",
          md_table(perf[["ann_return", "ann_vol", "sharpe", "max_drawdown", "time_in_market"]],
                   {"ann_return": pct, "ann_vol": pct, "sharpe": two, "max_drawdown": pct,
                    "time_in_market": pct}), "",
          "## Cumulative excess return in major drawdowns", "",
          md_table(episode.T, {c: pct for c in episode.index}), "",
          "## Primary test and latest model", "", "```json", json.dumps(tests, indent=2), "```"]
    (res_dir / "summary.md").write_text("\n".join(md) + "\n")
    return {"performance": perf.round(4).to_dict(), "episodes": episode.round(4).to_dict(), **tests}
