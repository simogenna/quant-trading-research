"""Note 001: volatility forecasting and Value at Risk on the US equity market.

Questions for a risk committee: which volatility model forecasts best, and
which VaR method passes regulatory-style backtests through 2008, 2020 and 2022?

Daily US market returns (Kenneth French) from July 1963. Models are
re-estimated every January on all earlier data and forecast out of sample
from 1990.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qtr import volatility as vol
from qtr.research.common import GREY, ORANGE, TEAL, md_table, out_dirs, save, style

OOS_START = 1990


def forecasts(r: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Out-of-sample one-day-ahead variance forecasts; f[t] forecasts r[t]."""
    x = r.to_numpy()
    idx = r.index
    out = {k: np.full(len(x), np.nan) for k in
           ["Rolling 22-day", "EWMA (0.94)", "GARCH-t", "GJR-GARCH-t", "HAR"]}
    roll = pd.Series(x**2).rolling(22).mean().to_numpy()
    ewma = vol.ewma_variance(x)
    out["Rolling 22-day"][1:] = roll[:-1]
    out["EWMA (0.94)"][1:] = ewma[:-1]
    fits = {}
    years = sorted({d.year for d in idx if d.year >= OOS_START})
    for y in years:
        train = idx.year < y
        test = np.where(idx.year == y)[0]
        if len(test) == 0:
            continue
        g = vol.fit_garch(x[train], asymmetric=False)
        j = vol.fit_garch(x[train], asymmetric=True)
        upto = test[-1] + 1
        s2g = g.variance(x[:upto])
        s2j = j.variance(x[:upto])
        out["GARCH-t"][test] = s2g[test]
        out["GJR-GARCH-t"][test] = s2j[test]
        har = vol.har_forecasts(r.iloc[:upto], train_end=int(train.sum()))
        out["HAR"][test] = har[test - 1]
        # standardised residuals from the estimation window, for filtered HS
        resid_train = (x[train] - j.mu) / np.sqrt(j.variance(x[train]))
        fits[y] = (j, np.quantile(resid_train, [0.01, 0.05]))
    df = pd.DataFrame(out, index=idx)
    df["realized"] = x**2
    return df.loc[str(OOS_START):], fits


def var_backtests(r: pd.Series, f: pd.DataFrame, fits: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = r.loc[f.index]
    rows, series = [], {}
    for level, qi in [(0.99, 0), (0.95, 1)]:
        hs = vol.var_historical(r, 500, level).shift(1).loc[f.index]
        sig_e = np.sqrt(f["EWMA (0.94)"])
        sig_j = np.sqrt(f["GJR-GARCH-t"])
        nu = pd.Series({d: fits[d.year][0].nu for d in f.index}, index=f.index)
        mu = pd.Series({d: fits[d.year][0].mu for d in f.index}, index=f.index)
        q_fhs = pd.Series({d: fits[d.year][1][qi] for d in f.index}, index=f.index)
        models = {
            "Historical simulation (500 days)": hs,
            "Normal, EWMA volatility": pd.Series(vol.var_parametric(sig_e, level), index=f.index),
            "Student-t, GJR-GARCH": pd.Series([vol.var_parametric(s, level, n, m)
                                               for s, n, m in zip(sig_j, nu, mu, strict=True)],
                                              index=f.index),
            "Filtered historical simulation": -(mu + q_fhs * sig_j),
        }
        for name, v in models.items():
            hits = (x < -v).astype(int).to_numpy()
            k = vol.kupiec(hits, level)
            c = vol.christoffersen(hits)
            worst = (x < -v)
            rows.append({"level": f"{level:.0%}", "model": name, "exceptions": k["exceptions"],
                         "expected": k["expected"], "rate": k["rate"], "kupiec_p": k["p_value"],
                         "christoffersen_p": c["p_value"],
                         "exceptions_2008": int(worst[worst.index.year == 2008].sum()),
                         "exceptions_2020": int(worst[worst.index.year == 2020].sum())})
            series[(level, name)] = v
    return pd.DataFrame(rows), pd.DataFrame(series)


def mc_10day(r: pd.Series, fits: dict, n_paths: int = 2000, seed: int = 1) -> pd.DataFrame:
    """10-day 99% VaR at each month-end: Monte Carlo GJR vs square-root-of-time normal."""
    rng = np.random.default_rng(seed)
    x = r.to_numpy()
    idx = r.index
    month_ends = r.loc[str(OOS_START):].resample("ME").apply(lambda s: s.index[-1]).dropna()
    rows = []
    for d in month_ends:
        t = idx.get_loc(d)
        if t + 10 >= len(x) or d.year not in fits:
            continue
        j = fits[d.year][0]
        s2 = j.variance(x[:t + 1])[-1]
        e = x[t] - j.mu
        s2 = j.omega + (j.alpha + j.gamma * (e < 0)) * e**2 + j.beta * s2   # variance for t+1
        z = rng.standard_t(j.nu, (n_paths, 10)) * np.sqrt((j.nu - 2) / j.nu)
        total = np.zeros(n_paths)
        var_t = np.full(n_paths, s2)
        for h in range(10):
            eps = np.sqrt(var_t) * z[:, h]
            total += j.mu + eps
            var_t = j.omega + (j.alpha + j.gamma * (eps < 0)) * eps**2 + j.beta * var_t
        var_mc = -np.quantile(total, 0.01)
        var_sqrt = -(10 * j.mu - 2.326 * np.sqrt(10 * s2))
        realized = float(np.prod(1 + x[t + 1:t + 11]) - 1)
        rows.append((d, var_mc, var_sqrt, realized))
    return pd.DataFrame(rows, columns=["date", "mc_gjr", "sqrt_time_normal", "realized"]).set_index("date")


def run(market: pd.DataFrame, root=None) -> dict:
    res_dir, docs = out_dirs("001", Path(root or "."))
    r = (market["Mkt-RF"] + market["RF"]).loc["1963-07-01":].dropna()
    f, fits = forecasts(r)
    models = ["Rolling 22-day", "EWMA (0.94)", "GARCH-t", "GJR-GARCH-t", "HAR"]
    ql = {m: vol.qlike_series(f["realized"].to_numpy(), f[m].to_numpy()) for m in models}
    acc = pd.DataFrame({
        "QLIKE": {m: float(np.mean(ql[m])) for m in models},
        "RMSE (x1e4)": {m: float(np.sqrt(np.mean((f["realized"] - f[m]) ** 2)) * 1e4) for m in models},
        "DM vs GJR (QLIKE)": {m: (vol.diebold_mariano(ql[m], ql["GJR-GARCH-t"]) if m != "GJR-GARCH-t"
                                  else np.nan) for m in models},
    })
    acc.index.name = "Model"
    bt, var_series = var_backtests(r, f, fits)
    mc = mc_10day(r, fits)
    mc_hits = {"Monte Carlo GJR-GARCH-t": int((mc["realized"] < -mc["mc_gjr"]).sum()),
               "Square-root-of-time normal": int((mc["realized"] < -mc["sqrt_time_normal"]).sum())}
    last_fit = fits[max(fits)][0]

    acc.to_csv(res_dir / "forecast_accuracy.csv")
    bt.to_csv(res_dir / "var_backtests.csv", index=False)
    mc.to_csv(res_dir / "var_10day_mc.csv")

    # charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=False)
    realized_vol = np.sqrt(pd.Series(r ** 2).rolling(22).mean() * 252)
    for ax, (a, b) in zip(axes, [("2007-06", "2009-12"), ("2019-10", "2020-12")], strict=True):
        ax.plot(realized_vol.loc[a:b], color=GREY, lw=1.2, label="Realised (22-day)")
        ax.plot(np.sqrt(f["GJR-GARCH-t"].loc[a:b] * 252), color=TEAL, lw=1.2, label="GJR-GARCH-t")
        ax.plot(np.sqrt(f["EWMA (0.94)"].loc[a:b] * 252), color=ORANGE, lw=1.0, label="EWMA")
        ax.set_title(f"Annualised volatility, {a[:4]}-{b[:4]}", fontsize=10)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, docs / "001_vol_forecasts.png")

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ret = r.loc[f.index]
    ax.plot(ret.index, ret, color=GREY, lw=0.4)
    for (lvl, name), col, lab in [((0.99, "Historical simulation (500 days)"), ORANGE, "HS 99%"),
                                  ((0.99, "Filtered historical simulation"), TEAL, "FHS 99%")]:
        v = var_series[(lvl, name)]
        ax.plot(v.index, -v, color=col, lw=0.8, label=lab)
        hits = ret < -v
        ax.scatter(ret.index[hits], ret[hits], color=col, s=6, zorder=3)
    ax.set_ylim(-0.12, 0.08)
    ax.set_title("99% one-day VaR: historical simulation reacts late, filtered HS adapts", fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, docs / "001_var_exceptions.png")

    pct, two = "{:.2%}", "{:.2f}"
    bt_tab = bt.set_index(["level", "model"])
    md = ["# Note 001 results (generated by the pipeline)", "",
          (f"Daily US market returns, out of sample {f.index[0]:%Y-%m-%d} to {f.index[-1]:%Y-%m-%d} "
          f"({len(f)} days). Models re-estimated each January on all earlier data from 1963."), "",
          "## Forecast accuracy (lower is better)", "",
          md_table(acc, {"QLIKE": "{:.4f}", "RMSE (x1e4)": "{:.3f}", "DM vs GJR (QLIKE)": two}), "",
          "DM > 0: the model's loss is higher than GJR-GARCH-t's.", "",
          "## One-day VaR backtests", "",
          md_table(bt_tab.reset_index(), {"expected": "{:.0f}", "rate": pct, "kupiec_p": "{:.3f}",
                                          "christoffersen_p": "{:.3f}"}, index=False), "",
          "Kupiec: is the exception rate right? Christoffersen: are exceptions clustered? p < 0.05 rejects.",
          "", "## Ten-day 99% VaR at month-ends", "",
          (f"{len(mc)} month-ends; expected exceptions at 99%: {0.01 * len(mc):.1f}. "
          f"Monte Carlo GJR-GARCH-t: {mc_hits['Monte Carlo GJR-GARCH-t']}; "
          f"square-root-of-time normal: {mc_hits['Square-root-of-time normal']}."), "",
          "## Latest GJR-GARCH-t estimates", "",
          "```json", json.dumps({"omega": last_fit.omega, "alpha": last_fit.alpha, "gamma": last_fit.gamma,
                                 "beta": last_fit.beta, "nu": last_fit.nu,
                                 "persistence": last_fit.persistence}, indent=2), "```"]
    (res_dir / "summary.md").write_text("\n".join(md) + "\n")
    return {"accuracy": acc.round(4).to_dict(), "var_backtests": bt.round(4).to_dict(orient="records"),
            "mc_10day_exceptions": mc_hits, "mc_10day_months": len(mc),
            "gjr_latest": {"alpha": last_fit.alpha, "gamma": last_fit.gamma, "beta": last_fit.beta,
                           "nu": last_fit.nu}}
