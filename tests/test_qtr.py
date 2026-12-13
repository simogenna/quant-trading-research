from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qtr import bayes, ml, statarb
from qtr import volatility as vol
from qtr.data import parse_french, to_weekly
from qtr.regimes import HMM, filtered_probs, fit_hmm, simulate_hmm

FIX = Path(__file__).parent / "fixtures"

# ---------- data ----------


def test_parse_daily_and_missing_codes():
    d = parse_french((FIX / "french_daily.csv").read_text())
    assert d.index[0] == pd.Timestamp("1926-07-01") and len(d) == 3
    assert d.loc["1926-07-02", "Mkt-RF"] == pytest.approx(0.0045)
    m = parse_french((FIX / "french_industry.csv").read_text())
    assert len(m) == 2                                  # stops at the first table
    assert np.isnan(m.iloc[0]["Soda"])                  # -99.99 is missing
    assert m.index[0] == pd.Timestamp("1926-07-31")


def test_weekly_compounding():
    idx = pd.bdate_range("2024-01-01", "2024-01-12")
    w = to_weekly(pd.DataFrame({"r": 0.01}, index=idx))
    assert w["r"].iloc[0] == pytest.approx(1.01**5 - 1)

# ---------- volatility and VaR ----------


@pytest.fixture(scope="module")
def gjr_sample():
    true = vol.GarchFit(2e-6, 0.03, 0.10, 0.90, 6.0, 0.0003)
    return true, vol.simulate_gjr(true, 8000, seed=1)


def test_gjr_recovers_parameters(gjr_sample):
    true, r = gjr_sample
    f = vol.fit_garch(r)
    assert f.gamma == pytest.approx(true.gamma, abs=0.03)
    assert f.beta == pytest.approx(true.beta, abs=0.02)
    assert f.nu == pytest.approx(true.nu, abs=1.5)


def test_variance_filter_matches_loop(gjr_sample):
    _, r = gjr_sample
    f = vol.fit_garch(r[:2000])
    eps = r[:2000] - f.mu
    loop = np.empty_like(eps)
    loop[0] = eps.var()
    for i in range(1, len(eps)):
        loop[i] = f.omega + (f.alpha + f.gamma * (eps[i - 1] < 0)) * eps[i - 1] ** 2 + f.beta * loop[i - 1]
    np.testing.assert_allclose(f.variance(r[:2000]), loop, rtol=1e-10)


def test_kupiec_and_christoffersen():
    rng = np.random.default_rng(0)
    hits = (rng.random(5000) < 0.01).astype(int)
    assert vol.kupiec(hits, 0.99)["p_value"] > 0.01
    assert vol.kupiec(np.r_[np.ones(200), np.zeros(4800)].astype(int), 0.99)["p_value"] < 0.01
    clustered = np.zeros(5000, dtype=int)
    clustered[1000:1050] = 1
    assert vol.christoffersen(clustered)["p_value"] < 0.01


def test_parametric_var_and_qlike():
    assert vol.var_parametric(np.array([0.01]), 0.99)[0] == pytest.approx(0.02326, abs=1e-4)
    assert vol.var_parametric(np.array([0.01]), 0.99, nu=5)[0] > vol.var_parametric(np.array([0.01]), 0.99)[0] * 0.9
    assert vol.qlike(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.0)

# ---------- regimes ----------


def test_hmm_recovers_regimes_in_real_time():
    true = HMM(np.array([0.5, 0.5]), np.array([[0.98, 0.02], [0.05, 0.95]]),
               np.array([0.002, -0.003]), np.array([0.01, 0.03]), 0.0)
    x, s = simulate_hmm(true, 3000, seed=2)
    m = fit_hmm(x, k=2, n_starts=3)
    np.testing.assert_allclose(m.sigma, true.sigma, rtol=0.1)
    acc = ((filtered_probs(m, x)[:, 1] > 0.5) == (s == 1)).mean()
    assert acc > 0.85


def test_filtered_probs_do_not_use_future():
    true = HMM(np.array([0.5, 0.5]), np.array([[0.97, 0.03], [0.05, 0.95]]),
               np.array([0.0, 0.0]), np.array([0.01, 0.03]), 0.0)
    x, _ = simulate_hmm(true, 500, seed=3)
    a = filtered_probs(true, x)
    y = x.copy()
    y[300:] *= 10
    b = filtered_probs(true, y)
    np.testing.assert_allclose(a[:300], b[:300])

# ---------- statistical arbitrage ----------


def test_cointegration_test_separates_random_walks():
    rng = np.random.default_rng(1)
    rw = np.cumsum(rng.normal(size=1000))
    assert statarb.adf_tstat(rw) > statarb.EG_CRITICAL_5PCT
    assert statarb.adf_tstat(rng.normal(size=1000)) < statarb.EG_CRITICAL_5PCT


def test_pairs_trading_profits_on_planted_pair():
    rng = np.random.default_rng(2)
    n = 1500
    common = np.cumsum(rng.normal(0, 0.01, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.9 * spread[t - 1] + rng.normal(0, 0.004)
    logp = pd.DataFrame({"A": common + spread, "B": common,
                         "C": np.cumsum(rng.normal(0, 0.01, n)), "D": np.cumsum(rng.normal(0, 0.01, n))},
                        index=pd.bdate_range("2000-01-03", periods=n))
    res = statarb.backtest(np.exp(logp), n_pairs=1, cost_bps=0.0)
    assert res["ret"].sum() > 0
    assert statarb.half_life(spread) == pytest.approx(np.log(2) / -np.log(0.9), rel=0.3)

# ---------- Bayesian portfolios ----------


def test_bayes_stein_and_predictive_cov():
    rng = np.random.default_rng(3)
    R = rng.multivariate_normal(np.full(5, 0.01), np.eye(5) * 0.002, 60)
    mu_bs, phi = bayes.bayes_stein_mean(R)
    assert 0 <= phi <= 1
    assert np.ptp(mu_bs) <= np.ptp(R.mean(axis=0)) + 1e-12      # shrinks dispersion of means
    T, N = R.shape
    np.testing.assert_allclose(bayes.predictive_cov(R) / np.cov(R, rowvar=False),
                               (1 + 1 / T) * (T - 1) / (T - N - 2))


def test_ledoit_wolf_shrinks_more_with_less_data():
    rng = np.random.default_rng(4)
    C = 0.5 * np.eye(8) + 0.5 * rng.uniform(0.1, 0.6, (8, 8))
    C = (C + C.T) / 2 + np.eye(8)
    small = bayes.ledoit_wolf_cc(rng.multivariate_normal(np.zeros(8), C, 40))[1]
    large = bayes.ledoit_wolf_cc(rng.multivariate_normal(np.zeros(8), C, 4000))[1]
    assert large < small


def test_weights_are_valid():
    rng = np.random.default_rng(5)
    R = rng.normal(0.01, 0.05, (120, 6))
    for method in bayes.ESTIMATORS.values():
        w = bayes.weights(R, method)
        assert w.sum() == pytest.approx(1.0) and (w >= -1e-12).all()

# ---------- machine learning ----------


def test_ml_embargo_and_signal_detection():
    rng = np.random.default_rng(6)
    idx = pd.date_range("1960-01-31", periods=420, freq="ME")
    r = pd.DataFrame(rng.normal(0.008, 0.05, (420, 15)), index=idx, columns=[f"I{i}" for i in range(15)])
    mom = (1 + r).rolling(11).apply(np.prod, raw=True).shift(1) - 1
    r = r + 0.02 * (mom.rank(axis=1, pct=True) - 0.5).shift(1).fillna(0)
    panel = ml.build_panel(r)
    out = ml.walk_forward(panel, first_year=1975, n_side=3)
    assert out["Momentum rule"]["ic"].mean() > 0.03
    first_test = out["Ridge regression"].index.min()
    assert first_test >= pd.Timestamp("1975-02-28")
