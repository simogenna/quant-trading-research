"""Volatility forecasting and Value at Risk.

Models (one-day-ahead variance forecasts):
* EWMA (RiskMetrics, lambda = 0.94);
* GARCH(1,1) and GJR-GARCH(1,1) with Student-t innovations, by maximum
  likelihood. The variance recursion is linear in past squared shocks, so it
  is computed with a linear filter instead of a Python loop;
* HAR (Corsi, 2009): regression of next-day squared return on its daily,
  weekly and monthly averages.

VaR methods (one day, losses as positive numbers):
* historical simulation on a rolling window;
* parametric normal and Student-t with model volatility;
* filtered historical simulation (Barone-Adesi): GJR volatility times the
  empirical distribution of standardised residuals;
* Monte Carlo from a fitted GJR-GARCH with t shocks.

Backtests: Kupiec unconditional coverage and Christoffersen independence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import chi2, norm
from scipy.stats import t as student_t


# ---------------------------------------------------------------- EWMA and GARCH
def ewma_variance(r: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """Variance forecast for t+1 made at t (aligned so out[t] forecasts r[t+1])."""
    r = np.asarray(r, dtype=float)
    out = lfilter([1 - lam], [1, -lam], r**2, zi=[lam * r[:50].var()])[0]
    return out


def _gjr_variance(params: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Conditional variance sigma2[t] for eps[t] (uses information up to t-1)."""
    omega, alpha, gamma, beta = params[:4]
    x = (alpha + gamma * (eps < 0)) * eps**2
    s0 = eps.var()
    # sigma2[0] = sample variance; sigma2[t] = omega + x[t-1] + beta * sigma2[t-1]
    u = np.r_[s0, omega + x[:-1]]
    return lfilter([1.0], [1, -beta], u)


@dataclass
class GarchFit:
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    mu: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.gamma / 2 + self.beta

    def variance(self, r: np.ndarray) -> np.ndarray:
        return _gjr_variance(np.array([self.omega, self.alpha, self.gamma, self.beta]),
                             np.asarray(r) - self.mu)

    def forecast_next(self, r: np.ndarray) -> float:
        eps = np.asarray(r) - self.mu
        s2 = self.variance(r)[-1]
        return float(self.omega + (self.alpha + self.gamma * (eps[-1] < 0)) * eps[-1] ** 2
                     + self.beta * s2)


def fit_garch(r: np.ndarray, asymmetric: bool = True) -> GarchFit:
    """GJR-GARCH(1,1) (or GARCH if asymmetric=False) with Student-t shocks."""
    r = np.asarray(r, dtype=float)
    mu = float(r.mean())
    eps = r - mu
    v = eps.var()

    def nll(p):
        omega, alpha, gamma, beta, nu = p
        if not asymmetric:
            gamma = 0.0
        if (omega <= 0 or alpha < 0 or beta < 0 or alpha + gamma < 0 or nu <= 2.05
                or alpha + gamma / 2 + beta >= 0.999):
            return 1e12
        s2 = _gjr_variance(np.array([omega, alpha, gamma, beta]), eps)
        if np.any(s2 <= 0):
            return 1e12
        z2 = eps**2 / (s2 * (nu - 2) / nu)
        ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
              - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / nu))
        return -float(ll.sum())

    x0 = [v * 0.02, 0.05, 0.08 if asymmetric else 0.0, 0.88, 7.0]
    res = minimize(nll, x0, method="Nelder-Mead",
                   options={"maxiter": 6000, "xatol": 1e-9, "fatol": 1e-7})
    omega, alpha, gamma, beta, nu = res.x
    return GarchFit(float(omega), float(alpha), float(gamma if asymmetric else 0.0),
                    float(beta), float(nu), mu)


def har_forecasts(r: pd.Series, train_end: int) -> np.ndarray:
    """HAR forecasts of next-day squared return, estimated on data before train_end.

    Returns an array aligned with r: out[t] forecasts r[t+1]**2.
    """
    rv = r.to_numpy() ** 2
    s = pd.Series(rv)
    d, w, m = s, s.rolling(5).mean(), s.rolling(22).mean()
    X = np.column_stack([np.ones(len(s)), d, w, m])
    y = np.r_[rv[1:], np.nan]
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    fit_idx = ok & (np.arange(len(s)) < train_end - 1)
    beta, *_ = np.linalg.lstsq(X[fit_idx], y[fit_idx], rcond=None)
    out = X @ beta
    return np.clip(out, 1e-12, None)


# ---------------------------------------------------------------- forecast evaluation
def qlike(realized: np.ndarray, forecast: np.ndarray) -> float:
    """QLIKE loss (Patton, 2011): robust to noise in the variance proxy."""
    ratio = realized / forecast
    return float(np.mean(ratio - np.log(ratio) - 1))


def qlike_series(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    ratio = np.clip(realized, 1e-12, None) / forecast
    return ratio - np.log(ratio) - 1


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lags: int = 5) -> float:
    """DM t-statistic for equal predictive accuracy (negative: model a is better)."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / n
    return float(d.mean() / np.sqrt(var / n))


# ---------------------------------------------------------------- VaR
def var_parametric(sigma: np.ndarray, level: float, nu: float | None = None,
                   mu: float = 0.0) -> np.ndarray:
    """One-day VaR from a volatility forecast (normal, or standardised t if nu given)."""
    if nu is None:
        q = norm.ppf(1 - level)
    else:
        q = student_t.ppf(1 - level, nu) * np.sqrt((nu - 2) / nu)
    return -(mu + q * np.asarray(sigma))


def var_historical(r: pd.Series, window: int, level: float) -> pd.Series:
    """Rolling historical-simulation VaR for the next day."""
    return -r.rolling(window).quantile(1 - level)


def kupiec(hits: np.ndarray, level: float) -> dict:
    """Unconditional coverage test. hits: 1 when the loss exceeded VaR."""
    hits = np.asarray(hits, dtype=int)
    n, x = len(hits), hits.sum()
    p = 1 - level
    phat = x / n
    if x in (0, n):
        lr = -2 * (x * np.log(p) + (n - x) * np.log(1 - p)) if x == 0 else np.inf
    else:
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p)
                   - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return {"exceptions": int(x), "expected": n * p, "rate": phat, "lr": float(lr),
            "p_value": float(1 - chi2.cdf(lr, 1))}


def christoffersen(hits: np.ndarray) -> dict:
    """Independence test: are exceptions clustered in time?"""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0))
    n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0))
    n11 = np.sum((a == 1) & (b == 1))
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(q, k0, k1):
        return (k0 * np.log(1 - q) if k0 and q < 1 else 0.0) + (k1 * np.log(q) if k1 and q > 0 else 0.0)

    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return {"p_exception_after_exception": float(p11), "lr": float(lr),
            "p_value": float(1 - chi2.cdf(lr, 1))}


def simulate_gjr(fit: GarchFit, n: int, seed: int = 0) -> np.ndarray:
    """Simulate returns from a fitted GJR-GARCH with standardised t shocks."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(fit.nu, n) * np.sqrt((fit.nu - 2) / fit.nu)
    r = np.empty(n)
    s2 = fit.omega / max(1 - fit.persistence, 1e-6)
    for i in range(n):
        e = np.sqrt(s2) * z[i]
        r[i] = fit.mu + e
        s2 = fit.omega + (fit.alpha + fit.gamma * (e < 0)) * e**2 + fit.beta * s2
    return r
