"""Estimation risk in portfolio choice: Bayesian and shrinkage estimators.

Mean-variance weights built from sample estimates are notoriously unstable.
Estimators compared:
* sample means and covariance (plug-in);
* Bayes-Stein shrinkage of means towards the minimum-variance portfolio's
  mean (Jorion, 1986);
* Ledoit-Wolf shrinkage of the covariance towards a constant-correlation
  target (Ledoit & Wolf, 2004);
* Bayesian predictive covariance under a diffuse prior: the sample
  covariance scaled by (1 + 1/T)(T - 1)/(T - N - 2), which accounts for
  parameter uncertainty (Klein & Bawa, 1976).
Portfolios are long-only and fully invested, maximising mu'w - (gamma/2) w'Sw.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def sample_moments(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return R.mean(axis=0), np.cov(R, rowvar=False)


def bayes_stein_mean(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Jorion's Bayes-Stein means and the shrinkage intensity."""
    T, N = R.shape
    mu, S = sample_moments(R)
    Sinv = np.linalg.inv(S)
    ones = np.ones(N)
    mu_g = float(ones @ Sinv @ mu / (ones @ Sinv @ ones))
    d = mu - mu_g
    phi = (N + 2) / ((N + 2) + T * float(d @ Sinv @ d))
    phi = min(max(phi, 0.0), 1.0)
    return (1 - phi) * mu + phi * mu_g, phi


def ledoit_wolf_cc(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage towards constant correlation; returns (Sigma, delta)."""
    T, N = R.shape
    X = R - R.mean(axis=0)
    S = X.T @ X / T
    var = np.diag(S)
    sd = np.sqrt(var)
    corr = S / np.outer(sd, sd)
    rbar = (corr.sum() - N) / (N * (N - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    # pi-hat: asymptotic variance of the sample covariance entries
    Y = X**2
    pi_mat = Y.T @ Y / T - S**2
    pi_hat = pi_mat.sum()
    # rho-hat
    theta_ii = (X**3).T @ X / T - var[:, None] * S
    rho = np.trace(pi_mat)
    off = rbar / 2 * ((np.sqrt(var)[None, :] / sd[:, None]) * theta_ii
                      + (sd[:, None] / sd[None, :]) * theta_ii.T)
    np.fill_diagonal(off, 0)
    rho += off.sum()
    gamma = ((F - S) ** 2).sum()
    kappa = (pi_hat - rho) / gamma
    delta = min(max(kappa / T, 0.0), 1.0)
    return delta * F + (1 - delta) * S, delta


def predictive_cov(R: np.ndarray) -> np.ndarray:
    T, N = R.shape
    _, S = sample_moments(R)
    if T <= N + 2:
        raise ValueError("need T > N + 2")
    return S * (1 + 1 / T) * (T - 1) / (T - N - 2)


def mv_weights(mu: np.ndarray, S: np.ndarray, gamma: float = 5.0,
               max_weight: float = 1.0) -> np.ndarray:
    n = len(mu)
    res = minimize(lambda w: -(w @ mu) + 0.5 * gamma * w @ S @ w, np.full(n, 1 / n),
                   method="SLSQP", bounds=[(0, max_weight)] * n,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_var_weights(S: np.ndarray) -> np.ndarray:
    return mv_weights(np.zeros(len(S)), S, gamma=1.0)


ESTIMATORS = {
    "Equal weight (1/N)": None,
    "Sample mean-variance": "sample",
    "Bayes-Stein means": "bayes_stein",
    "Bayes-Stein + Ledoit-Wolf": "bs_lw",
    "Bayesian predictive": "predictive",
    "Minimum variance (Ledoit-Wolf)": "minvar_lw",
}


def weights(R: np.ndarray, method: str | None, gamma: float = 5.0) -> np.ndarray:
    n = R.shape[1]
    if method is None:
        return np.full(n, 1 / n)
    mu, S = sample_moments(R)
    if method == "sample":
        return mv_weights(mu, S, gamma)
    if method == "bayes_stein":
        return mv_weights(bayes_stein_mean(R)[0], S, gamma)
    if method == "bs_lw":
        return mv_weights(bayes_stein_mean(R)[0], ledoit_wolf_cc(R)[0], gamma)
    if method == "predictive":
        return mv_weights(mu, predictive_cov(R), gamma)
    if method == "minvar_lw":
        return min_var_weights(ledoit_wolf_cc(R)[0])
    raise ValueError(method)
