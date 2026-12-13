"""Gaussian hidden Markov model for market regimes, written from scratch.

* `fit_hmm`: Baum-Welch (EM) with scaled forward-backward recursions and
  several random starts; states are ordered by volatility (0 = calmest).
* `filtered_probs`: P(state_t | returns up to t). Only the forward pass is
  used, so the probabilities are available in real time. Smoothed
  probabilities (forward-backward) use future data and must never drive a
  backtest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class HMM:
    pi: np.ndarray      # initial state probabilities (K,)
    A: np.ndarray       # transition matrix (K, K), rows sum to 1
    mu: np.ndarray      # state means (K,)
    sigma: np.ndarray   # state volatilities (K,)
    loglik: float

    @property
    def expected_duration(self) -> np.ndarray:
        return 1 / (1 - np.diag(self.A))


def _emissions(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return norm.pdf(x[:, None], mu[None, :], sigma[None, :]) + 1e-300


def _forward(B: np.ndarray, pi: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, k = B.shape
    alpha = np.empty((n, k))
    c = np.empty(n)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def _backward(B: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    n, k = B.shape
    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    return beta


def fit_hmm(x: np.ndarray, k: int = 2, n_starts: int = 5, max_iter: int = 200,
            tol: float = 1e-6, seed: int = 0) -> HMM:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        mu = rng.choice(x, k)
        sigma = np.sort(x.std() * rng.uniform(0.5, 1.5, k))
        A = np.full((k, k), 0.05 / max(k - 1, 1)) + np.eye(k) * (0.95 - 0.05 / max(k - 1, 1))
        pi = np.full(k, 1 / k)
        prev = -np.inf
        for _ in range(max_iter):
            B = _emissions(x, mu, sigma)
            alpha, c = _forward(B, pi, A)
            beta = _backward(B, A, c)
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            xi = (alpha[:-1, :, None] * A[None] * (B[1:] * beta[1:])[:, None, :]
                  / c[1:, None, None])
            pi = gamma[0]
            A = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
            A /= A.sum(axis=1, keepdims=True)
            w = gamma.sum(axis=0)
            mu = gamma.T @ x / w
            sigma = np.sqrt(np.maximum((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / w, 1e-12))
            ll = float(np.log(c).sum())
            if ll - prev < tol:
                break
            prev = ll
        if best is None or ll > best.loglik:
            best = HMM(pi, A, mu, sigma, ll)
    order = np.argsort(best.sigma)
    return HMM(best.pi[order], best.A[np.ix_(order, order)], best.mu[order],
               best.sigma[order], best.loglik)


def filtered_probs(model: HMM, x: np.ndarray) -> np.ndarray:
    """P(state_t | x_1..x_t) for every t (real-time)."""
    B = _emissions(np.asarray(x, dtype=float), model.mu, model.sigma)
    alpha, _ = _forward(B, model.pi, model.A)
    return alpha


def smoothed_probs(model: HMM, x: np.ndarray) -> np.ndarray:
    """P(state_t | all data): for description only, never for trading."""
    B = _emissions(np.asarray(x, dtype=float), model.mu, model.sigma)
    alpha, c = _forward(B, model.pi, model.A)
    beta = _backward(B, model.A, c)
    g = alpha * beta
    return g / g.sum(axis=1, keepdims=True)


def simulate_hmm(model: HMM, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = len(model.mu)
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(k, p=model.pi)
    for t in range(1, n):
        states[t] = rng.choice(k, p=model.A[states[t - 1]])
    x = rng.normal(model.mu[states], model.sigma[states])
    return x, states
