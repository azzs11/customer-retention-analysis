"""BG/NBD buy-till-you-die model, fitted by maximum likelihood.

Fader, Hardie & Lee (2005), "Counting your customers the easy way". Each customer buys as a
Poisson process with rate lambda ~ Gamma(r, alpha) and, after each purchase, drops out with
probability p ~ Beta(a, b). Inputs per customer: repeat purchases ``x``, time of last purchase
``t_x`` and age ``T`` (all measured from the first purchase, in days).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import betaln, gammaln  # pyright: ignore[reportMissingTypeStubs]

from retention.ml import FloatArray, minimise


@dataclass(frozen=True, slots=True)
class BGNBDParams:
    """Fitted population parameters."""

    r: float
    alpha: float
    a: float
    b: float


def _log_likelihood(
    params: FloatArray, x: FloatArray, t_x: FloatArray, t: FloatArray
) -> FloatArray:
    r, alpha, a, b = np.exp(params)
    common = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    term1 = betaln(a, b + x) - betaln(a, b) - (r + x) * np.log(alpha + t)
    # Second term only exists for repeat buyers; guard b + x - 1 > 0 when x = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        term2 = np.where(
            x > 0,
            np.log(a)
            - np.log(b + np.maximum(x, 1) - 1)
            + (r + x) * (np.log(alpha + t) - np.log(alpha + t_x)),
            -np.inf,
        )
    return np.asarray(common + term1 + np.logaddexp(0.0, term2), dtype=np.float64)


def fit_bgnbd(x: FloatArray, t_x: FloatArray, t: FloatArray) -> BGNBDParams:
    """Maximum-likelihood fit; parameters are optimised on the log scale to stay positive."""
    if x.size == 0:
        msg = "cannot fit BG/NBD on zero customers"
        raise ValueError(msg)

    def objective(p: FloatArray) -> float:
        return -float(np.sum(_log_likelihood(p, x, t_x, t))) / x.size

    best = minimise(objective, np.zeros(4))
    r, alpha, a, b = (float(v) for v in np.exp(best))
    return BGNBDParams(r, alpha, a, b)


def p_alive(params: BGNBDParams, x: FloatArray, t_x: FloatArray, t: FloatArray) -> FloatArray:
    """Probability each customer is still active at age ``T``."""
    r, alpha, a, b = params.r, params.alpha, params.a, params.b
    with np.errstate(divide="ignore"):
        log_odds_dead = np.where(
            x > 0,
            np.log(a)
            - np.log(b + np.maximum(x, 1) - 1)
            + (r + x) * (np.log(alpha + t) - np.log(alpha + t_x)),
            -np.inf,
        )
    return np.asarray(1.0 / (1.0 + np.exp(log_odds_dead)), dtype=np.float64)


def p_no_purchase(
    params: BGNBDParams, x: FloatArray, t_x: FloatArray, t: FloatArray, horizon: float
) -> FloatArray:
    """Probability of no purchase in the next ``horizon`` days.

    Dead customers never buy; an alive customer's rate has posterior Gamma(r + x, alpha + T),
    so P(no purchase | alive) = ((alpha + T) / (alpha + T + horizon)) ** (r + x).
    """
    alive = p_alive(params, x, t_x, t)
    silent_if_alive = np.exp(
        (params.r + x) * (np.log(params.alpha + t) - np.log(params.alpha + t + horizon))
    )
    return np.asarray((1.0 - alive) + alive * silent_if_alive, dtype=np.float64)


def simulate(
    params: BGNBDParams, n: int, t_age: float, seed: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Draw (x, t_x, T) from the BG/NBD process: used to test that the fit recovers params."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(params.r, 1.0 / params.alpha, n)
    p = rng.beta(params.a, params.b, n)
    x = np.zeros(n)
    t_x = np.zeros(n)
    for i in range(n):
        time = 0.0
        while True:
            time += rng.exponential(1.0 / lam[i])
            if time > t_age:
                break
            x[i] += 1
            t_x[i] = time
            if rng.random() < p[i]:
                break
    return x, t_x, np.full(n, t_age)
