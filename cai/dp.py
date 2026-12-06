from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_STD = NormalDist()


def phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def q(x: float) -> float:
    return phi(-x)


def phi_inv(p: float) -> float:
    return _STD.inv_cdf(p)


def gaussian_noise(rng: np.random.Generator, sigma: float, size: int) -> np.ndarray:
    noise = sigma * rng.standard_normal(size)
    return noise


def per_round_mu(mu_total: float, releases: int) -> float:
    return mu_total / math.sqrt(releases)


def sigma_for(mu_total: float, releases: int, m: int) -> float:
    return math.sqrt(2 * m) / per_round_mu(mu_total, releases)


def threshold_for(sigma: float, beta: float) -> float:
    return -sigma * phi_inv(beta)


def gate_pass_prob(count: float, sigma: float, tau: float) -> float:
    return q((tau - count) / sigma)


def gdp_delta(mu: float, eps: float) -> float:
    if math.isinf(mu):
        return 1.0
    if mu == 0:
        return 0.0
    tail = phi(-eps / mu - mu / 2)
    second = math.exp(eps + math.log(tail)) if tail > 0 else 0.0
    return max(0.0, phi(-eps / mu + mu / 2) - second)


def gdp_epsilon(mu: float, delta: float) -> float:
    if gdp_delta(mu, 0.0) <= delta:
        return 0.0
    lo, hi = 0.0, 1.0
    while gdp_delta(mu, hi) > delta:
        lo, hi = hi, 2 * hi
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gdp_delta(mu, mid) > delta else (lo, mid)
    return hi


def bound_map(p: float, mu: float, eta: float) -> float:
    base = min(1.0, p + eta)
    if base >= 1.0 or math.isinf(mu):
        return 1.0
    if base <= 0.0:
        return 0.0
    return min(1.0, phi(phi_inv(base) + mu) + eta)


def certificate_bound(p: float, k: int, m: int, T: int, mu1: float, beta: float) -> float:
    return bound_map(p, k * mu1 * math.sqrt(T), k * m * T * beta)


def injection_bound(k: int, sigma: float, tau: float, sparse_rounds: int) -> float:
    return 1.0 - (1.0 - gate_pass_prob(k, sigma, tau)) ** sparse_rounds


def _kl(q: float, p: float) -> float:
    out = 0.0
    if q > 0:
        out += q * math.log(q / p)
    if q < 1:
        out += (1 - q) * math.log((1 - q) / (1 - p))
    return out


def chernoff_upper(x: int, n: int, alpha: float) -> float:
    if x >= n:
        return 1.0
    q, lo, hi, target = x / n, x / n, 1.0, math.log(1 / alpha)
    for _ in range(200):
        mid = (lo + hi) / 2
        if n * _kl(q, mid) <= target:
            lo = mid
        else:
            hi = mid
    return hi


def chernoff_lower(x: int, n: int, alpha: float) -> float:
    return 1.0 - chernoff_upper(n - x, n, alpha)


class Accountant:
    def __init__(self, m: int, rounds_per_agent: int | None = None):
        self.m = m
        self.rounds_per_agent = rounds_per_agent
        self.mu_rounds: list[float] = []
        self.beta_rounds: list[float] = []
        self.sparse: list[bool] = []

    def record(self, sigma: float, tau: float, sparse: bool, tail: float | None = None) -> None:
        self.mu_rounds.append(math.sqrt(2 * self.m) / sigma if sigma > 0 else math.inf)
        self.beta_rounds.append((q(tau / sigma) if tail is None else tail) if sparse and sigma > 0 else 0.0)
        self.sparse.append(sparse)

    def _costliest(self, values: list[float]) -> list[float]:
        return sorted(values, reverse=True)[:self.rounds_per_agent] if self.rounds_per_agent else values

    @property
    def mu(self) -> float:
        return math.sqrt(sum(self._costliest([mu_t * mu_t for mu_t in self.mu_rounds])))

    @property
    def eta(self) -> float:
        return self.m * sum(self._costliest(self.beta_rounds))

    @property
    def sparse_rounds(self) -> int:
        return sum(self.sparse)

    def as_dict(self) -> dict:
        return {"m": self.m, "mu_rounds": self.mu_rounds, "beta_rounds": self.beta_rounds,
                "sparse": self.sparse, "mu": self.mu, "eta": self.eta,
                "sparse_rounds": self.sparse_rounds,
                **({"rounds_per_agent": self.rounds_per_agent} if self.rounds_per_agent else {})}
