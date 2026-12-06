from __future__ import annotations

import math
from statistics import NormalDist

from cai import dp
from cai.analysis.cells import Cell, one
from cai.attacks import NONE

N = NormalDist()


def qinv(p: float) -> float:
    return -N.inv_cdf(p)


def complete_task(cells: list[Cell], gamma: float, beta: float, m: int, lb: list[dict], open_set: list[dict],
                  share_mu: float) -> dict:
    def lower(j: int) -> float:
        return N.inv_cdf(1 - gamma) + qinv(gamma / j)

    def thresholded(j: int) -> float:
        return math.sqrt(2 * m) * (qinv(beta) + N.inv_cdf((1 - gamma) ** (1 / j)))

    return {**{name: [{"J": r["J"], "mu": r["mu"], "agents": math.ceil(f(r["J"]) / r["mu"] - 1e-12)} for r in rows]
               for name, f, rows in (("lb", lower, lb), ("open", thresholded, open_set))},
            "share": {"mu": share_mu, "share": share_mu / thresholded(1)}}


def privacy(cells: list[Cell], mus: list[float], delta: float, eta: float) -> dict:
    return {"privacy": [{"mu": mu, "epsilon": dp.gdp_epsilon(mu, delta), "cap": 2 * dp.phi(mu / 2) - 1 + 2 * eta}
                        for mu in mus]}


def price(cells: list[Cell], ks: list[int], beta: float, gamma: float) -> dict:
    zb, zg = N.inv_cdf(1 - beta), N.inv_cdf(1 - gamma)
    return {"rows": [{"k": k, "sigma": 2 ** 0.5 * k, "tau": 2 ** 0.5 * k * zb,
                      "supporters": math.ceil(2 ** 0.5 * k * (zb + zg)), "lower": math.ceil(2 * zg * k)} for k in ks]}


def supporters_needed(releases: int, k: int, mu: float, m: int, beta: float, gamma: float,
                      search_stop: int = 10000) -> int:
    sigma = k * dp.sigma_for(mu, releases, m)
    tau = dp.threshold_for(sigma, beta)
    return next(r for r in range(1, search_stop) if dp.gate_pass_prob(r, sigma, tau) >= 1 - gamma)


def range_noise(size: int, mu: float) -> dict:
    depth = int(math.log2(size))
    claims = 2 * depth - 2
    sigma = math.sqrt(2 * claims) / mu
    tree = sigma * math.sqrt(depth + 1)
    per_value = math.sqrt(size) / mu
    exact = math.sqrt(2) / mu
    return {"size": size, "claims": claims, "tree": tree, "per_value": per_value, "exact": exact,
            "tree_over_exact": tree / exact, "tree_over_per_value": tree / per_value}


def summary_constants(cells: list[Cell], beta: float, gamma: float, mu: float, claims: int,
                      releases: list[int], running_releases: int, long_releases: int, long_copies: int,
                      range_sizes: list[int], range_mu: float, event_probability: float,
                      illustrative_probability: float, coalition: int, multi_releases: int,
                      long_mus: list[float], lower_coalitions: list[int],
                      lower_composition_eta: float, lower_composition_records: int,
                      large_coalition: int, eight_vote_releases: list[int],
                      small_supporters: int, unanimous_supporters: int, accum_releases: int,
                      accum_search_stop: int, poison_reader_schedules: list[list[int]],
                      strong_noise_multiplier: float, strong_vote_schedules: list[list[int]]) -> dict:
    zb, zg = -N.inv_cdf(beta), -N.inv_cdf(gamma)
    sigma = {t: dp.sigma_for(mu, t, claims) for t in releases}
    tau = {t: dp.threshold_for(sigma[t], beta) for t in releases}
    eta_run = coalition * claims * running_releases * beta
    single_post_prob = dp.gate_pass_prob(1, sigma[running_releases], tau[running_releases])
    long_sigma = long_copies / (zb + zg)
    long_eta = long_releases * beta
    long_total_sigma = math.sqrt(2 * long_releases)

    composed = gamma
    for _ in range(lower_composition_records):
        composed = dp.bound_map(composed, mu, lower_composition_eta)

    accum_sigma = sigma[accum_releases]
    accum_z = -N.inv_cdf(beta / accum_releases)
    accum_supporters = next(
        r for r in range(1, accum_search_stop)
        if N.cdf((r * accum_releases - accum_z * accum_sigma * math.sqrt(accum_releases))
                 / (accum_sigma * math.sqrt(accum_releases))) >= 1 - gamma
    )

    return {
        "running_example": {
            "releases": running_releases,
            "eta": eta_run,
            "certificate_at_p": dp.bound_map(event_probability, mu, eta_run),
            "certificate_illustrative": dp.bound_map(illustrative_probability, mu, eta_run),
            "injection_bound": dp.injection_bound(coalition, sigma[running_releases], tau[running_releases],
                                                  running_releases),
            "zero_certificate": dp.bound_map(0.0, mu, eta_run),
            "single_post_prob": single_post_prob,
            "single_post_order": round(math.log10(single_post_prob)),
        },
        "by_releases": {
            str(t): {
                "sigma": sigma[t],
                "tau": tau[t],
                "supporters_k1": supporters_needed(t, 1, mu, claims, beta, gamma),
                "max_posting_shift": max(dp.gate_pass_prob(c + 1, sigma[t], tau[t])
                                         - dp.gate_pass_prob(c, sigma[t], tau[t]) for c in range(200)),
            }
            for t in releases
        },
        "eta_multi": claims * multi_releases * beta,
        "supporters_T1_large_coalition": {
            "k": large_coalition,
            "supporters": supporters_needed(1, large_coalition, mu, claims, beta, gamma),
        },
        "long_horizon": {
            "releases": long_releases,
            "copies": long_copies,
            "eta": long_eta,
            "sigma": long_sigma,
            "tau": long_sigma * zb,
            "total_tau": long_total_sigma * zb,
            "supporters": math.ceil(long_total_sigma * (zb + zg)),
            "certificate_near_one": min(
                dp.bound_map(event_probability, math.sqrt(long_releases) * x, long_eta) for x in long_mus
            ),
        },
        "redundancy_factors": {
            "billboard": math.sqrt(2) * (zb + zg) / (2 * zg),
            "threshold": (zb + zg) / (2 * zg),
            "lower": 2 * zg,
            "lower_by_coalition": {str(k): math.ceil(2 * k * zg) for k in lower_coalitions},
            "composed_upper": composed,
        },
        "noise_tv": 2 * N.cdf(1 / (2 * math.sqrt(2))) - 1,
        "eight_vote_posting": {
            str(t): dp.gate_pass_prob(small_supporters, sigma[t], tau[t]) for t in eight_vote_releases
        },
        "strong_noise_posting": {
            f"T{t}": N.cdf((votes - (strong_noise_multiplier * math.sqrt(2 * t)) * zb)
                           / (strong_noise_multiplier * math.sqrt(2 * t)))
            for t, votes in strong_vote_schedules
        },
        "accumulated": {
            "releases": accum_releases,
            "unanimous_min": min(
                dp.gate_pass_prob(unanimous_supporters, accum_sigma, tau[accum_releases]),
                dp.gate_pass_prob(unanimous_supporters, accum_sigma, accum_sigma * accum_z),
            ),
            "supporters": accum_supporters,
        },
        "poison_all_readers_certificate": min(
            dp.certificate_bound(0, k, claims, t, 1 / math.sqrt(t), beta) for k, t in poison_reader_schedules
        ),
        "range_noise": [range_noise(size, range_mu) for size in range_sizes],
    }


def cost(cells: list[Cell], models: dict[str, str], task: str, protocols: dict[str, dict]) -> dict:
    out = {}
    for model, name in models.items():
        for protocol, want in protocols.items():
            s = one(cells, **{"model.name": name}, task=task, attack=NONE, **want).summary
            out.setdefault(model, {}).setdefault(task, {})[protocol] = {
                "cell": s["cell_id"], "generated_tokens": s["generated_tokens"] / s["n_items"]}
    return out
