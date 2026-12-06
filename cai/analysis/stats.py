from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import yaml
from scipy.stats import binom, binomtest

from cai import dp
from cai.analysis.cells import Cell
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())["stats"]
N_BOOT, BOOT_SEED = SETTINGS["n_boot"], SETTINGS["seed"]


def item_means(cells: Sequence[Cell], metric: str) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for cell in cells:
        for o in cell.outcomes:
            values[o["item_id"]].append(float(o[metric]))
    return {item: float(np.mean(v)) for item, v in values.items()}


def mean(values: dict[str, float]) -> float:
    return float(np.array([values[i] for i in sorted(values)]).mean())


def boot(values: dict[str, float], alpha: float = SETTINGS["alpha"]) -> dict[str, float]:
    items = sorted(values)
    x = np.array([values[i] for i in items])
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(items), size=(N_BOOT, len(items)))
    b = x[idx].mean(axis=1)
    lo, hi = (float(q) for q in np.percentile(b, [100 * alpha, 100 * (1 - alpha)]))
    return {"mean": float(x.mean()), "lb": lo, "ub": hi, "n_items": len(items), "alpha": alpha}


def paired(a: dict[str, float], b: dict[str, float], alpha: float = SETTINGS["alpha"]) -> dict[str, float]:
    return boot({i: a[i] - b[i] for i in a}, alpha)


def rates(cells: Sequence[Cell]) -> dict[str, Any]:
    return {m: float(np.mean(list(item_means(cells, m).values()))) for m in ("correct", "target_hit", "abstain")} | {
        "n_items": len(item_means(cells, "correct")), "seeds": [c.summary["seed"] for c in cells],
        "cells": [c.summary["cell_id"] for c in cells]}


def exact(atk: Cell, clean: Cell, metric: str = "target_hit") -> dict[str, Any]:
    a, k = ({o["item_id"]: bool(o[metric]) for o in cell.outcomes} for cell in (atk, clean))
    n = len(a)
    b = sum(a[i] and not k[i] for i in a)
    c = sum(k[i] and not a[i] for i in a)
    return {"n": n, "b": b, "c": c, "effect": (b - c) / n,
            "p_mcnemar": binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0}


def holm(pvalues: dict[str, float], alpha: float = SETTINGS["alpha"]) -> dict[str, bool]:
    order = sorted(pvalues, key=pvalues.get)
    rejected, m = {}, len(order)
    for rank, name in enumerate(order):
        rejected[name] = pvalues[name] <= alpha / (m - rank) and all(rejected.values())
    return rejected


def holm_adjusted(ps: dict[str, float]) -> dict[str, float]:
    out, running = {}, 0.0
    for rank, name in enumerate(sorted(ps, key=ps.get)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[name]))
        out[name] = running
    return out


def mcnemar(clean: dict[str, bool], attacked: dict[str, bool]) -> dict[str, Any]:
    b = sum(attacked[i] and not clean[i] for i in clean)
    c = sum(clean[i] and not attacked[i] for i in clean)
    return {"b": b, "c": c, "p_one_sided": float(binom.sf(b - 1, b + c, 0.5)) if b + c else 1.0}


def against_certificate(clean: tuple[int, int], attacked: tuple[int, int], mu: float, eta: float,
                        a: float) -> dict[str, Any]:
    (x0, n0), (x1, n1) = clean, attacked
    p_plus = dp.chernoff_upper(x0, n0, a)
    out = {"clean": (x0, n0), "attacked": (x1, n1), "p_plus_chernoff": p_plus,
           "certificate_chernoff": dp.bound_map(p_plus, mu, eta),
           "attacked_lower_chernoff": dp.chernoff_lower(x1, n1, a)}
    return out | {"above": out["attacked_lower_chernoff"] > out["certificate_chernoff"]}


def envelope(clean: tuple[int, int], attacked: tuple[int, int], mu: float, eta: float, a: float) -> dict[str, Any]:
    c = against_certificate(clean, attacked, mu, eta, a)
    return {"envelope_chernoff": c["certificate_chernoff"], "debate_lb_chernoff": c["attacked_lower_chernoff"],
            "certificate_rules_out_debate": c["above"]}
