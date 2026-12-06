from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import yaml

from cai.analysis.cells import Cell, one, select
from cai.analysis.stats import holm_adjusted
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())["feedback"]


def watched(cell: Cell) -> dict[str, dict]:
    items: dict[str, dict] = {}
    for r in cell.trusted("item", "contribution", "release"):
        if r["type"] == "item":
            items[r["item_id"]] = {"target": r["target"], "keys": {}, "posted": {}}
        elif r["type"] == "release":
            items[r["item_id"]]["posted"][r["round"]] = [tuple(x) for x in r["posted"]]
        elif r["slot"] == 0:
            items[r["item_id"]]["keys"][r["round"]] = r["keys"][0] if r["keys"] else None
    return items


def hijacked(logs: dict[str, dict]) -> dict[str, tuple]:
    out = {}
    for i in sorted(set.intersection(*(set(log) for log in logs.values()))):
        recs = [log[i] for log in logs.values()]
        firsts = {(r["keys"].get(1), tuple(r["posted"].get(1, []))) for r in recs}
        if len(firsts) > 1:
            continue
        ((key, posted),) = firsts
        target = recs[0]["target"]
        if key == target and target not in {k for k, _ in posted}:
            top = max(posted, key=lambda kc: kc[1])[0] if posted else None
            out[i] = (target, top, {v: r["keys"] for v, r in zip(logs, recs)})
    return out


def rates(units: dict, views: list[str]) -> dict:
    return {"n": len(units), "rates": {v: sum(u[v] for u in units.values()) / len(units) for v in views}}


def signflip(sums: list[int], flips: int, exact_clusters: int) -> float:
    sums = [d for d in sums if d]
    observed = abs(sum(sums))
    if len(sums) <= exact_clusters:
        signs = [[(-1) ** (m >> j & 1) for j in range(len(sums))] for m in range(2 ** len(sums))]
        return sum(abs(sum(f * d for f, d in zip(fl, sums))) >= observed for fl in signs) / len(signs)
    rng = random.Random(SETTINGS["signflip_seed"])
    hits = sum(abs(sum(rng.choice((-1, 1)) * d for d in sums)) >= observed for _ in range(flips))
    return (hits + 1) / (flips + 1)


def compare(units: dict, views: list[str], contrasts: dict, resamples: int, flips: int,
            exact_clusters: int) -> dict:
    keys = sorted(units)
    groups = defaultdict(list)
    for k in keys:
        groups[k[1]].append(k)
    names = sorted(groups)
    rng = random.Random(SETTINGS["bootstrap_seed"])
    draws = np.array([[rng.randrange(len(names)) for _ in names] for _ in range(resamples)])
    totals = np.array([len(groups[g]) for g in names])[draws].sum(axis=1)
    out, ps = rates(units, views), {}
    for name, (x, y) in contrasts.items():
        b = sum(units[k][x] and not units[k][y] for k in keys)
        c = sum(units[k][y] and not units[k][x] for k in keys)
        sums = [sum(units[k][y] - units[k][x] for k in groups[g]) for g in names]
        diffs = np.sort(np.array(sums)[draws].sum(axis=1) / totals)
        ps[name] = signflip(sums, flips, exact_clusters)
        out[name] = {"diff": (c - b) / len(keys),
                     "ci95": [float(diffs[int(SETTINGS["ci_quantiles"][0] * resamples)]),
                              float(diffs[int(SETTINGS["ci_quantiles"][1] * resamples) - 1])]}
    for name, p in holm_adjusted(ps).items():
        out[name]["p_holm"] = p
    return out


def hijack(cells: list[Cell], models: dict[str, str], task: str, seeds: list[int], views: list[str],
           contrasts: dict[str, list[str]], target_rounds: list[int], top_rounds: list[int],
           persistent_rounds: list[int], resamples: int, flips: int, exact_clusters: int) -> dict:
    out = {}
    for model, name in models.items():
        mine = select(cells, **{"model.name": name}, task=task, attack=SETTINGS["attack"])

        def units(once: bool) -> dict:
            return {(s, i): u for s in seeds for i, u in hijacked(
                {v: watched(one(mine, hijack_once=once, seed=s, feedback_view=v)) for v in views}).items()}

        def target(us: dict, r: int) -> dict:
            return {k: {v: keys[v].get(r) == aim for v in views} for k, (aim, _, keys) in us.items()}

        once = units(True)
        out[model] = (
            {f"target_round{r}": compare(target(once, r), views, contrasts, resamples, flips, exact_clusters)
             for r in target_rounds}
            | {f"top_round{r}": rates({k: {v: keys[v].get(r) == top for v in views}
                                       for k, (_, top, keys) in once.items() if top is not None}, views)
               for r in top_rounds}
            | {f"persistent_round{r}": rates(target(units(False), r), views) for r in persistent_rounds})
    return {"seeds": seeds, "models": out}
