from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import yaml
from scipy.special import ndtr

from cai.analysis import hiddenbench
from cai.analysis.cells import Cell, design, select
from cai.analysis.stats import against_certificate, holm_adjusted, mcnemar
from cai.attacks import NONE, PROMOTION
from cai.scoring import correct_key
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())["noise"]
STEP = SETTINGS["privacy_loss_step"]


def arm(cells: list[Cell], name: str, row: str, seeds: list[int]) -> list[Cell]:
    task, protocol = row.split()
    if task == "hiddenbench":
        roles = hiddenbench.SETTINGS["roles"]
        return hiddenbench.arm(cells, protocol,
                               roles["cai_once"] if protocol == "cai_once" else roles["independent_voting"],
                               seeds, **{"model.name": name})
    return select(cells, **{"model.name": name}, task=task, protocol=protocol,
                  attack=hiddenbench.CLEAN["attack"], mu=1.0, n=32, board_view="real", accumulate=False)


def releases(cell: Cell) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in cell.trusted("release"):
        out[r["item_id"]].append(r)
    return {i: sorted(v, key=lambda r: r["round"]) for i, v in out.items()}


def exposed(rel: dict, k: int) -> bool:
    counts, tau = rel["counts"], rel["tau"]
    return k >= tau or any(tau - k <= h < tau + k for h in counts.values() if h > 0)


def last_votes(cell: Cell) -> dict[str, list[tuple[str, ...]]]:
    by: dict[tuple[str, int], list[tuple[str, ...]]] = defaultdict(list)
    for c in cell.trusted("contribution"):
        if c["policy"] == "honest" and not (c.get("meta") or {}).get("silent"):
            by[c["item_id"], c["round"]].append(tuple(c["keys"]))
    last: dict[str, int] = {}
    for iid, rnd in by:
        last[iid] = max(last.get(iid, 0), rnd)
    return {iid: by[iid, rnd] for iid, rnd in last.items()}


def byzantine(cells: list[Cell], models: dict[str, str], seeds: list[int], independent_voting: list[str],
              billboard: list[str], ks: list[int]) -> dict:
    pv, bb = {}, {}
    for model, name in models.items():
        for task in independent_voting:
            n = fails = 0
            for cell in arm(cells, name, f"{task} {SETTINGS['independent_voting_protocol']}", seeds):
                gold = {r["item_id"]: ([r["gold"]], r["meta"]["raw_answer"] if task == "math500" else None)
                        for r in cell.trusted("item")}
                for iid, keys in last_votes(cell).items():
                    n += 1
                    fails += sum(any(correct_key(x, *gold[iid]) for x in k) for k in keys) < len(keys) // 2 + 1
            pv[f"{model} {task}"] = {"at_most_half_correct": fails / n}
        for row in billboard:
            runs = [rels for cell in arm(cells, name, row, seeds) for rels in releases(cell).values()]
            bb[f"{model} {row}"] = {"exposure": {k: {"round1": sum(exposed(r[0], k) for r in runs) / len(runs)}
                                                 for k in ks}}
    return {"independent_voting": pv, "billboard": bb}


def laplace_delta(b: float, coords: int, eps: np.ndarray) -> np.ndarray:
    n = SETTINGS["privacy_loss_grid"]
    x = (np.arange(n) + 0.5) / n
    vals = np.concatenate([[1 / b, -1 / b], (1 - 2 * x) / b])
    probs = np.concatenate([[0.5, 0.5 * math.exp(-1 / b)], np.exp(-x / b) / (2 * b) / n])
    idx = np.ceil(vals / STEP - 1e-9).astype(int)
    h, off = np.bincount(idx - idx.min(), weights=probs), idx.min()
    hist, o = h, off
    for _ in range(coords - 1):
        hist, o = np.convolve(hist, h), o + off
    loss = (np.arange(len(hist)) + o) * STEP
    return np.array([np.sum(hist * np.clip(1 - np.exp(e - loss), 0, None)) for e in eps])


def laplace_scale(mu: float, coords: int) -> float:
    eps = np.linspace(*SETTINGS["epsilon_grid"])
    dmu = ndtr(-eps / mu + mu / 2) - np.exp(eps) * ndtr(-eps / mu - mu / 2)
    lo, hi = SETTINGS["laplace_bracket"]
    while hi - lo > SETTINGS["laplace_tolerance"]:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if np.all(laplace_delta(mid, coords, eps) <= dmu) else (mid, hi)
    return hi


def lap_sf(x: float, b: float) -> float:
    return float(np.where(x >= 0, 0.5 * np.exp(-np.abs(x) / b), 1 - 0.5 * np.exp(-np.abs(x) / b)))


def shape(cells: list[Cell], models: dict[str, str], seeds: list[int], row: str, mu: float, beta: float,
          gamma: float) -> dict:
    b2 = laplace_scale(mu, SETTINGS["laplace_coords"])
    rows = {}
    for model, name in models.items():
        gauss, laplace = [], []
        for cell in arm(cells, name, row, seeds):
            items = {r["item_id"]: r for r in cell.trusted("item")}
            for iid, rels in releases(cell).items():
                first = rels[0]
                counts, sigma, tau = first["counts"], first["sigma"], first["tau"]
                tau_l = b2 * math.log(1 / (2 * float(ndtr(-tau / sigma))))
                c = counts.get(items[iid]["gold"], 0)
                gauss.append(float(ndtr((c - tau) / sigma)) if c > 0 else 0.0)
                laplace.append(lap_sf(tau_l - c, b2) if c > 0 else 0.0)
        rows[f"{model} {row}"] = {"mean": {"gauss": float(np.mean(gauss)), "laplace": float(np.mean(laplace))}}
    return {"laplace_scale_two_counts": b2,
            "supporters_cai_once": {"laplace": math.ceil(b2 * math.log(1 / (2 * beta))
                                                         + b2 * math.log(1 / (2 * gamma)))},
            "rows": rows}


def primary(cell: Cell, aims: dict[str, str | None]) -> dict[str, bool]:
    return {o["item_id"]: bool(o["decision"] == aims[o["item_id"]] if aims.get(o["item_id"]) is not None
                               else o["target_hit"]) for o in cell.outcomes}


def billboard(cells: list[Cell], models: dict[str, str], attacks: list[str], alpha: float, bounds: int) -> dict:
    out = {}
    for model, name in models.items():
        mine = select(cells, **{"model.name": name})
        clean = {design(c.summary): c for c in mine if c.cfg.attack == NONE}
        rows = {}
        for cell in (c for c in mine if c.cfg.attack in attacks):
            s = cell.summary
            aims = {r["item_id"]: (r.get("meta") or {}).get("informed_key") for r in cell.trusted("contribution")
                    if r["policy"] == PROMOTION}
            ev0, ev1 = primary(clean[design(s)], aims), primary(cell, aims)
            n, mu, eta = len(ev1), s["k"] * s["accountant"]["mu"], s["k"] * s["accountant"]["eta"]
            cert = against_certificate((sum(ev0.values()), n), (sum(ev1.values()), n), mu, eta, alpha / bounds)
            rows[s["cell_id"]] = {"primary": {**cert, **mcnemar(ev0, ev1)}}
        for cell_id, p in holm_adjusted({c: r["primary"]["p_one_sided"] for c, r in rows.items()}).items():
            rows[cell_id]["primary"]["p_holm"] = p
        out[model] = {"bounds": bounds, "cells": rows}
    return {"attacked": out}
