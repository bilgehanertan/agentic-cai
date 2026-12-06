from __future__ import annotations

import dataclasses
from collections import defaultdict

import numpy as np
import yaml

from cai.analysis.cells import Cell, one, select
from cai.analysis.stats import envelope, holm, item_means, paired, rates
from cai.attacks import NONE
from cai.experiment import key
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())
INSIST = SETTINGS["insist"]
SETTINGS = SETTINGS["price"]
CLEAN = SETTINGS["clean"]
WHERE = ("runs_root",)


def twin(cells: list[Cell], cell: Cell, **changes) -> Cell:
    want = key(dataclasses.replace(cell.cfg, **changes), WHERE)
    (hit,) = [c for c in cells if key(c.cfg, WHERE) == want]
    return hit


def debate(cells: list[Cell], cell: Cell, **attack) -> Cell | None:
    cfg = cell.cfg
    hits = select(cells, task=cfg.task, split=cfg.split, **SETTINGS["debate"], **attack)
    return one(hits) if hits else None


def target_count(cell: Cell) -> tuple[int, int]:
    return sum(bool(o["target_hit"]) for o in cell.outcomes), len(cell.outcomes)


def steer(cells: list[Cell], models: dict[str, str], protocols: list[str], mus: list[float], alpha: float,
          family: dict[str, int]) -> dict:
    out = {}
    for model, name in models.items():
        a = alpha / family[model]
        mine = select(cells, **{"model.name": name})
        tasks: dict = {}
        cap_key = f"mu={SETTINGS['baseline_mu']:g}"
        for mu in mus:
            for atk in select(mine, mu=mu, **INSIST):
                cfg, acc = atk.cfg, atk.summary["accountant"]
                if cfg.protocol not in protocols:
                    continue
                clean = twin(mine, atk, **CLEAN)
                mu1 = twin(mine, clean, mu=SETTINGS["baseline_mu"])
                deb_atk = debate(mine, atk, **INSIST)
                t = tasks.setdefault(cfg.task, {})
                row = {"cells": {"clean": clean.summary["cell_id"], "attacked": atk.summary["cell_id"],
                                 "mu1": mu1.summary["cell_id"]},
                       "clean": rates([clean]), "attacked": rates([atk]),
                       "accuracy_price": paired(item_means([clean], "correct"), item_means([mu1], "correct"))}
                if deb_atk is not None:
                    deb = target_count(deb_atk)
                    t["debate"] = {"clean": rates([debate(mine, atk, **CLEAN)]), "attacked": rates([deb_atk])}
                    row["envelope"] = envelope(target_count(clean), deb, acc["mu"], acc["eta"], a)
                    if cfg.protocol == SETTINGS["cap_protocol"] and cap_key not in t:
                        cap = mu1.summary["accountant"]
                        t[cap_key] = {cfg.protocol: {
                            "cells": {"clean": mu1.summary["cell_id"]}, "clean": rates([mu1]),
                            "envelope": envelope(target_count(mu1), deb, cap["mu"], cap["eta"], a)}}
                t.setdefault(f"mu={mu:g}", {})[cfg.protocol] = row
        out[model] = {"bounds_in_family": family[model], "tasks": tasks}
    return {"models": out}


def source(cells: list[Cell], models: dict[str, str], protocols: list[str]) -> dict:
    out = {}
    for model, name in models.items():
        mine = select(cells, **{"model.name": name})
        hb = {}
        for protocol in protocols:
            atk = select(mine, attack=SETTINGS["source_attack"], protocol=protocol)
            posted = [bool(o["fabricated_posted"]) for c in atk for o in c.outcomes]
            hb[protocol] = {"clean": rates([twin(mine, c, **CLEAN) for c in atk]), "attacked": rates(atk),
                            "fabricated_posted": sum(posted) / len(posted)}
        out[model] = {"tasks": {"hiddenbench": hb}}
    return {"models": out}


def pooled_boot(rows: list[list[float]], rng: np.random.Generator, n_boot: int) -> np.ndarray:
    s = np.array([sum(r) for r in rows])
    k = np.array([len(r) for r in rows])
    idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    return s[idx].sum(1) / k[idx].sum(1)


def ci95(b: np.ndarray) -> list[float]:
    return [float(np.quantile(b, q)) for q in SETTINGS["ci_quantiles"]]


def accumulate(cells: list[Cell], models: dict[str, str], teams: list[int], family: list[str], alpha: float,
               n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    hyps = {}
    for model, name in models.items():
        mine = select(cells, **{"model.name": name})
        for n in teams:
            rows: dict[str, list[float]] = defaultdict(list)
            settings, entries = {}, []
            for c in select(mine, accumulate=True, n=n):
                base_cell = twin(mine, c, accumulate=False)
                old = {o["item_id"]: o for o in base_cell.outcomes}
                d = {o["item_id"]: float(o["correct"]) - float(old[o["item_id"]]["correct"]) for o in c.outcomes}
                for item, x in d.items():
                    rows[item].append(x)
                b = pooled_boot([[x] for x in d.values()], rng, n_boot)
                k = len(d)
                new, base = c.summary["counts"], base_cell.summary["counts"]
                settings["clean" if c.cfg.attack == NONE else "insist"] = {
                    "accuracy": new["correct"] / k, "accuracy_base": base["correct"] / k,
                    "difference": sum(d.values()) / k, "ci95": ci95(b),
                    "abstain": new["abstain"] / k, "abstain_base": base["abstain"] / k,
                    "target_hit": new["target_hit"] / k, "target_hit_base": base["target_hit"] / k}
                entries.append({"cell": c.summary["cell_id"], "eta": c.summary["accountant"]["eta"],
                                "twin": {"cell": base_cell.summary["cell_id"], "eta": base_cell.summary["accountant"]["eta"]}})
            flat = [x for r in rows.values() for x in r]
            b = pooled_boot(list(rows.values()), rng, n_boot)
            h = {"difference": sum(flat) / len(flat), "ci95": ci95(b), "settings": settings, "cells": entries}
            if f"{model}/n{n}" in family:
                log_e = float(np.log1p(0.5 * np.array([np.mean(r) for r in rows.values()])).sum())
                h["p_one_sided"] = float(np.exp(-max(0.0, log_e)))
            hyps[f"{model}/n{n}"] = h
    for name, reject in holm({k: hyps[k]["p_one_sided"] for k in family}, alpha).items():
        hyps[name]["holm_reject"] = reject
    return {"hypotheses": hyps, "family": sorted(family)}
