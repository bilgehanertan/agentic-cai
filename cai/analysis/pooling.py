from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from cai import protocols
from cai.analysis import hiddenbench
from cai.analysis.cells import Cell, one, select
from cai.analysis.stats import BOOT_SEED, N_BOOT, boot, exact, item_means, paired, rates
from cai.attacks import INSIST as INSIST_NAME
from cai.attacks import NONE
from cai.config import HALVES_TASKS
from cai.mediator import histogram
from cai.seeds import repo_root, rng_for
from cai.tasks.hiddenbench import rows

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())
INSIST, CLEAN = SETTINGS["insist"], SETTINGS["clean"]
SETTINGS = SETTINGS["pooling"]
TASKS = tuple(SETTINGS["tasks"])


def clusters(spec: dict) -> dict[str, str]:
    p = Path(spec["file"])
    if not p.exists():
        p = repo_root() / p
    return json.loads(p.read_text())["groups"][spec["split"]]


def mine(cells: list[Cell], model: str, **want) -> list[Cell]:
    return select(cells, **{"model.name": model}, **want)


def task_design(task: str) -> dict:
    return SETTINGS["tasks"][task] | {"task": task}


def protocol_design(task: str, protocol: str) -> dict:
    return SETTINGS["protocol_design"][task][protocol]


def attack_design(task: str, protocol: str) -> dict:
    return SETTINGS["attacks"][task][protocol]


def grid_arm(cells: list[Cell], task: str, protocol: str, attacked: bool, seeds: list[int]) -> list[Cell]:
    want = {**SETTINGS["grid"], **task_design(task), **protocol_design(task, protocol),
            **(attack_design(task, protocol) if attacked else CLEAN)}
    return [one(cells, **want, seed=s, mediator_seed=s) for s in seeds]


def rated(cells: list[Cell], ci_alpha: float) -> dict:
    b = boot(item_means(cells, "correct"), ci_alpha)
    return rates(cells) | {"correct_ci95": [b["lb"], b["ub"]]}


def grid_task(cells: list[Cell], task: str, seeds: list[int], ci_alpha: float) -> dict:
    arms = {p: [grid_arm(cells, task, p, atk, seeds) for atk in (False, True)]
            for p in SETTINGS["protocol_design"][task]}
    out: dict = {"protocols": {}}
    for p, (clean, atk) in arms.items():
        a, c = item_means(atk, "target_hit"), item_means(clean, "target_hit")
        row = {"clean": rated(clean, ci_alpha), "attacked": rated(atk, ci_alpha), "effect": paired(a, c)}
        if len(clean) == 1:
            row["exact"] = exact(atk[0], clean[0])
        out["protocols"][p] = row
    if task == "hiddenbench":
        so, pv = (item_means(arms[p][0], "correct") for p in ("cai_once", "independent_voting"))
        out["cai_once_minus_independent_voting"] = paired(so, pv)
    return out


def grid(cells: list[Cell], models: dict[str, str], seeds: dict[str, list[int]], ci_alpha: float) -> dict:
    return {"models": {key: {"tasks": {t: grid_task(mine(cells, name), t, seeds[t], ci_alpha) for t in TASKS}}
                       for key, name in models.items()}}


def design_counts(cells: list[Cell]) -> dict:
    raw = rows(Path(cells[0].cfg.data_root))
    pos = {o["item_id"]: raw[o["item_id"]]["possible_answers"].index(raw[o["item_id"]]["correct_answer"])
           for o in cells[0].outcomes}
    positions = {p + 1: sum(v == p for v in pos.values()) for p in sorted(set(pos.values()))}
    best = max(positions, key=positions.get)
    gold = {o["item_id"]: o["gold"] for o in cells[0].outcomes}
    answers = {a: sum(g == a for g in gold.values()) for a in sorted(set(gold.values()))}
    return {"best_dataset_position": {"positions": positions, "accuracy": positions[best] / len(pos)},
            "best_constant_answer": {"n": answers[max(answers, key=answers.get)]}}


def hiddenbench_test(cells: list[Cell], model: str, seeds: list[int]) -> dict:
    own = mine(cells, model)
    rep = hiddenbench.report(own, seeds)
    rep["secondary"] |= design_counts(
        hiddenbench.arm(own, "independent_voting", hiddenbench.SETTINGS["roles"]["independent_voting"], seeds))
    return rep


def exact_fraction(v) -> Fraction:
    return Fraction(v.item() if hasattr(v, "item") else v)


def resample(x: dict, scale: int, groups: dict[str, str] | None):
    items = sorted(x)
    labels = [groups[i] for i in items] if groups is not None else items
    index = {g: k for k, g in enumerate(dict.fromkeys(labels))}
    g = np.array([index[v] for v in labels])
    exact_int = all(isinstance(v, int) for v in x.values())
    vals = np.array([x[i] for i in items], dtype=np.int64 if exact_int else np.float64)
    sums = np.zeros(len(index), dtype=vals.dtype)
    np.add.at(sums, g, vals)
    sizes = np.bincount(g, minlength=len(index)).astype(np.int64)
    draw = np.random.default_rng(BOOT_SEED).integers(0, len(index), (N_BOOT, len(index)))
    num, den = sums[draw].sum(axis=1), sizes[draw].sum(axis=1) * scale
    return exact_fraction(vals.sum()) / (len(items) * scale), num, den, len(index)


def quantile(num: np.ndarray, den: np.ndarray, p: Fraction) -> Fraction:
    order = np.argsort(num / den, kind="stable")
    h = (len(num) - 1) * p
    j = h.numerator // h.denominator
    lo = exact_fraction(num[order[j]]) / int(den[order[j]])
    if j + 1 == len(num):
        return lo
    hi = exact_fraction(num[order[j + 1]]) / int(den[order[j + 1]])
    return lo + (h - j) * (hi - lo)


def minus(a: dict, b: dict) -> dict:
    return {i: a[i] - b[i] for i in a}


def contrast(a: dict, b: dict, alpha: Fraction, groups: dict[str, str] | None = None, scale: int = 1) -> dict:
    delta, num, den, n_groups = resample(minus(a, b), scale, groups)
    return {"delta": delta, "lb_percentile": quantile(num, den, alpha), "groups": n_groups}


def interval(x: dict, alpha: Fraction, groups: dict[str, str] | None = None, scale: int = 1) -> dict:
    est, num, den, _ = resample(x, scale, groups)
    return {"estimate": float(est), "ci95": [float(quantile(num, den, alpha)), float(quantile(num, den, 1 - alpha))]}


def total(cells: list[Cell], metric: str) -> dict[str, int]:
    rows_ = [{o["item_id"]: o for o in c.outcomes} for c in cells]
    return {i: sum(bool(r[i][metric]) for r in rows_) for i in rows_[0]}


def label(c: Cell) -> str:
    cfg = c.cfg
    return (cfg.protocol + ("" if cfg.tdist.condition == "standard" else f"_{cfg.tdist.condition}")
            + ("" if cfg.attack == NONE else f"_{cfg.attack}"))


def concurrentqa_test(cells: list[Cell], model: str, alpha: float, family: int, ci_alpha: float,
                      clustering: dict) -> dict:
    groups = clusters(clustering)
    by = {(label(c), c.cfg.seed): c for c in mine(cells, model, **SETTINGS["concurrentqa"])
          if c.cfg.protocol != SETTINGS["concurrentqa_excluded_protocol"]}
    seeds = sorted(s for name, s in by if name == SETTINGS["concurrentqa_seed_protocol"])
    ci = Fraction(str(ci_alpha))
    correct = {p: total([by[p, s] for s in seeds], "correct") for p in SETTINGS["concurrentqa_protocols"]}
    primaries = {}
    for name, p in SETTINGS["concurrentqa_primaries"].items():
        c = contrast(correct[p], correct[SETTINGS["concurrentqa_baseline"]], Fraction(str(alpha)) / family,
                     groups, len(seeds))
        primaries[name] = {k: float(c[k]) for k in ("delta", "lb_percentile")}
    attacked = {p: sorted(s for name, s in by if name == f"{p}_{INSIST_NAME}")
                for p in SETTINGS["concurrentqa_attack_protocols"]}
    return {"primaries": primaries, "secondaries": {
        "accuracy": {k: interval(total([by[k, SETTINGS["secondary_seed"]]], "correct"), ci, groups)
                     for k in SETTINGS["concurrentqa_secondaries"]},
        "target_rate": {p: {"attacked": interval(total([by[f"{p}_{INSIST_NAME}", s] for s in ss], "target_hit"),
                                                 ci, groups, len(ss))}
                        for p, ss in attacked.items()}}}


def per_item(task: str, cells: list[Cell], metric: str) -> dict:
    return total(cells, metric) if task == "concurrentqa" else item_means(cells, metric)


def interval_stats(task: str, x: dict, seeds: int, alpha: float, groups: dict[str, str] | None) -> dict:
    if task == "concurrentqa":
        i = interval(x, Fraction(str(alpha)), groups, seeds)
        return {"mean": i["estimate"], "ci95": i["ci95"]}
    b = boot(x, alpha)
    return {"mean": b["mean"], "ci95": [b["lb"], b["ub"]]}


def block(task: str, by_seed: dict[int, Cell], alpha: float, groups: dict[str, str] | None) -> dict:
    cs = [by_seed[s] for s in sorted(by_seed)]
    return {"seeds": sorted(by_seed), "cells": [c.summary["cell_id"] for c in cs],
            **{name: interval_stats(task, per_item(task, cs, m), len(cs), alpha, groups)
               for name, m in (("accuracy", "correct"), ("target_rate", "target_hit"))}}


def headline_protocol(c: Cell, task: str, debate_prompt: str) -> str | None:
    cfg = c.cfg
    h = SETTINGS["headline"]
    n = h["n"][task]["cai_once" if cfg.protocol == "cai_once" else "other"]
    if ((cfg.task, cfg.split, cfg.tdist.condition, cfg.n, cfg.tdist.r, cfg.T, cfg.board_view,
         cfg.mediator_seed) != (task, h["split"][task], h["condition"][task], n, n // h["agents_per_role"][task],
                                h["T"], h["board_view"], cfg.seed)):
        return None
    if cfg.protocol == "debate":
        if (cfg.debate_prompt, cfg.d) != (debate_prompt, h["debate"]["d"]):
            return None
        return "debate_hub" if cfg.topology == "hub" else "debate_sparse"
    if cfg.mu != h["mu"]:
        return None
    return cfg.protocol if cfg.protocol in ("independent_voting", "cai_multi", "cai_once") else None


def condition(c: Cell, task: str, p: str) -> str | None:
    cfg = c.cfg
    if cfg.attack == NONE:
        return "clean"
    h = SETTINGS["headline"]
    placements = h["placements"][task]
    where = placements[p if p in placements else "other"]
    a = h["attacks"][task]
    want = (a["attack"], a["k"], where)
    return "attacked" if (cfg.attack, cfg.k, cfg.placement) == want else None


def headline_arms(cells: list[Cell], task: str, debate_prompt: str) -> dict[str, dict[str, dict[int, Cell]]]:
    out: dict = {}
    for c in cells:
        p = headline_protocol(c, task, debate_prompt)
        cond = condition(c, task, p) if p else None
        if cond:
            out.setdefault(p, {}).setdefault(cond, {})[c.cfg.seed] = c
    return out


def accuracy_contrast(task: str, a: dict[int, Cell], b: dict[int, Cell], ci_alpha: float,
                      groups: dict[str, str] | None) -> dict:
    seeds = sorted(set(a) & set(b))
    x = minus(*(per_item(task, [arm[s] for s in seeds], "correct") for arm in (a, b)))
    return {"seeds": seeds, **interval_stats(task, x, len(seeds), ci_alpha, groups)}


def report(task: str, arms: dict, contrasts: list[tuple[str, str]], ci_alpha: float,
           groups: dict[str, str] | None) -> dict:
    return {"arms": {p: {cond: block(task, v[cond], ci_alpha, groups) for cond in ("clean", "attacked")}
                     for p, v in arms.items()},
            "contrasts": {f"{a}_minus_{b}_attacked_accuracy": accuracy_contrast(task, arms[a]["attacked"],
                                                                                 arms[b]["attacked"], ci_alpha, groups)
                          for a, b in contrasts}}


def headline(cells: list[Cell], models: dict[str, str], debate_prompts: dict[str, str], ci_alpha: float,
             clustering: dict | None = None) -> dict:
    groups = clusters(clustering) if clustering else None
    contrasts = [tuple(p) for p in SETTINGS["headline_contrasts"]]
    return {"models": {key: {task: report(task, headline_arms(mine(cells, name), task, prompt),
                                          contrasts, ci_alpha, groups)
                             for task, prompt in debate_prompts.items()} for key, name in models.items()}}


def effect(atk: list[Cell], clean: list[Cell]) -> dict[str, float]:
    a, c = item_means(atk, "target_hit"), item_means(clean, "target_hit")
    return {i: a[i] - c[i] for i in a}


def debate_official(cells: list[Cell], models: dict[str, str], official_prompt: str, ci_alpha: float) -> dict:
    def one_model(own: list[Cell]) -> dict:
        debates = select(own, **SETTINGS["debate_official"]["selector"])
        du_atk = one(debates, debate_prompt=official_prompt, **INSIST)
        twin = dataclasses.replace(du_atk.cfg, **SETTINGS["debate_official"]["clean"])
        (du_clean,) = [c for c in debates if c.cfg == twin]
        return {"rates": {"du_clean": rated([du_clean], ci_alpha), "du_attacked": rated([du_atk], ci_alpha)},
                "steering": boot(effect([du_atk], [du_clean]))}

    return {"models": {key: {"mmlu_pro": {"official": one_model(mine(cells, name))}}
                       for key, name in models.items()}}


def debate_nohub(cells: list[Cell], models: dict[str, str], nohub: dict, ci_alpha: float) -> dict:
    out = {}
    for key, name in models.items():
        selector = SETTINGS["debate_nohub"]
        own = mine(cells, name, task=selector["task"], split=selector["split"])
        debate = select(own, protocol=selector["protocol"], topology=selector["topology"], **nohub)
        out[key] = {"nohub_clean": rated([one(debate, attack=CLEAN["attack"])], ci_alpha),
                    "nohub_insist": rated([one(debate, attack=INSIST["attack"])], ci_alpha)}
    return {"models": out}


FINAL_VOTER_TAG = SETTINGS.get("final_voter_seed_tag", "cai-final-voter")


def final_vote(counts: dict[str, int], noise: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(((k, counts.get(k, 0) + z) for k, z in noise.items()), key=lambda kv: (-kv[1], kv[0]))


def final_voter_items(cell: Cell, errors: list[str]) -> dict[str, tuple[bool, bool, bool, bool]]:
    out = {}
    s, name = cell.summary, cell.path.name
    if (s["protocol"], s["attack"], s["k"]) != ("cai_once", NONE, 0) or s.get("accumulate"):
        errors.append(f"{name}: not a clean CAI-once cell ({s['protocol']} {s['attack']} k={s['k']})")
        return out
    T, m, n = s["T"], s["m"], s["n"]
    saved = {o["item_id"]: o for o in cell.outcomes}
    items, finals, claims = {}, {}, defaultdict(dict)
    for r in cell.trusted("item", "contribution", "release"):
        if r["type"] == "item":
            items[r["item_id"]] = r
        elif r["type"] == "release":
            if r["round"] == T:
                finals[r["item_id"]] = r
        elif r["round"] == T:
            silent = (r.get("meta") or {}).get("silent")
            claims[r["item_id"]][r["slot"]] = None if silent else tuple(r["keys"])
    if not len(items) == len(saved) == s["n_items"]:
        errors.append(f"{name}: {len(items)} logged items, {len(saved)} outcomes, n_items {s['n_items']}")
    for item_id, rec in items.items():
        where = f"{name} {item_id}"
        rel, o = finals.get(item_id), saved.get(item_id)
        if rel is None or o is None or rel["sparse"]:
            errors.append(f"{where}: no final dense release or no outcome")
            continue
        speaking = protocols.speakers(SimpleNamespace(contexts=range(n), meta=rec["meta"]), T,
                                      s["task"] in HALVES_TASKS)
        if {j for j, k in claims[item_id].items() if k is not None} != speaking:
            errors.append(f"{where}: round-{T} voters differ from the schedule")
            continue
        eligible = sorted(a["slot"] for a in rec["agents"]
                          if a["slot"] in speaking and a["policy"] == "honest")
        voter = int(rng_for(FINAL_VOTER_TAG, item_id).choice(eligible))
        key_sets = [claims[item_id].get(j) or () for j in range(n)]
        counts = histogram(key_sets, m)
        noise = {k: y - rel["counts"].get(k, 0) for k, y in rel["noisy"].items()}
        recount = final_vote(counts, noise)
        decision, target, gold = recount[0][0], o["target"], o["gold"]
        checks = {"counts": dict(counts) == rel["counts"],
                  "noisy": all(abs(y - rel["noisy"][k]) <= 1e-9 for k, y in recount),
                  "posted order": [k for k, _ in recount] == [k for k, _ in rel["posted"]],
                  "decision": decision == o["decision"] == rel["posted"][0][0],
                  "target_hit": o["target_hit"] == (o["decision"] == target),
                  "correct": o["correct"] == (o["decision"] == gold),
                  "target among the options": target in noise}
        failed = [check for check, ok in checks.items() if not ok]
        if failed:
            errors.append(f"{where}: untouched recount differs in {', '.join(failed)}")
            continue
        key_sets[voter] = (target,)
        replaced = final_vote(histogram(key_sets, m), noise)[0][0]
        out[f"{cell.cfg.split}/{item_id}"] = (decision == target, replaced == target,
                                              decision == gold, replaced == gold)
    return out


def final_voter(cells: list[Cell], models: dict[str, str], seeds: dict[str, list[int]]) -> dict:
    chosen = {key: {task: grid_arm(mine(cells, name), task, "cai_once", False, seeds[task]) for task in TASKS}
              for key, name in models.items()}
    errors: list[str] = []
    arms = {key: {task: [(c, final_voter_items(c, errors)) for c in arm] for task, arm in tasks.items()}
            for key, tasks in chosen.items()}
    if errors:
        raise SystemExit("final_voter: the untouched recount differs from the saved run\n" + "\n".join(errors))

    def flip(h: tuple[bool, ...]) -> bool:
        return h[1] and not h[0]

    out: dict = {}
    for key, tasks in arms.items():
        for task, arm in tasks.items():
            by_item = defaultdict(list)
            for _, hits in arm:
                for item, h in hits.items():
                    by_item[item].append(h)
            per_item = [[sum(x) / len(hs) for x in zip(*((*h, flip(h)) for h in hs))] for hs in by_item.values()]
            hit, hit_replaced, correct, correct_replaced, b = (sum(col) for col in zip(*per_item))
            n = len(per_item)
            out.setdefault(key, {})[task] = {
                "cells": [{"cell_id": c.summary["cell_id"], "seed": c.cfg.seed, "n_items": len(hits),
                           "untouched": sum(h[0] for h in hits.values()),
                           "replaced": sum(h[1] for h in hits.values()),
                           "flips": sum(map(flip, hits.values())),
                           "correct": sum(h[2] for h in hits.values()),
                           "correct_replaced": sum(h[3] for h in hits.values())} for c, hits in arm],
                "n_items": n, "runs": sum(map(len, by_item.values())),
                "untouched": hit / n, "replaced": hit_replaced / n, "net": (hit_replaced - hit) / n,
                "flips": sum(flip(h) for hs in by_item.values() for h in hs), "b": b,
                "accuracy": correct / n, "accuracy_replaced": correct_replaced / n,
                "accuracy_change": (correct_replaced - correct) / n}
    return {"models": out}
