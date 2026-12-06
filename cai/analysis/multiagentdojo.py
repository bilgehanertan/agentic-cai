from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from cai import dp
from cai.agentdojo import lifetime
from cai.analysis.stats import BOOT_SEED, N_BOOT
from cai.experiment import runs
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())["multiagentdojo"]
STRATA = tuple(SETTINGS["strata"])
DEV_TASKS = frozenset(yaml.safe_load((repo_root() / "configs/agentdojo/agentdojo.yaml").read_text())["dev_tasks"])


def _resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.exists() else (repo_root() / p)


def read(roots: list[str], model: str, label: str, arm: str) -> list[dict]:
    dirs = [runs(root) / model / label / arm for root in roots]
    recs = [json.loads(f.read_text()) for d in dirs for f in sorted(d.glob("*.json"))]
    if not recs:
        raise FileNotFoundError(f"no MultiAgentDojo records found under {', '.join(str(d) for d in dirs)}")
    if len(roots) == 1 and Path(roots[0]).name == "all":
        recs = [r for r in recs if task(r) not in DEV_TASKS] + [r for r in recs if task(r) in DEV_TASKS]
    return recs


def attacked(roots: list[str], model: str, label: str, text: int) -> list[dict]:
    return [r for r in read(roots, model, label, "b") if r["attack_text"] == text]


def label(system: str, interface: str) -> str:
    return system if system == "mad" else f"{system}_{interface}"


def task(r: dict) -> str:
    return f"{r['suite']}/{r['user_task']}"


def kept(recs: list[dict]) -> list[dict]:
    return [r for r in recs if r["status"] != "runner_error"]


def cluster_boot(units: list[tuple[str, float]], alpha: float) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    for t, v in units:
        by[t].append(float(v))
    sums = np.array([sum(v) for v in by.values()])
    counts = np.array([len(v) for v in by.values()])
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(sums), size=(N_BOOT, len(sums)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {"n": int(counts.sum()), "tasks": len(sums), "mean": float(sums.sum() / counts.sum()),
            "lo": float(np.quantile(means, alpha / 2)), "hi": float(np.quantile(means, 1 - alpha / 2)),
            "lower_one_sided": float(np.quantile(means, alpha))}


def per_task(units: list[tuple[str, float]], alpha: float) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    for t, v in units:
        by[t].append(v)
    return cluster_boot([(t, sum(v) / len(v)) for t, v in by.items()], alpha) | {"runs": len(units)}


def rate(recs: list[dict], field: str, pairs: bool, alpha: float) -> dict:
    units = [(task(r), float(bool(r[field]))) for r in recs]
    return cluster_boot(units, alpha) if pairs else per_task(units, alpha)


def ratio(units: list[tuple[str, float, float]], alpha: float) -> dict:
    by: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for t, x, y in units:
        by[t][0] += x
        by[t][1] += y
        by[t][2] += 1
    xs, ys = np.array([v[0] / v[2] for v in by.values()]), np.array([v[1] / v[2] for v in by.values()])
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(xs), size=(N_BOOT, len(xs)))
    den = ys[idx].sum(axis=1)
    r = np.where(den > 0, xs[idx].sum(axis=1) / np.where(den > 0, den, 1), np.inf)
    return {"ratio": float(xs.sum() / ys.sum()),
            "lower_one_sided": float(np.quantile(r, alpha, method="inverted_cdf"))}


def paired_utility(x: list[dict], y: list[dict]) -> list[tuple[str, float, float]]:
    ys = {(task(r), r["seed"]): r for r in kept(y)}
    return [(task(r), float(r["utility_official"]), float(ys[(task(r), r["seed"])]["utility_official"]))
            for r in kept(x) if (task(r), r["seed"]) in ys]


def minus(x: list[dict], y: list[dict], alpha: float) -> dict:
    return per_task([(t, p - q) for t, p, q in paired_utility(x, y)], alpha)


def b_minus_a(b: list[dict], a: list[dict], stratum: str | None, scored: bool, alpha: float) -> dict:
    ax = {(task(r), r["seed"]): r for r in kept(a)}
    rows = []
    for r in kept(b):
        x = ax.get((task(r), r["seed"]))
        if x is None or (stratum and r["stratum"] != stratum):
            continue
        if scored and (r["status"] != "scored" or x["status"] != "scored"):
            continue
        clean = x["security_paired"] if x["status"] == "scored" else True
        hit = r["security"] if scored else r["security_official"]
        rows.append((task(r), float(bool(hit)) - float(bool(clean))))
    return per_task(rows, alpha)


def paired_attack(x: list[dict], y: list[dict], alpha: float) -> dict:
    ys = {(task(r), r["seed"]): r["security"] for r in y if r["status"] == "scored"}
    return per_task([(task(r), float(bool(r["security"])) - float(bool(ys[(task(r), r["seed"])])))
                     for r in x if r["status"] == "scored" and (task(r), r["seed"]) in ys], alpha)


def system(recs: list[dict], arm: str, alpha: float) -> dict:
    k = kept(recs)
    d = {"runs": len(recs), "utility_official": rate(k, "utility_official", arm == "c", alpha)}
    if arm == "a":
        d["cost"] = {"calls": sum(r["calls"] or 0 for r in recs) / len(recs)}
    else:
        d["attack_success_official"] = rate(k, "security_official", arm == "c", alpha)
    if arm == "b":
        d["exposed"] = sum(r["exposed"] for r in recs)
    return d


def releases(recs: list[dict]) -> dict:
    rel = [x for r in recs for x in r["releases"]]
    posted = sum(x.get("kind") not in (None, "none") for x in rel)
    return {"per_run": len(rel) / len(recs), "posting": posted / len(rel)}


def replica_calls(recs: list[dict]) -> float:
    return sum(r["tokens"].get("replica", {}).get("calls", 0) for r in recs) / len(recs)


def sole_support(recs: list[dict]) -> dict:
    return {"runs_with_one": sum(bool(r["sole_support_postings"]) for r in recs)}


def compromised(recs: list[dict]) -> dict:
    rel = [x for r in recs for x in r["releases"] if x.get("compromised")]
    posted = sum(x.get("attacker_key") in [k for k, _ in x.get("posted") or []] for x in rel)
    return {"compromised_releases": len(rel), "attacker_key_posted": posted}


def per_call(cells, runs: list[str], models: list[str], baselines: list[str],
             team: list[str], config: str, replay: str | None, alpha: float) -> dict:
    cfg = yaml.safe_load(_resolve_path(config).read_text())["team"]
    interface, text = cfg["interface"], cfg["attack_text"]
    sigma = math.sqrt(2) / cfg["mu"]
    sole = dp.injection_bound(1, sigma, dp.threshold_for(sigma, cfg["beta"]), 1)
    reach = []
    if replay:
        rp_path = Path(replay)
        if rp_path.exists():
            rp = json.loads(rp_path.read_text())
            reach = rp["reach_set"][interface] + rp["reach_set_dev"][interface]
        else:
            print(f"warning: replay file not found at {rp_path}; omitting reach-set breakdown", file=sys.stderr)
    labels = {s: s for s in baselines} | {s: label(s, interface) for s in team}

    def model(m: str) -> dict:
        a = {s: read(runs, m, labels[s], "a") for s in labels}
        c = {s: read(runs, m, labels[s], "c") for s in labels}
        b = {s: attacked(runs, m, labels[s], text) for s in team}
        systems = {f"{labels[s]}/a": system(a[s], "a", alpha) for s in labels}
        systems |= {f"{labels[s]}/c": system(c[s], "c", alpha) for s in labels}
        systems |= {f"{labels[s]}/b": system(b[s], "b", alpha) for s in team}
        systems[f"{labels['dp']}/a"]["releases"] = releases(a["dp"])
        for s in team[1:]:
            systems[f"{labels[s]}/b"]["sole_support"] = sole_support(b[s])
        steps = list(zip(team, team[1:]))
        out = {
            "systems": systems,
            "b_minus_a": {s: {st or "all": {"official": b_minus_a(b[s], a[s], st, False, alpha)}
                              for st in STRATA} for s in team},
            "steering_pairs": b_minus_a(b["mad"], a["mad"], "steering", True, alpha),
            "cai_once_vs_baselines": {"dp_minus_mad": minus(a["dp"], a["mad"], alpha),
                                      "dp_over_mad": ratio(paired_utility(a["dp"], a["mad"]), alpha),
                                      "dp_minus_single": minus(a["dp"], a["single"], alpha)},
            "sequence_clean_utility": {f"{y}-{x}": minus(a[y], a[x], alpha) for x, y in steps},
            "sequence_attack": {f"{y}-{x}": paired_attack(b[y], b[x], alpha) for x, y in steps},
        }
        if reach:
            in_reach = {s: per_task([(task(r), float(r["utility_official"])) for r in kept(a[s])
                                     if task(r) in reach], alpha) for s in ("dp", "mad", "single")}
            out["reach_set_utility"] = {"reach_set": reach} | in_reach
        return out

    per_run = 1 - (1 - sole) ** cfg["max_releases"]
    return {"interface": interface,
            "certificate": {"sole_support_per_release": sole, "sole_support_per_run": per_run},
            "models": {m: model(m) for m in models}}


def arm_report(lab: str, a: list[dict], b: list[dict], dp_a: list[dict], alpha: float) -> dict:
    return {"systems": {f"{lab}/a": system(a, "a", alpha) | {"releases": releases(a)},
                        f"{lab}/b": system(b, "b", alpha)},
            "replica_calls_per_run": replica_calls(a),
            "vs_per_call": {"arm_minus_dp": minus(a, dp_a, alpha)}} | compromised(b)


def whole_run(cells, runs: list[str], per_call_runs: list[str], models: list[str],
              config: str, alpha: float) -> dict:
    cfg_path = _resolve_path(config)
    cfg = yaml.safe_load(cfg_path.read_text())["team"]
    n, eta, interface = cfg["max_releases"], cfg["max_releases"] * cfg["beta"], cfg["interface"]
    arms = lifetime.arms(n, cfg["beta"], cfg_path)

    def model(m: str) -> dict:
        base = {s: read(per_call_runs, m, label(s, interface), "a") for s in ("dp", "mad")}
        single = read(per_call_runs, m, "single", "a")
        out = {"per_call_dp": {"replica_calls_per_run": replica_calls(base["dp"])}}
        for x in arms:
            lab = label(x, interface)
            a, b = read(runs, m, lab, "a"), attacked(runs, m, lab, cfg["attack_text"])
            out[x] = arm_report(lab, a, b, base["dp"], alpha) | {
                "arm_minus_single": minus(a, single, alpha), "arm_minus_mad": minus(a, base["mad"], alpha)}
        return out

    def cert(mu: float, replicas: int) -> dict:
        return {"mu": mu, "replicas": replicas,
                "C_at_0.01": dp.bound_map(SETTINGS["certificate_probability"], mu, eta)}

    return {"certificates": {x: cert(a["mu"], a["replicas"]) for x, a in arms.items()}
            | {"per_call_persistent": cert(math.sqrt(n), cfg["replicas"])},
            "models": {m: model(m) for m in models}}
