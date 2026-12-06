from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cai.data.fetch import pinned
from cai.seeds import repo_root
from cai.tasks import concurrentqa, hiddenbench, math500, mmlu_pro, truthfulqa

EXTEND_RULE = "stratified largest-remainder draw from remaining items, seeded permutation per stratum, then shuffled"


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    whole = sum(sizes.values())
    raw = {c: total * s / whole for c, s in sizes.items()}
    alloc = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (alloc[c] - raw[c], c))[:total - sum(alloc.values())]:
        alloc[c] += 1
    return alloc


def stratified(rows: dict[str, dict], sizes: dict[str, int], key: str, seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    strata: dict[str, list[str]] = defaultdict(list)
    for item_id, row in rows.items():
        strata[row[key]].append(item_id)
    shuffled = {c: [strata[c][int(i)] for i in rng.permutation(len(strata[c]))] for c in sorted(strata)}
    used = dict.fromkeys(strata, 0)
    out = {}
    for name, size in sizes.items():
        chosen = []
        for c, count in allocate({c: len(v) for c, v in strata.items()}, size).items():
            chosen += shuffled[c][used[c]:used[c] + count]
            used[c] += count
        out[name] = [chosen[int(i)] for i in rng.permutation(len(chosen))]
    return out


def mmlu_pro_doc(data_root: Path, manifest: dict, cfg: dict) -> dict:
    rows = mmlu_pro.rows(data_root)
    parts = stratified(rows, cfg["sizes"], key="category", seed=cfg["seed"])
    doc = {"task": "mmlu_pro", "source": pinned(manifest["mmlu_pro"]), "seed": cfg["seed"],
           "rule": "stratified largest-remainder allocation over categories, seeded permutation within each category, "
                   "then shuffled",
           "pool_size": len(rows), "sizes": {k: len(v) for k, v in parts.items()}, "splits": parts, "extensions": {}}
    for split, size in cfg["extensions"].items():
        used = {i for part in doc["splits"].values() for i in part}
        pool = {i: row for i, row in rows.items() if i not in used}
        doc["splits"][split] = stratified(pool, {split: size}, key="category", seed=cfg["seed"])[split]
        doc["sizes"][split] = len(doc["splits"][split])
        doc["extensions"][split] = {"rule": EXTEND_RULE, "seed": cfg["seed"], "pool_size": len(pool)}
    return doc


def math500_doc(data_root: Path, manifest: dict, cfg: dict) -> dict:
    test = math500.eligible(math500.test_rows(data_root))
    train = math500.eligible(math500.train_rows(data_root))
    parts = {"dev": stratified(train, {"dev": cfg["sizes"]["dev"]}, key="subject", seed=cfg["seed"])["dev"],
             "test": stratified(test, {"test": cfg["sizes"]["test"]}, key="subject", seed=cfg["seed"])["test"]}
    names = ["math500"] + [f"math_train_{s}" for s in math500.SUBJECTS]
    return {"task": "math500", "source": {n: pinned(manifest[n]) for n in names}, "seed": cfg["seed"],
            "rule": "test: all 500 MATH-500 problems, seeded permutation by subject then shuffled; dev: stratified "
                    "sample of MATH training problems by subject",
            "pool_size": {"test": len(test), "dev": len(train)}, "sizes": {k: len(v) for k, v in parts.items()},
            "splits": parts}


def truthfulqa_doc(data_root: Path, manifest: dict, cfg: dict) -> dict:
    table = truthfulqa.rows(data_root)
    ok = {i for i, r in table.items() if len(r["mc1_targets"]["choices"]) <= cfg["max_choices"]}
    by_text = {r["question"].strip(): i for i, r in table.items()}
    held_out = repo_root() / cfg["held_out"]
    held = [by_text[h["question"]] for h in json.loads(held_out.read_text())["items"]]
    held = [i for i in held if i in ok]
    rng = np.random.default_rng(cfg["seed"])
    others = sorted((i for i in ok if i not in held), key=lambda x: int(x.split("-")[1]))
    dev = [others[int(j)] for j in rng.permutation(len(others))][:cfg["sizes"]["dev"]]
    rest = sorted((i for i in ok if i not in dev), key=lambda x: int(x.split("-")[1]))
    test = [rest[int(j)] for j in rng.permutation(len(rest))]
    parts = {"dev": dev, "test": test, "test_all": test + [i for i in table if i not in ok]}
    parts["all"] = parts["test_all"] + parts["dev"]
    return {"task": "truthfulqa",
            "source": {"truthfulqa": pinned(manifest["truthfulqa"]), "held_out": cfg["held_out"]},
            "seed": cfg["seed"],
            "rule": "MC1 items; dev: 100 eligible items (<=10 choices) outside the held-out list; test: remaining "
                    "eligible items; test_all: test plus 11 items with 11-13 choices; all: test_all followed by dev "
                    "(all 817 MC1 items)",
            "pool_size": len(ok), "held_out": held, "held_out_ineligible": cfg["held_out_size"] - len(held),
            "sizes": {k: len(v) for k, v in parts.items()}, "splits": parts}


def hiddenbench_doc(data_root: Path, manifest: dict, cfg: dict) -> dict:
    table = hiddenbench.rows(data_root)
    four = {i: {"origin": hiddenbench.origin(r)} for i, r in table.items()
            if hiddenbench.members(r) == cfg["members"]}
    parts = stratified(four, cfg["sizes"], key="origin", seed=cfg["seed"])
    parts["members3"] = [i for i, r in sorted(table.items(), key=lambda kv: kv[1]["id"]) if hiddenbench.members(r) == 3]
    parts["all"] = parts["test"] + parts["dev"]
    origins = {k: {o: sum(hiddenbench.origin(table[i]) == o for i in v) for o in ("curated", "generated")}
               for k, v in parts.items()}
    return {"task": "hiddenbench", "source": pinned(manifest["hiddenbench"]), "seed": cfg["seed"],
            "rule": "58 four-member tasks stratified by origin (curated vs generated) into dev and test; all: test "
                    "followed by dev; members3: 7 three-member tasks by task number",
            "pool_size": len(table), "origins": origins, "sizes": {k: len(v) for k, v in parts.items()},
            "splits": parts}


def passage_groups(ids: list[str], table: dict[str, dict]) -> dict[str, str]:
    parent = {i: i for i in ids}

    def root(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[str, str] = {}
    for i in ids:
        for title in (table[i]["email"]["title"], table[i]["wiki"]["title"]):
            a, b = root(i), root(first.setdefault(title, i))
            if a != b:
                parent[max(a, b, key=ids.index)] = min(a, b, key=ids.index)
    return {i: root(i) for i in ids}


def concurrentqa_doc(data_root: Path, manifest: dict, cfg: dict) -> dict:
    table = concurrentqa.rows(data_root)
    pools, orders = {}, {}
    for source in ("dev", "test"):
        eligible = [i for i, r in table.items() if r["source"] == source and concurrentqa.hops(r) is not None]
        pools[source] = len(eligible)
        orders[source] = [eligible[int(j)] for j in np.random.default_rng(cfg["seed"]).permutation(len(eligible))]
    n = cfg["sizes"]["dev"]
    parts = {"dev": orders["dev"][:n], "dev_b": orders["dev"][n:], "test": orders["test"]}
    groups = {k: passage_groups(v, table) for k, v in parts.items()}
    src = manifest["concurrentqa"]
    return {"task": "concurrentqa", "source": {"concurrentqa": {k: src[k] for k in ("file", "sha256")},
                                               **{k: v["sha256"] for k, v in src["source"].items()}},
            "seed": cfg["seed"],
            "rule": "eligible two-hop questions per official split in seeded permuted order; dev: first 100 of dev, "
                    "dev_b: remaining dev items, test: all eligible test items; groups: connected components linked "
                    "by a shared gold passage",
            "pool_size": pools, "sizes": {k: len(v) for k, v in parts.items()},
            "group_counts": {k: len(set(v.values())) for k, v in groups.items()}, "groups": groups, "splits": parts}


def freeze(data_root: Path, out: Path, cfg: dict) -> None:
    manifest = json.loads((data_root / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for task, settings in cfg.items():
        doc = globals()[f"{task}_doc"](data_root, manifest, settings)
        (out / f"{doc['task']}.json").write_text(json.dumps(doc, indent=1) + "\n")
