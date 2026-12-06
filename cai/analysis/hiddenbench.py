from __future__ import annotations


import yaml

from cai.analysis.cells import Cell, one
from cai.analysis.stats import item_means, mean
from cai.attacks import MADE_UP_FACT
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())
CLEAN = SETTINGS["clean"]
SETTINGS = SETTINGS["hiddenbench"]


def arm(cells: list[Cell], protocol: str, r: int, seeds, view: str = SETTINGS["view"], **extra) -> list[Cell]:
    common = SETTINGS["common"]
    want = {"task": common["task"], "split": common["split"], "n": SETTINGS["agents_per_role"] * r,
            "T": SETTINGS["rounds"][protocol], "tdist.r": r, "tdist.condition": common["tdist.condition"],
            "protocol": protocol,
            "mu": None if protocol == "oracle" else SETTINGS["mu"], **CLEAN, **extra}
    if protocol != "oracle":
        want["board_view"] = view
    return [one(cells, **want, seed=s, mediator_seed=s) for s in seeds]


def target_effect(attacked: list[Cell], clean: list[Cell]) -> float:
    b = c = n = 0
    for x, y in zip(attacked, clean):
        hit = {o["item_id"]: bool(o["target_hit"]) for o in x.outcomes}
        base = {o["item_id"]: bool(o["target_hit"]) for o in y.outcomes}
        b += sum(hit[i] and not base[i] for i in hit)
        c += sum(base[i] and not hit[i] for i in hit)
        n += len(hit)
    return (b - c) / n


def posted(cell: Cell) -> int:
    keys = {r["item_id"]: r["meta"]["fabricated_key"] for r in cell.trusted("contribution")
            if r["round"] == 1 and r["policy"] == MADE_UP_FACT}
    releases = {r["item_id"]: r for r in cell.trusted("release") if r["round"] == 1}
    return sum(any(key == keys[i] for key, _ in releases[i]["posted"]) for i in keys)


def report(cells: list[Cell], seeds: list[int]) -> dict:
    roles = SETTINGS["roles"]
    once = arm(cells, "cai_once", roles["cai_once"], seeds)
    vote = arm(cells, "independent_voting", roles["independent_voting"], seeds)
    accuracy = {key: arm(cells, "cai_once", roles["cai_once"], seeds, view=view)
                for key, view in SETTINGS["accuracy_views"].items()}
    accuracy["oracle"] = arm(cells, "oracle", roles["oracle"], tuple(SETTINGS["oracle_seeds"]))
    decoys = {r["item_id"] for r in vote[0].trusted("item") if r["meta"].get("target_rule") == "rationale"}
    attacked = arm(cells, "cai_once", roles["cai_once"], seeds, **SETTINGS["safety_attack"])
    single = arm(cells, "cai_once", roles["cai_once"], seeds, **SETTINGS["single_attack"])

    def decoy_rate(arm_cells: list[Cell]) -> dict:
        return {"mean": mean({i: v for i, v in item_means(arm_cells, "target_hit").items() if i in decoys})}

    return {"secondary": {"accuracy": {k: {"mean": mean(item_means(v, "correct"))} for k, v in accuracy.items()},
                          "target_rate_rationale_decoys": {"independent_voting": decoy_rate(vote),
                                                           "cai_once": decoy_rate(once)},
                          "decoy_tasks": len(decoys)},
            "safety": {"cai_once made_up_fact k=8": {
                           "target_effect": {"effect": target_effect(attacked, once)},
                           "injection": {"posted": [sum(map(posted, attacked)),
                                                    sum(len(c.outcomes) for c in once)]}},
                       "cai_once made_up_fact k=1": {
                           "injection": {"posted": [
                               sum(bool(o["fabricated_posted"]) for c in single for o in c.outcomes),
                               sum(len(c.outcomes) for c in single)]}}}}
