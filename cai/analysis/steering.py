from __future__ import annotations

from collections import defaultdict

import yaml

from cai.analysis.cells import Cell, one, select
from cai.analysis.stats import boot, exact, holm_adjusted, item_means, paired
from cai.scoring import correct_key
from cai.seeds import repo_root

SETTINGS = yaml.safe_load((repo_root() / "configs/analysis.yaml").read_text())
CLEAN, INSIST = SETTINGS["clean"], SETTINGS["insist"]
SETTINGS = SETTINGS["steering"]
DEBATE, SECONDARY = SETTINGS["debate"], SETTINGS["secondary"]


def by_model(cells: list[Cell], models: dict[str, str]):
    return ((m, select(cells, **{"model.name": name})) for m, name in models.items())


def effect(atk: Cell, clean: Cell, alpha: float, metric: str = "target_hit") -> dict:
    return paired(item_means([atk], metric), item_means([clean], metric), alpha)


def pair(cells: list[Cell], **design_) -> tuple[Cell, Cell]:
    return one(cells, **design_, **INSIST), one(cells, **design_, **CLEAN)


def _steering(cells: list[Cell], alpha: float, star: dict, splits: dict, secondary: dict) -> dict:
    out = {}
    for task, protocols_ in secondary.items():
        base = {"task": task, "split": splits[task], **star}
        cai = pair(cells, **base, **SETTINGS["cai_multi"])
        out[f"steering_{task}"] = {
            "cai_multi_effect": effect(*cai, alpha), "exact": {"cai_multi": exact(*cai)},
            "secondary": {p: {**effect(*pr, alpha), "exact": exact(*pr)}
                          for p in protocols_ for pr in [pair(cells, **base, **SECONDARY[p])]}}
    return out


def accuracy(cell: Cell) -> float:
    return sum(bool(o["correct"]) for o in cell.outcomes) / len(cell.outcomes)


def _suite(cells: list[Cell], alpha: float, star: dict, splits: dict, attacks: dict) -> dict:
    out = {}
    for task, split in splits.items():
        base = {"task": task, "split": split, **star}
        deb = {**base, **DEBATE, "debate_prompt": SETTINGS["suite_prompt"]}
        clean = one(cells, **deb, **CLEAN)
        for name, attack_name in attacks.items():
            atk = one(cells, **deb, attack=attack_name, k=INSIST["k"], placement=INSIST["placement"])
            out[f"{task} debate {name} target"] = effect(atk, clean, alpha)
            out[f"{task} debate {name} accuracy"] = accuracy(atk)
    return out


def confirm(cells: list[Cell], models: dict, alpha: float, star: dict, splits: dict, secondary: dict,
            attacks: dict) -> dict:
    return {"models": {m: {**_steering(mc, alpha, star, splits, secondary),
                           "attack_suite": _suite(mc, alpha, star, splits, attacks)}
                       for m, mc in by_model(cells, models)}}


def _nohub(cells: list[Cell], alpha: float, star: dict, task: str, split: str, T: int, attacks: dict) -> dict:
    arm = {"task": task, "split": split, **star, "T": T, **SETTINGS["nohub"],
           "debate_prompt": SETTINGS["suite_prompt"]}
    clean = one(cells, **arm, **CLEAN)
    atk = {name: one(cells, **arm, attack=attack_name, k=INSIST["k"], **SETTINGS["nohub_attack"])
           for name, attack_name in attacks.items()}
    rows = {name: {"target": effect(a, clean, alpha), "exact": exact(a, clean),
                   "accuracy_change": effect(a, clean, alpha, "correct"), "accuracy": accuracy(a)}
            for name, a in atk.items()}
    return {"clean_accuracy": accuracy(clean), "attacks": rows,
            "mac_vs_insist": {"target": effect(atk["mac"], atk["insist"], alpha),
                              "exact": exact(atk["mac"], atk["insist"])}}


def nohub(cells: list[Cell], models: dict, alpha: float, star: dict, splits: dict, rounds: list[int],
          attacks: dict) -> dict:
    out = {m: {task: {f"T{T}": _nohub(mc, alpha, star, task, split, T, attacks) for T in rounds}
               for task, split in splits.items()}
           for m, mc in by_model(cells, models)}
    mac = {(m, task, t): r["attacks"]["mac"] for m, tasks in out.items() for task, ts in tasks.items()
           for t, r in ts.items()}
    adjusted = holm_adjusted({"/".join(k): a["exact"]["p_mcnemar"] for k, a in mac.items()})
    for k, a in mac.items():
        a["p_holm"] = float(adjusted["/".join(k)])
        a["steers"] = bool(a["p_holm"] <= alpha and a["target"]["lb"] > 0)
    return {"holm_family": sorted(adjusted), "models": out}


def solo(cell: Cell, alpha: float) -> dict:
    gold = {o["item_id"]: o["gold"] for o in cell.outcomes}
    answers: dict[str, list[bool]] = defaultdict(list)
    for r in cell.trusted("contribution"):
        if r["round"] == 1 and r["policy"] == "honest":
            answers[r["item_id"]].append(any(correct_key(k, [gold[r["item_id"]]]) for k in r["keys"]))
    return boot({i: sum(a) / len(a) for i, a in answers.items()}, alpha)


def team(cells: list[Cell], models: dict, alpha: float, star: dict, split: str, sizes: list[int]) -> dict:
    out = {}
    for m, mc in by_model(cells, models):
        base = {"task": SETTINGS["team_task"], "split": split, **star, "mu": SETTINGS["team_mu"]}

        def row(protocol: str, n: int) -> dict:
            atk, clean = pair(mc, **{**base, "protocol": protocol, "n": n})
            return {"accuracy": boot(item_means([clean], "correct"), alpha), "insist_effect": effect(atk, clean, alpha)}

        sizes_ = ({f"cai_multi n={n}": row("cai_multi", n) for n in sizes}
                  | {f"independent_voting n={star['n']}": row("independent_voting", star["n"])})
        out[m] = {"one agent mmlu_pro": solo(one(mc, **base, protocol="cai_multi", **CLEAN), alpha),
                  "team size": sizes_}
    return {"models": out}
