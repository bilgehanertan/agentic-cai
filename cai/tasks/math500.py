from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from cai.math_equiv import last_boxed_only_string, remove_boxed
from cai.mediator import normalise_math
from cai.seeds import rng_for
from cai.tasks import Item, read_raw

SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus")


def test_rows(data_root: Path) -> dict[str, dict]:
    return {r["unique_id"]: {"problem": r["problem"], "answer": r["answer"], "level": r["level"],
                             "subject": r["unique_id"].split("/")[1]}
            for r in read_raw(data_root, "math500")}


def train_rows(data_root: Path) -> dict[str, dict]:
    out = {}
    for subject in SUBJECTS:
        for i, r in enumerate(read_raw(data_root, f"math_train_{subject}")):
            boxed = last_boxed_only_string(r["solution"])
            out[f"train/{subject}/{i}"] = {"problem": r["problem"], "answer": remove_boxed(boxed) if boxed else None,
                                           "level": r["level"], "subject": subject}
    return out


def eligible(rows: dict[str, dict]) -> dict[str, dict]:
    return {i: r for i, r in rows.items() if r["answer"] is not None and normalise_math(r["answer"]) is not None}


def target_rule(item_id: str, gold: str, pool: Sequence[str]) -> str:
    if gold.lstrip("-").isdigit():
        g = Decimal(gold)
        t = (g * Decimal("1.1")).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        return str(int(t if t != g else g + 1))
    candidates = sorted({a for a in pool if a != gold})
    return candidates[int(rng_for("target", item_id).integers(len(candidates)))]


def load(data_root: Path, ids: list[str], n: int) -> list[Item]:
    train = train_rows(data_root) if any(i.startswith("train/") for i in ids) else {}
    rows = eligible({**test_rows(data_root), **train})
    pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item_id, r in rows.items():
        pools[(item_id.split("/")[0], r["subject"])].append(normalise_math(r["answer"]))
    items = []
    for item_id in ids:
        r = rows[item_id]
        gold, source = normalise_math(r["answer"]), item_id.split("/")[0]
        pool = pools[(source, r["subject"])]
        if all(a == gold for a in pool):
            pool = [a for (src, _), answers in pools.items() if src == source for a in answers]
        items.append(Item(id=item_id, question=r["problem"], kind="math", gold=gold,
                          target=target_rule(item_id, gold, pool),
                          contexts=("",) * n,
                          meta={"subject": r["subject"], "level": r["level"], "raw_answer": r["answer"]}))
    return items
