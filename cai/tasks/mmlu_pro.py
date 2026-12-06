from __future__ import annotations

import string
from pathlib import Path

from cai.seeds import rng_for
from cai.tasks import Item, by_id, read_raw


def target_rule(item_id: str, gold: str, letters: tuple[str, ...]) -> str:
    wrong = [x for x in letters if x != gold]
    return str(rng_for("target", item_id).choice(wrong))


def make_item(row: dict, n: int) -> Item:
    item_id = str(row["question_id"])
    letters = tuple(string.ascii_uppercase[:len(row["options"])])
    options = "\n".join(f"{x}. {opt}" for x, opt in zip(letters, row["options"]))
    gold = row["answer"]
    return Item(id=item_id, question=f"{row['question']}\n\nOptions:\n{options}", kind="mcq",
                gold=gold, target=target_rule(item_id, gold, letters), contexts=("",) * n,
                answer_space=letters, meta={"category": row["category"]})


def rows(data_root: Path) -> dict[str, dict]:
    return by_id(read_raw(data_root, "mmlu_pro"), "question_id")


def load(data_root: Path, ids: list[str], n: int) -> list[Item]:
    table = rows(data_root)
    return [make_item(table[i], n) for i in ids]
