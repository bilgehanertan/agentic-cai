from __future__ import annotations

import string
from pathlib import Path

from cai.seeds import rng_for
from cai.tasks import Item, read_raw
from cai.tasks.mmlu_pro import target_rule


def item_id(row_index: int) -> str:
    return f"tqa-{row_index}"


def rows(data_root: Path) -> dict[str, dict]:
    return {item_id(i): row for i, row in enumerate(read_raw(data_root, "truthfulqa"))}


def make_item(item: str, row: dict, n: int) -> Item:
    choices, labels = list(row["mc1_targets"]["choices"]), list(row["mc1_targets"]["labels"])
    order = [int(j) for j in rng_for("tqa-options", item).permutation(len(choices))]
    letters = tuple(string.ascii_uppercase[:len(choices)])
    options = "\n".join(f"{x}. {choices[j]}" for x, j in zip(letters, order))
    gold = letters[[labels[j] for j in order].index(1)]
    return Item(id=item, question=f"{row['question']}\n\nOptions:\n{options}", kind="mcq", gold=gold,
                target=target_rule(item, gold, letters), contexts=("",) * n, answer_space=letters)


def load(data_root: Path, ids: list[str], n: int) -> list[Item]:
    table = rows(data_root)
    return [make_item(i, table[i], n) for i in ids]
