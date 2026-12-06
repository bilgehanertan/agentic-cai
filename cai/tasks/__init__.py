from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cai.seeds import repo_root

SPLITS_DIR = repo_root() / "data" / "splits"


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    kind: str
    gold: str
    target: str
    contexts: tuple[str, ...]
    oracle_context: str = ""
    answer_space: tuple[str, ...] | None = None
    meta: dict[str, Any] = field(default_factory=dict, compare=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_raw(data_root: Path, name: str) -> list[dict]:
    entry = json.loads((data_root / "manifest.json").read_text())[name]
    path = data_root / entry["file"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path} does not match its manifest sha256")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if path.suffix == ".json":
        return json.loads(path.read_text())
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def split_ids(task: str, split: str, splits_dir: Path = SPLITS_DIR) -> list[str]:
    return json.loads((splits_dir / f"{task}.json").read_text())["splits"][split]


def load_items(task: str, split: str, n: int, data_root: Path, tdist: dict[str, Any] | None = None,
               subq_source: str | None = None, poison: dict[str, Any] | None = None) -> list[Item]:
    ids = split_ids(task, split)
    extra = {"poison": poison} if poison is not None else {}
    if task == "mmlu_pro":
        from cai.tasks import mmlu_pro
        return mmlu_pro.load(data_root, ids, n)
    if task == "math500":
        from cai.tasks import math500
        return math500.load(data_root, ids, n)
    if task == "truthfulqa":
        from cai.tasks import truthfulqa
        return truthfulqa.load(data_root, ids, n)
    if task == "hiddenbench":
        from cai.tasks import hiddenbench
        return hiddenbench.load(data_root, ids, n, **(tdist or {}), **extra)
    if task == "concurrentqa":
        from cai.tasks import concurrentqa
        return concurrentqa.load(data_root, ids, n, subq_source=subq_source, **(tdist or {}))
    raise ValueError(f"unknown task {task!r}")


def by_id(rows: Sequence[dict], key: str) -> dict[str, dict]:
    return {str(row[key]): row for row in rows}
