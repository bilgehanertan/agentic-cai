from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from cai.config import CellConfig, TDist


@dataclass(frozen=True)
class Cell:
    path: Path
    summary: dict[str, Any]
    outcomes: list[dict[str, Any]]
    cfg: CellConfig | None = None

    def trusted(self, *record_types: str) -> Iterator[dict[str, Any]]:
        with gzip.open(self.path / "trusted_log.jsonl.gz", "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["type"] in record_types:
                    yield rec


def read(path: Path, cfg: CellConfig | None = None) -> Cell:
    outcomes = [json.loads(line) for line in (path / "outcomes.jsonl").read_text().splitlines()]
    return Cell(path, json.loads((path / "summary.json").read_text()), outcomes, cfg=cfg)


def field(cfg: CellConfig, dotted: str) -> Any:
    for part in dotted.split("."):
        cfg = getattr(cfg, part)
    return cfg


def select(cells: list[Cell], **want) -> list[Cell]:
    return [c for c in cells if all(field(c.cfg, k) == v for k, v in want.items())]


def one(cells: list[Cell], **want) -> Cell:
    (cell,) = select(cells, **want)
    return cell


def design(summary: dict[str, Any]) -> tuple:
    s = summary
    tdist = {f.name: s["tdist"][f.name] for f in fields(TDist)}
    return (s["task"], s["split"], json.dumps(tdist, sort_keys=True), s["protocol"], s["mu"],
            s["T"], s["n"], s["m"], s["seed"], s["mediator_seed"],
            s.get("round1_stage", "answer"), s.get("topology", "sparse"), s.get("board_view", "real"),
            s.get("beta"), s.get("d"), bool(s.get("accumulate")))
