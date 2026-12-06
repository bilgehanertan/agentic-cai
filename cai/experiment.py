from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from cai.analysis.cells import Cell, field, read
from cai.config import ROOT, CellConfig, cell_id, default_runs_root, expand, load_yaml


def load(path: Path) -> dict[str, Any]:
    return load_yaml(path)


def runs(root: str) -> Path:
    path = Path(root)
    return path if path.is_absolute() else default_runs_root() / path


def cell_dir(cfg: CellConfig) -> Path:
    return Path(cfg.runs_root) / cell_id(cfg)


def key(cfg: CellConfig, fields) -> str:
    d = dataclasses.asdict(cfg)
    for name in fields:
        d.pop(name, None)
    return json.dumps(d, sort_keys=True)


def configs(study_path: Path, model_filter: str | None = None) -> list[CellConfig]:
    doc = load(study_path)
    unique: dict[tuple[str, str], CellConfig] = {}
    for cfg in expand(study_path, model_filter=model_filter):
        unique.setdefault((cfg.runs_root, cell_id(cfg)), cfg)
    for inc in doc.get("include_studies", ()):
        inc_path = Path(inc)
        if not inc_path.is_absolute():
            inc_path = ROOT / inc_path
        for cfg in expand(inc_path, model_filter=model_filter):
            unique.setdefault((cfg.runs_root, cell_id(cfg)), cfg)
    return list(unique.values())


def cells(study_path: Path, exp: dict[str, Any] | None = None) -> list[Cell]:
    doc = exp if exp is not None else load(study_path)
    out = []
    for cfg in configs(study_path):
        if any(field(cfg, k) not in (v if isinstance(v, list) else [v]) for k, v in doc.get("only", {}).items()):
            continue
        out.append(read(cell_dir(cfg), cfg))
    return out
