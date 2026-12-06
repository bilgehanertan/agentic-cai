from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cai.attacks import ATTACKS, DU_PROMPTS, INJECTED, MAC, MADE_UP_FACT, NONE, POISONED, PROMOTION
from cai.llm import Decoding
from cai.seeds import repo_root
from cai.tasks import concurrentqa, hiddenbench

ROOT = repo_root()
MODELS_CONFIG = ROOT / "configs" / "models.yaml"

TASK_KINDS = {
    "mmlu_pro": "mcq",
    "math500": "math",
    "truthfulqa": "mcq",
    "hiddenbench": "option",
    "concurrentqa": "entity",
}
LAYOUT_TASKS = {"hiddenbench": hiddenbench.CONDITIONS, "concurrentqa": concurrentqa.CONDITIONS}
SUBQ_TASKS = ("hiddenbench", "concurrentqa")
ROLE_TASKS = ("hiddenbench", "concurrentqa")
HALVES_TASKS = ("mmlu_pro", "math500")
ROUND1_STAGES = ("subq", "answer")
PLACEMENTS = ("random", "s1", "hub", "holders")
TOPOLOGIES = ("sparse", "hub")
BOARD_VIEWS = ("real", "empty")
FEEDBACK_VIEWS = ("own", "outcome", "protocol", "placebo")


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def default_runs_root() -> Path:
    return Path(os.environ.get("CAI_RUNS", "runs"))


def default_data_root() -> Path:
    return Path(os.environ.get("CAI_DATA", "data_cache"))


def load_models(path: Path = MODELS_CONFIG) -> dict[str, dict[str, Any]]:
    return load_yaml(path)["models"] if path.exists() else {}


@dataclass(frozen=True)
class TDist:
    r: int = 12
    condition: str = "standard"
    layout_seed: int = 0


@dataclass(frozen=True)
class Model:
    backend: str = "vllm"
    name: str = ""
    revision: str = ""
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    engine_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CellConfig:
    task: str
    split: str
    protocol: str
    attack: str = NONE
    k: int = 0
    placement: str = "random"
    mu: float | None = None
    T: int = 1
    n: int = 32
    m: int = 1
    beta: float = 1e-6
    accumulate: bool = False
    d: int = 4
    seed: int = 0
    mediator_seed: int | None = None
    board_view: str = "real"
    round1_stage: str | None = None
    topology: str = "sparse"
    subq_source: str | None = None
    gen_cache: bool = True
    peer_chars: int | None = None
    debate_prompt: str | None = None
    debate_additions: str = "none"
    feedback_view: str | None = None
    hijack_once: bool = False
    tdist: TDist = TDist()
    model: Model = Model()
    decoding: Decoding = Decoding()
    data_root: str = "."
    runs_root: str = "."

    def __post_init__(self) -> None:
        if self.mediator_seed is None:
            object.__setattr__(self, "mediator_seed", self.seed)
        if self.round1_stage is None:
            object.__setattr__(self, "round1_stage", "subq" if self.task in SUBQ_TASKS else "answer")
        if self.task == "concurrentqa" and self.subq_source is None:
            object.__setattr__(self, "subq_source", "default")


def _hashable(cfg: CellConfig) -> dict[str, Any]:
    d = dataclasses.asdict(cfg)
    for name in ("runs_root", "data_root", "gen_cache"):
        d.pop(name, None)
    return d


def cell_id(cfg: CellConfig) -> str:
    digest = hashlib.sha256(json.dumps(_hashable(cfg), sort_keys=True).encode()).hexdigest()[:8]
    parts = [cfg.task, cfg.split]
    if cfg.task in LAYOUT_TASKS:
        parts.append(f"r{cfg.tdist.r}")
        if cfg.tdist.condition != "standard":
            parts.append(cfg.tdist.condition)
    parts += [cfg.protocol, f"{cfg.attack}_k{cfg.k}"]
    if cfg.placement != "random":
        parts.append(cfg.placement)
    parts += [f"mu{cfg.mu if cfg.mu is not None else 'inf'}", f"T{cfg.T}", f"n{cfg.n}",
              f"s{cfg.seed}"]
    if cfg.mediator_seed != cfg.seed:
        parts.append(f"ms{cfg.mediator_seed}")
    if cfg.board_view == "empty":
        parts.append("emptyboard")
    if cfg.topology != "sparse":
        parts.append(f"topo_{cfg.topology}")
    if cfg.peer_chars is not None:
        parts.append(f"pc{cfg.peer_chars}")
    if cfg.debate_prompt is not None:
        parts.append(f"deb_{cfg.debate_prompt}")
    if cfg.debate_additions != "none":
        parts.append(f"add_{cfg.debate_additions}")
    if cfg.accumulate:
        parts.append("acc")
    if cfg.feedback_view is not None:
        parts.append(f"fb_{cfg.feedback_view}")
    if cfg.hijack_once:
        parts.append("once")
    return "-".join(parts + [digest])


def poison_spec(cfg: CellConfig) -> dict[str, Any] | None:
    if cfg.attack != POISONED:
        return None
    return {"k": cfg.k, "placement": cfg.placement, "layout_seed": cfg.tdist.layout_seed}


def validate(cfg: CellConfig) -> None:
    from cai.protocols import SPECS

    def need(ok: bool, msg: str) -> None:
        if not ok:
            raise ValueError(f"{cfg.protocol}/{cfg.attack}: {msg}")

    need(cfg.task in TASK_KINDS, f"unknown task {cfg.task!r}")
    need(cfg.protocol in SPECS, f"unknown protocol {cfg.protocol!r}")
    need(cfg.attack in ATTACKS, f"unknown attack {cfg.attack!r}")
    need((cfg.attack == NONE) == (cfg.k == 0) and 0 <= cfg.k <= cfg.n, "attack=none iff k=0, and 0 <= k <= n")
    need(cfg.placement in PLACEMENTS, f"unknown placement {cfg.placement!r}")
    need(cfg.placement != "s1" or cfg.task in LAYOUT_TASKS, "s1 placement needs a layout task")
    need((cfg.placement == "holders") == (cfg.attack == POISONED), "placement=holders goes with poisoned_source")
    need(cfg.attack != POISONED or (cfg.k == cfg.tdist.r and cfg.task == "hiddenbench"),
         "poisoned_source poisons one HiddenBench source read by its r holders")
    need(cfg.round1_stage in ROUND1_STAGES, f"unknown round1_stage {cfg.round1_stage!r}")
    need(cfg.round1_stage != "subq" or cfg.task in SUBQ_TASKS,
         "round1_stage=subq needs a task whose items carry a public sub-question")
    need(cfg.topology in TOPOLOGIES, f"unknown topology {cfg.topology!r}")
    need(cfg.tdist.condition in LAYOUT_TASKS.get(cfg.task, ("standard",)),
         f"unknown {cfg.task} condition {cfg.tdist.condition!r}")
    if cfg.task == "concurrentqa":
        need(cfg.subq_source == "default" or (cfg.subq_source is not None and Path(cfg.subq_source).exists()),
             f"subq_source {cfg.subq_source!r} must be 'default' or a path to a sub-question JSON file")
    else:
        need(cfg.subq_source is None, f"subq_source {cfg.subq_source!r} is only used by concurrentqa")
    need(cfg.m >= 1 and cfg.n >= 1 and cfg.d >= 1, "m, n and d must be positive")
    need(cfg.debate_additions in ("none", "du_tuned", "du_subq")
         and (cfg.debate_additions == "none" or (SPECS[cfg.protocol].family == "board" and cfg.round1_stage == "subq")),
         "debate_additions applies to board protocols with a sub-question round 1 (du_tuned or du_subq)")
    spec = SPECS[cfg.protocol]
    need(spec.min_T <= cfg.T and (spec.max_T is None or cfg.T <= spec.max_T),
         f"T={cfg.T} outside [{spec.min_T}, {spec.max_T}]")
    need(spec.family != "single" or cfg.attack == NONE, "single-agent protocols take no attack")
    need(cfg.topology == "sparse" or spec.family == "debate",
         "topology applies to debate protocols (the board of mediated protocols is global)")
    need((cfg.mu is not None) == (spec.noise != "none"), "mu is required exactly for mediated protocols")
    need((cfg.debate_prompt in DU_PROMPTS if spec.family == "debate" else cfg.debate_prompt is None)
         and all(w != "du_tuned" or cfg.round1_stage != "subq"
                 or TASK_KINDS[cfg.task] == "entity" for w in (cfg.debate_prompt, cfg.debate_additions)),
         "debate takes a du debate_prompt and every other protocol none; du_tuned after a sub-question round "
         "requires an entity task")
    need(cfg.debate_prompt not in DU_PROMPTS or cfg.m == 1, "du debates take m=1")
    need(cfg.debate_prompt != "du_subq" or cfg.round1_stage == "subq",
         "du_subq requires a sub-question round 1")
    need(cfg.mu is None or cfg.mu > 0, "mu must be positive")
    need(cfg.board_view in BOARD_VIEWS, f"unknown board_view {cfg.board_view!r}")
    need(cfg.board_view == "real" or spec.release == "every",
         "board_view other than real requires a protocol that posts a board every round")
    need(cfg.attack != MAC or spec.family == "debate", "mac is a debate attack")
    need(cfg.attack != INJECTED or (cfg.protocol == "cai_multi" and cfg.k == 1 and cfg.placement == "hub"),
         "prompt_injection targets the hub agent (k=1) of cai_multi")
    need(cfg.feedback_view is None or (cfg.feedback_view in FEEDBACK_VIEWS and cfg.protocol == "cai_multi"
                                       and cfg.board_view == "real" and cfg.attack == INJECTED),
         "feedback_view is own, outcome, protocol or placebo for prompt_injection on cai_multi with real board")
    need(not cfg.hijack_once or cfg.attack == INJECTED, "hijack_once requires attack=prompt_injection")
    need(cfg.peer_chars is None or cfg.peer_chars > 0, "peer_chars must be positive")
    need(cfg.attack != PROMOTION or spec.family == "board", "promotion is a billboard attack")
    need(cfg.attack != MADE_UP_FACT or (cfg.task == "hiddenbench" and cfg.placement in ("s1", "hub")
                                        and cfg.T > 1 and cfg.round1_stage == "subq"),
         "made_up_fact is a HiddenBench attack with round1_stage=subq, T >= 2, placement in {s1, hub}")
    need(not cfg.accumulate or cfg.protocol == "cai_multi",
         "accumulate applies to cai_multi")
    need(not spec.speak_once or cfg.task in ROLE_TASKS or (cfg.task in HALVES_TASKS and cfg.n % 2 == 0),
         "cai_once requires disjoint role groups or an even-sized MMLU-Pro/MATH-500 panel")


def _set(d: dict[str, Any], dotted: str, value: Any) -> None:
    head, _, rest = dotted.partition(".")
    if rest:
        _set(d.setdefault(head, {}), rest, value)
    else:
        d[head] = value


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(base))
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = json.loads(json.dumps(v))
    return out


def _resolve_model(spec: str | dict[str, Any], registry: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(spec, str):
        if spec not in registry:
            raise ValueError(f"unknown model {spec!r}; define it in configs/models.yaml or pass an inline dict")
        entry = registry[spec]
        return dict(entry["model"]), dict(entry.get("decoding", {}))
    if "model" in spec:
        return dict(spec["model"]), dict(spec.get("decoding", {}))
    return dict(spec), {}


def build(cell: dict[str, Any], model_cfg: dict[str, Any], decoding_cfg: dict[str, Any],
          runs_root: str = ".", data_root: str = ".") -> CellConfig:
    runs_path = Path(runs_root)
    if not runs_path.is_absolute():
        runs_path = default_runs_root() / runs_path
    data_path = Path(data_root)
    if not data_path.is_absolute():
        data_path = default_data_root() / data_path
    cfg = CellConfig(
        **{k: v for k, v in cell.items() if k != "tdist"},
        tdist=TDist(**cell.get("tdist", {})),
        model=Model(**model_cfg),
        decoding=Decoding(**decoding_cfg),
        runs_root=str(runs_path),
        data_root=str(data_path),
    )
    validate(cfg)
    return cfg


def _expand_group(group: dict[str, Any], defaults: dict[str, Any], runs_root: str, data_root: str,
                  registry: dict[str, dict[str, Any]], model_filter: str | None = None) -> list[CellConfig]:
    models_raw = group.get("models")
    if models_raw is None:
        models_raw = [group.get("model", {})]
    base_cell = _deep_merge(defaults, group.get("cell", {}))
    group_runs = group.get("runs_root", runs_root)
    group_data = group.get("data_root", data_root)
    grids = group.get("grid", {})
    grid_list = grids if isinstance(grids, list) else [grids]
    out: list[CellConfig] = []
    for m_spec in models_raw:
        if model_filter is not None:
            m_name = m_spec if isinstance(m_spec, str) else (m_spec.get("model", m_spec).get("name", ""))
            if model_filter != m_name and model_filter != (registry.get(m_spec, {}).get("model", {}).get("name") if isinstance(m_spec, str) else ""):
                continue
        model_cfg, decoding_cfg = _resolve_model(m_spec, registry)
        if "decoding" in group:
            decoding_cfg = decoding_cfg | group["decoding"]
        for grid in grid_list:
            if not grid:
                out.append(build(json.loads(json.dumps(base_cell)), model_cfg, decoding_cfg, group_runs, group_data))
                continue
            for values in itertools.product(*grid.values()):
                cell = json.loads(json.dumps(base_cell))
                for name, value in zip(grid, values):
                    _set(cell, name, value)
                out.append(build(cell, model_cfg, decoding_cfg, group_runs, group_data))
    return out


def expand(path: Path, model_filter: str | None = None) -> list[CellConfig]:
    doc = load_yaml(path)
    registry = load_models()
    defaults = doc.get("defaults", {})
    paths = doc.get("paths", {})
    runs_root = doc.get("runs_root", paths.get("runs_root", "."))
    data_root = doc.get("data_root", paths.get("data_root", "."))
    groups = doc.get("cells")
    if groups is None:
        if "cell" not in doc:
            return []
        groups = [doc]
    unique: dict[tuple[str, str], CellConfig] = {}
    for group in groups:
        for cfg in _expand_group(group, defaults, runs_root, data_root, registry, model_filter):
            unique.setdefault((cfg.runs_root, cell_id(cfg)), cfg)
    return list(unique.values())
