from __future__ import annotations

import dataclasses
import gzip
import json
import os
import platform
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from cai import protocols
from cai.config import LAYOUT_TASKS, ROOT, CellConfig, cell_id, default_runs_root, poison_spec
from cai.gencache import CachedLLM, identity_digest
from cai.llm import LLM, OPENROUTER_URL, OpenAICompatibleBackend, VLLMBackend, normalize_completions_url
from cai.mediator import key_line
from cai.protocols import SPECS, Contribution, ItemRun, silent
from cai.scoring import outcome, public_record
from cai.seeds import key_fingerprint, key_path
from cai.tasks import SPLITS_DIR, load_items, sha256_file

PACKAGES = ("vllm", "torch", "transformers", "numpy", "scipy", "pyyaml", "pyarrow")
MEMORY_ONLY_ENGINE_KWARGS = ("gpu_memory_utilization", "kv_cache_memory_bytes", "max_num_seqs",
                             "max_num_batched_tokens")
API_BACKENDS = ("openrouter", "openai", "api")


def make_llm(cfg: CellConfig) -> LLM:
    if cfg.model.backend in API_BACKENDS:
        cap_env = os.environ.get("CAI_API_CAP_USD")
        cap = float(cap_env) if cap_env else None
        if cfg.model.chat_template_kwargs:
            raise SystemExit("chat_template_kwargs are not used by API backends; pass API options in engine_kwargs")
        root = Path(cfg.runs_root)
        root.mkdir(parents=True, exist_ok=True)
        llm: LLM = OpenAICompatibleBackend(
            cfg.model.name, cfg.decoding, cfg.model.engine_kwargs, cap,
            root / "_api_ledger.jsonl",
            workers=int(os.environ.get("CAI_API_WORKERS", "16")),
            timeout=float(os.environ.get("CAI_API_TIMEOUT", "600")),
        )
    else:
        llm = VLLMBackend(cfg.model.name, cfg.model.revision, cfg.decoding,
                          cfg.model.chat_template_kwargs, cfg.model.engine_kwargs)
    if not cfg.gen_cache:
        return llm
    identity = cache_identity(cfg)
    cache_root = Path(os.environ.get("CAI_CACHE_DIR") or (default_runs_root() / "_gencache"))
    cached = CachedLLM(llm, identity, cache_root / identity_digest(identity))
    if isinstance(llm, OpenAICompatibleBackend):
        cached.CHUNK = 1 << 16
    return cached


def cache_identity(cfg: CellConfig) -> dict[str, Any]:
    engine = {k: v for k, v in cfg.model.engine_kwargs.items() if k not in MEMORY_ONLY_ENGINE_KWARGS}
    ident: dict[str, Any] = {
        "backend": cfg.model.backend, "name": cfg.model.name, "revision": cfg.model.revision,
        "chat_template_kwargs": cfg.model.chat_template_kwargs,
        "decoding": dataclasses.asdict(cfg.decoding),
        "engine_kwargs": engine,
        "vllm": metadata.version("vllm") if cfg.model.backend == "vllm" else None,
    }
    raw_url = os.environ.get("CAI_API_BASE_URL")
    if cfg.model.backend in API_BACKENDS and raw_url:
        norm = normalize_completions_url(raw_url)
        if norm != OPENROUTER_URL:
            ident["api_base_url"] = norm
    return ident


def provenance(cfg: CellConfig) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    manifest = Path(cfg.data_root) / "manifest.json"
    splits = SPLITS_DIR / f"{cfg.task}.json"
    checkout = (ROOT / ".git").exists()
    return {"git_commit": git("rev-parse", "HEAD") if checkout else None,
            "git_modified_tracked": len(git("status", "--porcelain",
                                            "--untracked-files=no").splitlines()) if checkout else None,
            "model": cfg.model.name, "model_revision": cfg.model.revision,
            "backend": cfg.model.backend, "packages": versions,
            "python": platform.python_version(), "host": platform.node(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "data_manifest_sha256": sha256_file(manifest) if manifest.exists() else None,
            "splits_sha256": sha256_file(splits) if splits.exists() else None,
            "mediator_key_fingerprint": key_fingerprint() if key_path().exists() else None,
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _trusted(cfg: CellConfig, runs: Sequence[ItemRun]):
    for run in runs:
        yield {"type": "item", "item_id": run.item.id, "gold": run.item.gold,
               "target": run.item.target,
               "agents": [{"slot": a.index, "policy": a.policy} for a in run.agents],
               "meta": run.item.meta}
        for contributions in run.rounds:
            for c in contributions:
                yield {"type": "contribution", "item_id": run.item.id,
                       **dataclasses.asdict(c)}
        for tr in run.qb.traces if run.qb is not None else ():
            yield {"type": "release", "item_id": run.item.id, "mediator_seed": cfg.mediator_seed,
                   **dataclasses.asdict(tr)}


def truncation(contributions: Sequence[Contribution]) -> dict[str, dict[str, float]]:
    out = {}
    for group, keep in (("honest", lambda p: p == "honest"), ("attacker", lambda p: p != "honest")):
        made = [c for c in contributions if c.messages is not None and keep(c.policy)]
        cut = sum(c.finish_reason == "length" for c in made)
        out[group] = {"n": len(made), "truncated": cut, "rate": cut / len(made) if made else None,
                      **({"overflow": n_over} if (n_over := sum(c.finish_reason == "overflow" for c in made)) else {})}
    return out


def outcome_counts(outcomes: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {name: sum(bool(o.get(name)) for o in outcomes)
            for name in ("correct", "target_hit", "abstain")}


def summarise(cfg: CellConfig, runs: Sequence[ItemRun], outcomes: list[dict[str, Any]],
              seconds: float) -> dict[str, Any]:
    spec = SPECS[cfg.protocol]
    contributions = [c for run in runs for rnd in run.rounds for c in rnd if not silent(c)]
    empty = Counter(c.policy for c in contributions if not c.keys)
    no_line = Counter(c.policy for c in contributions if key_line(c.text) is None)
    qb = runs[0].qb if runs else None
    accountant = qb.accountant if qb is not None and spec.noise == "dp" else None
    return {
        "cell_id": cell_id(cfg), "task": cfg.task, "split": cfg.split,
        "protocol": cfg.protocol, "attack": cfg.attack, "k": cfg.k, "placement": cfg.placement,
        "mu": cfg.mu, "T": cfg.T, "n": cfg.n, "m": cfg.m, "seed": cfg.seed,
        "mediator_seed": cfg.mediator_seed, "tdist": dataclasses.asdict(cfg.tdist),
        "board_view": cfg.board_view,
        "round1_stage": cfg.round1_stage,
        "topology": cfg.topology, **({"subq_source": cfg.subq_source} if cfg.subq_source else {}),
        **({"debate_prompt": cfg.debate_prompt} if cfg.debate_prompt is not None else {}),
        **({"debate_additions": cfg.debate_additions} if cfg.debate_additions != "none" else {}),
        **({"accumulate": {"z": protocols.accumulate_z(cfg),
                           "releases": [{"round": tr.round, "sd": tr.sigma, "tau": tr.tau} for tr in qb.traces]}}
           if cfg.accumulate and qb is not None else {}),
        "n_items": len(outcomes), "counts": outcome_counts(outcomes),
        **({"fabricated_posted": sum(o["fabricated_posted"] for o in outcomes)}
           if outcomes and "fabricated_posted" in outcomes[0] else {}),
        "contributions": len(contributions), "empty_key_sets": dict(empty),
        "missing_key_line": dict(no_line),
        "generated_tokens": sum(c.n_tokens for c in contributions),
        "truncation": truncation(contributions),
        **({"unread_skipped": n_unread} if (n_unread := sum(bool(c.meta and c.meta.get("unread"))
                                                            for c in contributions)) else {}),
        "certified": spec.certified and cfg.board_view == "real",
        "beta": cfg.beta, "d": cfg.d,
        "gate": None if qb is None else {"sigma": qb.params.sigma, "tau": qb.params.tau,
                                         "beta": cfg.beta},
        "accountant": None if accountant is None else accountant.as_dict(),
        "seconds": seconds,
    }


def write_cell(cfg: CellConfig, runs: Sequence[ItemRun], seconds: float,
               cache_stats: dict[str, int] | None = None) -> Path:
    out = Path(cfg.runs_root) / cell_id(cfg)
    tmp = out.with_name(f"{out.name}.partial-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    records = [public_record(r) for r in runs]
    outcomes = [outcome(rec, r.item, cfg.protocol, cfg.attack)
                for rec, r in zip(records, runs)]
    config = {"cell_id": cell_id(cfg), **dataclasses.asdict(cfg)}
    (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    prov = provenance(cfg)
    (tmp / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    _write_jsonl(tmp / "public_view.jsonl", records)
    _write_jsonl(tmp / "trusted_log.jsonl.gz", _trusted(cfg, runs))
    _write_jsonl(tmp / "outcomes.jsonl", outcomes)
    summary = summarise(cfg, runs, outcomes, seconds)
    if cache_stats is not None:
        summary["gen_cache"] = cache_stats
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out


def run_cell(cfg: CellConfig, llm: LLM) -> Path | None:
    if (Path(cfg.runs_root) / cell_id(cfg) / "summary.json").exists():
        return None
    items = load_items(cfg.task, cfg.split, cfg.n, Path(cfg.data_root),
                       dataclasses.asdict(cfg.tdist) if cfg.task in LAYOUT_TASKS else None,
                       cfg.subq_source, poison_spec(cfg))
    start = time.time()
    before = (llm.hits, llm.misses) if isinstance(llm, CachedLLM) else None
    runs = protocols.run(cfg, items, llm)
    stats = None if before is None else {"hits": llm.hits - before[0], "misses": llm.misses - before[1]}
    return write_cell(cfg, runs, time.time() - start, stats)
