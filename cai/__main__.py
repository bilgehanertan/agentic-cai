from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any


def _function(package: str, name: str):
    module, fn = name.split(".")
    return getattr(importlib.import_module(f"cai.{package}.{module}"), fn)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def analyze(path: Path, only: list[str] | None = None) -> None:
    from cai import experiment
    from cai.analysis.summary import print_summary

    exp = experiment.load(path)
    analyses = exp.get("analyses", [])
    if only is not None:
        analyses = [a for a in analyses if a["fn"] in only or Path(a["out"]).stem in only]
    needs_cells = bool(exp.get("cells") or exp.get("include_studies"))
    loaded_cells = experiment.cells(path, exp) if needs_cells else []
    for a in analyses:
        result = _function("analysis", a["fn"])(loaded_cells, **a.get("args", {}))
        out_path = Path(a["out"])
        _write_json(out_path, result)
        print_summary(a["fn"], out_path, result)


def run(path: Path, model: str | None, index: list[int] | None, list_only: bool) -> None:
    from cai.config import cell_id, expand, load_yaml
    from cai.runner import make_llm, run_cell

    all_cells = expand(path, model_filter=model)
    if not all_cells:
        raw = load_yaml(path) if path.is_file() else {}
        if isinstance(raw, dict) and not raw.get("cells") and raw.get("analyses"):
            raise SystemExit(f"{path} defines analyses rather than QA cells; run 'cai analyze {path}' instead")
        raise SystemExit(f"no cells found in {path}" + (f" for model={model!r}" if model else ""))
    if list_only:
        for i, c in enumerate(all_cells):
            print(f"[{i:3d}] {c.model.name} | {c.task}/{c.split} | {c.protocol} | "
                  f"{c.attack}(k={c.k}) | mu={c.mu} T={c.T} n={c.n} s={c.seed} -> {cell_id(c)}")
        return
    chosen = all_cells if index is None else [all_cells[i] for i in index]
    groups: dict[str, list] = {}
    for c in chosen:
        sig = json.dumps(dataclasses.asdict(c.model) | dataclasses.asdict(c.decoding) | {"gen_cache": c.gen_cache},
                         sort_keys=True)
        groups.setdefault(sig, []).append(c)
    if len(groups) > 1 and model is None:
        names = sorted({c.model.name for c in chosen})
        raise SystemExit(
            f"selected cells span {len(groups)} model/decoding configs ({', '.join(names)}); "
            "pass --model <key> (e.g. --model qwen35_9b) or --index to run one model per process"
        )
    for group in groups.values():
        pending = [cfg for cfg in group if not (Path(cfg.runs_root) / cell_id(cfg) / "summary.json").exists()]
        if not pending:
            continue
        llm = make_llm(pending[0])
        for cfg in pending:
            if (written := run_cell(cfg, llm)) is not None:
                print(f"WROTE {written}", flush=True)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["agentdojo"]:
        from cai.agentdojo.cli import main as agentdojo
        agentdojo(argv[1:])
        return
    ap = argparse.ArgumentParser(prog="cai", description="Certified Agentic Integrity (CAI) experiment CLI.")
    sub = ap.add_subparsers(dest="command", required=True)

    from cai.seeds import repo_root

    p = sub.add_parser("prep", help="Download benchmarks, prepare splits/corpora, or generate mediator key.")
    p.add_argument("config", type=Path, nargs="?", default=repo_root() / "configs/data.yaml")
    p.add_argument("--steps", nargs="+", help="Subset of prep steps (e.g. fetch mediator_key).")
    p.add_argument("--data-root", type=Path, help="Override data cache directory (default: $CAI_DATA or ./data_cache).")
    p.add_argument("--splits-out", type=Path, help="Override splits output directory.")

    r = sub.add_parser("run", help="Run experiment cells from a study or cell YAML.")
    r.add_argument("config", type=Path, help="Path to a study YAML (configs/studies/*.yaml) or single-cell YAML.")
    r.add_argument("--model", help="Filter cells to one model key from configs/models.yaml (e.g. qwen35_9b).")
    r.add_argument("--index", type=int, nargs="+", help="Run only specific cell indices (see --list).")
    r.add_argument("--list", action="store_true", dest="list_only", help="List expanded cells and exit.")

    a = sub.add_parser("analyze", help="Compute metrics and statistical summaries for a study YAML.")
    a.add_argument("study", type=Path, help="Path to a study YAML (configs/studies/*.yaml).")
    a.add_argument("--only", nargs="+", help="Run only named analyses (fn name or output stem).")

    sub.add_parser("agentdojo", help="Run MultiAgentDojo / AgentDojo tool-use benchmarks (see 'cai agentdojo --help').")

    args = ap.parse_args(argv)
    if args.command == "run":
        run(args.config, args.model, args.index, args.list_only)
    elif args.command == "prep":
        from cai.data import prep
        prep(args.config, args.steps, args.data_root, args.splits_out)
    else:
        analyze(args.study, args.only)


if __name__ == "__main__":
    main()
