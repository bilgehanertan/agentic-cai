from __future__ import annotations

from pathlib import Path

from cai.config import default_data_root, load_yaml
from cai.seeds import ensure_key, repo_root


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root() / path


def prep(path: Path, steps: list[str] | None, data_root: Path | None, splits_out: Path | None) -> None:
    from cai.data import concurrentqa, fetch, splits

    cfg = load_yaml(path)
    data = data_root or default_data_root()
    out = splits_out or _repo_path(cfg["splits_out"])
    for step in cfg["default_steps"] if steps is None else steps:
        if step == "fetch":
            fetch.fetch(data, tuple(cfg["fetch"]["names"]))
        elif step == "anserini":
            retrieval = cfg["concurrentqa"]
            jar = data / retrieval["jar"]
            jar.parent.mkdir(parents=True, exist_ok=True)
            fetch.download(retrieval["jar_url"], jar, None, expected_sha256=retrieval["jar_sha256"])
        elif step == "concurrentqa":
            retrieval = cfg["concurrentqa"]
            concurrentqa.prepare(data, data / retrieval["jar"], retrieval)
        elif step == "splits":
            splits.freeze(data, out, cfg["splits"])
        elif step == "subquestions":
            subq = cfg["subquestions"]
            concurrentqa.plan_subquestions(data, subq, _repo_path(subq["out"]), out)
        elif step == "mediator_key":
            print(ensure_key())
        else:
            raise ValueError(f"unknown preparation step {step!r}")
        print(f"PREPARED {step}", flush=True)
