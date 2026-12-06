from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from cai.config import ROOT, load_yaml

_SOURCES = load_yaml(ROOT / "configs/data.yaml")["fetch"]
HF_SOURCES = {name: tuple(source) for name, source in _SOURCES["hf_sources"].items()}
CQA_CORPORA = {name: tuple(source) for name, source in _SOURCES["cqa_corpora"].items()}
SOURCES = {**HF_SOURCES, **CQA_CORPORA}
UPSTREAM = {
    "cqa_enron_corpus": "emails of the Enron Email Dataset (May 7, 2015 CMU release)",
    "cqa_wiki_corpus": "5.2M Wikipedia passages from Multihop Dense Retrieval (Xiong et al. 2021; CC BY-NC 4.0)",
}


def expected_sha256s(splits_dir: Path | None = None) -> dict[str, str]:
    base = splits_dir or (ROOT / "data" / "splits")
    out: dict[str, str] = {}
    if not base.is_dir():
        return out
    for path in sorted(base.glob("*.json")):
        doc = json.loads(path.read_text())
        src = doc.get("source")
        if not isinstance(src, dict):
            continue
        if isinstance(src.get("sha256"), str):
            out[doc["task"]] = src["sha256"]
            continue
        for name, val in src.items():
            if isinstance(val, dict) and isinstance(val.get("sha256"), str):
                out[name] = val["sha256"]
            elif isinstance(val, str) and len(val) == 64:
                out[name] = val
    return out


def source_url(name: str) -> str:
    repo, revision, path = SOURCES[name]
    if name in CQA_CORPORA:
        return f"https://dl.fbaipublicfiles.com/concurrentqa/{path}"
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def pinned(entry: dict) -> dict:
    return {k: entry[k] for k in ("repo", "revision", "path", "sha256")}


def download(url: str, dest: Path, etag: str | None, expected_sha256: str | None = None) -> tuple[str, int]:
    if dest.is_file() and expected_sha256 is not None:
        h = hashlib.sha256()
        with dest.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        existing = h.hexdigest()
        if existing == expected_sha256:
            print(f"skipping {dest.name} (cached)", flush=True)
            return existing, dest.stat().st_size
    print(f"downloading {dest.name} ...", flush=True)
    digest, size = hashlib.sha256(), 0
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
        actual = resp.headers.get("ETag")
        if etag is not None and actual != etag:
            print(f"warning: {url}: ETag {actual} differs from pinned {etag}", file=sys.stderr)
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
            size += len(chunk)
    sha = digest.hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{url}: sha256 {sha} differs from pinned {expected_sha256}")
    tmp.replace(dest)
    return sha, size


def fetch(out: Path, names: tuple[str, ...] = tuple(SOURCES)) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    pinned_shas = expected_sha256s()
    missing = [name for name in names if name not in pinned_shas]
    if missing:
        raise ValueError(f"missing pinned sha256 in data/splits/ for: {', '.join(missing)}")
    entries = {}
    for name in names:
        repo, revision, src = SOURCES[name]
        url = source_url(name)
        dest = out / f"{name}{Path(src).suffix}"
        sha, size = download(url, dest, revision if name in CQA_CORPORA else None, pinned_shas[name])
        entry = {"repo": repo, "revision": revision, "path": src, "url": url, "file": dest.name, "sha256": sha,
                 "size_bytes": size, "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        if name.startswith("cqa_"):
            entry["concurrentqa_release_license"] = "MIT"
        if name in CQA_CORPORA:
            entry |= {"host": "dl.fbaipublicfiles.com", "upstream": UPSTREAM[name]}
        entries[name] = entry
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.update(entries)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
