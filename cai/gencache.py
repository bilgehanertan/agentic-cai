from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
import socket
import time
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cai.llm import LLM, Generation, Request


def identity_digest(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def read_shard(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                if line.endswith("\n"):
                    records.append(json.loads(line))
    except (EOFError, gzip.BadGzipFile, zlib.error):
        pass
    return records


class CachedLLM:
    def __init__(self, llm: LLM, identity: dict[str, Any], directory: Path | None):
        self._llm, self._identity = llm, json.dumps(identity, sort_keys=True)
        self._mem: dict[str, Generation] = {}
        self.hits = self.misses = 0
        self._shard: Path | None = None
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            for path in sorted(directory.glob("*.jsonl.gz")):
                for rec in read_shard(path):
                    if rec["finish_reason"] != "error":
                        self._mem[rec["key"]] = Generation(rec["text"], rec["n_tokens"], rec["finish_reason"])
            self._shard = directory / f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}.jsonl.gz"

    def reset_prefix_cache(self) -> None:
        reset = getattr(self._llm, "reset_prefix_cache", None)
        if reset is not None:
            reset()

    def key(self, r: Request) -> str:
        body = {"id": self._identity, "messages": r.messages, "seed": r.seed,
                "decoding": dataclasses.asdict(r.decoding) if r.decoding else None}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    CHUNK = 4096
    STREAM_FLUSH = 256

    def generate(self, requests: Sequence[Request]) -> list[Generation]:
        keys = [self.key(r) for r in requests]
        out: list[Generation | None] = [self._mem.get(k) for k in keys]
        out = [None if g is not None and g.finish_reason == "error" else g for g in out]
        miss = [i for i, g in enumerate(out) if g is None]
        streams = getattr(self._llm, "streams", False)
        for start in range(0, len(miss), self.CHUNK):
            part = miss[start:start + self.CHUNK]
            new: list[dict[str, Any]] = []

            def done(j: int, gen: Generation) -> None:
                i = part[j]
                out[i] = gen
                self._mem[keys[i]] = gen
                new.append({"key": keys[i], "text": gen.text, "n_tokens": gen.n_tokens,
                            "finish_reason": gen.finish_reason})
                if streams and len(new) >= self.STREAM_FLUSH:
                    self._save(new)
                    new.clear()

            try:
                if streams:
                    self._llm.generate([requests[i] for i in part], on_done=done)
                else:
                    for j, gen in enumerate(self._llm.generate([requests[i] for i in part])):
                        done(j, gen)
            finally:
                self._save(new)
        self.hits += len(requests) - len(miss)
        self.misses += len(miss)
        return out

    def _save(self, new: list[dict[str, Any]]) -> None:
        if new and self._shard is not None:
            with open(self._shard, "ab") as raw:
                with gzip.GzipFile(fileobj=raw, mode="ab") as fh:
                    fh.write("".join(json.dumps(rec) + "\n" for rec in new).encode())
                raw.flush()
                os.fsync(raw.fileno())
