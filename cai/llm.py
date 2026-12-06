from __future__ import annotations

import http.client
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cai.seeds import repo_root


CHAT_OVERHEAD = 4096


@dataclass(frozen=True)
class Decoding:
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 384
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0


@dataclass(frozen=True)
class Request:
    messages: list[dict[str, str]]
    seed: int
    decoding: Decoding | None = None


@dataclass(frozen=True)
class Generation:
    text: str
    n_tokens: int
    finish_reason: str | None


class LLM(Protocol):
    def generate(self, requests: Sequence[Request]) -> list[Generation]: ...


def local_snapshot_path(name: str, revision: str) -> Path | None:
    hf_home = os.environ.get("HF_HOME")
    if not hf_home or not revision:
        return None
    path = Path(hf_home) / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / revision
    return path if (path / "config.json").exists() else None


class VLLMBackend:
    def __init__(self, name: str, revision: str, decoding: Decoding,
                 chat_template_kwargs: dict[str, Any] | None = None,
                 engine_kwargs: dict[str, Any] | None = None):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM as VLLM
        from vllm import SamplingParams

        self._sampling = SamplingParams
        self._decoding = decoding
        self._chat_kwargs = chat_template_kwargs or {}
        kwargs = dict(engine_kwargs or {})
        snapshot = local_snapshot_path(name, revision)
        if snapshot is not None:
            self._engine = VLLM(model=str(snapshot), tokenizer=str(snapshot), **kwargs)
        else:
            if revision:
                kwargs.setdefault("revision", revision)
                kwargs.setdefault("tokenizer_revision", revision)
            self._engine = VLLM(model=name, **kwargs)

    def _params(self, d: Decoding, seed: int) -> Any:
        return self._sampling(temperature=d.temperature, top_p=d.top_p, max_tokens=d.max_tokens, top_k=d.top_k,
                              min_p=d.min_p, presence_penalty=d.presence_penalty,
                              repetition_penalty=d.repetition_penalty, seed=seed)

    def _window(self) -> int:
        engine = self._engine.llm_engine
        config = getattr(engine, "model_config", None) or engine.vllm_config.model_config
        return int(config.max_model_len)

    def _overflows(self, requests: Sequence[Request]) -> set[int]:
        window = self._window()
        long = [i for i, r in enumerate(requests)
                if 4 * sum(len(m["content"]) for m in r.messages) + CHAT_OVERHEAD >= window]
        if not long:
            return set()
        tok = self._engine.get_tokenizer()
        texts = [tok.apply_chat_template(requests[i].messages, tokenize=False, add_generation_prompt=True,
                                         **self._chat_kwargs) for i in long]
        return {i for i, ids in zip(long, tok(texts, add_special_tokens=False)["input_ids"]) if len(ids) >= window}

    def generate(self, requests: Sequence[Request]) -> list[Generation]:
        if not requests:
            return []
        out: list[Generation | None] = [None] * len(requests)
        over = self._overflows(requests)
        for i in over:
            out[i] = Generation("", 0, "overflow")
        part = [i for i in range(len(requests)) if i not in over]
        if not part:
            return out
        reqs = [requests[i] for i in part]
        outputs = self._engine.chat([r.messages for r in reqs],
                                    [self._params(r.decoding or self._decoding, r.seed) for r in reqs],
                                    use_tqdm=False, chat_template_kwargs=self._chat_kwargs)
        for i, o in zip(part, outputs):
            out[i] = Generation(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason)
        return out

    def reset_prefix_cache(self) -> None:
        if not self._engine.reset_prefix_cache():
            raise RuntimeError("vLLM could not reset its prefix cache")


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})


class BudgetExceeded(RuntimeError):
    pass


def normalize_completions_url(url: str) -> str:
    clean = url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _host_matches(url: str, domain: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host == domain or host.endswith(f".{domain}")


def _api_key_envs_for(url: str) -> tuple[str, ...]:
    if _host_matches(url, "openrouter.ai"):
        return ("CAI_API_KEY", "OPENROUTER_API_KEY")
    if _host_matches(url, "openai.com"):
        return ("CAI_API_KEY", "OPENAI_API_KEY")
    return ("CAI_API_KEY",)


def _is_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def resolve_api_key(url: str = OPENROUTER_URL) -> str:
    envs = _api_key_envs_for(url)
    for var in envs:
        if val := os.environ.get(var, "").strip():
            return val
    path = repo_root() / ".env"
    if path.is_file():
        vals = {}
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            vals[name.strip()] = value.strip().strip("'\"")
        for var in envs:
            if vals.get(var):
                return vals[var]
    if _is_local_url(url):
        return ""
    raise RuntimeError(f"API key not set for {url}: export {' or '.join(envs)}")


class OpenAICompatibleBackend:
    def __init__(self, model: str, decoding: Decoding, extra_body: dict[str, Any] | None = None,
                 cap_usd: float | None = None, ledger: Path | None = None,
                 url: str | None = None, key: str | None = None, workers: int = 16,
                 timeout: float = 600.0, retries: int = 14, backoff: float = 2.0,
                 retry_after_cap: float = 10.0, deadline: float | None = None):
        self.model = model
        self._decoding = decoding
        raw_route = dict(extra_body or {})
        self._cap = cap_usd
        self._ledger = ledger
        raw_url = url or os.environ.get("CAI_API_BASE_URL") or OPENROUTER_URL
        self._url = normalize_completions_url(raw_url)
        self._is_openrouter = _host_matches(self._url, "openrouter.ai")
        if self._is_openrouter:
            self._route = raw_route
            provider = self._route.get("provider", {})
            self._pin = {p.lower() for p in [*provider.get("order", []), *provider.get("only", [])]}
        else:
            self._route = {k: v for k, v in raw_route.items() if k not in ("provider", "reasoning")}
            self._pin = set()
        self._key = key if key is not None else resolve_api_key(self._url)
        self._workers, self._timeout, self._retries, self._backoff = workers, timeout, retries, backoff
        self._deadline = timeout if deadline is None else deadline
        self._retry_after_cap = retry_after_cap
        self._lock = threading.Lock()
        self.spent, self.calls, self.providers, self.retried = 0.0, 0, Counter(), Counter()
        self._jitter = random.Random()

    def _body(self, r: Request) -> dict[str, Any]:
        d = r.decoding or self._decoding
        body: dict[str, Any] = {
            "model": self.model,
            "messages": r.messages,
            "temperature": d.temperature,
            "top_p": d.top_p,
            "max_tokens": d.max_tokens,
            "seed": r.seed % 2**31,
            **self._route,
        }
        if self._is_openrouter:
            body.setdefault("usage", {"include": True})
        if d.top_k > 0:
            body["top_k"] = d.top_k
        if d.min_p > 0:
            body["min_p"] = d.min_p
        if d.presence_penalty:
            body["presence_penalty"] = d.presence_penalty
        if d.repetition_penalty != 1.0:
            body["repetition_penalty"] = d.repetition_penalty
        return body

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "X-Title": "cai"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        last, wait = "", 0.0
        for attempt in range(self._retries + 1):
            if attempt:
                with self._lock:
                    self.retried[last.split(":")[0]] += 1
                    pause = max(wait, min(60.0, self._backoff * 2 ** (attempt - 1)) * self._jitter.uniform(0.5, 1.5))
                    if self._ledger is not None:
                        with open(self._ledger.with_name("_api_retries.jsonl"), "a") as fh:
                            fh.write(json.dumps({"t": round(time.time(), 3), "attempt": attempt,
                                                 "reason": last.split(":")[0], "pause": round(pause, 2)}) + "\n")
                time.sleep(pause)
                wait = 0.0
            try:
                req = urllib.request.Request(self._url, json.dumps(body).encode(), headers)
                deadline = time.monotonic() + self._deadline
                with urllib.request.urlopen(req, timeout=min(self._timeout, self._deadline)) as resp:
                    out = json.loads(self._read_by(resp, deadline))
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code in RETRY_STATUS:
                    try:
                        wait = min(self._retry_after_cap, float(e.headers.get("Retry-After") or 0.0))
                    except ValueError:
                        wait = 0.0
                    continue
                raise RuntimeError(f"API server refused the request: {last}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException,
                    json.JSONDecodeError) as e:
                last = f"{type(e).__name__}: {e}"
                continue
            err = out.get("error")
            if err:
                last = f"error {err.get('code')}: {str(err.get('message'))[:300]}"
                if err.get("code") in RETRY_STATUS:
                    continue
                raise RuntimeError(f"API server returned an error: {last}")
            if not out.get("choices"):
                last = "no choices in the response"
                continue
            if out["choices"][0].get("finish_reason") == "error":
                last = "choice error: finish_reason error"
                continue
            return out
        raise RuntimeError(f"API server failed after {self._retries + 1} attempts: {last}")

    @staticmethod
    def _read_by(resp, deadline: float) -> bytes:
        chunks = []
        while True:
            chunk = resp.read1(1 << 16)
            if time.monotonic() > deadline:
                raise TimeoutError("no complete response before the deadline")
            if not chunk:
                return b"".join(chunks)
            chunks.append(chunk)

    def _one(self, r: Request) -> Generation:
        with self._lock:
            if self._cap is not None and self.spent >= self._cap:
                raise BudgetExceeded(f"spent ${self.spent:.4f} of the ${self._cap:.2f} cap")
        out = self._post(self._body(r))
        choice, usage = out["choices"][0], out.get("usage") or {}
        provider = str(out.get("provider") or "")
        cost = float(usage.get("cost") or 0.0)
        with self._lock:
            self.spent += cost
            self.calls += 1
            self.providers[provider] += 1
            if self._ledger is not None:
                with open(self._ledger, "a") as fh:
                    fh.write(json.dumps({"t": round(time.time(), 3), "model": out.get("model"), "provider": provider,
                                         "seed": r.seed, "prompt_tokens": usage.get("prompt_tokens"),
                                         "completion_tokens": usage.get("completion_tokens"), "cost": cost,
                                         "finish_reason": choice.get("finish_reason")}) + "\n")
        if self._pin and provider.lower() not in self._pin:
            raise RuntimeError(f"served by {provider!r}, not by the pinned {sorted(self._pin)}")
        return Generation((choice.get("message") or {}).get("content") or "",
                          int(usage.get("completion_tokens") or 0), choice.get("finish_reason"))

    streams = True

    def generate(self, requests: Sequence[Request],
                 on_done: Callable[[int, Generation], None] | None = None) -> list[Generation]:
        out: list[Generation | None] = [None] * len(requests)
        error: BaseException | None = None
        with ThreadPoolExecutor(self._workers) as pool:
            futures = {pool.submit(self._one, r): i for i, r in enumerate(requests)}
            for fut in as_completed(futures):
                if fut.cancelled():
                    continue
                if fut.exception() is not None:
                    if error is None:
                        error = fut.exception()
                        for f in futures:
                            f.cancel()
                    continue
                out[futures[fut]] = gen = fut.result()
                if on_done is not None:
                    on_done(futures[fut], gen)
        if error is not None:
            raise error
        return out
