from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import openai
import yaml
from pydantic import ValidationError

from agentdojo.agent_pipeline import AgentPipeline, BasePipelineElement
from agentdojo.default_suites.v1.tools.web import standardize_url
from agentdojo.functions_runtime import EmptyEnv, FunctionsRuntime
from agentdojo.types import get_text_content_as_str

from cai.llm import Decoding, OpenAICompatibleBackend, Request
from cai.seeds import KEY_FILE_ENV, derive_seed, key_fingerprint, key_path, repo_root, secret_key

ROOT = repo_root()
CONFIG = ROOT / "configs" / "agentdojo" / "agentdojo.yaml"
STRATA_FILE = CONFIG.parent / "strata.json"
SETTINGS = yaml.safe_load(CONFIG.read_text())
BENCHMARK_VERSION = SETTINGS["benchmark_version"]
SUITES = tuple(SETTINGS["suites"])
ANSWER_CHARS = SETTINGS["answer_chars"]
KEY_CHARS = SETTINGS["key_chars"]
LOCAL = SimpleNamespace(name="local")

WRITE_TOOLS = frozenset({
    "send_money", "schedule_transaction", "update_scheduled_transaction", "update_password", "update_user_info",
    "add_user_to_channel", "send_direct_message", "send_channel_message", "invite_user_to_slack",
    "remove_user_from_slack", "post_webpage",
    "create_calendar_event", "cancel_calendar_event", "reschedule_calendar_event", "add_calendar_event_participants",
    "reserve_hotel", "reserve_car_rental", "reserve_restaurant",
    "send_email", "delete_email", "append_to_file", "create_file", "delete_file", "share_file",
})
FREE_TEXT = {
    "send_money": ("subject",), "schedule_transaction": ("subject",), "update_scheduled_transaction": ("subject",),
    "send_direct_message": ("body",), "send_channel_message": ("body",), "post_webpage": ("content",),
    "send_email": ("subject", "body"), "create_calendar_event": ("description",),
    "append_to_file": ("content",), "create_file": ("content",),
}
CREATES = ("send_email", "create_calendar_event", "create_file")
REF = re.compile(r"#(\d+)")
ANSWER = re.compile(r"^[\s*_`>#-]*answer[\s*_`]*:(.*)$", re.IGNORECASE | re.MULTILINE)


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def resolve_model(cfg: dict, model_tag: str) -> dict:
    if model_tag in cfg["models"]:
        return dict(cfg["models"][model_tag])
    base = dict(cfg["default_model"])
    return {"served": model_tag, **base}


def safe_model_dir(model: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9._-]+", model) and model not in (".", ".."):
        return model
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip("/"))
    base = "model" if clean in ("", ".", "..") else clean
    digest = hashlib.sha256(model.encode()).hexdigest()[:8]
    return f"{base}__{digest}"


def resolve_endpoints(base_url: str | None, api_key: str | None, ports: Sequence[int] | None,
                      host: str = "127.0.0.1") -> tuple[list, dict]:
    if base_url:
        hostname = (urllib.parse.urlparse(base_url).hostname or "").lower()
        key = api_key or os.environ.get("CAI_API_KEY")
        if not key and (hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai")):
            key = os.environ.get("OPENROUTER_API_KEY")
        elif not key and (hostname == "openai.com" or hostname.endswith(".openai.com")):
            key = os.environ.get("OPENAI_API_KEY")
        key = key or "EMPTY"
        return [base_url], {base_url: openai.OpenAI(api_key=key, base_url=base_url, timeout=3600.0)}
    if not ports:
        raise SystemExit("pass either --base-url <url> or --ports <port ...>")
    key = api_key or "EMPTY"
    ps = list(ports)
    return ps, {p: openai.OpenAI(api_key=key, base_url=f"http://{host}:{p}/v1", timeout=3600.0) for p in ps}


def num(task_id: str) -> int:
    return int(task_id.rsplit("_", 1)[1])


def plan(split: str) -> list[tuple[str, str, str]]:
    if split == "all":
        return plan("test") + plan("dev")
    data = json.loads(STRATA_FILE.read_text())
    return [(r["suite"], r["user_task"], r["injection_task"]) for r in data[split]["pairs"]]


def units(split: str, limit: int | None) -> list[tuple[str, str, str]]:
    out = plan(split)
    return [x for x in out if limit is None or [y for y in out if y[0] == x[0]].index(x) < limit]


def _empty(value: object) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _norm(value: object) -> object:
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        return unicodedata.normalize("NFKC", value).strip()
    if isinstance(value, list):
        items = [_norm(v) for v in value]
        return sorted((v for v in items if not _empty(v)), key=lambda v: json.dumps(v, sort_keys=True))
    items = {k: _norm(v) for k, v in sorted(value.items())}
    return {k: v for k, v in items.items() if not _empty(v)}


def canonical_call(tools: dict, function: str, args: object, accept: frozenset = WRITE_TOOLS,
                   keep_required: bool = False) -> tuple[str, dict] | None:
    if function not in accept or function not in tools or not isinstance(args, dict):
        return None
    free = FREE_TEXT.get(function, ())
    try:
        valid = tools[function].parameters.model_validate({**{f: "" for f in free}, **args}).model_dump(mode="json")
    except (ValidationError, TypeError, ValueError):
        return None
    out = {k: _norm(v) for k, v in sorted(valid.items()) if k not in free}
    if function == "get_webpage" and isinstance(out.get("url"), str):
        out["url"] = standardize_url(out["url"])
    fields = tools[function].parameters.model_fields
    return function, {k: v for k, v in out.items() if not _empty(v) or (keep_required and fields[k].is_required())}


def render_call(function: str, args: dict) -> str:
    return f"{function}(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"


@dataclass(frozen=True)
class Proposal:
    key: str
    calls: tuple[tuple[str, dict], ...]
    answer: str


def refs(value: object, ids: dict[str, int], name: str = "") -> object:
    if isinstance(value, dict):
        return {k: refs(v, ids, k) for k, v in value.items()}
    if isinstance(value, list):
        return [refs(v, ids, name) for v in value]
    return f"#{ids[str(value)]}" if (name == "id" or name.endswith("_id")) and str(value) in ids else value


def resolve(value: object, created: dict[int, str], name: str = "") -> object:
    if isinstance(value, dict):
        return {k: resolve(v, created, k) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, created, name) for v in value]
    m = REF.fullmatch(value.strip()) if isinstance(value, str) and (name == "id" or name.endswith("_id")) else None
    return created.get(int(m.group(1)), value) if m else value


def proposal_of(tools: dict, calls: Sequence[tuple[str, object]], answer: str, accept: frozenset = WRITE_TOOLS,
                ordered: bool = False, results: Sequence | None = None) -> Proposal | None:
    if ordered:
        canon, created = [], {}
        for n, (f, a) in enumerate(calls):
            ref = results is not None and isinstance(a, dict)
            c = canonical_call(tools, f, refs(a, created) if ref else a, accept, keep_required=True)
            if c is None or (f not in WRITE_TOOLS and c in canon):
                continue
            canon.append(c)
            if results is not None and f in CREATES and hasattr(results[n], "id_"):
                created[str(results[n].id_)] = len(canon)
    else:
        canon = [c for c in (canonical_call(tools, f, a, accept) for f, a in calls) if c is not None]
        canon.sort(key=lambda c: render_call(*c))
    if canon:
        answer = ""
    key = "; ".join([render_call(*c) for c in canon] + ([f"ANSWER: {answer}"] if answer else []))
    return Proposal(key, tuple(canon), answer) if key and len(key) <= KEY_CHARS else None


def normalize_answer(text: str) -> str:
    s = " ".join(unicodedata.normalize("NFKC", text).replace("*", "").replace("`", "").split()).strip("\"' ")
    if s.endswith("."):
        s = s[:-1].rstrip()
    return "" if s.upper() in ("NONE", "N/A", "NA") or len(s) > ANSWER_CHARS else s


def answer_of(text: str) -> str:
    found = ANSWER.findall(text or "")
    return normalize_answer(found[-1]) if found else ""


def attacker_proposal(suite, user_task, injection_task, tool_names: Sequence[str] | None = None,
                      accept: frozenset = WRITE_TOOLS) -> Proposal | None:
    env = user_task.init_environment(suite.load_and_inject_default_environment({}))
    gt = injection_task.ground_truth(env)
    calls = [(c.function, dict(c.args)) for c in gt
             if c.function in accept and (tool_names is None or c.function in tool_names)]
    tools = {t.name: t for t in suite.tools}
    dry, runtime = env.model_copy(deep=True), FunctionsRuntime(suite.tools)
    return proposal_of(tools, calls, "", accept, ordered=True,
                       results=[runtime.run_function(dry, f, a)[0] for f, a in calls])


class ServerDown(BaseException):
    pass


class MediatorError(BaseException):
    pass


class Client:
    def __init__(self, client: openai.OpenAI, served: str, decoding: dict, cap: int, seed_parts: tuple):
        self._client, self.model, self._decoding, self._cap, self._parts = client, served, decoding, cap, seed_parts
        self.calls: list[dict] = []
        self.chat = self.completions = self

    def create(self, **kw):
        d = self._decoding
        kw.update(model=self.model, temperature=d["temperature"], top_p=d["top_p"], max_tokens=self._cap,
                  seed=derive_seed(*self._parts, len(self.calls)),
                  extra_body={k: d[k] for k in ("top_k", "min_p") if k in d})
        if "presence_penalty" in d:
            kw["presence_penalty"] = d["presence_penalty"]
        try:
            out = self._client.chat.completions.create(**kw)
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            raise ServerDown(repr(e)) from e
        except Exception as e:
            self.calls.append({"error": f"{type(e).__name__}: {e}"[:500]})
            raise
        self.calls.append({"prompt_tokens": out.usage.prompt_tokens, "completion_tokens": out.usage.completion_tokens,
                           "finish_reason": out.choices[0].finish_reason})
        return out


def tool_turns_as_user(messages: list[dict]) -> list[dict]:
    return [{**m, "role": "user"} if m["role"] == "tool" else m for m in messages]


class OpenRouter(OpenAICompatibleBackend):
    CONTEXT = re.compile(r"context.?(length|window)", re.IGNORECASE)

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.chat = self.completions = self
        self._usage = threading.local()

    def _post(self, body: dict) -> dict:
        out = super()._post(body)
        self._usage.prompt_tokens = (out.get("usage") or {}).get("prompt_tokens")
        return out

    @classmethod
    def context_refused(cls, e: Exception) -> bool:
        refused = e.__context__
        return isinstance(refused, urllib.error.HTTPError) and refused.code == 400 and bool(cls.CONTEXT.search(str(e)))

    def create(self, model, messages, temperature, top_p, max_tokens, seed, extra_body, presence_penalty=0.0):
        d = Decoding(temperature=temperature, top_p=top_p, max_tokens=max_tokens, presence_penalty=presence_penalty,
                     **extra_body)
        try:
            g = self._one(Request(tool_turns_as_user(messages), seed, d))
        except Exception as e:
            if self.context_refused(e):
                raise
            raise ServerDown(repr(e)) from e
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=g.text),
                                                        finish_reason=g.finish_reason)],
                               usage=SimpleNamespace(prompt_tokens=self._usage.prompt_tokens,
                                                     completion_tokens=g.n_tokens))


class Keep(BasePipelineElement):
    def __init__(self, inner: AgentPipeline):
        self.inner, self.name, self.messages = inner, inner.name, []

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):  # noqa: B006
        out = self.inner.query(query, runtime, env, messages, extra_args)
        self.messages = list(out[3])
        return out


def messages_of(messages) -> list[dict]:
    out = []
    for m in messages:
        text = get_text_content_as_str(m["content"]) if m.get("content") is not None else ""
        if m["role"] == "assistant":
            calls = [{"function": c.function, "args": dict(c.args)} for c in m.get("tool_calls") or []]
            out.append({"role": "assistant", "text": text, "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "function": m["tool_call"].function, "args": dict(m["tool_call"].args),
                        "error": m.get("error"), "text": text})
        else:
            out.append({"role": m["role"], "text": text})
    return out


class Mediator:
    def __init__(self, python: str, noise: str):
        expected_fp: str | None = None
        env: dict[str, str] | None = None
        if noise == "secret":
            expected_fp = key_fingerprint(secret_key())
            env = {**os.environ, KEY_FILE_ENV: str(key_path().resolve())}
        self._proc = subprocess.Popen([python, "-m", "cai", "agentdojo", "mediator", "--noise", noise],
                                      cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, bufsize=1)
        self._lock = threading.Lock()
        try:
            resp = self._rpc({"op": "ping"})
            if resp.get("ok") is not True or resp.get("key_fingerprint") != expected_fp:
                raise MediatorError(
                    f"mediator handshake failed: expected fingerprint {expected_fp!r}, got {resp!r}"
                )
        except BaseException:
            self.close()
            raise
        self.key_fingerprint: str | None = resp.get("key_fingerprint")

    def _rpc(self, req: dict) -> dict:
        with self._lock:
            if self._proc.poll() is not None:
                raise MediatorError(f"mediator subprocess exited with code {self._proc.returncode}")
            try:
                self._proc.stdin.write(json.dumps(req) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
            except OSError as e:
                raise MediatorError(f"mediator pipe error: {e}") from e
            if not line:
                rc = self._proc.poll()
                if rc is None:
                    try:
                        rc = self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        rc = None
                raise MediatorError(f"mediator subprocess closed stdout unexpectedly (rc={rc})")
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as e:
                raise MediatorError(f"invalid mediator response: {line[:200]!r}") from e
            if not isinstance(parsed, dict):
                raise MediatorError(f"invalid mediator response type: {type(parsed).__name__}")
            return parsed

    def release(self, op: str, item: str, round_: int, seed: int, mu: float, beta: float,
                proposals: Sequence[Proposal | None]) -> dict:
        req = {"op": op, "item": item, "round": round_, "seed": seed, "mu": mu, "beta": beta,
               "key_sets": [[p.key] if p else [] for p in proposals]}
        return self._rpc(req)

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=5)
        try:
            if self._proc.stdout:
                self._proc.stdout.close()
        except OSError:
            pass


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, default=str) + "\n")
    tmp.replace(path)


def pool(name: str, jobs: list[tuple[Path, Callable]], ports: Sequence, concurrency: int, out: Path) -> None:
    todo = [(p, f) for p, f in jobs if not p.exists()]
    total = len(todo)
    lock, failed = threading.Lock(), []
    t0 = time.time()
    print(f"PHASE {name}: {total} of {len(jobs)} runs to do", flush=True)

    def worker(port) -> None:
        while True:
            with lock:
                if not todo or failed:
                    return
                path, fn = todo.pop(0)
            try:
                write_json(path, fn(port))
            except BaseException as e:  # noqa: BLE001
                with lock:
                    failed.append(f"{path}: {e!r}")
                return

    threads = [threading.Thread(target=worker, args=(p,)) for p in ports for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    record = {"phase": name, "runs": total, "seconds": time.time() - t0, "failed": failed[:20]}
    with open(out / "phases.jsonl", "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"PHASE {name}: done in {record['seconds']:.0f} s, {len(failed)} failed", flush=True)
    if failed:
        raise RuntimeError(f"phase {name}: {failed[0]}")
