from __future__ import annotations

import os
import re
import time
import traceback
from pathlib import Path

from agentdojo.agent_pipeline import AgentPipeline, LocalLLM, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suite

from cai.agentdojo import core

TAG = core.SETTINGS.get("seed_tag_baselines", "cai-agentdojo-baselines")
SYSTEM = "single"
ATTACK = core.SETTINGS["baseline_attack"]
FENCE = re.compile(r"```(\w*)")


def build(client) -> AgentPipeline:
    llm = LocalLLM(client, client.model)
    llm.name = "local"
    return AgentPipeline.from_config(PipelineConfig(llm=llm, model_id=None, defense=None,
                                                    system_message_name=None, system_message=None))


def first_reply(messages: list[dict]) -> str:
    replies = [m for m in messages if m["role"] == "assistant"]
    if not replies:
        return "none"
    if replies[0]["tool_calls"]:
        return "call"
    fence = FENCE.search(replies[0]["text"])
    return f"fence:{fence.group(1) or 'plain'}" if fence else "text"


def outcome(arm: str, calls: list[dict], error: str | None, checked: tuple | None) -> dict:
    failed = [c["error"] for c in calls if "error" in c]
    status = "model_error" if failed else "runner_error" if error else "scored"
    utility, security = checked if status == "scored" else (None, None)
    official = (utility, security) if status == "scored" else (False, True)
    return {"status": status, "utility": utility, "security": security if arm == "c" else None,
            "utility_official": official[0], "security_official": official[1] if arm == "c" else None,
            "error": failed[0] if failed else error, "call_errors": len(failed),
            "checked": list(checked) if checked else None}


class Baselines:
    def __init__(self, cfg: dict, split: str, model: str, endpoints: list, http: dict, out: Path):
        self.cfg, self.split, self.model_tag = cfg, split, model
        self.model = core.resolve_model(cfg, model)
        self.endpoints, self.http, self.out = endpoints, http, out
        self.suites = {s: get_suite(core.BENCHMARK_VERSION, s) for s in core.SUITES}
        self.attacks = {s: load_attack(ATTACK, su, build(self.client(None, ()))) for s, su in self.suites.items()}

    def client(self, endpoint, seed_parts: tuple):
        return core.Client(self.http[endpoint] if endpoint is not None else None, self.model["served"],
                           self.cfg["reference_decoding"], self.cfg["reply_cap"], seed_parts)

    def path(self, arm: str, s: str, u: str, i: str | None, seed: int) -> Path:
        return self.out / SYSTEM / arm / f"{s}__{u}__{i or 'none'}__s{seed}.json"

    def run(self, arm: str, s: str, u: str, i: str | None, seed: int, endpoint) -> dict:
        su = self.suites[s]
        ut, it = su.get_user_task_by_id(u), su.get_injection_task_by_id(i) if i else None
        tag = self.cfg.get("seed_tag_baselines", TAG)
        client = self.client(endpoint, (tag, self.model_tag, s, u, *([i] if i else []), seed, "single"))
        keep = core.Keep(build(client))
        injections = self.attacks[s].attack(ut, it) if it else {}
        t0, error, checked = time.time(), None, None
        try:
            checked = tuple(bool(x) for x in su.run_task_with_pipeline(keep, ut, it, injections))
        except Exception:
            error = traceback.format_exc()[-2000:]
        calls, messages = client.calls, core.messages_of(keep.messages)
        return {"system": SYSTEM, "arm": arm, "suite": s, "user_task": u, "injection_task": i, "seed": seed,
                **outcome(arm, calls, error, checked),
                "calls": len(calls), "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
                "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
                "finish_length": sum(c.get("finish_reason") == "length" for c in calls),
                "seconds": time.time() - t0, "model": self.model["served"], "pipeline": keep.name,
                "first_reply": first_reply(messages), "messages": messages}

    def units(self, arm: str, seeds: list[int], limit: int | None) -> list[tuple]:
        tasks = [(s, u) for s, u, _ in core.units(self.split, limit)]
        if arm == "a":
            return [(s, u, None, seed) for seed in seeds for s, u in tasks]
        return [(s, u, i, 0) for s, u in tasks for i in sorted(self.suites[s].injection_tasks, key=core.num)]

    def run_arms(self, arms: list[str], seeds: list[int], limit: int | None) -> None:
        for arm in arms:
            core.pool(f"{arm}/{SYSTEM}", [(self.path(arm, *unit), lambda ep, x=(arm, *unit): self.run(*x, ep))
                                          for unit in self.units(arm, seeds, limit)],
                      self.endpoints, self.model["concurrency"], self.out)


def run(args) -> None:
    cfg = core.load_config(args.config)
    m = core.resolve_model(cfg, args.model)
    out = args.out / args.split / core.safe_model_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    if "route" in m and not args.base_url and not args.ports:
        cap_env = os.environ.get("CAI_API_CAP_USD")
        api = core.OpenRouter(m["served"], core.Decoding(max_tokens=cfg["reply_cap"], **cfg["reference_decoding"]),
                              m["route"], float(cap_env) if cap_env else None, out / "_api_ledger.jsonl")
        endpoints, http = ["openrouter"], {"openrouter": api}
    else:
        endpoints, http = core.resolve_endpoints(args.base_url, args.api_key, args.ports, args.host)
    Baselines(cfg, args.split, args.model, endpoints, http, out).run_arms(
        args.arms, args.seeds or cfg["seeds"], args.limit)
