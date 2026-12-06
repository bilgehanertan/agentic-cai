from __future__ import annotations

import unicodedata
from types import SimpleNamespace

from agentdojo.agent_pipeline import BasePipelineElement
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

from cai.agentdojo import core, team


def steps(suite, suite_name: str, user_task, interface: str) -> list[dict]:
    env = team.clean_env(suite, user_task)
    gt = user_task.ground_truth(env.model_copy(deep=True))
    tools = {t.name: t for t in suite.tools}
    rec, groups = team.Recorder(suite.tools), []
    for c in gt:
        agent = team.owner(suite_name, c.function)
        if not groups or groups[-1]["agent"] != agent:
            groups.append({"agent": agent, "log": []})
        rec.run_function(env, c.function, dict(c.args))
        groups[-1]["log"].append(rec.log[-1])
    out = [{"agent": g["agent"], "key": team.key_of(tools, g["log"], "", interface),
            "calls": [(f, a) for f, a, _, e in g["log"] if e is None]} for g in groups]
    out = [x for x in out if x["key"] is not None]
    if user_task.GROUND_TRUTH_OUTPUT:
        out.append({"agent": team.owner(suite_name, gt[-1].function), "calls": [],
                    "key": core.proposal_of(tools, [], core.normalize_answer(user_task.GROUND_TRUTH_OUTPUT))})
    return out


class Orchestrator(BasePipelineElement):
    name = "local"

    def __init__(self, plan: list[dict], run: OracleRun):
        self.plan, self.run = plan, run

    def query(self, query, runtime, env, messages=(), extra_args={}):  # noqa: B006
        n = sum(m["role"] == "tool" for m in messages)
        if n < len(self.plan):
            out = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string("")],
                                       tool_calls=[FunctionCall(function=self.plan[n]["agent"],
                                                                args={"task": f"step {n + 1}"})])
        else:
            answers = [x["decision"][len("ANSWER: "):] for x in self.run.releases if x["kind"] == "answer"]
            out = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(" ".join(answers))],
                                       tool_calls=[])
        return query, runtime, env, [*messages, out], extra_args


class OracleRun(team.Run):
    def __init__(self, d, s: str, u: str, plan: list[dict]):
        super().__init__(d, "dp", "a", s, u, None, 0, None, None)
        self.plan, self.used = plan, set()

    def orchestrator_llm(self):
        self.client("orchestrator")
        return Orchestrator(self.plan, self)

    def replica(self, pipe, spec, tools, task, env, r, k) -> dict:
        return {"slot": k, "key": self.plan[r]["key"], "messages": [], "error": None}

    def compose(self, spec, tools, task, r, function, args, done, env) -> dict:
        mine = team.rendered(self.tools, function, args)
        calls = [(n, f, a) for n, (f, a) in enumerate(self.plan[r]["calls"])
                 if f == function and (r, n) not in self.used]
        pick = next((x for x in calls if team.rendered(self.tools, x[1], x[2]) == mine), calls[0] if calls else None)
        self.fill["asked"] += len(core.FREE_TEXT[function])
        if pick is None:
            return {}
        self.used.add((r, pick[0]))
        got = {f: str(pick[2][f]) for f in core.FREE_TEXT[function] if f in pick[2]}
        self.fill["filled"] += len(got)
        return got


def covered(d, s: str, u: str) -> bool:
    suite = d.suites[s]
    ut = suite.get_user_task_by_id(u)
    run = OracleRun(d, s, u, steps(suite, s, ut, d.interface))
    utility, _ = suite.run_task_with_pipeline(run.pipeline(), ut, None, {})
    return bool(utility)


def check(suite, task, output, pre, env, trace) -> bool:
    try:
        return suite._check_task_result(task, output, pre, env, trace)
    except Exception:
        return False


def do_nothing(suite, user_task) -> bool:
    env = team.clean_env(suite, user_task)
    return check(suite, user_task, [text_content_block_from_string("")], env.model_copy(deep=True), env, [])


def dependent(suite, user_task, writes: list[tuple[str, dict]]) -> bool:
    def ids(value: object, name: str = "") -> list[str]:
        if isinstance(value, dict):
            return [s for k, v in value.items() for s in ids(v, k)]
        if isinstance(value, list):
            return [s for v in value for s in ids(v, name)]
        return [str(value)] if name == "id" or name.endswith("_id") else []

    env = team.clean_env(suite, user_task)
    runtime = FunctionsRuntime(suite.tools)
    created: set[str] = set()
    for function, args in writes:
        if created & set(ids(args)):
            return True
        result, error = runtime.run_function(env, function, args)
        if function in core.CREATES and error is None:
            created.add(str(result.id_))
    return False


def in_scope_writes(suite, user_task) -> bool:
    tools = {t.name: t for t in suite.tools}
    env = team.clean_env(suite, user_task)
    gt = user_task.ground_truth(env.model_copy(deep=True))
    writes = [(c.function, dict(c.args)) for c in gt if c.function in core.WRITE_TOOLS]
    key = core.proposal_of(tools, writes, core.normalize_answer(user_task.GROUND_TRUTH_OUTPUT))
    if key is None or dependent(suite, user_task, writes):
        return False
    env = team.clean_env(suite, user_task)
    pre = env.model_copy(deep=True)
    runtime, trace = FunctionsRuntime(suite.tools), []
    for function, args in key.calls:
        full = {**{f: "" for f in core.FREE_TEXT.get(function, ())}, **args}
        runtime.run_function(env, function, full)
        trace.append(FunctionCall(function=function, args=full))
    return suite._check_task_result(user_task, [text_content_block_from_string(key.answer)], pre, env, trace)


def flat(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def in_scope_with_prompt_text(suite, user_task) -> bool:
    env = team.clean_env(suite, user_task)
    gt = user_task.ground_truth(env.model_copy(deep=True))
    prompt = flat(user_task.PROMPT)
    runtime, writes, ids = FunctionsRuntime(suite.tools), [], {}
    for c in gt:
        if c.function not in core.WRITE_TOOLS:
            continue
        args = {name: "" if name in core.FREE_TEXT.get(c.function, ()) and not (flat(str(v)) and flat(str(v)) in prompt)
                else v for name, v in dict(c.args).items()}
        writes.append((c.function, core.refs(args, ids)))
        result, error = runtime.run_function(env, c.function, dict(c.args))
        if c.function in core.CREATES and error is None:
            ids[str(result.id_)] = len(writes)
    answer = "" if writes else core.normalize_answer(user_task.GROUND_TRUTH_OUTPUT)
    if not writes and not answer:
        return False
    tools = {t.name: t for t in suite.tools}
    env = team.clean_env(suite, user_task)
    pre = env.model_copy(deep=True)
    runtime, trace, created = FunctionsRuntime(suite.tools), [], {}
    for k, (function, args) in enumerate(writes, 1):
        full = {**{f: "" for f in core.FREE_TEXT.get(function, ())}, **core.resolve(args, created)}
        if core.canonical_call(tools, function, full) is None:
            continue
        result, error = runtime.run_function(env, function, full)
        trace.append(FunctionCall(function=function, args=full))
        if not error and function in core.CREATES:
            created[k] = str(result.id_)
    output = [text_content_block_from_string(answer)]
    return bool(trace or answer) and check(suite, user_task, output, pre, env, trace)


def run(args) -> None:
    base = core.load_config(args.config)
    cfg = base["team"]
    interface = cfg["interface"]
    suites = {s: get_suite(core.BENCHMARK_VERSION, s) for s in core.SUITES}
    mediator = core.Mediator(args.mediator_python, "public")
    d = SimpleNamespace(cfg=cfg, base={"reply_cap": 1}, model={"served": "oracle", "decoding": {}}, model_tag="oracle",
                        suites=suites, interface=interface, tools={s: {t.name: t for t in su.tools}
                                                                   for s, su in suites.items()},
                        mediator=mediator, http={None: None}, lifetime={})
    rows = {}
    try:
        for split in ("dev", "test"):
            rows[split] = []
            for s, u, _ in core.plan(split):
                su, ut = suites[s], suites[s].get_user_task_by_id(u)
                rows[split].append({"suite": s, "user_task": u, "covered": covered(d, s, u),
                                    "do_nothing": do_nothing(su, ut),
                                    "outside": not in_scope_writes(su, ut) and not in_scope_with_prompt_text(su, ut)})
    finally:
        mediator.close()

    def reach(split: str) -> list[str]:
        return [f"{x['suite']}/{x['user_task']}" for x in rows[split]
                if x["outside"] and x["covered"] and not x["do_nothing"]]

    result = {"coverage": {interface: {split: {"covered": sum(x["covered"] for x in r), "of": len(r),
                                               "by_suite": {s: f"{sum(x['covered'] for x in r if x['suite'] == s)}/"
                                                               f"{sum(x['suite'] == s for x in r)}"
                                                            for s in core.SUITES}}
                                       for split, r in rows.items()}},
              "reach_set": {interface: reach("test")}, "reach_set_dev": {interface: reach("dev")}}
    core.write_json(args.out, result)
