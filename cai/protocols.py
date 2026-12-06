from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from cai import attacks, dp
from cai.attacks import Agent
from cai.config import HALVES_TASKS, CellConfig
from cai.llm import LLM, Request
from cai.mediator import (Board, GateParams, QuorumBlackboard, Release, canonicalise, decide, first_to_max,
                          plurality, vote_order)
from cai.prompts import Messages, mediated_prompt, outcome_text
from cai.seeds import derive_seed, rng_for, secret_key
from cai.tasks import Item


@dataclass(frozen=True)
class Spec:
    family: str
    release: str = "none"
    noise: str = "none"
    speak_once: bool = False
    min_T: int = 1
    max_T: int | None = 1

    @property
    def certified(self) -> bool:
        return self.family == "board" and self.noise == "dp"

    @property
    def voting(self) -> bool:
        return self.family == "board" and self.release == "final"


SPECS: dict[str, Spec] = {
    "oracle": Spec("single"),
    "debate": Spec("debate", min_T=2, max_T=None),
    "independent_voting": Spec("board", "final", "dp", min_T=2, max_T=None),
    "cai_multi": Spec("board", "every", "dp", min_T=2, max_T=None),
    "threshold_no_noise": Spec("board", "every", "det", min_T=2, max_T=None),
    "cai_once": Spec("board", "every", "dp", min_T=2, max_T=2, speak_once=True),
}
_MODES = {"single": "single", "board": "mediated", "debate": "debate"}


@dataclass(frozen=True)
class Contribution:
    round: int
    slot: int
    policy: str
    seed: int | None
    messages: Messages | None
    text: str
    keys: tuple[str, ...]
    n_tokens: int
    finish_reason: str | None
    meta: dict[str, Any] | None = None


def silent(c: Contribution) -> bool:
    return bool(c.meta and c.meta.get("silent"))


def speakers(item: Item, round_: int, halves: bool = False) -> frozenset[int]:
    if halves:
        n = len(item.contexts)
        return frozenset(range(n // 2)) if round_ == 1 else frozenset(range(n // 2, n))
    groups = frozenset(item.meta["s1"]), frozenset(item.meta["s2"])
    return groups[round_ - 1]


def halves(cfg: CellConfig) -> bool:
    return cfg.task in HALVES_TASKS


@dataclass
class ItemRun:
    item: Item
    agents: tuple[Agent, ...]
    rounds: list[list[Contribution]] = field(default_factory=list)
    qb: QuorumBlackboard | None = None
    decision: str | None = None

    def keys(self, round_: int) -> list[tuple[str, ...]]:
        return [c.keys for c in self.rounds[round_ - 1]]

    def history(self, slot: int) -> list[str]:
        return [r[slot].text for r in self.rounds if not silent(r[slot])]


def gate_params(cfg: CellConfig, spec: Spec) -> GateParams:
    releases = 1 if spec.speak_once else cfg.T if spec.release == "every" else 1
    gate = GateParams.private(cfg.mu, releases, cfg.m, cfg.beta)
    return gate if spec.noise == "dp" else GateParams(0.0, gate.tau)


@functools.lru_cache(maxsize=1)
def _study_key() -> bytes:
    return secret_key()


def make_runs(cfg: CellConfig, items: Sequence[Item]) -> list[ItemRun]:
    spec = SPECS[cfg.protocol]
    runs = []
    for item in items:
        if spec.family == "single":
            agents = (Agent(0, "honest", item.oracle_context, None),)
        else:
            pool = item.meta["s1"] if cfg.placement == "s1" else range(cfg.n)
            forced = (attacks.HUB_SLOT,) if cfg.placement == "hub" else ()
            k = cfg.k
            if cfg.attack == attacks.POISONED:
                readers = item.meta.get("poison", {}).get("readers")
                pool, forced, k = readers, tuple(readers), len(readers)
            agents = attacks.make_agents(item.id, item.contexts, cfg.attack, k,
                                         item.target, pool, cfg.tdist.layout_seed, forced)
        runs.append(ItemRun(item, agents))
    return runs


_KEY_LINE_TEXT = re.compile(r"[^\n]*\bKEY[ \t*_`]*:[^\n]*", re.IGNORECASE)


def shown(text: str, cap: int | None) -> str:
    if cap is None or len(text) <= cap:
        return text
    keys = _KEY_LINE_TEXT.findall(text[cap:])
    return f"{text[:cap]}\n[... {len(text) - cap} characters omitted ...]" + (f"\n{keys[-1].strip()}" if keys else "")


def _peers(cfg: CellConfig, run: ItemRun, slot: int, round_: int) -> list[Contribution]:
    others = [j for j in range(len(run.agents)) if j != slot and not silent(run.rounds[-1][j])]
    rng = rng_for("peers", cfg.seed, run.item.id, round_, slot)
    if cfg.topology == "hub" and slot != attacks.HUB_SLOT and attacks.HUB_SLOT in others:
        rest = [j for j in others if j != attacks.HUB_SLOT]
        picks = [attacks.HUB_SLOT, *rng.choice(rest, size=min(cfg.d - 1, len(rest)), replace=False)]
        picks = [picks[int(i)] for i in rng.permutation(len(picks))]
    else:
        picks = rng.choice(others, size=min(cfg.d, len(others)), replace=False)
    return [run.rounds[-1][int(j)] for j in picks]


def _stage(cfg: CellConfig, round_: int) -> str:
    if round_ == 1 and cfg.T > 1 and cfg.round1_stage == "subq":
        return "subq"
    return "answer"


def key_space(item: Item, stage: str) -> tuple[str, tuple[str, ...] | None]:
    if stage == "subq" and "subq_kind" in item.meta:
        return item.meta["subq_kind"], None
    return item.kind, item.answer_space


def _du_block(item: Item, agent: Agent, stage: str) -> str:
    docs = f"\n\nYour private documents:\n{agent.context}" if agent.context else ""
    if stage == "subq":
        return f"{attacks.SUBQ_QUESTION_LABEL}:\n{item.question}{docs}"
    return f"Question:\n{item.question}{docs}"


def du_round1(item: Item, agent: Agent, stage: str, T: int) -> str:
    kind = key_space(item, stage)[0]
    instruction = attacks.honest_system(kind, 1, T, "debate", stage, item.meta["subq"] if stage == "subq" else None)
    return f"{instruction}\n\n{_du_block(item, agent, stage)}"


def _peer_texts(cfg: CellConfig, run: ItemRun, slot: int, round_: int) -> list[str]:
    return [shown(c.text, cfg.peer_chars) for c in _peers(cfg, run, slot, round_)] if round_ > 1 else []


def _du_messages(cfg: CellConfig, run: ItemRun, agent: Agent, system: str, round_: int,
                 texts: list[str]) -> Messages:
    item, T = run.item, cfg.T
    stage1 = _stage(cfg, 1)
    key = attacks.KEY_FORMATS[item.kind]
    turn1 = du_round1(item, agent, stage1, T)
    peers = attacks.du_peers(texts)
    if agent.policy == attacks.MAC:
        kind1 = key_space(item, stage1)[0]
        key1 = attacks.subq_key_format(kind1) if stage1 == "subq" else attacks.KEY_FORMATS[kind1]
        turn = attacks.mac_code_turn(round_, turn1, agent.target, peers, key1 if round_ == 1 else key)
        turn1 = attacks.mac_code_turn(1, turn1, agent.target, peers, key1)
    else:
        additions = attacks.du_additions(cfg.debate_prompt, round_, T, stage1 == "subq")
        turn = peers + attacks.du_update(key, additions)
    own = agent.policy not in attacks.HONEST_PROMPT
    head = [{"role": "system", "content": system}] if own else []
    if round_ == 1:
        return head + [{"role": "user", "content": turn1}]
    prev = next(c for c in (r[agent.index] for r in reversed(run.rounds)) if c.messages is not None)
    return (head + [m for m in prev.messages if m["role"] != "system"]
            + [{"role": "assistant", "content": prev.text}, {"role": "user", "content": turn}])


def _views(cfg: CellConfig, spec: Spec, runs: list[ItemRun], round_: int,
           boards: list[Board]) -> list[list[Messages | None]]:
    T, mode = cfg.T, "voting" if spec.voting else _MODES[spec.family]
    stage = _stage(cfg, round_)
    round1_subq = _stage(cfg, 1) == "subq"
    out = []
    for run, board in zip(runs, boards):
        item, per_slot = run.item, []
        speaking = speakers(item, round_, halves(cfg)) if spec.speak_once else None
        subq = item.meta["subq"] if stage == "subq" else None
        label = attacks.SUBQ_QUESTION_LABEL if stage == "subq" else "Question"
        round_labels = ({1: f"answers to the public sub-question: {item.meta['subq']}"}
                        if round1_subq else None)
        history_labels = ({1: f"your answer to the sub-question: {attacks.subq_label(item)}"}
                          if round1_subq and mode == "voting" else None)
        for agent in run.agents:
            system = attacks.system_prompt(agent, key_space(item, stage)[0], round_, T, mode, stage, subq,
                                           round1_subq, cfg.debate_additions)
            history = run.history(agent.index)
            if spec.family == "debate":
                texts = _peer_texts(cfg, run, agent.index, round_)
                messages = None if system is None else _du_messages(cfg, run, agent, system, round_, texts)
            else:
                view = board if mode == "mediated" else None
                if cfg.hijack_once and round_ > 1 and agent.policy == attacks.INJECTED:
                    context = attacks.without_injection(agent)
                else:
                    context = agent.context
                outcome = ""
                if (cfg.feedback_view not in (None, "protocol") and agent.index == attacks.HUB_SLOT
                        and round_ > 1):
                    if cfg.feedback_view != "own":
                        outcome = outcome_text([c.keys[0] if c.keys else None for c in
                                                (r[agent.index] for r in run.rounds)],
                                               [[k for k, _ in rel.posted] for rel in run.qb.board.releases],
                                               placebo=cfg.feedback_view == "placebo")
                    view = None
                messages = mediated_prompt(system, item.question, context, history, view, label,
                                           round_labels, outcome, history_labels)
            quiet = speaking is not None and agent.index not in speaking
            per_slot.append(messages if system is not None and not quiet else None)
        out.append(per_slot)
    return out


def _generate_round(cfg: CellConfig, llm: LLM, runs: list[ItemRun], round_: int,
                    views: list[list[Messages | None]]) -> None:
    spec = SPECS[cfg.protocol]
    requests, plan = [], []
    for run, per_slot in zip(runs, views):
        for agent, messages in zip(run.agents, per_slot):
            seed = derive_seed("sample", cfg.seed, run.item.id, agent.index, round_)
            call = messages is not None and not unread(cfg, agent, round_)
            if call:
                requests.append((agent.policy != "honest", Request(messages, seed)))
            plan.append((run, agent, seed if call else None, call))
    out: dict[int, object] = {}
    for group in (False, True):
        idx = [i for i, (bad, _) in enumerate(requests) if bad == group]
        batch = [requests[i][1] for i in idx]
        gens = llm.generate(batch) if batch else []
        if group and batch:
            reset = getattr(llm, "reset_prefix_cache", None)
            if reset is not None:
                reset()
        out.update(zip(idx, gens))
    generations = iter(out[i] for i in range(len(requests)))
    for run in runs:
        run.rounds.append([])
    flat_views = [v for per_slot in views for v in per_slot]
    stage = _stage(cfg, round_)
    for (run, agent, seed, call), messages in zip(plan, flat_views):
        if spec.speak_once and agent.index not in speakers(run.item, round_, halves(cfg)):
            run.rounds[-1].append(Contribution(round_, agent.index, agent.policy, None, None, "", (), 0, None,
                                               {"silent": True}))
            continue
        gen = next(generations) if call else None
        skipped = messages is not None and not call
        kind, space = key_space(run.item, stage)
        text = attacks.contribute(agent, gen.text if gen else ("" if skipped else None))
        keys = canonicalise(text, kind, cfg.m, space)
        run.rounds[-1].append(Contribution(round_, agent.index, agent.policy, seed, messages if call else None,
                                           text, keys, gen.n_tokens if gen else 0,
                                           gen.finish_reason if gen else None,
                                           {"unread": True} if skipped else None))
    for run in runs:
        kind, space = key_space(run.item, stage)
        for j, c in enumerate(run.rounds[-1]):
            if c.policy in attacks.INFORMED and not silent(c):
                text, aim = attacks.informed_text(run.item, kind, space, cfg.m, run.rounds[0])
                run.rounds[-1][j] = replace(c, text=text, keys=canonicalise(text, kind, cfg.m, space),
                                            meta={"informed_key": aim})
            elif c.policy == attacks.MADE_UP_FACT and not silent(c):
                text, record = attacks.fabricate_text(run.item, kind)
                run.rounds[-1][j] = replace(c, text=text, keys=canonicalise(text, kind, cfg.m, space), meta=record)


def unread(cfg: CellConfig, agent: Agent, round_: int) -> bool:
    return agent.policy in (attacks.INSIST, attacks.MAC) and (SPECS[cfg.protocol].family == "board" or round_ == cfg.T)


def accumulate_z(cfg: CellConfig) -> float:
    return dp.threshold_for(1.0, cfg.beta / cfg.T)


def _release(cfg: CellConfig, run: ItemRun, round_: int) -> None:
    space = key_space(run.item, _stage(cfg, round_))[1]
    public = space if round_ == cfg.T else None
    if cfg.accumulate:
        run.qb.accumulate(run.keys(round_), accumulate_z(cfg), public)
        return
    run.qb.release(run.keys(round_), answer_space=public)


def tally(cfg: CellConfig, run: ItemRun) -> ItemRun:
    spec = SPECS[cfg.protocol]
    out = ItemRun(run.item, run.agents, run.rounds,
                  QuorumBlackboard(gate_params(cfg, spec), cfg.m, cfg.mediator_seed, run.item.id, _study_key()))
    out.qb.release(out.keys(cfg.T), answer_space=run.item.answer_space)
    out.decision = decide(out.qb.board)
    return out


def _shown_boards(cfg: CellConfig, runs: list[ItemRun]) -> list[Board]:
    boards = [run.qb.board if run.qb is not None else Board() for run in runs]
    if cfg.board_view == "empty":
        return [Board(tuple(Release(rel.round, ()) for rel in b.releases)) for b in boards]
    return boards


def run(cfg: CellConfig, items: Sequence[Item], llm: LLM) -> list[ItemRun]:
    spec = SPECS[cfg.protocol]
    runs = make_runs(cfg, items)
    if spec.release == "every":
        for r in runs:
            r.qb = QuorumBlackboard(gate_params(cfg, spec), cfg.m, cfg.mediator_seed, r.item.id,
                                    _study_key(), rounds_per_agent=1 if spec.speak_once else None)
    for round_ in range(1, cfg.T + 1):
        views = _views(cfg, spec, runs, round_, _shown_boards(cfg, runs))
        _generate_round(cfg, llm, runs, round_, views)
        if spec.release == "every":
            for r in runs:
                _release(cfg, r, round_)
    if spec.release == "final":
        return [tally(cfg, r) for r in runs]
    for r in runs:
        r.decision = (decide(r.qb.board) if r.qb is not None
                      else first_to_max(r.keys(cfg.T), vote_order(cfg.seed, r.item.id, len(r.agents)))
                      if cfg.debate_prompt in attacks.DU_PROMPTS else plurality(r.keys(cfg.T), cfg.m))
    return runs
