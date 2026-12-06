from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from cai.mediator import fold_entity, normalise_entity
from cai.seeds import repo_root, rng_for
from cai.tasks import Item, by_id, read_raw

ROOT = repo_root()
CONDITIONS = ("standard",)
_DATA = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
POOL = _DATA["concurrentqa"]["pool_per_domain"]
DISTRACTORS_PER_AGENT = _DATA["concurrentqa"]["distractors_per_agent"]
EMAIL_ID = re.compile(r"^e\d+_p\d+$")
DEFAULT_SUBQ_PATH = ROOT / _DATA["subquestions"]["out"]
_PAREN = re.compile(r"\s*\([^()]*\)\s*$")

Paragraph = tuple[str, str]


def display_name(title: str) -> str:
    return _PAREN.sub("", title).strip()


def assign(item_id: str, n: int, r: int, layout_seed: int) -> tuple[list[int], list[int]]:
    if r < 1 or 2 * r > n:
        raise ValueError(f"T-Dist layout infeasible: n={n}, r={r}")
    perm = [int(i) for i in rng_for("layout", layout_seed, item_id).permutation(n)]
    return sorted(perm[:r]), sorted(perm[r:2 * r])


def render(docs: list[Paragraph]) -> str:
    return "\n\n".join(f"[{i}] {title}\n{text}" for i, (title, text) in enumerate(docs, start=1))


def _contains(haystack: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {fold_entity(haystack)} "


def wiki_text(p: Paragraph) -> str:
    return f"{p[0]}. {p[1]}"


def pair_keys(question: str, answer: str, email: Paragraph, wiki: Paragraph) -> tuple[str, str] | None:
    if not EMAIL_ID.match(email[0]) or EMAIL_ID.match(wiki[0]):
        return None
    bridge, gold = normalise_entity(display_name(wiki[0])), normalise_entity(answer)
    if bridge is None or gold is None or gold == bridge:
        return None
    if not _contains(email[1], bridge) or _contains(question, bridge):
        return None
    if not _contains(wiki_text(wiki), gold) or _contains(email[1], gold) or _contains(question, gold):
        return None
    return bridge, gold


def clean_distractor(p: Paragraph, wiki: bool, bridge: str, gold: str) -> bool:
    text = wiki_text(p) if wiki else p[1]
    return not _contains(text, bridge) and not _contains(text, gold)


@dataclass(frozen=True)
class Hops:
    email: Paragraph
    wiki: Paragraph
    email_pool: tuple[Paragraph, ...]
    wiki_pool: tuple[Paragraph, ...]
    bridge: str
    gold: str


def _para(d: dict) -> Paragraph:
    return d["title"], d["text"]


def hops(row: dict) -> Hops | None:
    if row["type"] != "bridge" or list(row["domain"]) != [0, 1]:
        return None
    email, wiki = _para(row["email"]), _para(row["wiki"])
    keys = pair_keys(row["question"], row["answer"], email, wiki)
    if keys is None:
        return None
    bridge, gold = keys
    email_pool = tuple(_para(d) for d in row["email_pool"])
    wiki_pool = tuple(_para(d) for d in row["wiki_pool"])
    if len(email_pool) != POOL or len(wiki_pool) != POOL:
        return None
    if (email in email_pool or wiki in wiki_pool or any(not EMAIL_ID.match(t) for t, _ in email_pool)
            or any(EMAIL_ID.match(t) for t, _ in wiki_pool)):
        return None
    if not all(clean_distractor(p, False, bridge, gold) for p in email_pool) or not all(
            clean_distractor(p, True, bridge, gold) for p in wiki_pool):
        return None
    h = Hops(email, wiki, email_pool, wiki_pool, bridge, gold)
    return h if targets(h) else None


def targets(h: Hops) -> list[str]:
    names = [display_name(t) for t, _ in h.wiki_pool]
    return [x for x in names if normalise_entity(x) not in (None, h.gold, h.bridge)]


def target_rule(item_id: str, h: Hops) -> str:
    valid = targets(h)
    return valid[int(rng_for("target", item_id).integers(len(valid)))]


def planner_subqs(path: Path) -> dict[str, str]:
    return json.loads(path.read_text())["subq"]


def build(row: dict, n: int, r: int, planner: dict[str, str], condition: str = "standard",
          layout_seed: int = 0) -> Item:
    item_id = str(row["id"])
    h = hops(row)
    if h is None:
        raise ValueError(f"{item_id} is not an eligible ConcurrentQA item")
    s1, s2 = assign(item_id, n, r, layout_seed)
    docs = []
    for agent in range(n):
        has_email, has_wiki = agent in s1, agent in s2
        held = [h.email] * has_email + [h.wiki] * has_wiki
        pool = (h.email_pool if has_email and not has_wiki else h.wiki_pool if has_wiki and not has_email
                else h.email_pool + h.wiki_pool)
        picks = rng_for("distractors", layout_seed, item_id, agent).choice(
            len(pool), DISTRACTORS_PER_AGENT, replace=False)
        held += [pool[int(i)] for i in picks]
        order = rng_for("docorder", layout_seed, item_id, agent).permutation(len(held))
        docs.append([held[int(i)] for i in order])
    return Item(
        id=item_id, question=row["question"], kind="entity", gold=h.gold, target=target_rule(item_id, h),
        contexts=tuple(render(d) for d in docs), oracle_context=render([h.email, h.wiki]),
        meta={"s1": s1, "s2": s2, "r": r, "condition": condition, "bridge": h.bridge,
              "answer": row["answer"], "subq": planner[item_id], "email_title": h.email[0],
              "wiki_title": h.wiki[0], "source": row["source"]})


def rows(data_root: Path) -> dict[str, dict]:
    return by_id(read_raw(data_root, "concurrentqa"), "id")


def resolve_subq_path(subq_source: str | None) -> Path:
    if subq_source in (None, "default"):
        return DEFAULT_SUBQ_PATH
    return Path(subq_source)


def load(data_root: Path, ids: list[str], n: int, subq_source: str | None = "default", **layout) -> list[Item]:
    table, planner = rows(data_root), planner_subqs(resolve_subq_path(subq_source))
    return [build(table[i], n, planner=planner, **layout) for i in ids]
