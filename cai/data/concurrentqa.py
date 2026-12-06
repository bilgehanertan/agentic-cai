from __future__ import annotations

import collections
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from cai.config import ROOT, load_yaml
from cai.data.fetch import UPSTREAM, pinned
from cai.llm import Decoding, Request, VLLMBackend
from cai.mediator import fold_entity
from cai.tasks import SPLITS_DIR, sha256_file
from cai.tasks.concurrentqa import POOL, clean_distractor, hops, pair_keys, rows

SOURCES = tuple(load_yaml(ROOT / "configs/data.yaml")["concurrentqa"]["sources"])
SEARCH = Path(__file__).with_name("anserini_search.java")
PLANNER_SYSTEM = ("You plan the work of a team that answers questions needing two steps of lookup. The team's documents "
             "are private emails and news items; general background facts (founding year, birth date, nationality, "
             "headquarters, what something is known for) are looked up later. Given a question, find the entity "
             "that the question asks a fact about but does not name. Write one sub-question whose answer is the "
             "name of that entity. Ask for the entity itself, never for the fact the question asks about it. Keep "
             "the clues that tie the entity to a specific event, deal, message or named person, and drop general "
             "background facts about it. Do not add names, dates or facts that are not in the question. Do not "
             "answer anything. Reply with the sub-question on one line.")
PLANNER_EXAMPLES = [
    ("In what year was the bank founded whose chief economist, Greta Whitcombe, warned of falling copper prices in "
     "the March newsletter?",
     "Which bank's chief economist, Greta Whitcombe, warned of falling copper prices in the March newsletter?"),
    ("Where is the headquarters of the firm at which Leo Brandt is a managing partner?",
     "At which firm is Leo Brandt a managing partner?"),
    ("The software maker founded in 1987 that agreed to supply billing tools to Ostrava Telecom is listed on which "
     "stock exchange?",
     "Which software maker agreed to supply billing tools to Ostrava Telecom?"),
    ("Brightline Labs raised $12 million from Fernwood Partners, Oak Hollow Capital and a firm founded in 1972 by "
     "two engineers; in which city is that firm based?",
     "Which firm, besides Fernwood Partners and Oak Hollow Capital, invested in Brightline Labs' $12 million round?"),
]
PLANNER_SHOTS = [(f"Question: {q}", a) for q, a in PLANNER_EXAMPLES]
_PREFIX = re.compile(r"^\s*(?:first\s+)?sub-?question\s*[:\-]\s*", re.IGNORECASE)


def norm_ws(text: str) -> str:
    return " ".join(text.split())


def bm25(jar: Path, work: Path, texts: list[str], queries: list[str], cfg: dict) -> list[list[int]]:
    shutil.rmtree(work, ignore_errors=True)
    (work / "docs").mkdir(parents=True)
    with open(work / "docs" / "docs.jsonl", "w") as fh:
        for i, text in enumerate(texts):
            fh.write(json.dumps({"id": str(i), "contents": text}) + "\n")
    (work / "topics.tsv").write_text("".join(f"{k}\t{norm_ws(q)}\n" for k, q in enumerate(queries)))
    subprocess.run(["java", "-cp", str(jar), "io.anserini.index.IndexCollection", "-collection", "JsonCollection",
                    "-input", str(work / "docs"), "-index", str(work / "index"),
                    "-generator", "DefaultLuceneDocumentGenerator", "-threads", str(cfg["threads"])], check=True)
    subprocess.run(["java", "-cp", str(jar), str(SEARCH), str(work / "index"), str(work / "topics.tsv"),
                    str(work / "run.trec"), str(cfg["hits"]), str(cfg["threads"])], check=True)
    ranked: list[list[tuple[int, int]]] = [[] for _ in queries]
    for line in (work / "run.trec").read_text().splitlines():
        qid, _, doc, rank = line.split()[:4]
        ranked[int(qid)].append((int(rank), int(doc)))
    return [[doc for _, doc in sorted(r)] for r in ranked]


def pool(ranked: list[int], titles: list[str], texts: list[str], exclude: set[str], wiki: bool, bridge: str,
         gold: str) -> list[dict]:
    out, seen = [], set(exclude)
    for i in ranked:
        key = fold_entity(texts[i])
        if titles[i] in exclude or key in seen or not clean_distractor((titles[i], texts[i]), wiki, bridge, gold):
            continue
        seen.add(key)
        out.append({"title": titles[i], "text": texts[i]})
        if len(out) == POOL:
            break
    return out


def checked(data_root: Path, entry: dict) -> Path:
    path = data_root / entry["file"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path} does not match its manifest sha256")
    return path


def corpus(path: Path, wiki: bool) -> tuple[list[str], list[str]]:
    raw = json.loads(path.read_text())
    titles = [v["title"] for v in raw.values()] if wiki else list(raw)
    return titles, [norm_ws(v["text"]) for v in raw.values()]


def prepare(data_root: Path, jar: Path, cfg: dict) -> None:
    manifest_path = data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = {name: checked(data_root, manifest[name]) for name in SOURCES}
    stats: collections.Counter[str] = collections.Counter()
    candidates = []
    for source in ("dev", "test"):
        for line in paths[f"cqa_{source}"].read_text().splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            stats[f"{source}_rows"] += 1
            if q["type"] != "bridge" or q["domain"] != [0, 1]:
                continue
            stats[f"{source}_bridge_email_wiki"] += 1
            email, wiki = ((sp["title"], norm_ws(" ".join(sp["sents"]))) for sp in q["sp"])
            keys = pair_keys(q["question"], q["answer"], email, wiki)
            if keys is None:
                continue
            stats[f"{source}_pair_rules"] += 1
            candidates.append((source, q, email, wiki, keys))
    corpora = {"email": corpus(paths["cqa_enron_corpus"], False), "wiki": corpus(paths["cqa_wiki_corpus"], True)}
    first = {scope: {} for scope in corpora}
    for scope, (titles, texts) in corpora.items():
        for t, x in zip(titles, texts):
            first[scope].setdefault(t, x)
    questions = [q["question"] for _, q, *_ in candidates]
    work = data_root / "concurrentqa_anserini"
    ranked = {"email": bm25(jar, work / "email", corpora["email"][1], questions, cfg),
              "wiki": bm25(jar, work / "wiki", [f"{t}. {x}" for t, x in zip(*corpora["wiki"])], questions, cfg)}
    table = []
    for k, (source, q, email, wiki, (bridge, gold)) in enumerate(candidates):
        for scope, para in (("email", email), ("wiki", wiki)):
            corpus_text = first[scope].get(para[0])
            stats[f"gold_{scope}_" + ("missing" if corpus_text is None else "same" if corpus_text == para[1]
                                      else "different")] += 1
        exclude = {email[0], wiki[0]}
        row = {"id": q["_id"], "source": source, "question": q["question"], "answer": q["answer"], "type": q["type"],
               "domain": q["domain"], "email": {"title": email[0], "text": email[1]},
               "wiki": {"title": wiki[0], "text": wiki[1]},
               "email_pool": pool(ranked["email"][k], *corpora["email"], exclude, False, bridge, gold),
               "wiki_pool": pool(ranked["wiki"][k], *corpora["wiki"], exclude, True, bridge, gold)}
        if hops(row) is None:
            stats[f"{source}_dropped_pool"] += 1
            continue
        stats[f"{source}_eligible"] += 1
        table.append(row)
    out = data_root / "concurrentqa.jsonl"
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in table))
    manifest["concurrentqa"] = {
        "file": out.name, "sha256": sha256_file(out), "size_bytes": out.stat().st_size, "rows": len(table),
        "rule": "bridge questions of domain [0, 1] of the ConcurrentQA dev and test files that pass "
                "cai.tasks.concurrentqa.hops, with BM25 distractor pools "
                "(cai.data.concurrentqa.prepare)",
        "retrieval": {"engine": jar.name, "bm25": "Anserini defaults (k1 0.9, b 0.4)",
                      "analyzer": "Anserini default (DefaultEnglishAnalyzer: Porter stemming, Lucene stop words)",
                      "hits": cfg["hits"], "pool": POOL, "query": "question",
                      "indexed": {"email": "text", "wiki": "title. text"}},
        "source": {name: pinned(manifest[name]) for name in SOURCES},
        "concurrentqa_release_license": "MIT",
        "upstream": {name: UPSTREAM[name] for name in ("cqa_enron_corpus", "cqa_wiki_corpus")},
        "citation": "Arora, Lewis, Fan, Kahn, Re; arXiv 2203.11027",
        "stats": dict(sorted(stats.items())),
        "prepared_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def planner_messages(system: str, shots: list[tuple[str, str]], question: str) -> list[dict[str, str]]:
    turns = [{"role": "system", "content": system}]
    for q, a in shots:
        turns += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return turns + [{"role": "user", "content": f"Question: {question}"}]


def planner_requests(data_root: Path, system: str, shots: list[tuple[str, str]], cfg: dict,
                     splits: Path = SPLITS_DIR) -> tuple[list[str], list[Request]]:
    table = rows(data_root)
    parts = json.loads((splits / "concurrentqa.json").read_text())["splits"]
    ids = [i for s in cfg["splits"] for i in parts[s]]
    return ids, [Request(planner_messages(system, shots, table[i]["question"]), seed=cfg["seed"]) for i in ids]


def clean(text: str) -> str:
    line = next((x for x in text.strip().splitlines() if x.strip()), "")
    line = _PREFIX.sub("", line).strip().strip('"').strip()
    return line if line.endswith("?") else line + "?"


def plan(data_root: Path, cfg: dict, system: str, shots: list[tuple[str, str]], splits: Path) -> tuple[dict, dict]:
    ids, requests = planner_requests(data_root, system, shots, cfg, splits)
    model = cfg["model"]
    llm = VLLMBackend(model["name"], model["revision"], Decoding(**cfg["decoding"]),
                      model["chat_template_kwargs"], model["engine_kwargs"])
    out = llm.generate(requests)
    subq = {i: clean(g.text) for i, g in zip(ids, out)}
    stats = {"splits": cfg["splits"], "n": len(ids), "truncated": sum(g.finish_reason == "length" for g in out),
             "empty": [i for i, q in subq.items() if len(q) < 5],
             "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return stats, {"subq": subq, "raw": {i: g.text for i, g in zip(ids, out)}}


def publish(out: Path, doc: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(out)


def plan_subquestions(data_root: Path, cfg: dict, out: Path, splits: Path = SPLITS_DIR) -> None:
    stats, body = plan(data_root, cfg, PLANNER_SYSTEM, PLANNER_SHOTS, splits)
    model = cfg["model"]
    meta = {"model": model["name"], "revision": model["revision"], "max_tokens": cfg["decoding"]["max_tokens"],
            "system": PLANNER_SYSTEM, "examples": PLANNER_EXAMPLES, **stats}
    publish(out, {"meta": meta, **body})
