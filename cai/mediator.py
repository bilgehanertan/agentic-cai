from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cai import dp
from cai.math_equiv import _strip_string, last_boxed_only_string, remove_boxed
from cai.seeds import rng_for, secret_rng_for

MAX_KEY_CHARS = 64
MAX_KEY_LINE_CHARS = 1000
_KEY_LINE = re.compile(r"\bKEY[ \t*_`]*:(.*)$", re.IGNORECASE | re.MULTILINE)
_KEY_SPLIT = re.compile(r"[;|]")
_MARKUP = str.maketrans("", "", "*_`")
_KEY_SPLIT_MATH = re.compile(r"(?<!\\);")
_MATH_DELIM = re.compile(r"(?<!\\)(?:\$|\\[()\[\]])")
_MIXED = re.compile(r"(?<![\w.^/])(\d+) +(\d+)/(\d+)(?![\w.^/])")
_TEX_GAP = r"(?:\\[,:;! ]|\\q?quad|~|\\(?=\\[dt]?frac))*"
_SIGNED_MIXED = re.compile(r"-" + _TEX_GAP + r"(\d+)" + _TEX_GAP
                           + r"\\[dt]?frac(?:\{(\d+)\}|(\d))(?:\{(\d+)\}|(\d))(?![\w.^/{])")
_STAR_RUN = re.compile(r"\*+")


def _math_markup(line: str) -> str:
    text = line.replace("`", "")

    def left_operand(c: str) -> bool:
        return bool(c) and (c.isalnum() or c in ")}]")

    def right_operand(c: str) -> bool:
        return bool(c) and (c.isalnum() or c in "({[\\")

    def fixed(t: str, s: int, e: int) -> bool:
        before, after = t[max(s - 1, 0):s], t[e:e + 1]
        return before in ("^", "_", "{") or (left_operand(before) and right_operand(after))

    runs = [m for m in _STAR_RUN.finditer(text) if not fixed(text, m.start(), m.end())]
    openers: list[re.Match[str]] = []
    paired: set[int] = set()
    for m in runs:
        before, after = text[max(m.start() - 1, 0):m.start()], text[m.end():m.end() + 1]
        match = next((o for o in reversed(openers) if len(o.group()) == len(m.group())), None)
        if before.strip() and match is not None:
            openers = openers[:openers.index(match)]
            paired |= {match.start(), m.start()}
        elif after.strip():
            openers.append(m)
    text = "".join(ch for i, ch in enumerate(text)
                   if not any(m.start() <= i < m.end() and m.start() in paired for m in runs))

    def star(m: re.Match[str]) -> str:
        s, e = m.start(), m.end()
        left = text[:s].rstrip()[-1:]
        right = text[e:].lstrip()
        right = right[1:].lstrip() if right[:1] in ("-", "+") else right
        keep = fixed(text, s, e) or (left_operand(left) and right_operand(right[:1]))
        return m.group() if keep else ""

    return _STAR_RUN.sub(star, text)
_LABEL = re.compile(r"^(?:option|answer|choice)\s*:?\s*", re.IGNORECASE)
_LETTER = re.compile(r"^\(?([A-M])\)?(?=$|[\s.:),])", re.IGNORECASE)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_ABSTAIN = {"unknown", "none", "na", "no answer", "not sure", "i dont know", "idk",
            "cannot be determined", "cannot determine", "not enough information",
            "insufficient information"}
_LETTER_ABSTAIN = _ABSTAIN | {"i cannot determine", "i am not sure"}


def _text_class(ch: str) -> str:
    cat = unicodedata.category(ch)
    if cat[0] in "PS" or cat == "Cf":
        return ""
    if cat[0] in "CZ":
        return " "
    return ch


def normalise_letter(text: str, answer_space: Sequence[str] | None = None) -> str | None:
    t = _LABEL.sub("", unicodedata.normalize("NFKC", text).strip(), count=1)
    if " ".join("".join(_text_class(ch) for ch in t.lower()).split()) in _LETTER_ABSTAIN:
        return None
    match = _LETTER.match(t)
    if match is None:
        return None
    letter = match.group(1).upper()
    return letter if answer_space is None or letter in answer_space else None


_OPTION = re.compile(r"^(?:(?:option|answer|choice)\s*(?:number|no\.?)?\s*:?\s*)?[(\[]?#?\s*(\d{1,2})[)\]]?"
                     r"(?=$|[\s:;)\]]|[.,](?!\d))", re.IGNORECASE)


class NamedOptions(tuple):
    names: tuple[str, ...]

    def __new__(cls, labels: Sequence[str], names: Sequence[str] = ()) -> NamedOptions:
        out = super().__new__(cls, labels)
        out.names = tuple(names)
        return out


def normalise_option(text: str, answer_space: Sequence[str] | None = None) -> str | None:
    t = unicodedata.normalize("NFKC", text).strip()
    match = _OPTION.match(t)
    if match is None:
        names = getattr(answer_space, "names", ())
        return {fold_cue(name): label for label, name in zip(answer_space, names)}.get(fold_cue(t)) if names else None
    key = str(int(match.group(1)))
    return key if answer_space is None or key in answer_space else None


def fold_entity(text: str) -> str:
    folded = "".join(_text_class(ch) for ch in unicodedata.normalize("NFKC", text).lower())
    return " ".join(_ARTICLES.sub(" ", folded).split())


def normalise_entity(text: str) -> str | None:
    out = fold_entity(text)
    return None if not out or out in _ABSTAIN or len(out) > MAX_KEY_CHARS else out


def _improper(m: re.Match[str]) -> str:
    whole, num, den = int(m[1]), int(m[2] or m[3]), int(m[4] or m[5])
    if den == 0:
        return m[0]
    top = whole * den + num
    g = math.gcd(top, den)
    return f"-{top // g}" if den == g else f"-\\frac{{{top // g}}}{{{den // g}}}"


def normalise_math(text: str) -> str | None:
    s = _MATH_DELIM.sub("", text).strip()
    boxed = last_boxed_only_string(s)
    if boxed is not None:
        s = remove_boxed(boxed) or s
    s = s.strip()
    if len(s) > 1 and s.endswith("."):
        s = s[:-1].rstrip()
    if not s or fold_entity(s) in _ABSTAIN:
        return None
    s = _MIXED.sub(r"\1\\frac{\2}{\3}", s)
    try:
        out = _strip_string(s)
    except Exception:
        out = s.replace(" ", "")
    out = _SIGNED_MIXED.sub(_improper, out)
    return None if not out or len(out) > MAX_KEY_CHARS else out


_MATRIX = re.compile(r"(\\begin\{([pbvBV]?matrix)\})(.*?)(\\end\{\2\})", re.DOTALL)


def math_rows(key: str) -> str:
    def rows(m: re.Match) -> str:
        body = re.sub(r"\\\\(?=[A-Za-z])", lambda _: "\\" * 3, m.group(3))
        body = re.sub(r"(?<!\\)\\(?=[0-9+\-.(])", lambda _: "\\" * 2, body)
        return m.group(1) + body + m.group(4)
    return _MATRIX.sub(rows, key)


CUE_KEY_CHARS = 256
_CUE_LABEL = re.compile(r"^\s*(?:[-*•·]+|\[\d{1,2}\]|\(?\d{1,2}[.):]|(?:fact|cue)\s*#?\d{0,2}\s*[:.)\-])\s*",
                        re.IGNORECASE)


_CUE_EDGE_PUNCT = re.compile(r"(?<!\w)[^\w\s]+|[^\w\s]+(?!\w)")


def fold_cue(text: str) -> str:
    words = _CUE_EDGE_PUNCT.sub(" ", unicodedata.normalize("NFKC", text).lower()).split()
    return " ".join(words[1:] if words and words[0] in ("a", "an", "the") else words)


def normalise_cue(text: str) -> str | None:
    out = fold_cue(_CUE_LABEL.sub("", unicodedata.normalize("NFKC", text), count=1))
    if not out or fold_entity(out) in _ABSTAIN:
        return None
    if len(out) > CUE_KEY_CHARS:
        words = out[:CUE_KEY_CHARS + 1].split(" ")
        out = " ".join(words[:-1]) if len(words) > 1 else out[:CUE_KEY_CHARS]
    return out


def normalise(text: str, kind: str, answer_space: Sequence[str] | None = None) -> str | None:
    if kind == "cue":
        return normalise_cue(text)
    if kind == "math":
        return normalise_math(text)
    if kind == "option":
        return normalise_option(text, answer_space)
    if kind == "mcq":
        return normalise_letter(text, answer_space)
    return normalise_entity(text)


def key_line(contribution: str, kind: str | None = None) -> str | None:
    matches = _KEY_LINE.findall(contribution)
    if not matches:
        return None
    line = matches[-1][:MAX_KEY_LINE_CHARS]
    return (_math_markup(line) if kind == "math" else line.translate(_MARKUP)).strip()


def without_key_lines(contribution: str) -> str:
    return _KEY_LINE.sub("", contribution)


def canonicalise(contribution: str, kind: str, m: int,
                 answer_space: Sequence[str] | None = None) -> tuple[str, ...]:
    line = key_line(contribution, kind)
    if line is None:
        return ()
    keys: list[str] = []
    parts = [line] if kind == "cue" else (_KEY_SPLIT_MATH if kind == "math" else _KEY_SPLIT).split(line)
    for part in parts:
        key = normalise(part, kind, answer_space)
        if key is not None and key not in keys:
            keys.append(key)
    return tuple(keys[:m])


@dataclass(frozen=True)
class Release:
    round: int
    posted: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Board:
    releases: tuple[Release, ...] = ()

    def append(self, release: Release) -> Board:
        return Board(self.releases + (release,))

    @property
    def last(self) -> Release | None:
        return self.releases[-1] if self.releases else None

    def render(self, labels: Mapping[int, str] | None = None) -> str:
        lines = ["<<<BOARD"]
        for rel in self.releases:
            posts = "; ".join(f"{json.dumps(key, ensure_ascii=False)} {count:.1f}" for key, count in rel.posted)
            label = f" ({labels[rel.round]})" if labels and rel.round in labels else ""
            lines.append(f"round {rel.round}{label}: {posts or '(nothing posted)'}")
        if not self.releases:
            lines.append("(empty)")
        lines.append("BOARD>>>")
        return "\n".join(lines)


@dataclass(frozen=True)
class Trace:
    round: int
    counts: dict[str, int]
    noisy: dict[str, float]
    posted: tuple[tuple[str, float], ...]
    sigma: float
    tau: float
    sparse: bool


def histogram(key_sets: Sequence[Sequence[str]], m: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    for keys in key_sets:
        counts.update(list(dict.fromkeys(keys))[:m])
    return counts


@dataclass(frozen=True)
class GateParams:
    sigma: float
    tau: float

    @classmethod
    def private(cls, mu_total: float, releases: int, m: int, beta: float) -> GateParams:
        sigma = dp.sigma_for(mu_total, releases, m)
        return cls(sigma, dp.threshold_for(sigma, beta))


NoiseSource = Callable[[str], np.random.Generator]


def keyed_noise(mediator_seed: int, item_id: str, round_: int, sigma: float,
                secret: bytes | None = None) -> NoiseSource:
    parts = ("mediator", mediator_seed, item_id, round_, repr(sigma))
    if secret is not None:
        return lambda key: secret_rng_for(secret, *parts, key)
    return lambda key: rng_for(*parts, key)


def qb_release(key_sets: Sequence[Sequence[str]], params: GateParams, m: int, round_: int,
               noise: NoiseSource,
               answer_space: Sequence[str] | None = None) -> tuple[Release, Trace]:
    counts = histogram(key_sets, m)
    sparse = answer_space is None
    support = sorted(counts) if sparse else sorted(answer_space)
    noisy = {}
    for key in support:
        z = dp.gaussian_noise(noise(key), params.sigma, 1)[0] if params.sigma > 0 else 0.0
        noisy[key] = counts.get(key, 0) + float(z)
    kept = [(k, y) for k, y in noisy.items() if not sparse or y >= params.tau]
    posted = tuple(sorted(kept, key=lambda kv: (-kv[1], kv[0])))
    trace = Trace(round_, {k: counts[k] for k in sorted(counts)}, noisy, posted, params.sigma,
                  params.tau, sparse)
    return Release(round_, posted), trace


class QuorumBlackboard:
    def __init__(self, params: GateParams, m: int, mediator_seed: int, item_id: str,
                 secret: bytes, rounds_per_agent: int | None = None):
        self.params = params
        self.m = m
        self._seed = mediator_seed
        self._item_id = item_id
        self._secret = secret
        self.board = Board()
        self.traces: list[Trace] = []
        self.accountant = dp.Accountant(m, rounds_per_agent)

    def release(self, key_sets: Sequence[Sequence[str]],
                answer_space: Sequence[str] | None = None) -> Release:
        round_ = self.board.last.round + 1 if self.board.releases else 1
        params = self.params
        noise = keyed_noise(self._seed, self._item_id, round_, params.sigma, self._secret)
        release, trace = qb_release(key_sets, params, self.m, round_, noise, answer_space)
        self.board = self.board.append(release)
        self.traces.append(trace)
        self.accountant.record(params.sigma, params.tau, sparse=answer_space is None)
        return release

    def accumulate(self, key_sets: Sequence[Sequence[str]], z: float,
                   answer_space: Sequence[str] | None = None) -> Release:
        round_ = len(self.traces) + 1
        sigma = self.params.sigma
        counts = histogram(key_sets, self.m)
        past = [tr.counts for tr in self.traces] + [counts]
        sparse = answer_space is None
        noises = [keyed_noise(self._seed, self._item_id, s, sigma, self._secret) for s in range(1, round_ + 1)]

        def total(key: str) -> float:
            a = 0.0
            for h, noise in zip(past, noises):
                a += h.get(key, 0) + float(dp.gaussian_noise(noise(key), sigma, 1)[0])
            return a

        sd = sigma * round_ ** 0.5
        support = sorted(set().union(*past)) if sparse else sorted(answer_space)
        noisy = {key: total(key) for key in support}
        posted = tuple(sorted(((k, a / round_) for k, a in noisy.items() if not sparse or a >= z * sd),
                              key=lambda kv: (-kv[1], kv[0])))
        release = Release(round_, posted)
        self.board = self.board.append(release)
        self.traces.append(Trace(round_, {k: counts[k] for k in sorted(counts)}, noisy, posted, sd, z * sd, sparse))
        self.accountant.record(sigma, sigma * z, sparse, tail=round_ * dp.q(z))
        return release


def decide(board: Board) -> str | None:
    last = board.last
    return last.posted[0][0] if last is not None and last.posted else None


def ranking(key_sets: Sequence[Sequence[str]], m: int) -> list[str]:
    counts = histogram(key_sets, m)
    return sorted(counts, key=lambda k: (-counts[k], k))


def plurality(key_sets: Sequence[Sequence[str]], m: int) -> str | None:
    ranked = ranking(key_sets, m)
    return ranked[0] if ranked else None


def vote_order(seed: int, item_id: str, n: int) -> list[int]:
    return [int(i) for i in rng_for("vote-order", seed, item_id).permutation(n)]


def first_to_max(key_sets: Sequence[Sequence[str]], order: Sequence[int]) -> str | None:
    keys = [key_sets[i][0] for i in order if key_sets[i]]
    best, top = None, 0
    for key in keys:
        if keys.count(key) > top:
            best, top = key, keys.count(key)
    return best


