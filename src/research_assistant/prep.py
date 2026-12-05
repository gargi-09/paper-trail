"""Data preparation: turn the multi-GB arXiv metadata snapshot into a small,
clean corpus of cs.CL papers about RAG, hallucination, and LLM agents.

Everything here is a pure function over one record (or one line) so it can be
unit-tested without the real file. ``scripts/prep_data.py`` wires these
functions into a streaming pipeline.

Design choices (explain-in-an-interview version):
- We stream line by line and do a cheap substring check (``"cs.CL" in line``)
  before parsing JSON, so ~3.3M lines are scanned in a few minutes with
  constant memory.
- The paper date is the *first version's* submission date (``versions[0]``),
  falling back to ``update_date``. ``update_date`` changes whenever a paper is
  revised, so it would let old papers masquerade as new ones.
- Topics are assigned with transparent keyword rules (not an LLM), so the
  corpus is reproducible and anyone can audit why a paper was included.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from email.utils import parsedate_to_datetime
from typing import Any, Iterable, Iterator

ARXIV_ABS_URL = "https://arxiv.org/abs/{id}"

# ---------------------------------------------------------------------------
# Topic rules
# ---------------------------------------------------------------------------
# Each topic is a list of regexes matched case-insensitively against the title
# and abstract. Patterns are deliberately specific: a bare "agent" would pull in
# reinforcement-learning papers, so we require LLM-agent phrasing.
TOPIC_PATTERNS: dict[str, list[str]] = {
    "rag": [
        r"retrieval[- ]augmented",
        r"\brag\b",
        r"retrieval[- ]enhanced generation",
        r"\bgraph ?rag\b",
    ],
    "hallucination": [
        r"hallucinat\w*",
        r"confabulat\w*",
        r"\bunfaithful\w*",
    ],
    "agents": [
        r"\bagentic\b",
        r"\b(llm|language[- ]model)[- ](based )?agents?\b",
        r"\bautonomous agents?\b",
        r"\bmulti[- ]agent\b",
        r"\btool[- ](use|using|calling|learning|augmented)\b",
        r"\bfunction[- ]calling\b",
        r"\bweb agents?\b",
    ],
}
_COMPILED = {t: [re.compile(p, re.IGNORECASE) for p in ps] for t, ps in TOPIC_PATTERNS.items()}

# A keyword in the title is strong evidence; a single passing mention in the
# abstract is weak. score = 3 * title_hits + abstract_hits, keep if >= MIN_SCORE.
TITLE_WEIGHT = 3
MIN_TOPIC_SCORE = 2


@dataclass
class Paper:
    """One cleaned paper as stored in ``data/papers.jsonl``."""

    id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    date: str  # ISO yyyy-mm-dd (first-version submission date)
    url: str
    license: str | None
    latest_version: str  # e.g. "v3" -- needed to build PDF paths in Phase 2
    topics: list[str] = field(default_factory=list)  # every matching topic
    primary_topic: str = ""  # topic with the highest score (used for caps)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Field cleaning
# ---------------------------------------------------------------------------
_WS = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Collapse the hard line-wraps and runs of whitespace arXiv stores."""
    return _WS.sub(" ", text or "").strip()


def parse_authors(record: dict[str, Any]) -> list[str]:
    """Prefer ``authors_parsed`` ([last, first, suffix, ...]) -> "First Last".

    Falls back to splitting the raw ``authors`` string on commas / " and ".
    """
    parsed = record.get("authors_parsed")
    if parsed:
        names = []
        for parts in parsed:
            last = parts[0] if len(parts) > 0 else ""
            first = parts[1] if len(parts) > 1 else ""
            suffix = parts[2] if len(parts) > 2 else ""
            names.append(clean_text(" ".join(p for p in (first, last, suffix) if p)))
        return [n for n in names if n]
    raw = clean_text(record.get("authors"))
    return [a.strip() for a in re.split(r",| and ", raw) if a.strip()]


def paper_date(record: dict[str, Any]) -> date | None:
    """First-version submission date; fall back to ``update_date``."""
    versions = record.get("versions") or []
    if versions:
        created = versions[0].get("created")
        if created:
            try:
                return parsedate_to_datetime(created).date()
            except (TypeError, ValueError):
                pass
    upd = record.get("update_date")
    if upd:
        try:
            return date.fromisoformat(upd)
        except ValueError:
            return None
    return None


def latest_version(record: dict[str, Any]) -> str:
    versions = record.get("versions") or []
    return versions[-1].get("version", "v1") if versions else "v1"


def has_category(record: dict[str, Any], category: str) -> bool:
    """``categories`` is a space-separated string, e.g. "cs.CL cs.AI"."""
    return category in (record.get("categories") or "").split()


# ---------------------------------------------------------------------------
# Topic scoring
# ---------------------------------------------------------------------------
def topic_scores(title: str, abstract: str) -> dict[str, int]:
    """Return {topic: score} for every topic scoring >= MIN_TOPIC_SCORE."""
    scores: dict[str, int] = {}
    for topic, patterns in _COMPILED.items():
        t_hits = sum(len(p.findall(title)) for p in patterns)
        a_hits = sum(len(p.findall(abstract)) for p in patterns)
        score = TITLE_WEIGHT * t_hits + a_hits
        if score >= MIN_TOPIC_SCORE:
            scores[topic] = score
    return scores


def primary_topic(scores: dict[str, int]) -> str:
    """Highest score wins; ties broken by the fixed topic order for reproducibility."""
    order = list(TOPIC_PATTERNS)
    return max(scores, key=lambda t: (scores[t], -order.index(t)))


# ---------------------------------------------------------------------------
# Record -> Paper
# ---------------------------------------------------------------------------
def record_to_paper(
    record: dict[str, Any],
    category: str = "cs.CL",
    start_year: int = 2024,
    end_year: int = 2026,
) -> Paper | None:
    """Apply every filter; return a cleaned Paper or None if it doesn't qualify."""
    if not has_category(record, category):
        return None
    d = paper_date(record)
    if d is None or not (start_year <= d.year <= end_year):
        return None
    title = clean_text(record.get("title"))
    abstract = clean_text(record.get("abstract"))
    if not title or not abstract:
        return None
    scores = topic_scores(title, abstract)
    if not scores:
        return None
    pid = record["id"]
    return Paper(
        id=pid,
        title=title,
        abstract=abstract,
        authors=parse_authors(record),
        categories=(record.get("categories") or "").split(),
        date=d.isoformat(),
        url=ARXIV_ABS_URL.format(id=pid),
        license=record.get("license"),
        latest_version=latest_version(record),
        topics=sorted(scores, key=list(TOPIC_PATTERNS).index),
        primary_topic=primary_topic(scores),
    )


def iter_candidates(
    lines: Iterable[str],
    category: str = "cs.CL",
    start_year: int = 2024,
    end_year: int = 2026,
) -> Iterator[Paper]:
    """Stream raw JSON lines and yield qualifying papers.

    The substring pre-check skips ~97% of lines without paying for json.loads.
    """
    for line in lines:
        if category not in line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # tolerate a truncated/corrupt line rather than crash
        paper = record_to_paper(record, category, start_year, end_year)
        if paper is not None:
            yield paper


def sample_per_topic(papers: list[Paper], per_topic: int, seed: int = 42) -> list[Paper]:
    """Seeded random sample of up to ``per_topic`` papers per primary topic.

    Sorting before shuffling makes the result independent of input order, so the
    same snapshot + seed always yields the same corpus.
    """
    rng = random.Random(seed)
    by_topic: dict[str, list[Paper]] = {t: [] for t in TOPIC_PATTERNS}
    for p in sorted(papers, key=lambda p: p.id):
        by_topic[p.primary_topic].append(p)
    chosen: list[Paper] = []
    for topic in TOPIC_PATTERNS:
        pool = by_topic[topic]
        rng.shuffle(pool)
        chosen.extend(pool[:per_topic])
    return sorted(chosen, key=lambda p: p.id)
