"""The paper corpus: load ``data/papers.jsonl`` and answer "does this ID exist?".

The verify node depends on ``Corpus.exists`` to catch fabricated arXiv IDs, so
the corpus is the single source of truth for which papers are real.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CORPUS_PATH = Path("data/papers.jsonl")


@dataclass(frozen=True)
class PaperRecord:
    """Read-only view of one paper (mirrors prep.Paper)."""

    id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    categories: tuple[str, ...]
    date: str
    url: str
    license: str | None
    latest_version: str
    topics: tuple[str, ...]
    primary_topic: str

    @property
    def search_text(self) -> str:
        """What both retrievers index: title + abstract."""
        return f"{self.title}. {self.abstract}"


class Corpus:
    """In-memory corpus (a few thousand abstracts is only a few MB)."""

    def __init__(self, papers: list[PaperRecord]):
        self.papers = papers
        self.by_id: dict[str, PaperRecord] = {p.id: p for p in papers}

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CORPUS_PATH) -> "Corpus":
        papers = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                papers.append(
                    PaperRecord(
                        id=d["id"],
                        title=d["title"],
                        abstract=d["abstract"],
                        authors=tuple(d["authors"]),
                        categories=tuple(d["categories"]),
                        date=d["date"],
                        url=d["url"],
                        license=d.get("license"),
                        latest_version=d.get("latest_version", "v1"),
                        topics=tuple(d.get("topics", [])),
                        primary_topic=d.get("primary_topic", ""),
                    )
                )
        return cls(papers)

    def __len__(self) -> int:
        return len(self.papers)

    def exists(self, paper_id: str) -> bool:
        return paper_id in self.by_id

    def get(self, paper_id: str) -> PaperRecord | None:
        return self.by_id.get(paper_id)
