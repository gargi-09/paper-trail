"""Keyword retrieval with BM25.

Why keep keyword search next to embeddings? Exact terms matter in research
questions: model names ("Self-RAG"), acronyms, dataset names, and arXiv IDs.
Embeddings blur those; BM25 nails them. We wrap ``rank_bm25`` directly (the
LangChain community BM25 wrapper is in an unmaintained package) and keep the
tokenizer simple and visible.
"""

from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from research_assistant.corpus import PaperRecord

# Small stopword list: enough to stop "the/of/and" dominating short queries.
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have in is it its of on or that the
    this to was were what which with we our how do does can about paper papers""".split()
)
# Keep hyphenated / dotted tokens together ("self-rag", "gpt-4o", "2405.01234").
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    out: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        out.append(tok)
        # Also index the parts of a hyphenated token so "retrieval-augmented"
        # matches a query for "retrieval augmented" and vice versa.
        if "-" in tok:
            out.extend(p for p in tok.split("-") if p and p not in _STOPWORDS)
    return out


class BM25Index:
    def __init__(self, papers: Sequence[PaperRecord]):
        self.ids = [p.id for p in papers]
        self._bm25 = BM25Okapi([tokenize(p.search_text) for p in papers])

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return up to k (paper_id, score) pairs, best first; zero scores dropped."""
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]
