"""Hybrid retrieval: run keyword + dense search for each query, fuse with RRF.

Reciprocal Rank Fusion (RRF): every ranked list votes for each document with
1 / (k + rank). Documents ranked well by several lists (or several queries)
rise to the top. It uses ranks, not raw scores, so we never have to calibrate
BM25 scores (unbounded) against cosine similarities (-1..1). k=60 is the value
from the original RRF paper (Cormack et al., 2009) and the LangChain docs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from research_assistant.retrieval.bm25 import BM25Index
from research_assistant.retrieval.embeddings import DenseIndex

RRF_K = 60


class RetrievalMode(str, Enum):
    KEYWORD = "keyword"  # BM25 only (experiment baseline)
    DENSE = "dense"  # embeddings only
    HYBRID = "hybrid"  # both, fused with RRF


@dataclass
class RetrievedPaper:
    """A fused result, with per-list ranks kept for debugging and traces."""

    id: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # e.g. {"bm25:q0": 1, "dense:q1": 4}


def reciprocal_rank_fusion(
    ranked_lists: dict[str, Sequence[str]], k: int = RRF_K
) -> list[RetrievedPaper]:
    """Fuse named ranked lists of IDs (best first) into one ranking."""
    fused: dict[str, RetrievedPaper] = {}
    for list_name, ids in ranked_lists.items():
        for rank, doc_id in enumerate(ids, start=1):
            item = fused.setdefault(doc_id, RetrievedPaper(id=doc_id, score=0.0))
            item.score += 1.0 / (k + rank)
            item.ranks[list_name] = rank
    # Tie-break on ID so results are deterministic.
    return sorted(fused.values(), key=lambda r: (-r.score, r.id))


class HybridRetriever:
    def __init__(self, bm25: BM25Index, dense: DenseIndex | None = None):
        self.bm25 = bm25
        self.dense = dense

    def search(
        self,
        queries: Sequence[str],
        k: int = 8,
        mode: RetrievalMode | str = RetrievalMode.HYBRID,
        per_list_k: int = 20,
    ) -> list[RetrievedPaper]:
        """Search every query with the chosen retriever(s); return the top-k fused papers."""
        mode = RetrievalMode(mode)
        if mode != RetrievalMode.KEYWORD and self.dense is None:
            raise ValueError(f"mode={mode.value} needs a DenseIndex")
        lists: dict[str, list[str]] = {}
        for qi, q in enumerate(queries):
            if mode in (RetrievalMode.KEYWORD, RetrievalMode.HYBRID):
                lists[f"bm25:q{qi}"] = [pid for pid, _ in self.bm25.search(q, per_list_k)]
            if mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
                lists[f"dense:q{qi}"] = [pid for pid, _ in self.dense.search(q, per_list_k)]
        return reciprocal_rank_fusion(lists)[:k]
