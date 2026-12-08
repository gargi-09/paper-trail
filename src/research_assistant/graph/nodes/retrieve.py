"""retrieve: hybrid search for every planned query; store the results in state.

Why: the retrieved set is the *evidence boundary*. Whatever lands in
``state["retrieved"]`` is the only material the synthesizer sees and the only
IDs the verifier will accept as citations.

Also: if the question mentions an arXiv ID that is really in the corpus, that
paper is pinned to the top (abstracts don't contain their own IDs, so search
alone can't find it). A fake ID matches nothing, so it never gets in.
"""

from __future__ import annotations

import re
from typing import Callable

from langgraph.runtime import Runtime

from research_assistant.graph.resources import Resources, RunContext
from research_assistant.graph.state import ResearchState, RetrievedDoc

# New-style arXiv IDs: YYMM.NNNNN (optionally with a version suffix).
ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")


def search_docs(res: Resources, queries: list[str], id_text: str, k: int, mode: str) -> list[RetrievedDoc]:
    """Hybrid search for ``queries``; arXiv IDs in ``id_text`` that exist are pinned first.

    Shared by the LangGraph retrieve node and the Deep Agents search tool, so both
    engines see exactly the same papers for the same query.
    """
    hits = res.retriever.search(queries, k=k, mode=mode)
    mentioned = [m for m in ARXIV_ID_RE.findall(id_text) if res.corpus.exists(m)]
    ordered: list[tuple[str, float, dict[str, int]]] = [(m, 1.0, {"id_lookup": 1}) for m in mentioned]
    ordered += [(h.id, h.score, h.ranks) for h in hits if h.id not in mentioned]

    docs: list[RetrievedDoc] = []
    for pid, score, ranks in ordered[:k]:
        p = res.corpus.get(pid)
        docs.append(
            RetrievedDoc(
                id=p.id, title=p.title, abstract=p.abstract, url=p.url,
                date=p.date, score=round(score, 5), ranks=ranks,
            )
        )
    return docs


def make_retrieve_node(res: Resources) -> Callable[..., dict]:
    def retrieve(state: ResearchState, runtime: Runtime[RunContext]) -> dict:
        ctx = runtime.context or RunContext()
        queries = state.get("queries") or [state["question"]]
        return {"retrieved": search_docs(res, queries, state["question"], ctx.top_k, ctx.retrieval_mode)}

    return retrieve
