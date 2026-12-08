"""The graph's typed state: the single object every node reads from and writes to.

Each node returns a *partial* dict; LangGraph merges it into the state (plain
overwrite per key, since we need no reducers for a linear flow). Reading this
file top to bottom tells you what the agent knows at each stage:

    question            -> set by the caller
    queries             -> plan
    retrieved           -> retrieve (the ONLY papers the answer may cite)
    draft, final_answer -> synthesize
    verification        -> verify
    status, final_answer-> fallback (overwrites the draft answer)
"""

from __future__ import annotations

from typing import Literal, TypedDict

# answered            : verified (or unverified, in the no-verify variant) answer
# fallback            : verify failed -> "I couldn't find this in the papers"
# abstained_by_model  : no-verify variant only; the model itself returned no claims
Status = Literal["answered", "fallback", "abstained_by_model"]


class RetrievedDoc(TypedDict):
    id: str
    title: str
    abstract: str
    url: str
    date: str
    score: float
    ranks: dict[str, int]  # rank in each retriever/query list (for debugging in traces)


class VerificationResult(TypedDict):
    passed: bool
    errors: list[str]
    cited_ids: list[str]


class QuestionInput(TypedDict):
    """What a caller provides (the graphs' input schema; Studio shows just this field)."""

    question: str


class ResearchState(TypedDict, total=False):
    question: str
    queries: list[str]
    retrieved: list[RetrievedDoc]
    draft: dict  # Answer.model_dump()
    final_answer: str
    citations: list[str]
    verification: VerificationResult
    status: Status
    agent: dict  # Deep Agents engine only: model calls and tool calls of the loop
