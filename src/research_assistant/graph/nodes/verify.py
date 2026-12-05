"""verify: deterministic citation checks. No LLM, no randomness, no network.

Why: an LLM asked to check its own citations can make the same mistake twice.
Set membership can't. These rules are cheap, explainable, and unit-tested:

  1. The answer makes at least one claim and cites at least one paper.
  2. Every claim cites at least one paper.
  3. Every cited ID was in the retrieved set (the model saw that abstract).
  4. Every cited ID exists in the dataset (catches fabricated IDs outright).

Rule 3 implies rule 4 for our own retriever, but we keep both: they answer
different questions ("did the model stay inside its evidence?" vs "is this a
real paper?") and produce different error messages in traces.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

from research_assistant.graph.resources import Resources
from research_assistant.graph.state import ResearchState, VerificationResult

_PREFIX = re.compile(r"^(arxiv:|https?://arxiv\.org/abs/)", re.IGNORECASE)
_VERSION = re.compile(r"v\d+$")


def normalize_id(raw: str) -> str:
    """'arXiv:2405.01234v2 ' -> '2405.01234'. Formatting only; never guesses."""
    return _VERSION.sub("", _PREFIX.sub("", raw.strip()))


def verify_answer(
    claims: Iterable[dict],
    retrieved_ids: set[str],
    exists: Callable[[str], bool],
) -> VerificationResult:
    """Pure function: same inputs -> same result. ``claims`` are Claim dicts."""
    claims = list(claims)
    errors: list[str] = []
    cited: list[str] = []

    if not claims:
        errors.append("no_claims: the answer makes no claims")
    for i, claim in enumerate(claims):
        ids = [normalize_id(c) for c in claim.get("citations", [])]
        if not ids:
            errors.append(f"uncited_claim: claim {i} has no citation")
        cited.extend(ids)

    cited = list(dict.fromkeys(cited))
    if claims and not cited:
        errors.append("no_citations: no paper is cited")
    for cid in cited:
        if not exists(cid):
            errors.append(f"nonexistent_id: {cid} is not in the dataset")
        if cid not in retrieved_ids:
            errors.append(f"not_retrieved: {cid} was not among the retrieved papers")

    return VerificationResult(passed=not errors, errors=errors, cited_ids=cited)


def make_verify_node(res: Resources) -> Callable[[ResearchState], dict]:
    def verify(state: ResearchState) -> dict:
        retrieved_ids = {d["id"] for d in state.get("retrieved") or []}
        claims = (state.get("draft") or {}).get("claims", [])
        return {"verification": verify_answer(claims, retrieved_ids, res.corpus.exists)}

    return verify


def route_after_verify(state: ResearchState) -> str:
    """Conditional edge: pass -> END, fail -> fallback."""
    return "pass" if state["verification"]["passed"] else "fail"
