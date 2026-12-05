"""fallback: the honest answer when verification fails.

Why: abstaining is a feature, not an error. Instead of an unverifiable answer,
the user gets a clear "not found" plus the closest papers we did find, with
links, so they can keep digging themselves. No LLM call: it can't fail or
hallucinate.
"""

from __future__ import annotations

from typing import Callable

from research_assistant.graph.resources import Resources
from research_assistant.graph.state import ResearchState

NOT_FOUND = "I couldn't find this in the papers."
N_CLOSEST = 3


def make_fallback_node(res: Resources) -> Callable[[ResearchState], dict]:
    def fallback(state: ResearchState) -> dict:
        docs = (state.get("retrieved") or [])[:N_CLOSEST]
        lines = [NOT_FOUND]
        reason = (state.get("draft") or {}).get("not_found_reason")
        if reason:
            lines.append(f"({reason})")
        if docs:
            lines.append("\nClosest papers I found:")
            lines += [f"- [{d['id']}]({d['url']}) {d['title']}" for d in docs]
        return {"final_answer": "\n".join(lines), "citations": [], "status": "fallback"}

    return fallback
