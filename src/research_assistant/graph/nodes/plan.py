"""plan: rewrite the user's question into 1-3 focused search queries.

Why: users ask conversational questions ("what's new with agents and tools?");
search works better with dense technical phrasing, and a comparison question
needs one query per side. We always keep the original question as a query too,
so a bad rewrite can't make retrieval worse than no rewrite.
"""

from __future__ import annotations

from typing import Callable

from research_assistant.graph.resources import Resources
from research_assistant.graph.schemas import SearchPlan
from research_assistant.graph.state import ResearchState

PLAN_SYSTEM = (
    "You turn a user's question about NLP research into search queries for a search engine over "
    "arXiv paper abstracts (cs.CL, 2024-2026). Return 1-3 short queries using precise technical "
    "terms. If the question compares or combines two topics or papers, write one query for each. "
    "Keep any paper titles, method names, or arXiv IDs from the question verbatim."
)


def make_plan_node(res: Resources) -> Callable[[ResearchState], dict]:
    def plan(state: ResearchState) -> dict:
        question = state["question"]
        result: SearchPlan = res.planner.invoke(
            [("system", PLAN_SYSTEM), ("human", question)]
        )
        # Original question first, then rewrites; de-duplicate, keep order.
        queries = list(dict.fromkeys([question, *(q.strip() for q in result.queries if q.strip())]))
        return {"queries": queries}

    return plan
