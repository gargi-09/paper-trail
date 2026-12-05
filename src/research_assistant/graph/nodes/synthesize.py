"""synthesize: answer from the retrieved abstracts only, as structured claims.

Why structured output: each claim carries its own list of arXiv IDs, so the
verifier can check citations with plain set logic. The human-readable answer is
then *rendered by code* from those claims: links are built from the corpus, so
the model can never produce a wrong or made-up URL.
"""

from __future__ import annotations

from typing import Callable

from research_assistant.graph.resources import Resources
from research_assistant.graph.nodes.verify import normalize_id
from research_assistant.graph.schemas import Answer
from research_assistant.graph.state import ResearchState, RetrievedDoc

SYNTH_SYSTEM = """You are a careful research assistant. Answer the user's question using ONLY the paper abstracts provided below.

Rules:
- Every claim must cite at least one arXiv ID from the provided list, written exactly as shown (e.g. 2405.01234).
- Only cite a paper if its abstract actually supports the claim. Never cite an ID that is not in the list.
- Abstracts describe each paper's problem, approach, and main result. If the question needs details that abstracts do not contain (exact numbers not stated, hyperparameters, tables, code, implementation details), or the papers are not about the question, return an EMPTY claims list and explain in not_found_reason.
- If the user mentions a paper or arXiv ID that is not in the list, do not describe it; say it was not found.
- Be concise: 1-6 claims."""


def format_papers(docs: list[RetrievedDoc]) -> str:
    return "\n\n".join(f"[{d['id']}] {d['title']} ({d['date']})\n{d['abstract']}" for d in docs)


def render_answer(answer: Answer, urls: dict[str, str]) -> str:
    """Claims -> markdown with links. Unknown IDs are shown without a link."""
    lines = []
    for c in answer.claims:
        refs = ", ".join(f"[{cid}]({urls[cid]})" if cid in urls else cid for cid in c.citations)
        lines.append(f"- {c.text} ({refs})")
    return "\n".join(lines)


def make_synthesize_node(res: Resources) -> Callable[[ResearchState], dict]:
    def synthesize(state: ResearchState) -> dict:
        docs = state.get("retrieved") or []
        answer: Answer = res.synthesizer.invoke(
            [
                ("system", SYNTH_SYSTEM),
                ("human", f"Papers:\n\n{format_papers(docs) or '(none)'}\n\nQuestion: {state['question']}"),
            ]
        )
        # Tidy ID formatting ("arXiv:2405.01234v2" -> "2405.01234") before anything uses it.
        for c in answer.claims:
            c.citations = [normalize_id(cid) for cid in c.citations]
        urls = {d["id"]: d["url"] for d in docs}
        cited = list(dict.fromkeys(cid for c in answer.claims for cid in c.citations))
        if answer.claims:
            final, status = render_answer(answer, urls), "answered"
        else:
            # Only reachable as the final output in the no-verify variant.
            final = f"I couldn't find this in the papers. {answer.not_found_reason or ''}".strip()
            status = "abstained_by_model"
        return {"draft": answer.model_dump(), "final_answer": final, "citations": cited, "status": status}

    return synthesize
