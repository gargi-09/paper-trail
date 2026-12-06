"""Run the graph and record every step: a self-contained "trace glimpse".

``graph.stream(..., stream_mode="updates")`` yields one ``{node: update}`` dict
each time a node finishes: exactly what that node wrote into the state. We keep
those updates (plus timing) in a plain JSON-able RunRecord, so the UI can show
the path through the graph, the retrieved papers, the draft claims and every
verify check, without needing access to LangSmith.

The same RunRecord format is used for live answers, cached answers, and the
precomputed example runs shipped with the app.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable

from research_assistant.graph.resources import RunContext

# Verify error codes -> the check they belong to (see graph/nodes/verify.py).
VERIFY_CHECKS: list[tuple[str, str, set[str]]] = [
    ("has_claims", "The answer makes at least one claim and cites a paper", {"no_claims", "no_citations"}),
    ("every_claim_cited", "Every claim cites at least one paper", {"uncited_claim"}),
    ("cited_were_retrieved", "Every cited paper was among the retrieved papers", {"not_retrieved"}),
    ("cited_exist", "Every cited arXiv ID exists in the dataset", {"nonexistent_id"}),
]


def verify_checklist(errors: list[str] | None) -> list[dict] | None:
    """Turn verify's error list into a 4-row pass/fail checklist (None if verify didn't run)."""
    if errors is None:
        return None
    codes = {e.split(":", 1)[0] for e in errors}
    return [
        {"key": key, "label": label, "passed": not (codes & fail_codes),
         "errors": [e for e in errors if e.split(":", 1)[0] in fail_codes]}
        for key, label, fail_codes in VERIFY_CHECKS
    ]


def _slim(update: Any) -> Any:
    """Keep step updates small but complete enough to explain the run."""
    if not isinstance(update, dict):
        return update
    out = dict(update)
    if "retrieved" in out:
        out["retrieved"] = [
            {k: d[k] for k in ("id", "title", "url", "date", "score", "ranks", "abstract")} for d in out["retrieved"]
        ]
    return out


def run_with_steps(
    graph,
    question: str,
    context: RunContext,
    verify: bool,
    config: dict | None = None,
    on_step: Callable[[str, dict, float], None] | None = None,
) -> dict:
    """Stream the graph, collect per-node updates, and return a RunRecord dict."""
    steps: list[dict] = []
    state: dict[str, Any] = {"question": question}
    t_start = last = time.perf_counter()
    for chunk in graph.stream({"question": question}, config=config, context=context, stream_mode="updates"):
        for node, update in chunk.items():
            now = time.perf_counter()
            ms = round((now - last) * 1000)
            last = now
            update = update or {}
            state.update(update)
            steps.append({"node": node, "ms": ms, "update": _slim(update)})
            if on_step:
                on_step(node, update, ms)

    verification = state.get("verification")
    return {
        "question": question,
        "settings": {"retrieval_mode": context.retrieval_mode, "verify": verify, "prompt": context.prompt},
        "status": state.get("status"),
        "final_answer": state.get("final_answer", ""),
        "citations": state.get("citations", []),
        "queries": state.get("queries", []),
        "retrieved": _slim({"retrieved": state.get("retrieved", [])})["retrieved"],
        "draft": state.get("draft"),
        "verification": verification,
        "checklist": verify_checklist(verification["errors"] if verification else None),
        "path": [s["node"] for s in steps],
        "steps": steps,
        "total_ms": round((time.perf_counter() - t_start) * 1000),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
