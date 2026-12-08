"""Scores on live traffic: attach feedback to each live question's LangSmith trace.

Offline experiments only cover the questions in our datasets. Live questions are
new every time, so we score them as they happen, in two ways:

- Code checks (``live_scores``): the same deterministic checks the eval suite
  uses, computed from the run record, attached to the trace as feedback. Free,
  instant, no extra model calls. In LangSmith they become filterable columns and
  dashboard charts ("show me live answers where verify failed").
- User ratings (``rate``): the thumbs up/down a visitor gives an answer.

Feedback attaches to the root run by ID. The app chooses that ID up front
(``config["run_id"]``), so it never has to search for the trace afterwards.
"""

from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable

SOURCE = {"source": "paper-trail-app"}


def live_scores(rec: dict, exists: Callable[[str], bool]) -> list[dict]:
    """Code checks on one finished run record: a list of {key, score, comment}."""
    retrieved = {d["id"] for d in rec.get("retrieved") or []}

    def bad(ids):
        return [c for c in ids if c not in retrieved or not exists(c)]

    shown = rec.get("citations") or []
    drafted = [c for cl in (rec.get("draft") or {}).get("claims", []) for c in cl.get("citations", [])]
    bad_shown, bad_drafted = bad(shown), bad(drafted)
    scores = [
        {"key": "answered", "score": int(rec.get("status") == "answered"), "comment": f"status={rec.get('status')}"},
        {"key": "citation_validity", "score": int(not bad_shown),
         "comment": f"bad shown: {bad_shown}" if bad_shown else f"{len(shown)} citations, all retrieved and real"},
        {"key": "hallucinated_citations", "score": len(bad_shown), "comment": str(bad_shown)},
        {"key": "attempted_bad_citations", "score": len(bad_drafted), "comment": str(bad_drafted)},
    ]
    if rec.get("verification") is not None:
        errors = rec["verification"]["errors"]
        scores.append({"key": "verify_passed", "score": int(rec["verification"]["passed"]),
                       "comment": "; ".join(errors) if errors else "all 4 checks passed"})
    return scores


def tracing_on() -> bool:
    from langsmith.utils import tracing_is_enabled

    return bool(tracing_is_enabled() and os.getenv("LANGSMITH_API_KEY"))


@lru_cache(maxsize=1)
def _client():
    from langsmith import Client

    return Client()


@lru_cache(maxsize=1)
def _destination() -> tuple[tuple[str, Any], ...]:
    """Where live runs are traced: an agent address, or a project (by ID).

    Run feedback must name it, or LangSmith has to search for the run (deprecated).
    """
    from langsmith.address import resolve_destination

    project, address = resolve_destination()
    if address is not None:
        return (("address", address),)
    return (("session_id", _client().read_project(project_name=project).id),)


def send(run_id: str, started: datetime, scores: list[dict], client=None, destination: dict | None = None) -> None:
    """Attach each score to the root run ``run_id``. Batched in the background by the SDK."""
    client = client or _client()
    dest = destination if destination is not None else dict(_destination())
    for s in scores:
        client.create_feedback(run_id=run_id, trace_id=run_id, start_time=started, key=s["key"],
                               score=s["score"], comment=s.get("comment"), source_info=SOURCE, **dest)


def rate(run_id: str, started: datetime, thumbs_up: bool, client=None, destination: dict | None = None) -> None:
    """A visitor's thumbs up (1) or down (0) on an answer."""
    send(run_id, started, [{"key": "user_rating", "score": int(thumbs_up), "comment": "thumbs up" if thumbs_up else "thumbs down"}],
         client=client, destination=destination)
