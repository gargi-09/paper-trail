"""Live-traffic scores: computed from a run record, attached to the trace by ID."""

from __future__ import annotations

from datetime import datetime, timezone

from research_assistant.app_support.feedback import live_scores, rate, send

REAL = {"2501.00001", "2501.00002"}


def record(status="answered", shown=("2501.00001",), drafted=("2501.00001",), passed=True, errors=()):
    return {
        "status": status,
        "citations": list(shown),
        "retrieved": [{"id": "2501.00001"}, {"id": "2501.00002"}],
        "draft": {"claims": [{"text": "x", "citations": list(drafted)}]},
        "verification": {"passed": passed, "errors": list(errors)},
    }


def scores(rec):
    return {s["key"]: s["score"] for s in live_scores(rec, REAL.__contains__)}


def test_verified_answer_scores_clean():
    assert scores(record()) == {"answered": 1, "citation_validity": 1, "hallucinated_citations": 0,
                                "attempted_bad_citations": 0, "verify_passed": 1}


def test_caught_bad_citation_counts_as_attempted_not_shown():
    rec = record(status="fallback", shown=(), drafted=("2599.99999",), passed=False,
                 errors=("nonexistent_id: 2599.99999 is not in the dataset",))
    s = scores(rec)
    assert s["attempted_bad_citations"] == 1 and s["hallucinated_citations"] == 0
    assert s["verify_passed"] == 0 and s["answered"] == 0 and s["citation_validity"] == 1


def test_without_verify_a_bad_citation_reaches_the_user():
    rec = record(shown=("2599.99999",), drafted=("2599.99999",))
    rec["verification"] = None
    s = scores(rec)
    assert s["hallucinated_citations"] == 1 and s["citation_validity"] == 0
    assert "verify_passed" not in s  # verify didn't run, so it isn't scored


class FakeClient:
    def __init__(self):
        self.calls = []

    def create_feedback(self, **kw):
        self.calls.append(kw)


def test_send_attaches_every_score_to_the_root_run_with_its_destination():
    client, started = FakeClient(), datetime.now(timezone.utc)
    send("run-1", started, live_scores(record(), REAL.__contains__), client=client, destination={"session_id": "p-1"})
    assert len(client.calls) == 5
    assert all(c["run_id"] == c["trace_id"] == "run-1" and c["session_id"] == "p-1" for c in client.calls)


def test_rating_is_user_feedback():
    client = FakeClient()
    rate("run-1", datetime.now(timezone.utc), thumbs_up=False, client=client, destination={"session_id": "p-1"})
    assert client.calls[0]["key"] == "user_rating" and client.calls[0]["score"] == 0
