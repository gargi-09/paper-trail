"""Tests for the code evaluators and the judge's skip logic (no network)."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from evals.evaluators import JudgeScores, make_code_evaluators, make_judge_evaluator
from research_assistant.corpus import Corpus, PaperRecord


def paper(pid):
    return PaperRecord(pid, f"T{pid}", f"A{pid}", (), ("cs.CL",), "2025-01-01",
                       f"https://arxiv.org/abs/{pid}", None, "v1", (), "")


CORPUS = Corpus([paper("2501.00001"), paper("2501.00002"), paper("2501.00003")])
EV = {f.__name__: f for f in make_code_evaluators(CORPUS)}
ANSWERABLE = {"should_abstain": False, "relevant_ids": ["2501.00001", "2501.00002"], "min_relevant_cited": 2}
ABSTAIN = {"should_abstain": True, "relevant_ids": [], "min_relevant_cited": 0}


def out(status="answered", citations=(), retrieved=("2501.00001", "2501.00002")):
    return {"status": status, "citations": list(citations), "retrieved_ids": list(retrieved), "final_answer": "x"}


def test_citation_validity_flags_unretrieved_and_fake():
    assert EV["citation_validity"](out(citations=["2501.00001"]))["score"] == 1
    assert EV["citation_validity"](out(citations=["2501.00003"]))["score"] == 0  # real, not retrieved
    r = EV["hallucinated_citations"](out(citations=["2501.00001", "2599.99999", "2501.00003"]))
    assert r["score"] == 2


def test_abstention_shows_no_bad_citations():
    assert EV["citation_validity"](out(status="fallback"))["score"] == 1


def test_correct_abstention_both_directions():
    ca = EV["correct_abstention"]
    assert ca(out(status="fallback"), ABSTAIN)["score"] == 1
    assert ca(out(status="abstained_by_model"), ABSTAIN)["score"] == 1
    assert ca(out(status="answered"), ABSTAIN)["score"] == 0  # answered a fake-paper question
    assert ca(out(status="fallback"), ANSWERABLE)["score"] == 0  # over-abstained
    assert ca(out(status="answered"), ANSWERABLE)["score"] == 1


def test_cites_expected_papers_needs_both_for_multi():
    cep = EV["cites_expected_papers"]
    assert cep(out(citations=["2501.00001"]), ANSWERABLE)["score"] == 0
    assert cep(out(citations=["2501.00001", "2501.00002"]), ANSWERABLE)["score"] == 1
    assert cep(out(status="fallback"), ABSTAIN)["score"] is None


def test_attempted_vs_shown_measures_what_verify_caught():
    # Draft cited an outside paper; verify routed to fallback, so nothing was shown.
    o = out(status="fallback", citations=[])
    o["draft_citations"] = ["2501.00001", "2310.11511"]
    assert EV["attempted_bad_citations"](o)["score"] == 1
    assert EV["hallucinated_citations"](o)["score"] == 0


def test_bait_abstention_is_not_scored():
    bait = {"should_abstain": None, "relevant_ids": [], "min_relevant_cited": 0}
    assert EV["correct_abstention"](out(status="answered"), bait)["score"] is None
    assert EV["cites_expected_papers"](out(status="answered"), bait)["score"] is None


def test_judge_skips_abstentions_and_scores_answers():
    calls = []

    def fake(msgs):
        calls.append(msgs)
        return JudgeScores(faithfulness_reasoning="ok", faithfulness=1.0, helpfulness_reasoning="ok", helpfulness=0.75)

    judge = make_judge_evaluator(CORPUS, RunnableLambda(fake))
    assert judge({"question": "q"}, out(status="fallback")) == {"results": []}
    assert calls == []  # no model call for an abstention
    r = judge({"question": "q"}, out(citations=["2501.00001", "2599.99999"]))
    assert {x["key"]: x["score"] for x in r["results"]} == {"faithfulness": 1.0, "helpfulness": 0.75}
    assert "(NOT FOUND)" in calls[0][1][1]  # fake ID is shown to the judge as missing
