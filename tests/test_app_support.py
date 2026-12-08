"""Tests for the demo app's helpers: run recording, usage limits, graph drawing."""

from __future__ import annotations

from research_assistant.app_support.graph_viz import graph_to_dot
from research_assistant.app_support.guard import AnswerCache, DailyLimit
from research_assistant.app_support.recorder import run_with_steps, verify_checklist
from research_assistant.graph import RunContext, build_graph
from tests.test_graph import FAKE_ID, GOOD, make_resources

KW = RunContext(retrieval_mode="keyword", top_k=3)


def test_recorder_captures_path_and_final_state():
    rec = run_with_steps(build_graph(make_resources(GOOD)), "Does debate reduce hallucination?", KW, verify=True)
    assert rec["path"] == ["plan", "retrieve", "synthesize", "verify"]
    assert rec["status"] == "answered"
    assert all(c["passed"] for c in rec["checklist"])
    assert rec["steps"][1]["update"]["retrieved"][0]["id"] == "2501.00001"


def test_recorder_shows_failed_check_and_fallback_path():
    rec = run_with_steps(build_graph(make_resources(FAKE_ID)), "Does debate reduce hallucination?", KW, verify=True)
    assert rec["path"][-2:] == ["verify", "fallback"]
    failed = {c["key"] for c in rec["checklist"] if not c["passed"]}
    assert failed == {"cited_were_retrieved", "cited_exist"}


def test_checklist_is_none_without_verify():
    rec = run_with_steps(build_graph(make_resources(GOOD), verify=False), "q", KW, verify=False)
    assert rec["checklist"] is None and rec["settings"]["verify"] is False
    assert verify_checklist([]) and all(c["passed"] for c in verify_checklist([]))


def test_daily_limit_fails_closed_and_persists(tmp_path):
    path = tmp_path / "daily.json"
    lim = DailyLimit(2, path)
    assert lim.try_reserve() and lim.try_reserve()
    assert not lim.try_reserve()  # cap reached
    assert DailyLimit(2, path).remaining() == 0  # survives a restart


def test_answer_cache_key_normalizes_question_but_not_settings(tmp_path):
    k1 = AnswerCache.key("  What is RAG? ", "hybrid", True, "strict")
    assert k1 == AnswerCache.key("what is   rag?", "hybrid", True, "strict")
    assert k1 != AnswerCache.key("what is rag?", "hybrid", False, "strict")
    # the engine is part of the key, but the default (pipeline) key is unchanged so old cache entries still hit
    assert k1 == AnswerCache.key("what is rag?", "hybrid", True, "strict", "pipeline")
    assert k1 != AnswerCache.key("what is rag?", "hybrid", True, "strict", "agent")
    cache = AnswerCache(tmp_path)
    cache.put(k1, {"final_answer": "x"})
    assert cache.get(k1) == {"final_answer": "x"}


def test_graph_dot_highlights_taken_path():
    dot = graph_to_dot(build_graph(make_resources(GOOD)), ["plan", "retrieve", "synthesize", "verify"])
    assert '"verify" -> "fallback"' in dot and 'style="dashed"' in dot
    assert '"synthesize" -> "verify" [color="#257de0"' in dot


def test_daily_limit_release_gives_back_a_failed_question(tmp_path):
    from research_assistant.app_support.guard import DailyLimit

    d = DailyLimit(2, tmp_path / "daily.json")
    assert d.try_reserve() and d.remaining() == 1
    d.release()  # the provider was busy: the question didn't count
    assert d.remaining() == 2
    d.release()  # never goes below zero
    assert d.remaining() == 2
