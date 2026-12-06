"""Graph wiring and fallback routing, with fake LLMs (no network, no keys).

The planner/synthesizer are RunnableLambdas returning fixed structured outputs,
which is exactly the interface the real ``with_structured_output`` models have.
"""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda

from research_assistant.budget import BudgetedRateLimiter, BudgetExceeded, CallBudget
from research_assistant.corpus import Corpus, PaperRecord
from research_assistant.graph import Resources, RunContext, build_graph
from research_assistant.graph.nodes.fallback import NOT_FOUND
from research_assistant.graph.schemas import Answer, Claim, SearchPlan
from research_assistant.retrieval import BM25Index, HybridRetriever


def paper(pid, title, abstract):
    return PaperRecord(pid, title, abstract, (), ("cs.CL",), "2025-01-01",
                       f"https://arxiv.org/abs/{pid}", None, "v1", (), "")


PAPERS = [
    paper("2501.00001", "Debate reduces hallucination", "Multi-agent debate lowers hallucination rates."),
    paper("2501.00002", "Corrective retrieval augmented generation", "A retrieval evaluator triggers web search."),
    paper("2501.00003", "Tool-calling agents", "Agents that call APIs."),
]
KW = RunContext(retrieval_mode="keyword", top_k=3)


def make_resources(answer: Answer) -> Resources:
    corpus = Corpus(PAPERS)
    return Resources(
        corpus=corpus,
        retriever=HybridRetriever(BM25Index(corpus.papers)),
        planner=RunnableLambda(lambda _: SearchPlan(queries=["debate hallucination"])),
        synthesizer=RunnableLambda(lambda _: answer.model_copy(deep=True)),
        planner_model="fake", synth_model="fake",
    )


def ask(answer: Answer, question="Does debate reduce hallucination?", verify=True):
    graph = build_graph(make_resources(answer), verify=verify)
    return graph.invoke({"question": question}, context=KW)


GOOD = Answer(claims=[Claim(text="Debate lowers hallucination.", citations=["2501.00001"])])
FAKE_ID = Answer(claims=[Claim(text="Made up.", citations=["2599.12345"])])
EMPTY = Answer(claims=[], not_found_reason="Abstracts give no learning rate.")


def test_graph_structure():
    nodes = set(build_graph(make_resources(GOOD)).get_graph().nodes)
    assert {"plan", "retrieve", "synthesize", "verify", "fallback"} <= nodes
    nodes_nv = set(build_graph(make_resources(GOOD), verify=False).get_graph().nodes)
    assert "verify" not in nodes_nv and "fallback" not in nodes_nv


def test_valid_answer_passes_through():
    out = ask(GOOD)
    assert out["status"] == "answered"
    assert out["verification"]["passed"]
    assert "[2501.00001](https://arxiv.org/abs/2501.00001)" in out["final_answer"]
    assert out["queries"][0] == "Does debate reduce hallucination?"  # original kept first


def test_fabricated_citation_routes_to_fallback():
    out = ask(FAKE_ID)
    assert out["status"] == "fallback"
    assert out["final_answer"].startswith(NOT_FOUND)
    assert out["citations"] == []
    assert "2501.00001" in out["final_answer"]  # closest paper offered


def test_model_abstention_routes_to_fallback():
    out = ask(EMPTY, question="What learning rate did the debate paper use?")
    assert out["status"] == "fallback"
    assert "no learning rate" in out["final_answer"]


def test_without_verify_fabricated_citation_gets_through():
    # The control arm of the experiment: this is the failure verify prevents.
    out = ask(FAKE_ID, verify=False)
    assert out["status"] == "answered"
    assert "2599.12345" in out["citations"]


def test_without_verify_model_abstention_is_reported():
    out = ask(EMPTY, verify=False)
    assert out["status"] == "abstained_by_model"


def test_naive_prompt_uses_naive_synthesizer_and_verify_catches_outside_citation():
    # Simulates the stress test: the naive prompt lets the model cite Self-RAG
    # (real, but not retrieved/not in corpus). Verify must route it to fallback.
    seen = {}

    def naive(msgs):
        seen["system"] = msgs[0][1]
        return Answer(claims=[Claim(text="Self-RAG uses reflection tokens.", citations=["2310.11511"])])

    res = make_resources(GOOD)
    res.naive_synthesizer = RunnableLambda(naive)
    naive_ctx = RunContext(retrieval_mode="keyword", top_k=3, prompt="naive")

    out = build_graph(res).invoke({"question": "Explain Self-RAG"}, context=naive_ctx)
    assert "own knowledge" in seen["system"]  # naive prompt was used
    assert out["status"] == "fallback"
    assert any(e.startswith("not_retrieved: 2310.11511") for e in out["verification"]["errors"])

    out_nv = build_graph(res, verify=False).invoke({"question": "Explain Self-RAG"}, context=naive_ctx)
    assert out_nv["status"] == "answered" and out_nv["citations"] == ["2310.11511"]  # shown to user


def test_mentioned_real_id_is_pinned_and_fake_id_is_not():
    out = ask(GOOD, question="Summarize 2501.00003 and 2599.00000")
    ids = [d["id"] for d in out["retrieved"]]
    assert ids[0] == "2501.00003"
    assert "2599.00000" not in ids


def test_budget_fails_closed():
    budget = CallBudget(max_calls=2)
    budget.spend()
    budget.spend()
    with pytest.raises(BudgetExceeded):
        budget.spend()
    assert budget.used == 2 and budget.remaining == 0


def fake_model(budget, cache=None):
    from langchain_core.language_models import GenericFakeChatModel

    limiter = BudgetedRateLimiter(budget, requests_per_minute=6000)  # fast for tests
    return GenericFakeChatModel(messages=iter(["one", "two", "three"]), rate_limiter=limiter, cache=cache)


def test_budget_blocks_a_real_chat_model_call():
    budget = CallBudget(max_calls=1)
    model = fake_model(budget)
    assert model.invoke("hi").content == "one"
    with pytest.raises(BudgetExceeded):
        model.invoke("hi again")


def test_cache_hits_are_free(tmp_path):
    # The rate limiter (and so the budget) is only consulted on a cache miss.
    from evals.llm_cache import DiskLLMCache

    budget = CallBudget(max_calls=1)
    cache = DiskLLMCache(tmp_path)
    model = fake_model(budget, cache=cache)
    assert model.invoke("same prompt").content == "one"
    assert model.invoke("same prompt").content == "one"  # replayed, not "two"
    assert budget.used == 1 and cache.hits == 1
    # A fresh cache object over the same folder still hits (persists across runs).
    assert fake_model(CallBudget(0), cache=DiskLLMCache(tmp_path)).invoke("same prompt").content == "one"
