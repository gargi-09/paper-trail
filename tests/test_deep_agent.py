"""The Deep Agents engine, driven by a scripted fake chat model (no network, no keys).

The fake replays a fixed list of AIMessages (tool calls), and records which tools
it was offered, so the tests pin down the loop, the caps and the lean tool set.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_assistant.deep_agent import MAX_SEARCHES, build_agent_graph
from research_assistant.graph.nodes.fallback import NOT_FOUND
from tests.test_graph import GOOD, KW, make_resources


class ScriptedModel(BaseChatModel):
    script: list[AIMessage]
    offered: list[list[str]] = []
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: list, **kwargs: Any):
        self.offered.append(sorted(t.get("name") if isinstance(t, dict) else t.name for t in tools))
        return self.bind(**kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        msg = self.script[min(self.step, len(self.script) - 1)]
        self.step += 1
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy())])


def search(q: str, i: int = 0) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": "search_papers", "args": {"query": q}, "id": f"s{i}"}])


def answer(*ids: str) -> AIMessage:
    claims = [{"text": f"Claim citing {i}.", "citations": [i]} for i in ids]
    return AIMessage("", tool_calls=[{"name": "Answer", "args": {"claims": claims}, "id": "a"}])


def run(script: list[AIMessage], lean: bool = True, question="Does debate reduce hallucination?"):
    model = ScriptedModel(script=script, offered=[])
    graph = build_agent_graph(make_resources(GOOD), model=model, lean=lean)
    return graph.invoke({"question": question}, context=KW), model


def test_graph_structure():
    nodes = set(build_agent_graph(make_resources(GOOD), model=ScriptedModel(script=[answer()])).get_graph().nodes)
    assert {"agent", "verify", "fallback"} <= nodes
    assert "plan" not in nodes and "synthesize" not in nodes  # the model decides those steps now


def test_search_then_cited_answer_passes_verify():
    out, model = run([search("multi-agent debate hallucination"), answer("2501.00001")])
    assert out["status"] == "answered"
    assert out["verification"]["passed"]
    assert out["queries"] == ["multi-agent debate hallucination"]
    assert "2501.00001" in {d["id"] for d in out["retrieved"]}
    assert out["agent"] == {"model_calls": 2, "tool_calls": ["search_papers", "Answer"]}
    assert "[2501.00001](https://arxiv.org/abs/2501.00001)" in out["final_answer"]


def test_lean_agent_is_offered_only_search_and_answer():
    _, model = run([search("debate"), answer("2501.00001")])
    assert all(names == ["Answer", "search_papers"] for names in model.offered)


def test_full_kit_offers_the_built_in_tools():
    _, model = run([search("debate"), answer("2501.00001")], lean=False)
    offered = set(model.offered[0])
    assert {"search_papers", "Answer", "ls", "read_file", "write_file", "task"} <= offered


def test_citation_from_memory_is_caught_by_verify():
    # The paper exists, but the agent never searched, so it never saw the abstract.
    out, _ = run([answer("2501.00001")])
    assert out["status"] == "fallback"
    assert any(e.startswith("not_retrieved") for e in out["verification"]["errors"])
    assert out["citations"] == []


def test_fabricated_id_is_caught_by_verify():
    out, _ = run([search("debate"), answer("2599.12345")])
    assert out["status"] == "fallback"
    assert out["final_answer"].startswith(NOT_FOUND)


def test_search_cap_and_model_call_cap_end_in_fallback():
    # A model stuck in a search loop: never answers.
    out, model = run([search(f"query {i}", i) for i in range(20)])
    assert len(out["queries"]) <= MAX_SEARCHES  # extra searches were refused
    assert model.step <= 6  # model-call cap stopped the loop
    assert out["status"] == "fallback"
    assert out["agent"]["model_calls"] == model.step  # the cap's own note isn't counted as a call
    assert out["agent"]["stopped_by_cap"]
