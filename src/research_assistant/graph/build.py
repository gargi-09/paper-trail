"""Wire the nodes into a LangGraph StateGraph.

    START -> plan -> retrieve -> synthesize -> verify --pass--> END
                                                  \\--fail--> fallback -> END

``verify=False`` builds the experiment's control arm: synthesize -> END, so the
model's answer goes out unchecked. Same nodes, different edges: the comparison
isolates exactly what the verify node is worth.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from research_assistant.graph.nodes import (
    make_fallback_node,
    make_plan_node,
    make_retrieve_node,
    make_synthesize_node,
    make_verify_node,
    route_after_verify,
)
from research_assistant.graph.resources import Resources, RunContext
from research_assistant.graph.state import QuestionInput, ResearchState


def build_graph(res: Resources, verify: bool = True):
    g = StateGraph(ResearchState, input_schema=QuestionInput, context_schema=RunContext)
    g.add_node("plan", make_plan_node(res))
    g.add_node("retrieve", make_retrieve_node(res))
    g.add_node("synthesize", make_synthesize_node(res))

    g.add_edge(START, "plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "synthesize")

    if verify:
        g.add_node("verify", make_verify_node(res))
        g.add_node("fallback", make_fallback_node(res))
        g.add_edge("synthesize", "verify")
        g.add_conditional_edges("verify", route_after_verify, {"pass": END, "fail": "fallback"})
        g.add_edge("fallback", END)
    else:
        g.add_edge("synthesize", END)

    name = "research-assistant" if verify else "research-assistant-no-verify"
    return g.compile(name=name)
