"""The same job, done by a Deep Agent: the model decides when and what to search.

    START -> agent --> verify --pass--> END
                          \\--fail--> fallback -> END

The LangGraph pipeline (graph/build.py) fixes the steps in code: plan once,
retrieve once, synthesize once. Here one node runs a Deep Agent
(``create_deep_agent``) that loops model -> search_papers -> model until it
returns a structured ``Answer``. Everything around it is shared with the
pipeline, so a comparison isolates the agent loop itself:

- same hybrid search (``search_docs``) and the same papers per query
- same answer schema and rendering (``Answer``, ``answer_update``)
- same deterministic verify and fallback nodes, unchanged

Lean by default: Deep Agents ships file tools, a shell tool and a sub-agent
tool. This assistant needs none of them, and each extra tool is another thing a
small model can wander into (and another model call against a free-tier quota).
``AllowOnlyTools`` shows the model only ``search_papers`` plus the answer tool.
``lean=False`` keeps the full default kit, for the side experiment.

Two hard caps keep a confused loop from burning quota: at most 3 searches and
6 model calls per question. Hitting a cap ends the run without an answer, which
verify turns into the honest fallback.
"""

from __future__ import annotations

from typing import Annotated, Any, Callable

from deepagents import create_deep_agent
from deepagents.graph import DeepAgentState
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from typing_extensions import NotRequired

from research_assistant.graph.nodes import make_fallback_node, make_verify_node, route_after_verify
from research_assistant.graph.nodes.retrieve import search_docs
from research_assistant.graph.nodes.synthesize import answer_update, format_papers
from research_assistant.graph.resources import Resources, RunContext
from research_assistant.graph.schemas import Answer
from research_assistant.graph.state import QuestionInput, ResearchState, RetrievedDoc

MAX_SEARCHES = 3
MAX_MODEL_CALLS = 6
ANSWER_TOOL = "Answer"  # ToolStrategy exposes the response schema as a tool with the class name

# Same rules as the pipeline's SYNTH_SYSTEM, plus how to use the search tool.
AGENT_SYSTEM = f"""You are a careful research assistant over a fixed collection of arXiv cs.CL paper abstracts (2024-2026) on RAG, hallucination and LLM agents.

How to work:
1. Call search_papers with a short, focused query in precise technical terms. Keep paper titles, method names and arXiv IDs from the question verbatim. If the question compares or combines two topics or papers, search once for each. At most {MAX_SEARCHES} searches.
2. Then call {ANSWER_TOOL} with your final answer, using ONLY abstracts that search_papers returned.

Rules:
- Every claim must cite at least one arXiv ID returned by search_papers, written exactly as shown (e.g. 2405.01234).
- Only cite a paper if its abstract actually supports the claim. Never cite an ID that search_papers did not return.
- Abstracts describe each paper's problem, approach, and main result. If the question needs details that abstracts do not contain (exact numbers not stated, hyperparameters, tables, code, implementation details), or the papers are not about the question, return an EMPTY claims list and explain in not_found_reason.
- If the user mentions a paper or arXiv ID that search does not return, do not describe it; say it was not found.
- Be concise: 1-6 claims."""


def _merge_docs(old: list[RetrievedDoc] | None, new: list[RetrievedDoc] | None) -> list[RetrievedDoc]:
    """Reducer: union of every paper any search returned, first occurrence wins."""
    out = list(old or [])
    seen = {d["id"] for d in out}
    out += [d for d in new or [] if d["id"] not in seen and not seen.add(d["id"])]
    return out


def _append(old: list | None, new: list | None) -> list:
    return [*(old or []), *(new or [])]


class AgentState(DeepAgentState):
    # The evidence boundary, built up by the tool: verify accepts only these IDs.
    retrieved: NotRequired[Annotated[list[RetrievedDoc], _merge_docs]]
    searches: NotRequired[Annotated[list[str], _append]]


def make_search_tool(res: Resources):
    @tool
    def search_papers(query: str, runtime: ToolRuntime[RunContext]) -> Command:
        """Search the paper collection (arXiv cs.CL abstracts, 2024-2026).

        Returns up to 8 papers, each as "[arXiv ID] title (date)" followed by its abstract.
        """
        ctx = runtime.context or RunContext()
        question = next((m.content for m in runtime.state["messages"] if isinstance(m, HumanMessage)), "")
        # IDs typed in the question are pinned, exactly as in the pipeline's retrieve node.
        docs = search_docs(res, [query], f"{question} {query}", ctx.top_k, ctx.retrieval_mode)
        return Command(update={
            "retrieved": docs,
            "searches": [query],
            "messages": [ToolMessage(format_papers(docs) or "No papers found.", tool_call_id=runtime.tool_call_id)],
        })

    return search_papers


def _tool_name(t: Any) -> str | None:
    return t.get("name") if isinstance(t, dict) else getattr(t, "name", None)


class AllowOnlyTools(AgentMiddleware):
    """Show the model only the named tools; refuse calls to any other.

    Deep Agents registers its built-in tools no matter what; this decides which
    ones the model is offered on each call.
    """

    def __init__(self, allowed: set[str]):
        super().__init__()
        self.allowed = allowed

    def wrap_model_call(self, request, handler):
        return handler(request.override(tools=[t for t in request.tools if _tool_name(t) in self.allowed]))

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        if name not in self.allowed:
            return ToolMessage(f"Tool {name!r} is not available.", tool_call_id=request.tool_call["id"], status="error")
        return handler(request)


def build_deep_agent(res: Resources, model: Any, lean: bool = True, backup: Any = None):
    """The inner agent: model <-> search_papers, ending in a structured Answer.

    ``backup``: a second chat model tried when a model call fails (e.g. Google's 503
    "high demand"), via LangChain's ModelFallbackMiddleware, the agent-side twin of
    the pipeline's ``with_fallbacks``.
    """
    middleware: list[AgentMiddleware] = [
        ToolCallLimitMiddleware(tool_name="search_papers", run_limit=MAX_SEARCHES),
        ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
    ]
    if backup is not None:
        middleware.append(ModelFallbackMiddleware(backup))
    if lean:
        middleware.append(AllowOnlyTools({"search_papers", ANSWER_TOOL}))
    return create_deep_agent(
        model,
        [make_search_tool(res)],
        system_prompt=AGENT_SYSTEM,
        middleware=middleware,
        response_format=ToolStrategy(Answer),  # tool-call based: works the same on Gemini and Ollama
        state_schema=AgentState,
        context_schema=RunContext,
        name="paper-search-agent",
    )


CAP_NOTE = "Model call limits exceeded"  # the AIMessage ModelCallLimitMiddleware adds when it stops the loop


def agent_stats(messages: list) -> dict:
    """What the loop did: model calls, every tool the model asked for (in order), and whether a cap hit."""
    ai = [m for m in messages if isinstance(m, AIMessage)]
    capped = [m for m in ai if not m.tool_calls and str(m.content).startswith(CAP_NOTE)]
    stats = {"model_calls": len(ai) - len(capped), "tool_calls": [tc["name"] for m in ai for tc in m.tool_calls]}
    if capped:
        stats["stopped_by_cap"] = True
    return stats


def make_agent_node(agent) -> Callable[..., dict]:
    def agent_step(state: ResearchState, runtime: Runtime[RunContext]) -> dict:
        ctx = runtime.context or RunContext()
        out = agent.invoke({"messages": [HumanMessage(state["question"])]}, context=ctx)
        answer = out.get("structured_response")
        if not isinstance(answer, Answer):  # hit a cap or never answered: abstain
            answer = Answer(claims=[], not_found_reason="The agent stopped before giving an answer.")
        docs = out.get("retrieved") or []
        return {
            "queries": out.get("searches") or [],
            "retrieved": docs,
            **answer_update(answer, docs),
            "agent": agent_stats(out["messages"]),
        }

    return agent_step


def build_agent_graph(res: Resources, model: Any = None, lean: bool = True, verify: bool = True,
                      backup: str | None = None):
    """Outer graph: the Deep Agent node, then the pipeline's own verify + fallback."""
    if model is None:  # app and Studio: the production model, fewer retries when a backup exists
        retries = res.models.settings.max_retries
        model = res.models.chat(res.synth_model, max_retries=min(retries, 2) if backup else retries)
    backup_model = res.models.chat(backup, max_retries=res.models.settings.max_retries) if backup else None
    g = StateGraph(ResearchState, input_schema=QuestionInput, context_schema=RunContext)
    g.add_node("agent", make_agent_node(build_deep_agent(res, model, lean=lean, backup=backup_model)))
    g.add_edge(START, "agent")
    if verify:
        g.add_node("verify", make_verify_node(res))
        g.add_node("fallback", make_fallback_node(res))
        g.add_edge("agent", "verify")
        g.add_conditional_edges("verify", route_after_verify, {"pass": END, "fail": "fallback"})
        g.add_edge("fallback", END)
    else:
        g.add_edge("agent", END)
    return g.compile(name="research-assistant-deep-agent" if lean else "research-assistant-deep-agent-full-kit")
