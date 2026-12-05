"""Long-lived dependencies the nodes need (indexes, models), built once.

Two kinds of inputs reach a node, and we keep them apart on purpose:
- Resources (this file): heavy, shared objects: the corpus, the retriever, the
  LLM runnables. Injected into nodes when the graph is built (closures), so
  tests can swap in fakes.
- RunContext: small per-run knobs (retrieval mode, k), passed at invoke time via
  LangGraph's ``context=`` (``context_schema``), so one compiled graph serves
  both arms of an experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable

from research_assistant.budget import CallBudget
from research_assistant.config import Settings
from research_assistant.corpus import Corpus
from research_assistant.graph.schemas import Answer, SearchPlan
from research_assistant.retrieval import BM25Index, DenseIndex, HybridRetriever, make_embeddings


@dataclass
class RunContext:
    retrieval_mode: str = "hybrid"  # "keyword" | "dense" | "hybrid"
    top_k: int = 8


@dataclass
class Resources:
    corpus: Corpus
    retriever: HybridRetriever
    planner: Runnable  # input: messages -> SearchPlan
    synthesizer: Runnable  # input: messages -> Answer
    planner_model: str  # names, for trace metadata
    synth_model: str
    budget: CallBudget | None = None


def make_chat_model(spec: str, budget: CallBudget | None, role: str):
    """init_chat_model + the budget callback + a readable run name in traces."""
    model = init_chat_model(
        spec,
        max_retries=2,  # free-tier 429s: retry a little, don't hammer
        callbacks=[budget] if budget else None,
    )
    return model, {"run_name": f"{role}-llm", "metadata": {"model": spec, "role": role}}


def load_resources(settings: Settings | None = None, with_dense: bool = True) -> Resources:
    settings = settings or Settings.from_env()
    budget = CallBudget(settings.max_model_calls)
    corpus = Corpus.load(settings.corpus_path)
    bm25 = BM25Index(corpus.papers)
    dense = (
        DenseIndex(corpus.papers, make_embeddings(settings.embeddings), settings.embeddings)
        if with_dense
        else None
    )
    planner_llm, planner_cfg = make_chat_model(settings.planner_model, budget, "planner")
    synth_llm, synth_cfg = make_chat_model(settings.synth_model, budget, "synthesizer")
    return Resources(
        corpus=corpus,
        retriever=HybridRetriever(bm25, dense),
        planner=planner_llm.with_structured_output(SearchPlan).with_config(planner_cfg),
        synthesizer=synth_llm.with_structured_output(Answer).with_config(synth_cfg),
        planner_model=settings.planner_model,
        synth_model=settings.synth_model,
        budget=budget,
    )
