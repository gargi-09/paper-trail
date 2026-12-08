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

from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable

from research_assistant.budget import BudgetedRateLimiter, CallBudget
from research_assistant.config import Settings
from research_assistant.corpus import Corpus
from research_assistant.graph.schemas import Answer, NaiveAnswer, SearchPlan
from research_assistant.retrieval import BM25Index, DenseIndex, HybridRetriever, make_embeddings


@dataclass
class RunContext:
    retrieval_mode: str = "hybrid"  # "keyword" | "dense" | "hybrid"
    top_k: int = 8
    prompt: str = "strict"  # "strict" (production) | "naive" (stress test only)


class ModelFactory:
    """Builds chat models that share one budget and one rate limiter *per model*.

    If the planner and the judge both use gemini-3.5-flash-lite, they draw from
    the same per-minute quota, so they must share one limiter.
    """

    def __init__(self, settings: Settings, budget: CallBudget):
        self.settings = settings
        self.budget = budget
        self._limiters: dict[str, BudgetedRateLimiter] = {}

    def limiter_for(self, spec: str) -> BudgetedRateLimiter:
        if spec not in self._limiters:
            self._limiters[spec] = BudgetedRateLimiter(self.budget, self.settings.rpm_for(spec))
        return self._limiters[spec]

    def chat(self, spec: str, use_cache: bool = True, max_retries: int = 2):
        """A plain chat model on the shared budget and per-model limiter.

        ``use_cache=False`` bypasses the global LLM cache for this model only, so
        every call is a real request (needed to measure real latency).
        """
        extra = {} if use_cache else {"cache": False}
        return init_chat_model(
            spec,
            max_retries=max_retries,  # transient errors only; pacing avoids most 429s
            rate_limiter=self.limiter_for(spec),
            **extra,
        )

    def structured(self, spec: str, schema: type, role: str, use_cache: bool = True,
                   max_retries: int = 2, backup: str | None = None) -> Runnable:
        """chat model -> structured output, with a readable run name in traces.

        With ``backup``, a failure of ``spec`` (after a couple of quick retries) hands the
        same input to the backup model, which gets the full ``max_retries``.
        """
        if not backup or backup == spec:
            return self._structured(spec, schema, role, use_cache, max_retries)
        primary = self._structured(spec, schema, role, use_cache, min(max_retries, 2))
        fallback = self._structured(backup, schema, f"{role}-backup", use_cache, max_retries)
        return with_backup(primary, fallback, role)

    def _structured(self, spec: str, schema: type, role: str, use_cache: bool, max_retries: int) -> Runnable:
        model = self.chat(spec, use_cache=use_cache, max_retries=max_retries)
        return model.with_structured_output(schema).with_config(
            {"run_name": f"{role}-llm", "metadata": {"model": spec, "role": role}}
        )


def with_backup(primary: Runnable, backup: Runnable, role: str) -> Runnable:
    """Try ``primary``; if it raises, run the same input on ``backup``.

    LangChain's ``with_fallbacks``. Both attempts appear in the trace, so you can see
    when the backup answered and why. Our own call budget still stops both: the
    backup's rate limiter refuses before any request is sent.
    """
    return primary.with_fallbacks([backup]).with_config({"run_name": f"{role}-with-backup"})


@dataclass
class Resources:
    corpus: Corpus
    retriever: HybridRetriever
    planner: Runnable  # input: messages -> SearchPlan
    synthesizer: Runnable  # input: messages -> Answer
    planner_model: str  # names, for trace metadata
    synth_model: str
    planner_backup: str | None = None
    synth_backup: str | None = None
    budget: CallBudget | None = None
    models: ModelFactory | None = field(default=None, repr=False)
    naive_synthesizer: Runnable | None = None  # stress-test prompt variant (same model)


def load_resources(settings: Settings | None = None, with_dense: bool = True) -> Resources:
    settings = settings or Settings.from_env()
    budget = CallBudget(settings.max_model_calls)
    models = ModelFactory(settings, budget)
    corpus = Corpus.load(settings.corpus_path)
    bm25 = BM25Index(corpus.papers)
    dense = (
        DenseIndex(corpus.papers, make_embeddings(settings.embeddings), settings.embeddings)
        if with_dense
        else None
    )
    return Resources(
        corpus=corpus,
        retriever=HybridRetriever(bm25, dense),
        planner=models.structured(settings.planner_model, SearchPlan, "planner", max_retries=settings.max_retries,
                                  backup=settings.planner_backup),
        synthesizer=models.structured(settings.synth_model, Answer, "synthesizer", max_retries=settings.max_retries,
                                      backup=settings.synth_backup),
        planner_model=settings.planner_model,
        synth_model=settings.synth_model,
        planner_backup=settings.planner_backup,
        synth_backup=settings.synth_backup,
        budget=budget,
        models=models,
        naive_synthesizer=models.structured(settings.synth_model, NaiveAnswer, "synthesizer-naive",
                                            max_retries=settings.max_retries, backup=settings.synth_backup),
    )
