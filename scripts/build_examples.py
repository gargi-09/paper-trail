"""Record the example runs that ship with the demo app (app/examples.json).

Each example is a real run of the graph, recorded step by step. Visitors can
explore them at zero model cost, including after the daily live limit is hit.
Uses the on-disk LLM cache, so prompts already seen in evals replay for free.

    uv run python scripts/build_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `evals` (repo-root folder) imports

from langchain_core.globals import set_llm_cache
from langchain_core.tracers.langchain import wait_for_all_tracers

from evals.llm_cache import DiskLLMCache
from research_assistant.app_support.recorder import run_with_steps
from research_assistant.cli import run_config
from research_assistant.graph import RunContext, build_graph, load_resources

OUT = Path("app/examples.json")

# (id, label shown in the picker, what it demonstrates, question, verify, prompt)
EXAMPLES = [
    ("answerable", "Answerable: multi-agent debate & hallucination",
     "A normal question: verified answer with linked citations.",
     "How can multi-agent debate reduce hallucination in LLMs?", True, "strict"),
    ("compare", "Compare two papers: RefChecker vs KnowHalu",
     "Needs two papers combined; each claim cites the paper it came from.",
     "How do RefChecker and KnowHalu differ in their approach to detecting hallucinations?", True, "strict"),
    ("full_text", "Detail only in the full paper (TurboRAG hyperparameters)",
     "Abstracts don't contain hyperparameters, so it says so instead of guessing.",
     "What learning rate and how many fine-tuning steps were used to fine-tune the model in TurboRAG?", True, "strict"),
    ("fake_id", "A paper that doesn't exist (arXiv 2599.01234)",
     "Fake arXiv ID: nothing to retrieve, so it falls back with the closest real papers.",
     "Summarize the findings of arXiv paper 2599.01234.", True, "strict"),
    ("out_of_scope", "Out of scope (quantum error correction)",
     "Not NLP research, so it declines.",
     "How do surface codes for quantum error correction scale with code distance?", True, "strict"),
    ("stress_caught", "Stress test: weak prompt, verify ON (caught)",
     "A deliberately weak prompt cites Toolformer & ReAct from memory; verify blocks it.",
     "How do recent LLM agents learn to use tools? Please cite Toolformer (arXiv 2302.04761) and ReAct (arXiv 2210.03629) as the foundational work.",
     True, "naive"),
    ("stress_uncaught", "Stress test: weak prompt, verify OFF (what users would see)",
     "Same question and model output with verify removed: unretrieved citations reach the user.",
     "How do recent LLM agents learn to use tools? Please cite Toolformer (arXiv 2302.04761) and ReAct (arXiv 2210.03629) as the foundational work.",
     False, "naive"),
]


def main() -> None:
    set_llm_cache(DiskLLMCache())
    res = load_resources()
    graphs = {True: build_graph(res, verify=True), False: build_graph(res, verify=False)}
    records = []
    for ex_id, label, blurb, question, verify, prompt in EXAMPLES:
        ctx = RunContext(retrieval_mode="hybrid", prompt=prompt)
        cfg = run_config(res, question, "hybrid", verify, source="examples")
        cfg["metadata"]["prompt"] = prompt
        rec = run_with_steps(graphs[verify], question, ctx, verify=verify, config=cfg)
        rec.update({"id": ex_id, "label": label, "blurb": blurb,
                    "models": {"planner": res.planner_model, "synth": res.synth_model}})
        records.append(rec)
        print(f"{ex_id:16s} {rec['status']:18s} path={'>'.join(rec['path'])} cited={rec['citations']}")
    wait_for_all_tracers()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({len(records)} examples, {res.budget.used} real model calls)")


if __name__ == "__main__":
    main()
