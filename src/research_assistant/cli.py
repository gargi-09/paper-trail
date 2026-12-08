"""Ask the research assistant a question from the terminal (traced to LangSmith).

    uv run python -m research_assistant.cli "How do multi-agent debates reduce hallucination?"
    uv run python -m research_assistant.cli --mode keyword --no-verify "..."

Tracing: with LANGSMITH_TRACING=true, every invoke becomes one trace. We give
the root run a clear name and attach metadata (question, models, retrieval
mode, verify on/off) so traces can be filtered and grouped in LangSmith. Each
node shows up as a child run named after the node; each LLM call is named
"planner-llm" / "synthesizer-llm" with its model in metadata.
"""

from __future__ import annotations

import argparse
import json

from langchain_core.tracers.langchain import wait_for_all_tracers

from research_assistant.graph import RunContext, build_graph, load_resources
from research_assistant.graph.resources import Resources


def run_config(res: Resources, question: str, mode: str, verify: bool, source: str = "cli",
               engine: str = "pipeline") -> dict:
    """The LangSmith-facing config for one run: name, tags, metadata."""
    return {
        "run_name": "research-assistant" if verify else "research-assistant-no-verify",
        "tags": [f"retrieval:{mode}", f"verify:{'on' if verify else 'off'}", f"source:{source}", f"engine:{engine}"],
        "metadata": {
            "question": question,
            "planner_model": res.planner_model,
            "synth_model": res.synth_model,
            "planner_backup": res.planner_backup,
            "synth_backup": res.synth_backup,
            "retrieval_mode": mode,
            "verify": verify,
            "source": source,
            "engine": engine,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="hybrid", choices=["keyword", "dense", "hybrid"])
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full final state")
    args = ap.parse_args()

    verify = not args.no_verify
    res = load_resources(with_dense=args.mode != "keyword")
    graph = build_graph(res, verify=verify)
    out = graph.invoke(
        {"question": args.question},
        config=run_config(res, args.question, args.mode, verify),
        context=RunContext(retrieval_mode=args.mode),
    )
    wait_for_all_tracers()  # flush traces before the process exits

    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    print(f"\nQueries: {out.get('queries')}")
    print(f"Retrieved: {[d['id'] for d in out.get('retrieved', [])]}")
    if "verification" in out:
        v = out["verification"]
        print(f"Verify: {'PASS' if v['passed'] else 'FAIL'} {v['errors']}")
    print(f"Status: {out['status']}  (model calls used: {res.budget.used})\n")
    print(out["final_answer"])


if __name__ == "__main__":
    main()
