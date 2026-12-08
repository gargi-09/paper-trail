"""Run LangSmith experiments: each "arm" is one agent configuration evaluated on
the same dataset with the same evaluators, so differences come from the config.

Arms:
  hybrid_verify     baseline: hybrid retrieval + verify node
  hybrid_noverify   same, without verify (measures what verify is worth)
  keyword_verify    keyword-only retrieval + verify (measures what hybrid is worth)
  synth_*           model comparison (Phase 2): same graph, only the synthesizer
                    model changes; its calls bypass the cache so latency is real
  engine_*          engine head-to-head (Phase 2): the LangGraph pipeline vs a Deep
                    Agent (deep_agent.py) with the same search, model, verify and
                    evaluators; no LLM cache, so time and model calls are real

Usage:
  uv run python -m evals.run_experiments --arms hybrid_verify --limit 3   # smoke test
  uv run python -m evals.run_experiments                                   # default 3 arms
  uv run python -m evals.run_experiments --dataset v2 --arms naive_verify,naive_noverify  # stress test
  uv run python -m evals.run_experiments --arms synth_gemini_31_flash_lite,synth_llama31_8b  # model comparison
  uv run python -m evals.run_experiments --arms engine_langgraph,engine_deepagents        # head-to-head

Each arm gets a fresh model-call budget (MAX_MODEL_CALLS) that fails closed.
Results are also exported to evals/results/<arm>.json (for the README and the
dashboard) so nothing downstream needs a LangSmith key.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from langchain_core.globals import set_llm_cache
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client

from evals.dataset import DATASETS
from evals.evaluators import JudgeScores, make_code_evaluators, make_judge_evaluator
from evals.llm_cache import DiskLLMCache
from research_assistant.app_support.recorder import run_with_steps
from research_assistant.cli import run_config
from research_assistant.config import Settings
from research_assistant.graph import RunContext, build_graph, load_resources
from research_assistant.deep_agent import build_agent_graph
from research_assistant.graph.schemas import Answer, SearchPlan

ARMS = {
    "hybrid_verify": {"mode": "hybrid", "verify": True},
    "hybrid_noverify": {"mode": "hybrid", "verify": False},
    "keyword_verify": {"mode": "keyword", "verify": True},
    # Stress test: a weaker first-draft synthesizer prompt, with and without verify.
    "naive_verify": {"mode": "hybrid", "verify": True, "prompt": "naive"},
    "naive_noverify": {"mode": "hybrid", "verify": False, "prompt": "naive"},
}
# Model comparison (Phase 2): hybrid + verify + strict prompt, only the synthesizer differs.
# gemini-3.8-flash is left out: its free tier allows 20 requests/day, fewer than one run needs.
SYNTH_MODELS = {
    "synth_gemini_35_flash_lite": "google_genai:gemini-3.5-flash-lite",  # production model
    "synth_gemini_31_flash_lite": "google_genai:gemini-3.1-flash-lite",
    "synth_gemma4_26b": "google_genai:gemma-4-26b-a4b-it",  # also the judge: see README caveat
    "synth_llama31_8b": "ollama:llama3.1:8b",  # local, on this laptop's CPU
    "synth_qwen3_4b": "ollama:qwen3:4b-instruct-2507-q4_K_M",  # local
}
for _name, _spec in SYNTH_MODELS.items():
    ARMS[_name] = {"mode": "hybrid", "verify": True, "synth_model": _spec, "group": "models"}
# Engine head-to-head (Phase 2): same hybrid search, synthesizer model, verify and evaluators.
# Only how the steps are chosen differs: fixed in code (LangGraph) or by the model (Deep Agents).
for _name, _engine in {"engine_langgraph": "langgraph", "engine_deepagents": "deepagents",
                       "engine_deepagents_full_kit": "deepagents_full"}.items():
    ARMS[_name] = {"mode": "hybrid", "verify": True, "engine": _engine, "uncached": True, "group": "engines"}
# Same pipeline, but the planner on the synthesizer's model, so every call in both engines uses one model.
ARMS["engine_langgraph_one_model"] = {**ARMS["engine_langgraph"], "planner_model": "google_genai:gemini-3.5-flash-lite"}
DEFAULT_ARMS = ["hybrid_verify", "hybrid_noverify", "keyword_verify"]
RESULTS_DIR = Path("evals/results")


LLM_NODES = {"plan", "synthesize"}  # pipeline nodes that make one model call each


def make_target(res, verify: bool, mode: str, prompt: str = "strict", graph=None, engine: str = "langgraph"):
    graph = graph or build_graph(res, verify=verify)

    def target(inputs: dict) -> dict:
        q = inputs["question"]
        cfg = run_config(res, q, mode, verify, source="eval")
        cfg["metadata"]["prompt"] = prompt
        cfg["tags"] += [f"prompt:{prompt}", f"engine:{engine}"]
        cfg["metadata"]["engine"] = engine
        # Stream instead of invoke: same result, plus how long each node took.
        rec = run_with_steps(graph, q, RunContext(retrieval_mode=mode, prompt=prompt), verify=verify, config=cfg)
        out = rec
        step_ms = {s["node"]: s["ms"] for s in rec["steps"]}
        agent = next((s["update"].get("agent") for s in rec["steps"] if s["node"] == "agent"), None)
        if agent:  # Deep Agent: the loop decided how many calls and which tools
            model_calls, tool_calls = agent["model_calls"], agent["tool_calls"]
        else:  # pipeline: one call per LLM node on the path
            model_calls, tool_calls = sum(n in LLM_NODES for n in rec["path"]), []
        return {
            "final_answer": out.get("final_answer", ""),
            "status": out.get("status"),
            "citations": out.get("citations", []),  # what the user was shown
            "draft_citations": [c for cl in (out.get("draft") or {}).get("claims", []) for c in cl["citations"]],
            "retrieved_ids": [d["id"] for d in out.get("retrieved", [])],
            "queries": out.get("queries", []),
            "verification_errors": (out.get("verification") or {}).get("errors"),
            "synth_ms": step_ms.get("synthesize"),
            "total_ms": rec["total_ms"],
            "model_calls": model_calls,
            "tool_calls": tool_calls,
            "stopped_by_cap": bool(agent and agent.get("stopped_by_cap")),
        }

    return target


def summarize(rows: list[dict]) -> dict:
    """Mean of each metric overall and per category (None scores skipped)."""
    def agg(subset):
        metrics = defaultdict(list)
        for r in subset:
            for k, v in r["scores"].items():
                if v is not None:
                    metrics[k].append(v)
        out = {k: round(mean(v), 3) for k, v in metrics.items()}
        out["n"] = len(subset)
        out["hallucinated_citations_total"] = sum(r["scores"].get("hallucinated_citations") or 0 for r in subset)
        out["attempted_bad_citations_total"] = sum(r["scores"].get("attempted_bad_citations") or 0 for r in subset)
        out["caught_by_verify_total"] = out["attempted_bad_citations_total"] - out["hallucinated_citations_total"]
        return out

    def median_p90(values):
        v = sorted(values)
        return v[len(v) // 2], v[int(len(v) * 0.9) - 1 if len(v) >= 10 else -1]

    synth = [r["synth_ms"] for r in rows if r.get("synth_ms") is not None]
    latency = None
    if synth:
        med, p90 = median_p90(synth)
        latency = {"synth_ms_median": med, "synth_ms_p90": p90, "n_timed": len(synth)}
    total = [r["total_ms"] for r in rows if r.get("total_ms") is not None]
    if total:
        med, p90 = median_p90(total)
        latency = {**(latency or {}), "total_ms_median": med, "total_ms_p90": p90, "n_total_timed": len(total)}
    calls = [r["model_calls"] for r in rows if r.get("model_calls") is not None]
    tools = defaultdict(int)
    for r in rows:
        for t in r.get("tool_calls") or []:
            tools[t] += 1
    cost = ({"model_calls_mean": round(mean(calls), 2), "model_calls_max": max(calls),
             "tool_calls": dict(sorted(tools.items())),
             "stopped_by_cap": sum(bool(r.get("stopped_by_cap")) for r in rows)} if calls else None)

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {"overall": agg(rows), "by_category": {c: agg(v) for c, v in sorted(by_cat.items())},
            "errors": sum(1 for r in rows if r["error"]), "latency": latency, "cost": cost}


def run_arm(name: str, client: Client, settings: Settings, res, limit: int | None, concurrency: int,
            dataset: str = "v1") -> dict:
    dataset_name = DATASETS[dataset][0]
    cfg = ARMS[name]
    res.budget.reset()  # fresh budget per arm (counts real requests only; cache hits are free)
    synth_model = cfg.get("synth_model", settings.synth_model)
    planner_model = cfg.get("planner_model", settings.planner_model)
    default_synth, default_planner = res.synthesizer, res.planner
    if cfg.get("uncached"):  # head-to-head: every model call is real, so time and call counts are too
        res.planner = res.models.structured(planner_model, SearchPlan, "planner", use_cache=False, max_retries=6)
        res.synthesizer = res.models.structured(synth_model, Answer, "synthesizer", use_cache=False, max_retries=6)
    if "synth_model" in cfg:  # model comparison: a fresh, uncached synthesizer for this arm
        # More retries: free-tier models return transient 503s under load. Retry time counts
        # toward latency (users wait through it too); the summary reports the median.
        res.synthesizer = res.models.structured(synth_model, Answer, "synthesizer", use_cache=False, max_retries=6)
    judge = res.models.structured(settings.judge_model, JudgeScores, "judge")
    evaluators = make_code_evaluators(res.corpus) + [make_judge_evaluator(res.corpus, judge)]

    engine = cfg.get("engine", "langgraph")
    graph = None
    if engine.startswith("deepagents"):
        model = res.models.chat(synth_model, use_cache=False, max_retries=6)
        graph = build_agent_graph(res, model=model, lean=engine == "deepagents", verify=cfg["verify"])

    data = client.list_examples(dataset_name=dataset_name, limit=limit) if limit else dataset_name
    t0 = time.perf_counter()
    results = client.evaluate(
        make_target(res, cfg["verify"], cfg["mode"], cfg.get("prompt", "strict"), graph=graph, engine=engine),
        data=data,
        evaluators=evaluators,
        experiment_prefix=name,
        description=f"engine={engine}, retrieval={cfg['mode']}, verify={cfg['verify']}, prompt={cfg.get('prompt', 'strict')}",
        metadata={"arm": name, "engine": engine, "retrieval_mode": cfg["mode"], "verify": cfg["verify"],
                  "prompt": cfg.get("prompt", "strict"),
                  "planner_model": planner_model, "synth_model": synth_model,
                  "judge_model": settings.judge_model, "embeddings": settings.embeddings},
        max_concurrency=concurrency,
    )

    rows = []
    for row in results:
        ex, run = row["example"], row["run"]
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        rows.append({
            "question": ex.inputs["question"],
            "category": ex.metadata.get("category"),
            "topic": ex.metadata.get("topic"),
            "status": (run.outputs or {}).get("status"),
            "draft_citations": (run.outputs or {}).get("draft_citations"),
            "verification_errors": (run.outputs or {}).get("verification_errors"),
            "citations": (run.outputs or {}).get("citations"),
            "synth_ms": (run.outputs or {}).get("synth_ms"),
            "total_ms": (run.outputs or {}).get("total_ms"),
            "model_calls": (run.outputs or {}).get("model_calls"),
            "tool_calls": (run.outputs or {}).get("tool_calls"),
            "stopped_by_cap": (run.outputs or {}).get("stopped_by_cap"),
            "error": run.error,
            "scores": scores,
        })
    wait_for_all_tracers()
    res.synthesizer, res.planner = default_synth, default_planner

    summary = {
        "arm": name, "dataset": dataset_name, **cfg,
        "experiment_name": results.experiment_name,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": {"planner": planner_model, "synth": synth_model, "judge": settings.judge_model},
        "model_calls_used": res.budget.used,
        "seconds": round(time.perf_counter() - t0, 1),
        "summary": summarize(rows),
        "rows": rows,
    }
    n_err = summary["summary"]["errors"]
    if limit:
        print("(smoke test: not exported)")
    elif n_err:
        # A run with errored examples is not a result: scores would silently cover a subset.
        print(f"NOT EXPORTED: {n_err} example(s) errored. First error: {next(r['error'] for r in rows if r['error'])[:300]}")
    else:
        base = RESULTS_DIR / cfg["group"] if cfg.get("group") else RESULTS_DIR
        out_dir = base if (dataset == "v1" and not cfg.get("group")) else base / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS), help=f"comma-separated, from {list(ARMS)}")
    ap.add_argument("--dataset", default="v1", choices=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples (smoke test)")
    ap.add_argument("--concurrency", type=int, default=1, help="free-tier RPM limits: keep this low")
    ap.add_argument("--no-cache", action="store_true", help="disable the on-disk LLM response cache")
    args = ap.parse_args()

    cache = None
    if not args.no_cache:
        cache = DiskLLMCache()
        set_llm_cache(cache)  # global: every chat model checks it before sending a request
    # No backup models in experiments: every score must belong to the one model the arm names.
    settings = replace(Settings.from_env(), planner_backup=None, synth_backup=None)
    client = Client()
    arms = args.arms.split(",")
    res = load_resources(settings, with_dense=any(ARMS[a]["mode"] != "keyword" for a in arms))
    for name in arms:
        s = run_arm(name, client, settings, res, args.limit, args.concurrency, args.dataset)
        cache_note = f", cache hits so far {cache.hits}" if cache else ""
        print(f"\n=== {name}: {s['experiment_name']}  ({s['model_calls_used']} real model calls{cache_note}, {s['seconds']}s)")
        print(json.dumps(s["summary"]["overall"], indent=2))


if __name__ == "__main__":
    main()
