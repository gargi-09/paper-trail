# Cookbook

Short recipes for common tasks. Run everything from the repository root after
`uv sync`, with a `.env` copied from `.env.example`.

**Contents**

1. [Ask one question from the terminal](#1-ask-one-question-from-the-terminal)
2. [Use the pipeline from Python](#2-use-the-pipeline-from-python)
3. [Use the Deep Agent from Python](#3-use-the-deep-agent-from-python)
4. [Change a model](#4-change-a-model)
5. [Run a model locally with Ollama](#5-run-a-model-locally-with-ollama)
6. [Turn the backup models off](#6-turn-the-backup-models-off)
7. [Run one experiment arm](#7-run-one-experiment-arm)
8. [Step through a run in LangGraph Studio](#8-step-through-a-run-in-langgraph-studio)
9. [Find low-scoring live answers in LangSmith](#9-find-low-scoring-live-answers-in-langsmith)
10. [Change the app's usage limits](#10-change-the-apps-usage-limits)
11. [Run the app in Docker](#11-run-the-app-in-docker)

---

## 1. Ask one question from the terminal

```powershell
uv run python -m research_assistant.cli "How can multi-agent debate reduce hallucination?"
```

Options: `--mode keyword|dense|hybrid`, `--no-verify`, and `--json` for the full final
state. The output lists the search queries, the retrieved IDs, the verify result and
how many model calls were used.

## 2. Use the pipeline from Python

```python
from research_assistant.graph import RunContext, build_graph, load_resources

res = load_resources()                    # papers, indexes, models: load once
graph = build_graph(res, verify=True)
out = graph.invoke(
    {"question": "What is RAG-Fusion?"},
    context=RunContext(retrieval_mode="hybrid", top_k=8, prompt="strict"),
)
print(out["status"])        # "answered" or "fallback"
print(out["final_answer"])
print(out["citations"])     # arXiv IDs that passed verify
```

`Resources` hold what's shared across runs (corpus, indexes, models); `RunContext`
holds per-run settings. To see each step as it finishes, use
`graph.stream(..., stream_mode="updates")`: one `{node: update}` per finished node.

## 3. Use the Deep Agent from Python

```python
from research_assistant.deep_agent import build_agent_graph
from research_assistant.graph import RunContext, load_resources

res = load_resources()
agent_graph = build_agent_graph(res, verify=True, backup=res.synth_backup)
out = agent_graph.invoke({"question": "What is RAG-Fusion?"}, context=RunContext())
print(out["agent"])         # {"model_calls": ..., "tool_calls": [...]}, plus "stopped_by_cap" if a cap hit
print(out["queries"])       # the searches the agent chose
print(out["final_answer"])
```

The output has the same shape as the pipeline's, so the app, the evals and verify
treat both engines alike. `lean=False` gives the agent the full default Deep Agents
tool kit (files, shell, sub-agents), as used in the `engine_deepagents_full_kit` arm.

## 4. Change a model

Models are set by environment variables, in `provider:model` form, through
LangChain's `init_chat_model`:

```dotenv
PLANNER_MODEL=google_genai:gemini-3.1-flash-lite
SYNTH_MODEL=google_genai:gemini-3.5-flash-lite
JUDGE_MODEL=google_genai:gemma-4-26b-a4b-it
```

Give each new model a pace below its free-tier limit, in requests per minute:

```dotenv
MODEL_RPM=gemini-3.1-flash-lite=12,gemini-3.5-flash-lite=12,gemma-4-26b-a4b-it=8
DEFAULT_RPM=4
```

`MAX_MODEL_CALLS` caps the real requests per process; once it's reached, the next
call fails before anything is sent.

## 5. Run a model locally with Ollama

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

```dotenv
SYNTH_MODEL=ollama:qwen3:4b-instruct-2507-q4_K_M
```

Local models skip pacing (no provider quota). On a laptop CPU they took 60–80 s per
answer in the model comparison, against about 5 s for Gemini flash-lite, with the
same citation validity.

## 6. Turn the backup models off

When a Google model answers 503 ("high demand"), each role retries twice, then
switches to a backup model. To always use only the named model, leave the backups
empty:

```dotenv
PLANNER_BACKUP_MODEL=
SYNTH_BACKUP_MODEL=
MODEL_MAX_RETRIES=4
```

The experiments turn backups off by themselves, so an arm's numbers always come
from the model it names.

## 7. Run one experiment arm

```powershell
uv run python -m evals.run_experiments --arms engine_deepagents --dataset v1 --limit 3
```

`--limit` is a smoke test: results are only exported to `evals/results/` for a full
run with zero errors. Arms include the Phase 1 arms (search mode, verify, prompt),
`synth_<model>` for the model comparison and `engine_*` for the head-to-head.
Keep `--concurrency 1` on free tiers. The LLM cache replays identical prompts for
free; `--no-cache` forces real calls.

After a run, rebuild the README charts:

```powershell
uv run python scripts/make_readme_charts.py
```

## 8. Step through a run in LangGraph Studio

```powershell
uv run langgraph dev
```

Open the Studio link it prints, pick `pipeline` or `deep_agent`, type a question,
and watch each node run. Retrieval mode, `top_k` and prompt appear as settings.
Restart the server after editing files other than `src/research_assistant/studio.py`.

## 9. Find low-scoring live answers in LangSmith

Each live app answer carries feedback on its trace:

| Key | Meaning |
|---|---|
| `answered` | 1 = answered, 0 = declined (fallback) |
| `citation_validity` | 1 if no unbacked citation was shown |
| `hallucinated_citations` | unbacked citations shown (should always be 0 with verify on) |
| `attempted_bad_citations` | unbacked citations in the draft, before verify |
| `verify_passed` | only when verify ran |
| `user_rating` | thumbs up (1) or down (0) from the visitor |

In the LangSmith tracing project, filter runs by feedback, for example
`user_rating = 0` or `attempted_bad_citations > 0`, and by tag (`source:app`,
`engine:agent`) to look at one engine.

## 10. Change the app's usage limits

```dotenv
APP_DAILY_LIMIT=40          # live questions per day, all visitors
APP_AGENT_DAILY_LIMIT=15    # Deep Agent questions per day, counted inside the 40
APP_SESSION_LIMIT=5         # per browser session
```

On Streamlit Cloud, set them in the app's secrets. The counters live on the server
disk and reset when the cloud app restarts; a Google key from a project with no
billing is what makes a bill impossible.

## 11. Run the app in Docker

```powershell
docker build -t paper-trail .
```

```powershell
docker run --rm -p 8501:8501 -e GOOGLE_API_KEY -e LANGSMITH_TRACING -e LANGSMITH_API_KEY -e LANGSMITH_AGENT_ID -e LANGSMITH_AGENT_ENVIRONMENT paper-trail
```

`-e NAME` passes the variable from your current shell, so keys never go into a file
or the image. (`--env-file .env` also works if no line has spaces around `=`.) Open
http://localhost:8501.
