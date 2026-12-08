# Design notes

How Paper Trail is built, why each piece is the way it is, what went wrong along
the way, and what it still can't do. Read alongside the code: every section names
the file it describes.

**Contents**

1. [The one idea](#1-the-one-idea)
2. [The graph and its state](#2-the-graph-and-its-state)
3. [Data](#3-data)
4. [Retrieval](#4-retrieval)
5. [The nodes](#5-the-nodes)
6. [Wiring: resources vs. run context](#6-wiring-resources-vs-run-context)
7. [Models, cost and quota](#7-models-cost-and-quota)
8. [Tracing](#8-tracing)
9. [Evaluation](#9-evaluation)
10. [The demo app](#10-the-demo-app)
11. [Deployment](#11-deployment)
12. [Phase 2: more models, a second engine, live scoring](#12-phase-2-more-models-a-second-engine-live-scoring)
13. [What went wrong, and what changed](#13-what-went-wrong-and-what-changed)
14. [Known limitations](#14-known-limitations)
15. [Self-check questions](#15-self-check-questions)

---

## 1. The one idea

**The retrieved papers are the evidence boundary.** Whatever the search step puts
into `state["retrieved"]` is the *only* material the model sees, and the *only*
set of arXiv IDs the verify step accepts as citations. Everything else follows:

- The model writes **structured claims**, each with a list of IDs, not free prose.
- **Code**, not the model, checks every cited ID against that set.
- **Code**, not the model, turns IDs into links, so a link can't be made up.
- If the check fails, or the model finds nothing, the user gets an honest
  "I couldn't find this in the papers" plus the closest real papers.

The rest of this document is the details of making that hold up and measuring it.

## 2. The graph and its state

`src/research_assistant/graph/build.py`, `state.py`

```
START → plan → retrieve → synthesize → verify ──pass──→ END
                                          └──fail──→ fallback → END
```

A LangGraph `StateGraph` over a `TypedDict` state. Each node returns a *partial*
dict, and LangGraph merges it in (plain overwrite per key; a linear flow needs no
reducers). Reading the state top to bottom tells you what the agent knows at each
stage:

| Field | Written by | Meaning |
|---|---|---|
| `question` | caller | the user's question |
| `queries` | plan | search queries, original question first |
| `retrieved` | retrieve | the papers, with fused score and per-list ranks |
| `draft` | synthesize | the model's structured answer (claims + IDs) |
| `final_answer`, `citations` | synthesize, then fallback | what the user sees |
| `verification` | verify | `passed`, `errors`, `cited_ids` |
| `status` | synthesize / fallback | `answered`, `fallback`, or `abstained_by_model` |

**Why a graph and not a single chain?** The flow has one real decision (pass or
fail after verify), and every step's output should be inspectable on its own:
in traces, in tests, and in the app's step-by-step view. A graph makes each step
a named unit with a typed input and output, and the conditional edge makes the
decision explicit.

**The control arm is the same graph with different edges.** `build_graph(res,
verify=False)` wires `synthesize → END`. Same nodes, same prompts, so comparing the
two measures exactly what the verify step is worth.

## 3. Data

`src/research_assistant/prep.py`, `scripts/prep_data.py`

- **Source:** the Kaggle arXiv metadata snapshot (Cornell, CC0): 3.27 M lines,
  streamed line by line, with a cheap `"cs.CL" in line` check before JSON parsing.
  The full scan takes about a minute.
- **Scope:** `cs.CL` abstracts, 2024–2026, three topics (RAG, hallucination, LLM
  agents), 600 papers each = 1,800. Abstracts, not full text: free, small, and
  enough to answer "what does this paper do and find".
- **Date = the first version's date**, not `update_date`. `update_date` changes on
  every revision, so a 2019 paper revised in 2024 would wrongly count as new.
- **Topics by keyword score:** a regex match in the title scores 3, in the abstract
  1; a paper needs ≥ 2. Simple, explainable and easy to inspect. 116 papers match
  more than one topic.
- **Seeded sampling** (seed 42), so the corpus is reproducible.
- **Trade-off:** keyword topic rules miss papers that use unusual wording. For a
  bounded demo corpus, explainability beats recall.

## 4. Retrieval

`src/research_assistant/retrieval/`

**Hybrid search: BM25 + embeddings, fused with Reciprocal Rank Fusion.**

- **BM25 (keywords)** nails exact terms: model names ("Self-RAG"), acronyms,
  dataset names. The tokenizer keeps hyphenated and dotted tokens together
  (`gpt-4o`, `2405.01234`) *and* indexes their parts, so "retrieval-augmented"
  matches "retrieval augmented". `rank-bm25` is wrapped directly, because
  LangChain's BM25 wrapper lives in a package that is no longer maintained.
- **Embeddings** (`BAAI/bge-small-en-v1.5`, local, normalized, cosine via numpy)
  catch paraphrases that share no words.
- **RRF** combines them: each ranked list gives a paper `1 / (60 + rank)`, summed
  across lists. It uses *ranks*, not scores, so unbounded BM25 scores never need
  calibrating against cosine similarities. k = 60 is the value from the original
  RRF paper.
- Each query gets its own BM25 list and its own embedding list (top 20 each); the
  fused top 8 go to the model. The per-list ranks are kept on every result, which
  is what the app's "best keyword rank / best embedding rank" columns show.
- **arXiv IDs in the question are looked up directly** and pinned first, because
  an abstract never contains its own ID, so search alone can't find it. A fake ID
  matches nothing, so it never enters the evidence set.
- **Embeddings are cached on disk** per model, keyed by paper ID + a hash of the
  text. Only new or changed papers are embedded, and swapping the embedding model
  (`EMBEDDINGS=hf:...` or `google:...`) gets its own cache folder.

**Did hybrid help?** On v1, hybrid found 17/17 expected papers, keyword and
embeddings alone 16/17 each. Small, but in the direction you'd expect.

## 5. The nodes

### plan (`nodes/plan.py`), LLM
Rewrites the question into 1–3 search queries (structured output `SearchPlan`),
one per side for comparison questions. **The original question is always kept as
the first query**, so a bad rewrite can't make search worse than no rewrite.

### retrieve (`nodes/retrieve.py`), code
Runs hybrid search for all queries and builds `RetrievedDoc`s (with the ID lookup
above). Reads its knobs (`retrieval_mode`, `top_k`) from the run context.

### synthesize (`nodes/synthesize.py`), LLM
- **Structured output** (`Answer`: a list of `Claim{text, citations}` plus
  `not_found_reason`). This is what makes the deterministic check possible:
  citations arrive as lists of IDs, not links buried in prose.
- **The strict prompt** requires every claim to cite an ID from the list, forbids
  any other ID, and says to return *no claims* when abstracts can't answer
  (numbers, hyperparameters, implementation details) or the papers are off-topic.
- **Abstaining is an empty claims list**, not a special string, so it's easy to
  check in code.
- **Links are rendered by code** from the corpus. IDs are normalized first
  (`arXiv:2405.01234v2` → `2405.01234`).
- A second, deliberately **weak ("naive") prompt** exists only for the stress
  test (section 9).

### verify (`nodes/verify.py`), code, no LLM
A pure function: same inputs, same result, unit-tested. Four checks:

1. the answer makes at least one claim and cites at least one paper,
2. every claim cites at least one paper,
3. every cited ID was retrieved (the model actually saw that abstract),
4. every cited ID exists in the dataset (catches fabricated IDs outright).

Check 3 implies check 4 for our own retriever, but both are kept: they answer
different questions ("did the model stay inside its evidence?" vs. "is this a
real paper?") and give clearer error messages in traces.

**Why not an LLM checker?** A model asked to check its own citations can make the
same mistake twice. Set membership can't be talked out of its answer, costs
nothing, and runs in microseconds.

**What it can't catch:** a *real, retrieved* paper cited for something it doesn't
say. That's semantic, so it's left to the strict prompt and the LLM judge in the
evals (section 9).

### fallback (`nodes/fallback.py`), code
"I couldn't find this in the papers", the model's `not_found_reason` if it gave
one, and the 3 closest retrieved papers with links. No LLM, so it can't fail or
make anything up. **Abstaining is treated as a feature:** a clear "not found" with
leads is more useful than a confident wrong answer.

## 6. Wiring: resources vs. run context

`src/research_assistant/graph/resources.py`

Two kinds of input reach a node, kept apart on purpose:

- **Resources**: heavy, shared objects (corpus, indexes, model runnables), built
  once and captured by each node when the graph is built (closures). Tests swap
  in fakes this way: `tests/test_graph.py` runs the real graph with fake models.
- **RunContext**: small per-run knobs (`retrieval_mode`, `top_k`, `prompt`), passed
  at call time through LangGraph's `context=` (`context_schema=RunContext`). One
  compiled graph serves every experiment arm.

## 7. Models, cost and quota

`src/research_assistant/config.py`, `budget.py`

**Free tiers only.** Gemini's free tier limits each model separately, by requests
per minute and per day. The split that fits:

| Role | Model | Why |
|---|---|---|
| planner | `gemini-3.1-flash-lite` | short task, 500 requests/day |
| synthesizer | `gemini-3.5-flash-lite` | the main answer; 500/day (the stronger `gemini-3.8-flash` allows only 20/day) |
| judge (evals only) | `gemma-4-26b-a4b-it` | a different model family, to limit a judge favoring its own family's answers |

Models are chosen by env var (`PLANNER_MODEL=google_genai:...`) through
`init_chat_model`, so switching provider is a config change, not a code change.

**Cost controls live in LangChain's rate-limiter hook.** In langchain-core the
response cache is checked *before* the rate limiter, so the limiter runs only when
a real request is about to be sent. (Callbacks, by contrast, fire even on cache
hits, which is why an earlier callback-based counter was wrong; see section 12.)

- `CallBudget`: one shared counter. When the cap is reached, the next request
  raises `BudgetExceeded` *before* anything is sent: it **fails closed**.
- `BudgetedRateLimiter`: one per model, pacing below that model's per-minute
  limit and charging the shared budget.
- `DiskLLMCache` (evals): identical prompts replay from disk for free. This also
  makes arm comparisons exact: two arms that send the same prompt get the same
  response, so a difference between arms can only come from the graph.

## 8. Tracing

Every run is traced to LangSmith: graph → node → model call, with inputs,
outputs, tokens and latency. Runs carry a name, tags (`retrieval:hybrid`,
`verify:on`, `source:app|cli|examples|eval`) and metadata (question, models), so
traces can be filtered by experiment arm or by where they came from.

Configuration is env-only: `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`,
`LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT`. **Never also set
`LANGSMITH_PROJECT`**: the SDK refuses a project and an agent address together.

## 9. Evaluation

`evals/dataset.py`, `evaluators.py`, `run_experiments.py`

**Datasets are defined in code**, validated locally, and uploaded to LangSmith
once (upload refuses to overwrite):

- **v1 (25):** 7 answerable, 5 multi-paper, 4 out-of-scope, 4 fake-paper,
  5 full-text-detail (answers only in the full paper, never in the abstract).
- **v2 adversarial (8):** famous pre-2024 papers that are real but not in the
  corpus, 3 of them explicitly asking the model to cite them.

**Fake paper names were checked against the full snapshot** before use: the first
picks ("RAGNarok", "HalluShield") turned out to be real names in other fields.

**Evaluators: code where the answer is exact, a judge where it's a judgment.**

| Evaluator | Kind | Measures |
|---|---|---|
| `citation_validity` | code | 1 if no bad citation was *shown* (abstaining scores 1) |
| `hallucinated_citations` | code | bad IDs shown to the user |
| `attempted_bad_citations` | code | bad IDs in the model's *draft*, before verify |
| `correct_abstention` | code | abstained exactly when it should |
| `cites_expected_papers` | code | cited the papers a good answer needs |
| `faithfulness`, `helpfulness` | LLM judge | are claims supported by the cited abstracts; does it answer the question |

`attempted − shown` = **what verify caught**. That pair of metrics is what makes
the verify step measurable at all. Evaluators return `None` when a metric doesn't
apply (for example "expected papers" on a question that should be declined), so it
doesn't count as a pass or a fail. The judge is skipped on abstentions.

**Experiments** compare arms on the same dataset: hybrid vs. keyword search,
verify on vs. off, strict vs. weak prompt. Results are exported to
`evals/results/*.json` only when the run had zero errors, so a half-failed run
never becomes a published number.

**The stress test.** On v1 and v2 the strict prompt *never* produced a bad
citation, so verify had nothing to catch. To check that verify works when it's
needed, a weak first-draft prompt that invites background knowledge was run with
and without verify. On v2 it cited Toolformer and ReAct from memory: shown to
users 0 times with verify, 2 times without. It also answered 4 of 5
should-decline questions with valid but loosely related papers, which verify
*can't* catch (abstention fell from 4/5 to 1/5, faithfulness to 0.90). Lesson:
the prompt, the verify step and the evals each cover failures the others miss.

## 10. The demo app

`app/streamlit_app.py`, `src/research_assistant/app_support/`

- **A step-by-step view from `graph.stream(stream_mode="updates")`**: each update is
  exactly what one node wrote, recorded with timing (`recorder.py`). That powers
  the live progress, the path highlight and the "Why you can trust this" panel,
  without exposing LangSmith.
- **The graph drawing comes from `graph.get_graph()`** (`graph_viz.py`), LangGraph's
  own introspection, so the picture can't drift from the code. Nodes are colored by
  role (blue LLM, green code, orange fallback).
- **Recorded examples** (`app/examples.json`, built by `scripts/build_examples.py`):
  real runs (mostly replayed from the LLM cache), free to browse forever, including the
  verify-catches-it pair.
- **Limits, cheapest first** (`guard.py`): answer cache (normalized question +
  settings) → daily cap for everyone → per-session cap → the model-call budget.
  Every layer fails closed, and the examples keep working when a limit is hit.
- **Eval tab** reads the exported JSON. No LangSmith key is needed in the app to
  show results.

## 11. Deployment

`app/requirements.txt`, `Dockerfile`

- **Host:** Streamlit Community Cloud (free). Hugging Face Docker Spaces now need a
  paid plan.
- **Dependencies:** Streamlit Cloud reads the requirements file next to the app
  before the root `uv.lock`. It pins **CPU-only torch**, avoiding ~2.5 GB of unused
  CUDA libraries.
- **`--find-links`, not `--extra-index-url`:** uv takes each package from the first
  index that has it, and PyTorch's index also hosts older numpy, which broke the
  install. `--find-links` points at a page with only torch wheels.
- **Secrets:** the app copies Streamlit secrets into environment variables, so the
  same `Settings.from_env()` works locally (`.env`) and in the cloud.
- **Data ships in the repo** (3.2 MB corpus, 2.7 MB vectors), so the server never
  re-embeds on boot.
- **The real cost backstop is the key:** one from a Google project with no billing
  linked can only be rate-limited, never billed, even if the app's own counters
  reset (the cloud disk is wiped on restart).
- The `Dockerfile` builds the same app for other hosts (non-root user, embedding
  model baked into the image). Tested 2026-12-08: the image is 2.9 GB and answered a
  live question (17 s, verified) with a rating sent to LangSmith. Pass keys with
  `-e NAME` rather than `--env-file`: Docker's env-file parser rejects
  `KEY = value` lines (spaces around `=`) that python-dotenv accepts.

## 12. Phase 2: more models, a second engine, live scoring

### Which model should write the answers?

`evals/run_experiments.py` (`SYNTH_MODELS`), `evals/results/models/`

Five arms change **only the synthesizer**: same planner, retrieval, prompt and
verify. Three run on Google's free tier and two run locally through Ollama on a
laptop CPU. Real runs, 2026-12-07, v1 (25 questions):

| Synthesizer | Where | Citation validity | Correct abstention | Median answer time |
|---|---|---|---|---|
| gemini-3.1-flash-lite | Google | 100% | 92% | 5 s |
| gemini-3.5-flash-lite | Google | 100% | 96% | 5 s |
| gemma-4-26b-a4b-it | Google | 100% | 96% | 23 s (paced) |
| qwen3:4b-instruct | Ollama | 100% | 100% | 60 s |
| llama3.1:8b | Ollama | 100% | 96% | 80 s |

Every model kept 100% citation validity, and verify blocked every unretrieved
citation any of them tried. The real difference is **speed**, so production keeps
`gemini-3.5-flash-lite`. Two practical points:

- **Gemma's limit is tokens, not requests.** Its free tier allows 16k input
  tokens per minute, and one synthesis prompt (10 abstracts) is several thousand
  tokens. The first run hit 429s; pacing gemma to 1.5 requests/minute
  (`MODEL_RPM`) fixed it. That is where its 23 s comes from.
- **Local models need no quota at all** (`LOCAL_PROVIDERS` skip pacing), which
  makes them a fallback for evals, not for the public app, which runs on a CPU-only
  host.

### A second engine: a Deep Agent

`src/research_assistant/deep_agent.py`

The pipeline fixes the steps: plan, retrieve, synthesize. A Deep Agent (from the
`deepagents` package) lets the model run a loop instead: it decides which searches
to make, reads the results, and ends by filling in the same `Answer` schema.

**The agent sits inside one node of an outer LangGraph graph**, followed by the
pipeline's own verify and fallback nodes. So both engines share the evidence
boundary: whatever the agent says, its citations are checked by the same plain
code. The agent's tool records every paper it returns in the agent's state
(`retrieved`, merged by ID), and that list becomes the evidence verify checks
against.

**Lean by default.** `create_deep_agent` ships file, shell and sub-agent tools.
A search-only job needs none of them, and in the head-to-head the full default
kit abstained less on the adversarial set (3 of 5 vs 5 of 5). The filesystem
middleware can't be given an empty tool list (`read_file` is required), so a
small `AllowOnlyTools` middleware hides every tool except `search_papers` and
the final `Answer`, and refuses any other call.

**Caps, because a loop can spend the whole quota on one question:**
`ToolCallLimitMiddleware` (3 searches) and `ModelCallLimitMiddleware` (6 model
calls, `exit_behavior="end"`). When a cap stops the loop, the node abstains
("The agent stopped before giving an answer"). The cap's own stop message is
an `AIMessage`, so `agent_stats` excludes it when counting model calls.

**Structured output by tool call** (`ToolStrategy(Answer)`): the answer arrives
as a tool call, which works the same on Gemini and on Ollama models.

**Head-to-head, same model for every step** (`evals/results/engines/`,
cache off, so times are real):

| Engine | Model calls / question (v1, v2) | Median time (v1, v2) | Correct abstention (v1, v2) |
|---|---|---|---|
| LangGraph pipeline | 2.0, 2.0 | 11 s, 12 s | 100%, 100% |
| Deep Agent, lean | 2.7, 3.8 | 14 s, 21 s | 100%, 100% |
| Deep Agent, full default kit | (not run), 2.8 | (not run), 16 s | (not run), 60% |

Same quality, more calls and more time: on this task, where one good search is
usually enough, the fixed pipeline is the better default. The agent earns its
place on questions that need a second search after seeing the first results;
the adversarial set needed more of those (3.8 calls).

**Making the comparison fair.** The first pipeline arm used its normal planner,
`gemini-3.1-flash-lite`, which was returning 503s that day; its retries pushed
the pipeline's median to 23 s. A second arm with one model for every step
(`engine_langgraph_one_model`) removed that difference. Only that arm is
compared above.

### Scoring live traffic

`src/research_assistant/app_support/feedback.py`

Offline evals cover the datasets; live questions are new. Each live answer gets
scores on its own trace:

- **The trace ID is chosen up front** (`config["run_id"] = uuid4()`), so no
  lookup is needed afterwards; this also avoids the SDK's run-listing calls,
  which LangSmith has deprecated.
- **Code scores, same as the evals:** `answered`, `citation_validity`,
  `hallucinated_citations`, `attempted_bad_citations` and `verify_passed`.
- **User ratings:** a thumbs up/down (`st.feedback`) sent as `user_rating`.
- Feedback goes to the agent address (`LANGSMITH_AGENT_ID`), the same place the
  traces go. Scoring never blocks an answer: a failure is swallowed.

Unit tests turn tracing off (`tests/conftest.py`), so test runs don't mix into
the project's real traces.

### Backup models

`src/research_assistant/graph/resources.py`, `config.py`

Google's free tier sometimes answers **503 UNAVAILABLE** ("high demand"). That's
Google's capacity, not our quota (that would be 429). Retrying the same model
mostly waits out the busy spell, so each role now has a backup:

- **Pipeline:** `primary.with_fallbacks([backup])`. The primary gets 2 retries,
  then the backup gets the full `MODEL_MAX_RETRIES` (4).
  `PLANNER_BACKUP_MODEL` = `gemini-3.5-flash-lite`,
  `SYNTH_BACKUP_MODEL` = `gemini-3.1-flash-lite`: each role backs up onto the
  other's model, so a busy spell on one model is covered by the other.
- **Deep Agent:** LangChain's `ModelFallbackMiddleware` does the same inside the
  agent loop.
- **Evals turn backups off**, so an arm's numbers always come from the model it
  names.
- **The app refunds failures:** if a question fails before answering, the
  session, the shared daily and the agent counters are all given back.

### LangGraph Studio

`langgraph.json`, `src/research_assistant/studio.py`

`langgraph dev` serves both graphs (`pipeline` and `deep_agent`) to Studio. Two
small changes made them pleasant there: `input_schema=QuestionInput` (Studio
shows one `question` box instead of the whole state) and
`context_schema=RunContext` (retrieval mode and prompt appear as settings).
Studio's hot reload watched only `studio.py`; changes elsewhere needed a server
restart.

### The app, Phase 2

- **Engine switch** under *Advanced settings*. Graphs are built once per process,
  keyed by `(engine, verify)`. If the agent can't load, the pipeline still serves.
- **The Deep Agent has its own daily limit** (`APP_AGENT_DAILY_LIMIT`, 15) inside
  the shared one (40), because it makes 2–5 model calls per question instead of 2.
  A question takes one unit from each.
- **The cache key includes the engine** only when it isn't the pipeline, so cached
  pipeline answers from before the switch still hit.
- The *prompt* option applies to the pipeline only; agent runs are recorded as
  `strict`.
- Traces carry an `engine:pipeline|agent` tag.

## 13. What went wrong, and what changed

| What happened | Why | Change |
|---|---|---|
| First CLI runs weren't traced | `LANGSMITH_PROJECT` was set alongside the agent ID; the SDK rejects both | Removed it; warning added to `.env.example` |
| First full experiment: 63 of 75 examples errored | Synthesizer was `gemini-3.8-flash`, 20 requests/day on the free tier | Per-model pacing, a disk LLM cache, concurrency 1, and the flash-lite model split |
| The call counter counted free cache hits | Callbacks fire even when the response comes from cache | Moved the budget into the rate limiter, which runs only on real requests |
| A run with errors could have been reported | Export didn't check for errors | Results export only when a run has zero errors and no `--limit` |
| Two "fake" paper names were real | "RAGNarok" (robotics) and "HalluShield" (vision) exist | Checked every fake name against the full snapshot |
| Judge model choice | Gemma 31B returned a 503 once and took ~38 s; 26B ~6 s | Gemma 4 26B as judge |
| HF Spaces deploy wasn't free | Docker Spaces now require a paid plan | Streamlit Community Cloud |
| Cloud install pulled the wrong numpy | uv's first-index rule plus PyTorch's index | `--find-links` for torch only |
| Live app crashed after a push | Streamlit reloads modules only in the app's own folder; `src/` stayed stale | Reboot the app after changes under `src/` |
| Graph looked washed out in light mode | Gray outlines on a transparent background | Filled boxes colored by role |
| Gemma runs failed with 429 | Its free tier limits input tokens per minute (16k), not just requests | Paced gemma to 1.5 requests/minute |
| Agent model-call counts were one too high when capped | The call-limit middleware adds its own stop message as an `AIMessage` | `agent_stats` skips that message and flags `stopped_by_cap` |
| Pipeline looked slower than the agent | Its separate planner model was hitting 503 retries that day | Added a one-model pipeline arm; compare only like with like |
| Couldn't remove the agent's file tools | The filesystem middleware requires `read_file` | `AllowOnlyTools` middleware filters the tool list instead |
| Users saw "something went wrong" on Google 503s | No backup and no specific message | Backup models, a "busy, try again" message, and refunded limits |
| Docker container crashed writing `.cache/usage` | Files copied from a Windows checkout arrive read-only | `chown` the app folder and `chmod -R u+w` after `COPY` |

## 14. Known limitations

- **Abstracts only.** Questions about numbers, hyperparameters or implementation
  details are declined, by design. Full text is a possible extension.
- **Small datasets** (25 + 8 questions). A score of 100% means "no failures seen",
  not "perfect". A few misses are really labelling edge cases (an adjacent but
  genuinely related paper).
- **Verify is structural, not semantic.** It can't tell a real, retrieved paper
  cited for the wrong thing; the judge only measures that offline.
- **One provider in production.** Five synthesizers were compared (Gemini, Gemma
  and two local Ollama models), but the live app uses Google only; a Google-wide
  outage would stop live answers (the examples keep working).
- **The engine comparison is small and one-model.** 33 questions, one model; it
  says the agent costs more calls here, not that agents never help.
- **Usage limits reset when the cloud app restarts**; the unbilled key is the true
  backstop.
- **Keyword topic rules** decide what's in the corpus; unusual wording can be missed.

## 15. Self-check questions

If you can answer these without looking, you know the project.

**Architecture**
1. What is the "evidence boundary", and which two steps depend on it?
2. Why does the graph keep the original question as the first search query?
3. What changes between `build_graph(verify=True)` and `verify=False`, and why
   does that make the comparison fair?
4. What goes in `Resources` vs. `RunContext`, and why keep them apart?

**Retrieval**
5. Why combine BM25 and embeddings? Give a question each one handles better.
6. How does RRF combine lists, and why does it use ranks instead of scores?
7. Why are arXiv IDs in the question looked up directly instead of searched?

**Trust**
8. Name the four verify checks. Which one would catch a made-up ID, and which one
   a real paper the model remembered but didn't retrieve?
9. Why is verify plain code and not an LLM? What can't it catch?
10. Why are links built by code instead of written by the model?
11. How does the model say "I don't know", and what does the user then see?

**Cost and operations**
12. Why does the call budget live in the rate limiter and not in a callback?
13. What does "fails closed" mean here, at each limit layer?
14. Why does the LLM cache make arm-vs-arm comparisons exact?

**Evaluation**
15. Which evaluators are code and which are a judge, and why that split?
16. What do `attempted_bad_citations` and `hallucinated_citations` together tell you?
17. Verify caught nothing on v1. Why run a weak prompt at all, and what did it show?
18. Why does an evaluator return `None` sometimes?

**Deployment**
19. Why CPU-only torch, and why `--find-links` instead of an extra index?
20. If the daily counter resets on restart, what actually stops a surprise bill?

**Phase 2**
21. All five synthesizers scored 100% citation validity. What, then, decided the
    production model?
22. Why does the Deep Agent's answer still go through the pipeline's verify node?
23. Name the two caps on the agent and what happens when one is hit.
24. Why was the pipeline-vs-agent comparison run a second time with one model?
25. 503 vs 429 from Google: which one does a backup model help with, and why?
26. Why is the trace ID chosen before the run starts?
