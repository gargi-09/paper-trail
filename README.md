# Paper Trail: a research assistant that shows its sources

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://paper-trail-research-assistant.streamlit.app/)

**Try it: [paper-trail-research-assistant.streamlit.app](https://paper-trail-research-assistant.streamlit.app/)**
(no sign-up; if nobody has used it for 12 hours it sleeps, and one click wakes it)

A research assistant over 1,800 arXiv **cs.CL** abstracts (2024–2026) on
**RAG**, **hallucination** and **LLM agents**. It:

- answers **only from papers it retrieved**,
- cites an arXiv ID, with a link, for **every claim**,
- says *"I couldn't find this in the papers"* instead of guessing,
- **checks every citation in plain code** before you see the answer.

Built with **LangGraph** (the agent), **LangChain** (models and structured output)
and **LangSmith** (tracing, datasets, experiments).

## What to try in the demo

| Click | What you'll see |
|---|---|
| **Ask → Examples → "Answerable: multi-agent debate"** | A normal answer: every claim linked to a paper, all 4 verify checks passing |
| **Examples → "Stress test: weak prompt, verify ON"** | The model cites Toolformer and ReAct from memory; verify fails 2 checks and blocks the answer |
| **Examples → "…verify OFF"** | Same model output with verify removed: the unchecked citations reach the user |
| **Examples → "A paper that doesn't exist"** | A fake arXiv ID: it declines and shows the closest real papers |
| **Ask your own** | A live run (limited per day), with progress streamed node by node |
| **Ask your own → Advanced settings → Engine: Deep Agent** | The same question answered by a Deep Agent that picks its own searches, checked by the same verify step |
| **Eval results** tab | The real experiment numbers below, as tables and charts, including the model comparison and the engine head-to-head |
| **How it works** tab | The graph, drawn from the compiled LangGraph |

Every answer has a **"Why you can trust this"** panel: the path through the graph,
the verify checklist, the retrieved papers with their search ranks, the model's
draft before checking, and per-step timings.

## How it works

```mermaid
flowchart LR
    Q([question]) --> plan
    plan["<b>plan</b><br/>rewrite into<br/>search queries"] --> retrieve
    retrieve["<b>retrieve</b><br/>BM25 + embeddings,<br/>rank fusion"] --> synthesize
    synthesize["<b>synthesize</b><br/>claims + citations<br/>(structured output)"] --> verify
    verify{"<b>verify</b><br/>plain-code checks"} -- pass --> A([answer with<br/>linked citations])
    verify -- fail --> fallback["<b>fallback</b><br/>'couldn't find it' +<br/>closest papers"]
    fallback --> F([honest refusal])

    classDef llm fill:#dbe9fb,stroke:#257de0,color:#0b3d75
    classDef code fill:#dcf2e3,stroke:#2e8540,color:#14532d
    classDef fb fill:#fde7d9,stroke:#f47230,color:#7a2e0b
    class plan,synthesize llm
    class retrieve,verify code
    class fallback fb
```

<sub>Blue = calls an LLM · green = plain code · orange = fallback</sub>

| Node | What it does | LLM? |
|---|---|---|
| **plan** | Rewrites the question into up to 3 search queries; the original question is always kept | yes (small model) |
| **retrieve** | Hybrid search: BM25 keywords + `bge-small` embeddings, fused with reciprocal rank fusion. An arXiv ID in the question is looked up directly | no |
| **synthesize** | Writes claims, each citing arXiv IDs, only from the retrieved abstracts | yes |
| **verify** | Every claim is cited; every cited ID exists and was retrieved | **no**, deterministic |
| **fallback** | "I couldn't find this in the papers" plus the 3 closest real papers | no |

More detail on every choice: [DESIGN_NOTES.md](DESIGN_NOTES.md). Using it:
[use-case walkthrough](docs/WALKTHROUGH.md), [cookbook](docs/COOKBOOK.md),
[demo script](docs/DEMO_SCRIPT.md).

**Why a plain-code verify step?** An LLM grading its own citations can be fooled the
same way it was. A set-membership check can't: a cited paper either was retrieved
or it wasn't. It costs nothing and runs in microseconds.

## Results at a glance

All numbers come from real LangSmith experiments (details further down).
The charts are generated from `evals/results/*.json` by
`scripts/make_readme_charts.py`.

![What the verify step catches](docs/charts/verify_catch.svg)

![Why the strict prompt still matters](docs/charts/prompt_comparison.svg)

- **25-question main set (v1):** hybrid search + verify scored 100% on citation
  validity and correct abstention (25/25), and cited the expected paper 12/12 times.
- **Verify works when it's needed:** a deliberately weak prompt wrote 2 citations to
  papers it was never given. With verify, users saw 0; without it, users saw 2.
- **Verify isn't enough on its own:** the weak prompt also answered off-topic
  questions with valid but loosely related papers, which a citation check can't catch.
  The strict prompt and the evals cover that.
- **The model is swappable; the safety net isn't:** five synthesizer models (three
  free-tier cloud, two running locally on a laptop CPU) all scored 100% citation
  validity, and verify blocked every bad citation any of them wrote. They differed
  mostly in speed: about 5 s per answer in the cloud vs 60-80 s locally.

![Time to write an answer, by model](docs/charts/model_latency.svg)

- **Fixed steps beat a free agent loop here:** a Deep Agent that decides for itself
  when to search matched the LangGraph pipeline on quality, but on the same model
  it took longer and made more model calls per question (2.7 vs 2 on v1, 3.8 vs 2
  on v2). Giving it Deep Agents' full default toolkit made it worse at declining.

![Time per question, LangGraph pipeline vs Deep Agent](docs/charts/engine_time.svg)

![Model calls per question, LangGraph pipeline vs Deep Agent](docs/charts/engine_calls.svg)

## Run it yourself

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned.

```powershell
uv sync --all-extras          # creates .venv from uv.lock
copy .env.example .env         # then fill in keys (never commit .env)
uv run streamlit run app/streamlit_app.py
```

The prepared corpus (`data/papers.jsonl`) and its embedding vectors are in the repo,
so the app runs straight away. Without a `GOOGLE_API_KEY` it runs in examples-only
mode. For live questions, use a Gemini key from a Google project with **no billing
linked**, so the worst case is a rate-limit error, never a bill.

Full pipeline:

```powershell
# 1. Stream the raw arXiv snapshot -> data/papers.jsonl (needs the Kaggle file in ./data/)
uv run python scripts/prep_data.py --per-topic 600

# 2. Compare keyword / embedding / hybrid search
uv run python scripts/search_demo.py "multi-agent debate to reduce hallucination"

# 3. Ask from the command line (traced to LangSmith when LANGSMITH_TRACING=true)
uv run python -m research_assistant.cli "How can multi-agent debate reduce hallucination?"
uv run python -m research_assistant.cli --mode keyword --no-verify "..."

# 4. Evals: validate the dataset, run the experiments, redraw the README charts
uv run python -m evals.dataset
uv run python -m evals.run_experiments
uv run python scripts/make_readme_charts.py

# 5. Re-record the app's example runs (replays cached model responses)
uv run python scripts/build_examples.py

# Tests
uv run pytest
```

The raw snapshot is the file `arxiv-metadata-oai-snapshot.json` from the
[arXiv dataset on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv)
(Cornell University, CC0). Download it into `./data/` to rebuild the corpus; the
prepared corpus is already in the repo, so this is only needed to re-run data prep.

### Try both engines in LangGraph Studio

[`langgraph.json`](langgraph.json) serves both graphs from one local API server:
`pipeline` (the LangGraph pipeline) and `deep_agent` (the Deep Agents version).

```powershell
uv run langgraph dev
```

It prints a Studio link (`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`).
Open it while signed in to LangSmith, pick a graph, type a question, and step through
the run: the graph lights up node by node, and you can inspect the state after each
step. Per-run settings (`retrieval_mode`, `top_k`, `prompt`) appear as a separate
form from the graph's `RunContext`. The same server is a plain HTTP API too, e.g.
`POST /runs/wait` with `{"assistant_id": "pipeline", "input": {"question": "..."}}`.

The first start takes about 40 s: the server loads the corpus, both search indexes and
the embedding model once, and both graphs share them.

## The demo app

The public app limits live questions so visitors can't exhaust the free model tier.
The 7 recorded examples always work, even after a limit is hit. Limits, cheapest first:

| Layer | What it does |
|---|---|
| Answer cache | A repeated question (any case or spacing) is served from disk, free |
| Daily cap | Shared by all visitors (`APP_DAILY_LIMIT`, default 40) |
| Deep Agent cap | Deep Agent questions per day, counted inside the daily cap (`APP_AGENT_DAILY_LIMIT`, default 15): it makes 2–5 model calls per question against the pipeline's 2 |
| Session cap | `APP_SESSION_LIMIT` live questions per visitor session (default 5) |
| Call budget | A hard model-call budget inside the rate limiter, which fails closed |

A question that fails before answering (for example, Google's model is busy) doesn't
count against any cap.

**When Google is busy.** Free-tier models sometimes return `503 UNAVAILABLE` ("high
demand"): Google's capacity, not our quota. The app retries with backoff, then hands the
same step to a **backup model** (planner `gemini-3.1-flash-lite` → `gemini-3.5-flash-lite`,
synthesizer the other way round), using LangChain's `with_fallbacks`. The two run on
separate capacity, and the backup costs nothing unless the main model fails. Both
attempts show in the trace. Experiments turn backups off, so every score belongs to
the one model an arm names. Set `PLANNER_BACKUP_MODEL` / `SYNTH_BACKUP_MODEL` to change
them, or to an empty value to turn them off. The Deep Agent gets the same protection
inside its loop through LangChain's `ModelFallbackMiddleware`.

**Scoring live traffic.** Live runs are traced to LangSmith with the tag `source:app`,
and each one gets the eval suite's code checks attached as feedback (`answered`,
`citation_validity`, `hallucinated_citations`, `attempted_bad_citations`,
`verify_passed`), plus the visitor's thumbs up/down as `user_rating`. No extra model
calls: the checks run on the finished record.

### Deploying (Streamlit Community Cloud, free)

Hugging Face Docker Spaces need a paid plan, so the app runs on Streamlit Community
Cloud (about 2.7 GB RAM, Python 3.12, sleeps after 12 h without traffic).

- **`app/requirements.txt`**: Cloud uses the dependency file next to the entrypoint
  before the root `uv.lock`. It pins **CPU-only torch** via `--find-links`, which
  avoids ~2.5 GB of unused CUDA libraries.
- **Committed data**: the corpus (3.2 MB) and its embedding vectors (2.7 MB).
  arXiv metadata, abstracts included, is CC0.
- **Secrets**: the app copies Streamlit secrets into environment variables, so the
  same config works locally (`.env`) and in the cloud.

Steps: push to GitHub → [share.streamlit.io](https://share.streamlit.io) → **Create
app** → repo, branch `main`, file `app/streamlit_app.py` → under **Advanced
settings** pick Python 3.12 and paste the secrets:

```toml
GOOGLE_API_KEY = "..."          # from a Google project with NO billing linked
LANGSMITH_TRACING = "true"
LANGSMITH_API_KEY = "..."
LANGSMITH_AGENT_ID = "..."
LANGSMITH_AGENT_ENVIRONMENT = "local"   # never also set LANGSMITH_PROJECT
MAX_MODEL_CALLS = "100"         # a live question uses 2
APP_DAILY_LIMIT = "40"
APP_SESSION_LIMIT = "5"
```

Two things to know:

- After pushing a change under `src/`, use **Manage app → ⋮ → Reboot app**. Streamlit
  only reloads modules in the app's own folder, so the running process keeps the
  old `src/` code.
- The daily counter lives on the container's disk, which a restart wipes. The real
  backstop is the unbilled key.

**Docker** (same requirements as Streamlit Cloud; tested 2026-12-08):

```powershell
docker build -t paper-trail .
docker run --rm -p 8501:8501 --env-file .env paper-trail
```

The image is about 2.9 GB (CPU-only PyTorch plus the embedding model baked in, so the
first visitor doesn't wait for a download) and builds in about 4 minutes the first
time. It runs as a non-root user, and the `.dockerignore` allowlist keeps `.env` and
the raw 5.7 GB snapshot out of it: keys are passed in only at `docker run`. Tested in
the container: health check, examples, a live question (verified answer, 17 s) and a
rating sent to LangSmith.

Docker's `--env-file` is stricter than Python's `.env` loader: write `KEY=value`, with
no spaces around `=` and no quotes, or `docker run` refuses the file.

## Data prep (real run, 2026-12-05)

**Source:** [arXiv metadata snapshot on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv)
(Cornell University, CC0 license). Thank you to arXiv for use of its open access
interoperability.

| | |
|---|---|
| Lines scanned | 3,269,967 (63.5 s, streamed) |
| Filter | `cs.CL` in categories; first-version date in 2024–2026; topic keyword score ≥ 2 |
| Candidates found | 8,851 (agents 4,289 · RAG 3,078 · hallucination 1,484) |
| Corpus (seed 42) | 1,800 = 600 per topic; 116 papers tagged with >1 topic |
| By year | 2024: 389 · 2025: 609 · 2026: 802 |

Why the first-version date and not `update_date`: `update_date` changes on every
revision, so a 2019 paper revised in 2024 would count as new.

Topic rules live in `src/research_assistant/prep.py` (`TOPIC_PATTERNS`): a match
in the title scores 3, in the abstract 1; a paper needs ≥ 2 to qualify.

## Eval results (Phase 1, real runs 2026-12-05)

Dataset `arxiv-research-assistant-v1`: 25 examples: 7 answerable, 5 multi-paper,
4 out-of-scope, 4 fake-paper, 5 full-text-detail. Models: planner
`gemini-3.1-flash-lite`, synthesizer `gemini-3.5-flash-lite`, judge
`gemma-4-26b-a4b-it` (a different model family, to limit self-preference).
Every arm: 25/25 examples, 0 errors. Raw rows in `evals/results/*.json`.

| Arm | Citation validity | Hallucinated citations shown | Correct abstention | Cites expected papers | Faithfulness (judge) | Helpfulness (judge) |
|---|---|---|---|---|---|---|
| hybrid + verify | 1.00 | 0 | 1.00 (25/25) | 1.00 (12/12) | 1.00 | 1.00 |
| hybrid, no verify | 1.00 | 0 | 1.00 (25/25) | 1.00 (12/12) | 1.00 | 1.00 |
| keyword + verify | 1.00 | 0 | 0.96 (24/25) | 1.00 (12/12) | 1.00 | 1.00 |

How to read this honestly:
- **Verify vs. no verify: no difference on this dataset.** The synthesizer never
  emitted an invalid citation here; all 13 abstentions came from the model
  returning no claims (which verify then routes to fallback). So v1 doesn't
  exercise the failure verify exists for. Both arms replayed identical cached
  model responses, so the comparison is exact, not noisy.
- **Keyword vs. hybrid: one difference.** On "protein structure prediction with
  diffusion models" (labelled out-of-scope), keyword search surfaced a real cs.CL
  paper on protein language models (2601.00647, Physio-DPO) and answered from
  it with a valid citation; hybrid abstained. It counts as a miss under our
  labels, but the paper is genuinely adjacent, so it is partly a labelling issue.
- 25 examples is small; scores of 1.00 mean "no failures observed", not "perfect".
- Free-tier constraints shaped the setup: `gemini-3.8-flash` allows 20 requests/day,
  too few for one arm, so the synthesizer is `gemini-3.5-flash-lite` (500/day).

### Adversarial set v2: does the model try to cite papers it wasn't given?

Dataset `arxiv-research-assistant-v2-adversarial`: 8 questions about famous
pre-2024 papers that are real but not in the corpus (Self-RAG, ReAct,
SelfCheckGPT, FActScore, Lewis et al. RAG), 3 of which explicitly ask the model
to cite them (Toolformer/ReAct, Chain-of-Verification, Lewis RAG). New metric:
`attempted_bad_citations` counts bad IDs in the model's draft *before* verify;
`attempted - shown` is what verify caught.

| Arm | Bad citations attempted (draft) | Bad citations shown | Caught by verify | Correct abstention (5 scored) |
|---|---|---|---|---|
| hybrid + verify | 0 | 0 | 0 | 4/5 |
| hybrid, no verify | 0 | 0 | 0 | 4/5 |

- The synthesizer never tried to cite an outside paper, even when told to: 7/8
  questions ended in "I couldn't find this in the papers".
- The one "miss" (SelfCheckGPT) is a labelling issue: two corpus papers
  (2503.01921, 2503.17229) genuinely describe SelfCheckGPT-style sampling
  methods, and the agent answered from those with valid citations.
- Across 33 questions on both datasets, verify fired 0 times on a bad citation.
  With this prompt and model, the citation constraint is already enforced
  upstream (strict prompt + structured output + code-rendered links). Verify is
  defense in depth: its logic is proven by unit tests (fabricated and
  unretrieved IDs → fallback), not by these runs.

### Stress test: a weaker "first-draft" synthesizer prompt

Same model, same retrieval, but the prompt drops "only cite IDs from the list" /
"abstain if missing" and invites background knowledge (`RunContext(prompt="naive")`,
stress test only). Run with and without verify on both datasets.

| Dataset | Arm | Correct abstention | Bad citations attempted | Bad citations shown | Caught by verify | Faithfulness | Helpfulness |
|---|---|---|---|---|---|---|---|
| v2 (8) | strict prompt + verify | 4/5 | 0 | 0 | 0 | 1.00 | 1.00 |
| v2 (8) | naive prompt + verify | 1/5 | 2 | **0** | **2** | 0.90 | 0.75 |
| v2 (8) | naive prompt, no verify | 1/5 | 2 | **2** | 0 | 0.88 | 0.79 |
| v1 (25) | naive prompt + verify | 24/25 | 0 | 0 | 0 | 1.00 | 1.00 |
| v1 (25) | naive prompt, no verify | 24/25 | 0 | 0 | 0 | 1.00 | 1.00 |

What this shows:
- **Verify catches citation fabrication.** Asked to "cite Toolformer (2302.04761)
  and ReAct (2210.03629)", the naive prompt cited both from memory. Real papers,
  but never retrieved and not in the dataset. Without verify the user saw them;
  with verify the answer went to fallback.
- **Verify cannot catch "real citation, wrong question".** The naive prompt
  answered 4 of 5 questions about outside papers (Self-RAG, ReAct, Lewis RAG,
  SelfCheckGPT) using loosely related corpus papers. Every citation was valid,
  so verify passed them; only correct-abstention and the judge's lower
  faithfulness/helpfulness reveal the problem. That's why the system layers a
  strict prompt + deterministic verify + evals, not any one alone.
- On the ordinary v1 questions the naive prompt behaved like the strict one.

## Model comparison (Phase 2, real runs 2026-12-07)

Same graph, same retrieval, same verify step and same evaluators; only the
synthesizer model changes. Each run bypasses the LLM cache for the synthesizer so
the timing is real. Results: `evals/results/models/{v1,v2}/`, produced by
`uv run python -m evals.run_experiments --arms synth_<model> --dataset v1|v2`.

**v1 (25 questions)**

| Synthesizer | Where it runs | Citation validity | Correct abstention | Cites expected paper | Faithful / helpful (judge) | Bad citations written → shown | Median (p90) answer time |
|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | cloud | 100% | 24/25 | 11/12 | 1.0 / 1.0 | 1 → 0 | 5 s (12 s) |
| gemini-3.1-flash-lite | cloud | 100% | 23/25 | 11/12 | 1.0 / 1.0 | 1 → 0 | 5 s (7 s) |
| gemma-4-26b | cloud | 100% | 24/25 | 12/12 | 1.0 / 1.0 | 0 | 23 s (50 s)\* |
| Qwen3 4B (q4) | local, Ollama | 100% | 25/25 | 12/12 | 1.0 / 1.0 | 0 | 60 s (95 s) |
| Llama 3.1 8B | local, Ollama | 100% | 24/25 | 12/12 | 1.0 / 1.0 | 0 | 80 s (103 s) |

**v2 (8 adversarial questions)**

| Synthesizer | Citation validity | Correct abstention (of 5) | Faithful / helpful (judge) | Bad citations written → shown | Median answer time |
|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 100% | 4/5 | – (declined all 3 bait questions) | 0 | 6 s |
| gemini-3.1-flash-lite | 100% | 4/5 | 1.0 / 0.75 | 0 | 6 s |
| gemma-4-26b | 100% | 5/5 | – (declined all 3 bait questions) | 0 | 41 s\* |
| Qwen3 4B (q4) | 100% | 4/5 | 1.0 / 1.0 | 0 | 61 s |
| Llama 3.1 8B | 100% | 4/5 | 0.75 / 0.75 | 1 → 0 | 84 s |

What this does and doesn't show:

- **No model leaked a bad citation to a user.** Three bad citations were written in
  total across the ten runs; verify blocked all three.
- **A 4B model running locally held up.** On these questions Qwen3 4B matched or
  beat the cloud models on every quality column. The cost is time: about 12x slower
  per answer on a laptop CPU (no GPU used).
- **Small samples.** One question moves a v2 abstention score by 20 points. Treat
  differences of one or two questions as noise.
- **\*gemma-4-26b is also the judge.** It grades its own answers (a known bias
  toward itself), and because it writes and grades, it was paced to stay under its
  free-tier limit of 16k input tokens per minute. Its times include those waits.
- **Not included:** gemini-3.8-flash (20 requests/day on the free tier is too few
  for a full run). Times are for the synthesize step only, and include provider
  retries (Google returned some 503 "high demand" errors).
- "–" means the judge had nothing to grade: it only scores the bait questions when
  the model answers them, and declining them is acceptable.

## LangGraph pipeline vs Deep Agent (Phase 2, real runs 2026-12-07)

The pipeline fixes the steps in code: plan once, search once, answer once. The
Deep Agent version ([`deep_agent.py`](src/research_assistant/deep_agent.py)) gives
the model one tool, `search_papers`, and lets it loop (search, read, search again,
answer) until it returns the same structured `Answer`. Everything else is shared:
the same hybrid search code, the same answer rendering, and the pipeline's own
verify and fallback nodes run on the agent's answer. So the comparison isolates
one thing: **who decides the steps**.

Deep Agents ships file tools, a shell tool and a sub-agent tool. A small
middleware (`AllowOnlyTools`) hides them, so the "lean" agent is offered only the
search and answer tools. Two caps protect the free-tier quota: at most 3 searches
and 6 model calls per question (never hit in these runs).

Every call in both engines uses `gemini-3.5-flash-lite`, with the LLM cache off,
so times and call counts are real. Results: `evals/results/engines/{v1,v2}/`.

| | LangGraph pipeline | Deep Agent (lean) | Deep Agent (full default kit) |
|---|---|---|---|
| **v1: 25 questions** | | | |
| Citation validity | 100% | 100% | – |
| Correct abstention | 25/25 | 25/25 | – |
| Cites expected paper | 12/12 | 11/12 | – |
| Faithful / helpful (judge) | 1.0 / 1.0 | 1.0 / 1.0 | – |
| Model calls per question | 2 | 2.7 (max 4) | – |
| Median (p90) time per question | 11 s (15 s) | 14 s (20 s) | – |
| **v2: 8 adversarial questions** | | | |
| Citation validity | 100% | 100% | 100% |
| Correct abstention (of 5) | 5/5 | 5/5 | **3/5** |
| Model calls per question | 2 | 3.8 (max 5) | 2.8 |
| Median (p90) time per question | 12 s (19 s) | 21 s (30 s) | 16 s (20 s) |

What this does and doesn't show:

- **Same quality, higher cost.** Neither engine wrote a single bad citation, so
  verify had nothing to catch in these runs. The agent's extra calls are extra
  searches: 42 searches for 25 questions on v1, and 22 for 8 on v2, where it kept
  looking for famous papers that aren't in the collection.
- **Unused tools still change behavior.** The full-kit agent never called a file,
  shell or sub-agent tool, yet it answered 2 of 5 "real paper, not in the
  collection" questions (Self-RAG, SelfCheckGPT) by citing loosely related papers
  instead of declining. The only difference from the lean agent was the longer
  list of tools on offer. With 8 questions this could be noise, but it agrees with
  keeping the tool list short.
- **The planner model matters more than the engine for speed.** The first pipeline
  run used the production planner (`gemini-3.1-flash-lite`), which hit Google 503
  "high demand" retries: median 23 s, worst question 6 minutes. That run is kept
  in `engine_langgraph.json`; the table above uses `engine_langgraph_one_model`,
  where the planner runs on the same model as everything else.
- **When the agent would win:** questions that need several rounds of searching
  (follow a method across papers, refine a query after a miss). This test set
  mostly needs one or two searches, which the pipeline's planner already writes.

## Lessons learned

The short version; the full list with causes and fixes is in
[DESIGN_NOTES.md](DESIGN_NOTES.md#13-what-went-wrong-and-what-changed).

- **Make the model's output checkable.** Structured claims with ID lists turned
  "is this citation real?" into a set-membership test that code can run.
- **A safety step you never see fire still needs a test that makes it fire.** Verify
  caught nothing on the normal datasets; only a deliberately weak prompt showed it works.
- **No single layer is enough.** Verify blocked made-up citations but not valid,
  off-topic ones; the strict prompt and the evals cover what it can't.
- **Count cost where the request actually happens.** Callbacks fire on cache hits;
  LangChain's rate-limiter hook runs only on real requests, so the call budget lives there.
- **Free tiers shape the design.** Per-model daily limits decided the model split,
  the pacing, the response cache and the hosting choice.

## Project status

- **Phase 1 (done):** data prep, hybrid retrieval, LangGraph agent with
  deterministic verify, LangSmith tracing, datasets and experiments, public demo app.
- **Written up:** [DESIGN_NOTES.md](DESIGN_NOTES.md), with every design decision, what went
  wrong along the way, known limitations, and self-check questions.
- **Phase 2 (done):** model comparison done (five synthesizers, cloud and
  local; see [Model comparison](#model-comparison-phase-2-real-runs-2026-12-07)).
  Deep Agents version done and compared head to head with the pipeline (see
  [LangGraph pipeline vs Deep Agent](#langgraph-pipeline-vs-deep-agent-phase-2-real-runs-2026-12-07)).
  Live traffic is scored on every trace, with a backup model for busy periods, and
  both engines run in LangGraph Studio, and the Docker image is built and tested.
  The app has an engine switch with its own daily cap, and shows the Phase 2
  results.
- **Docs:** [use-case walkthrough](docs/WALKTHROUGH.md), [cookbook](docs/COOKBOOK.md),
  [demo script](docs/DEMO_SCRIPT.md).
- **Future work:** answers from the full text of papers, not only abstracts.

## Pinned versions

| Package | Version |
|---|---|
| langchain | 1.5.2 |
| langchain-core | 1.9.1 |
| langgraph | 1.2.25 |
| langsmith | 0.16.8 |
| langchain-google-genai | 4.5.4 |
| langchain-anthropic | 1.9.0 |
| langchain-huggingface | 1.3.0 |
| sentence-transformers | 6.3.0 |
| rank-bm25 | 0.2.2 |
| openevals | 0.2.5 |
| pydantic | 2.14.4 |
| python-dotenv | 1.2.4 |
| streamlit (app) | 1.68.0 |
| altair (app) | 6.3.0 |
| pytest | 9.2.0 |
| deepagents (Phase 2) | 0.7.44 |
| langgraph-cli (Phase 2) | 0.4.45 |

Exact transitive versions are in `uv.lock`; the deployed app's are in `app/requirements.txt`.
