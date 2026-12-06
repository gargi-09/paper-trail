# Trustworthy arXiv Research Assistant

A research assistant over arXiv **cs.CL** abstracts (2024–2026) on three topics:
**RAG**, **hallucination**, and **LLM agents**. It answers only from papers it
retrieved, cites arXiv IDs for every claim, and says *"I couldn't find this in
the papers"* instead of guessing.

> Status: Phase 1 in progress: data prep, retrieval, LangGraph agent, tracing,
> evals and a local demo app are done; deployment and write-ups are next. Only real
> results from real runs are reported here.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned.

```powershell
uv sync --all-extras          # creates .venv from uv.lock
copy .env.example .env         # then fill in keys (never commit .env)
```

Place the Kaggle file `arxiv-metadata-oai-snapshot.json` (Cornell University,
CC0) in `./data/`.

## Pipeline

```powershell
# 1. Stream the snapshot -> data/papers.jsonl (+ data/prep_report.json)
uv run python scripts/prep_data.py --per-topic 600

# 2. Build/load retrieval indexes and compare keyword / dense / hybrid search
uv run python scripts/search_demo.py "multi-agent debate to reduce hallucination"

# 3. Ask a question (traced to LangSmith when LANGSMITH_TRACING=true)
uv run python -m research_assistant.cli "How can multi-agent debate reduce hallucination?"
uv run python -m research_assistant.cli --mode keyword --no-verify "..."   # experiment arms

# 4. Validate the eval dataset locally (add --upload to create it in LangSmith once)
uv run python -m evals.dataset

# Tests
uv run pytest
```

## Demo app (Streamlit)

```powershell
uv run python scripts/build_examples.py      # re-record app/examples.json (uses the LLM cache)
uv run streamlit run app/streamlit_app.py
```

Three tabs:

- **Ask**: pick one of 7 recorded example runs (always free), or ask your own question.
- **Eval results**: the numbers below, plus a chart of what the verify step catches.
- **How it works**: the graph, drawn from `graph.get_graph()`.

Every answer comes with a *"Why you can trust this"* panel:

- the path the run took through the graph, highlighted on the diagram
- the 4 verify checks, each pass/fail
- the retrieved papers with their keyword and embedding ranks
- the model's draft claims before verification
- per-node timings from `graph.stream(stream_mode="updates")`

Live questions are limited so the public demo can't exhaust the free model tier.
The examples keep working when a limit is hit. The limits, cheapest first:

| Layer | What it does |
|---|---|
| Answer cache | A repeated question (any case or spacing) is served from disk, free |
| Daily cap | Shared by all visitors (`APP_DAILY_LIMIT`, default 40); persisted, so a restart doesn't reset it |
| Session cap | `APP_SESSION_LIMIT` live questions per visitor session (default 5) |
| Call budget | The hard model-call budget inside the rate limiter |

Live runs are traced to LangSmith with the tag `source:app`.

### Deploying (Streamlit Community Cloud, free)

Hugging Face Docker Spaces need a paid plan, so the public app runs on Streamlit
Community Cloud. Their docs list about 2.7 GB RAM, Python 3.12, sleep after 12 h
without traffic, and a public app allowed even from a private repo.

What makes it deployable:

- **`app/requirements.txt`**: Cloud uses the dependency file next to the
  entrypoint before the root `uv.lock`. It pins **CPU-only torch** through
  `--find-links`, which avoids ~2.5 GB of unused CUDA libraries. It is resolved
  for Linux and tested in a clean venv.
- **Committed data**: the 1,800-paper corpus (`data/papers.jsonl`, 3.2 MB) and its
  embedding vectors (2.7 MB). arXiv metadata, abstracts included, is CC0.
- **Secrets**: the app copies Streamlit secrets into environment variables, so
  the same config code works locally (`.env`) and in the cloud.

Steps:

1. Push the repo to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), sign in with GitHub. Choose
   **Create app → Deploy a public app from GitHub**, pick the repo and branch
   `main`, and set the file path to `app/streamlit_app.py`.
3. Under **Advanced settings**, pick Python 3.12 and paste the secrets (TOML, values
   from your `.env`):

   ```toml
   GOOGLE_API_KEY = "..."          # from a Google project with NO billing linked
   PLANNER_MODEL = "google_genai:gemini-3.1-flash-lite"
   SYNTH_MODEL = "google_genai:gemini-3.5-flash-lite"
   MODEL_RPM = "gemini-3.1-flash-lite=12,gemini-3.5-flash-lite=12"
   MAX_MODEL_CALLS = "100"         # per process per day; a live question uses 2
   APP_DAILY_LIMIT = "40"
   APP_SESSION_LIMIT = "5"
   LANGSMITH_TRACING = "true"
   LANGSMITH_API_KEY = "..."
   LANGSMITH_AGENT_ID = "..."
   LANGSMITH_AGENT_ENVIRONMENT = "local"
   ```

4. Deploy. If the repo is private, set the app to **public** in its sharing settings.

**Limits on a host whose disk can be wiped:** the daily counter lives on the
container's disk, so a restart (deploy, or waking from sleep) resets it. The hard
backstop is the key itself: a key from an unbilled project can only be
rate-limited (429), never billed.

**Docker** (same requirements, for Phase 2 comparisons):

```powershell
docker build -t paper-trail .
docker run --rm -p 8501:8501 --env-file .env paper-trail
```

### Data prep (real run, 2026-12-05)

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

## Eval results (Phase 1, real run 2026-12-05)

Dataset `arxiv-research-assistant-v1`: 25 examples: 7 answerable, 5 multi-paper,
4 out-of-scope, 4 fake-paper, 5 full-text-detail. Models: planner
`gemini-3.1-flash-lite`, synthesizer `gemini-3.5-flash-lite`, judge
`gemma-4-26b-a4b-it` (a different model family, to limit self-preference).
Every arm: 25/25 examples, 0 errors. Run with `uv run python -m evals.run_experiments`;
raw rows in `evals/results/*.json`.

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
| pytest | 9.2.0 |
| deepagents (Phase 2) | 0.7.44 |
| langgraph-cli (Phase 2) | 0.4.45 |

Exact transitive versions are in `uv.lock`.
