# Trustworthy arXiv Research Assistant

A research assistant over arXiv **cs.CL** abstracts (2024–2026) on three topics:
**RAG**, **hallucination**, and **LLM agents**. It answers only from papers it
retrieved, cites arXiv IDs for every claim, and says *"I couldn't find this in
the papers"* instead of guessing.

> Status: Phase 1 in progress — data prep, retrieval, LangGraph agent, and
> tracing done; eval dataset and experiments next. Architecture, eval results, and lessons learned will be added
> here as each piece is finished (only real results from real runs).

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

# Tests
uv run pytest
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
