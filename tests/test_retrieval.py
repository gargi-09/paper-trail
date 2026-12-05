"""Tests for BM25, the embedding cache, and reciprocal rank fusion.

Uses LangChain's DeterministicFakeEmbedding so tests never download a model.
"""

from __future__ import annotations

import numpy as np
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from research_assistant.corpus import PaperRecord
from research_assistant.retrieval import (
    BM25Index,
    DenseIndex,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from research_assistant.retrieval.bm25 import tokenize


def paper(pid: str, title: str, abstract: str = "") -> PaperRecord:
    return PaperRecord(
        id=pid, title=title, abstract=abstract, authors=(), categories=("cs.CL",),
        date="2025-01-01", url=f"https://arxiv.org/abs/{pid}", license=None,
        latest_version="v1", topics=(), primary_topic="",
    )


PAPERS = [
    paper("2401.00001", "Self-RAG: learning to retrieve and critique", "retrieval augmented generation"),
    paper("2401.00002", "Detecting hallucination in summarization", "faithfulness of summaries"),
    paper("2401.00003", "Tool-calling LLM agents for web tasks", "agentic browsing benchmark"),
]


# --- tokenizer / BM25 -------------------------------------------------------
def test_tokenize_keeps_and_splits_hyphenated_terms():
    toks = tokenize("Self-RAG and retrieval-augmented GPT-4o")
    assert "self-rag" in toks and "rag" in toks and "augmented" in toks and "gpt-4o" in toks
    assert "and" not in toks


def test_bm25_finds_exact_term():
    idx = BM25Index(PAPERS)
    assert idx.search("Self-RAG", k=1)[0][0] == "2401.00001"


def test_bm25_returns_nothing_for_unknown_terms():
    assert BM25Index(PAPERS).search("quantum chromodynamics") == []


# --- RRF --------------------------------------------------------------------
def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion({"a": ["x", "y", "z"], "b": ["y", "x", "w"]})
    ids = [r.id for r in fused]
    assert set(ids[:2]) == {"x", "y"}  # in both lists -> top
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert ids[-1] in {"z", "w"}


def test_rrf_records_ranks_per_list():
    fused = reciprocal_rank_fusion({"bm25:q0": ["x"], "dense:q0": ["y", "x"]})
    x = next(r for r in fused if r.id == "x")
    assert x.ranks == {"bm25:q0": 1, "dense:q0": 2}


# --- dense cache ------------------------------------------------------------
def test_dense_index_caches_and_only_embeds_new_papers(tmp_path):
    emb = DeterministicFakeEmbedding(size=16)
    first = DenseIndex(PAPERS[:2], emb, "fake:test", cache_dir=tmp_path)
    assert first.newly_embedded == 2
    second = DenseIndex(PAPERS, emb, "fake:test", cache_dir=tmp_path)
    assert second.newly_embedded == 1  # only the added paper
    np.testing.assert_allclose(second.matrix[:2], first.matrix)


def test_different_models_use_separate_caches(tmp_path):
    emb = DeterministicFakeEmbedding(size=16)
    DenseIndex(PAPERS, emb, "fake:model-a", cache_dir=tmp_path)
    other = DenseIndex(PAPERS, emb, "fake:model-b", cache_dir=tmp_path)
    assert other.newly_embedded == 3


def test_dense_search_returns_exact_text_match_first(tmp_path):
    # The fake embedding is deterministic per text, so the identical text wins.
    emb = DeterministicFakeEmbedding(size=32)
    idx = DenseIndex(PAPERS, emb, "fake:test", cache_dir=tmp_path)
    assert idx.search(PAPERS[2].search_text, k=1)[0][0] == "2401.00003"


# --- hybrid -----------------------------------------------------------------
def test_hybrid_modes(tmp_path):
    bm25 = BM25Index(PAPERS)
    dense = DenseIndex(PAPERS, DeterministicFakeEmbedding(size=16), "fake:test", cache_dir=tmp_path)
    r = HybridRetriever(bm25, dense)
    kw = r.search(["Self-RAG"], k=3, mode="keyword")
    assert kw[0].id == "2401.00001" and all(k.startswith("bm25") for k in kw[0].ranks)
    hy = r.search(["Self-RAG", "hallucination"], k=3, mode="hybrid")
    assert {"2401.00001", "2401.00002"} <= {p.id for p in hy}


def test_keyword_only_retriever_rejects_dense_mode():
    with pytest.raises(ValueError):
        HybridRetriever(BM25Index(PAPERS)).search(["x"], mode="hybrid")
