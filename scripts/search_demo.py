"""Build (or load) the retrieval indexes and compare keyword vs dense vs hybrid.

Usage:
    uv run python scripts/search_demo.py "how do agents use tools" "Self-RAG critique tokens"

The first run downloads the embedding model and embeds the corpus (cached in
.cache/); later runs load from cache in seconds.
"""

from __future__ import annotations

import os
import sys
import time

from dotenv import load_dotenv

from research_assistant.corpus import Corpus
from research_assistant.retrieval import BM25Index, DenseIndex, HybridRetriever, make_embeddings

DEFAULT_QUERIES = [
    "Self-RAG reflection tokens",
    "detecting hallucinations without external knowledge",
    "benchmarks for LLM agents that use web browsers",
]


def main() -> None:
    load_dotenv()
    queries = sys.argv[1:] or DEFAULT_QUERIES
    spec = os.getenv("EMBEDDINGS", "hf:BAAI/bge-small-en-v1.5")

    corpus = Corpus.load()
    t0 = time.perf_counter()
    bm25 = BM25Index(corpus.papers)
    t1 = time.perf_counter()
    dense = DenseIndex(corpus.papers, make_embeddings(spec), spec)
    t2 = time.perf_counter()
    print(f"corpus={len(corpus)} papers | bm25 build {t1 - t0:.1f}s | "
          f"dense ({spec}) {t2 - t1:.1f}s, newly embedded={dense.newly_embedded}")

    retriever = HybridRetriever(bm25, dense)
    for q in queries:
        print(f"\n### {q}")
        for mode in ("keyword", "dense", "hybrid"):
            print(f"  [{mode}]")
            for r in retriever.search([q], k=3, mode=mode):
                print(f"    {r.id}  {corpus.get(r.id).title[:85]}")


if __name__ == "__main__":
    main()
