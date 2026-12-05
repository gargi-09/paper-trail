"""Dense retrieval with a swappable embedding model and an on-disk cache.

- ``make_embeddings("hf:BAAI/bge-small-en-v1.5")`` or ``"google:gemini-embedding-2"``
  returns a standard LangChain ``Embeddings`` object, so any provider can be
  swapped in with one env var (``EMBEDDINGS``).
- Vectors are cached per model under ``.cache/embeddings/<model>/``, keyed by
  paper ID + a hash of the text. Adding papers later only embeds the new ones;
  switching models never mixes vectors from two models (separate folders).
- Search is brute-force cosine similarity in numpy. For a few thousand
  abstracts that's ~1 ms and needs no vector database.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from langchain_core.embeddings import Embeddings

from research_assistant.corpus import PaperRecord

DEFAULT_CACHE_DIR = Path(".cache/embeddings")


def make_embeddings(spec: str) -> Embeddings:
    """Build an Embeddings object from "<provider>:<model>"."""
    provider, _, model = spec.partition(":")
    if provider == "hf":
        from langchain_huggingface import HuggingFaceEmbeddings

        # normalize -> dot product == cosine similarity
        return HuggingFaceEmbeddings(model_name=model, encode_kwargs={"normalize_embeddings": True})
    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=model)
    raise ValueError(f"Unknown embeddings provider in {spec!r}; use 'hf:<model>' or 'google:<model>'")


def cache_key(paper: PaperRecord) -> str:
    """ID + short text hash: if an abstract ever changes, it gets re-embedded."""
    digest = hashlib.sha1(paper.search_text.encode("utf-8")).hexdigest()[:10]
    return f"{paper.id}:{digest}"


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class DenseIndex:
    def __init__(
        self,
        papers: Sequence[PaperRecord],
        embeddings: Embeddings,
        model_spec: str,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        batch_size: int = 256,
    ):
        self.ids = [p.id for p in papers]
        self.embeddings = embeddings
        self.model_spec = model_spec
        # One folder per model, so vectors from different models never mix.
        self.cache_folder = Path(cache_dir) / re.sub(r"[^A-Za-z0-9_.-]+", "_", model_spec)
        self.newly_embedded = 0
        self.matrix = self._load_or_build(papers, batch_size)

    def _load_or_build(self, papers: Sequence[PaperRecord], batch_size: int) -> np.ndarray:
        """Load cached vectors, embed only what's missing, save, return the matrix."""
        folder = self.cache_folder
        folder.mkdir(parents=True, exist_ok=True)
        vec_path, key_path = folder / "vectors.npy", folder / "keys.json"

        cache: dict[str, np.ndarray] = {}
        if vec_path.exists() and key_path.exists():
            keys = json.loads(key_path.read_text(encoding="utf-8"))
            cache = dict(zip(keys, np.load(vec_path)))

        wanted = [cache_key(p) for p in papers]
        missing = [(k, p) for k, p in zip(wanted, papers) if k not in cache]
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            vecs = self.embeddings.embed_documents([p.search_text for _, p in batch])
            for (k, _), v in zip(batch, vecs):
                cache[k] = np.asarray(v, dtype=np.float32)
            print(f"  embedded {min(start + batch_size, len(missing))}/{len(missing)} new papers")
        self.newly_embedded = len(missing)

        if missing:  # persist everything (also keeps vectors of papers not in this corpus)
            all_keys = list(cache)
            np.save(vec_path, np.stack([cache[k] for k in all_keys]))
            key_path.write_text(json.dumps(all_keys), encoding="utf-8")

        if not wanted:
            return np.zeros((0, 1), dtype=np.float32)
        return _normalize(np.stack([cache[k] for k in wanted]))

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return up to k (paper_id, cosine similarity) pairs, best first."""
        if not self.ids:
            return []
        q = _normalize(np.asarray(self.embeddings.embed_query(query), dtype=np.float32))
        sims = self.matrix @ q
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]
