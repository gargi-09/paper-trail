"""All runtime configuration, read from environment variables (.env in dev).

Keys never appear in code: LangChain's provider packages read GOOGLE_API_KEY /
ANTHROPIC_API_KEY themselves, and LangSmith reads LANGSMITH_* itself. This
module only holds the knobs *we* choose (which model per role, budget, k).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # no-op in production, where real env vars are set


@dataclass(frozen=True)
class Settings:
    planner_model: str
    synth_model: str
    judge_model: str
    embeddings: str
    max_model_calls: int
    corpus_path: Path
    top_k: int  # papers handed to the synthesizer

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            planner_model=os.getenv("PLANNER_MODEL", "google_genai:gemini-3.5-flash-lite"),
            synth_model=os.getenv("SYNTH_MODEL", "google_genai:gemini-3.8-flash"),
            judge_model=os.getenv("JUDGE_MODEL", "google_genai:gemini-3.5-flash-lite"),
            embeddings=os.getenv("EMBEDDINGS", "hf:BAAI/bge-small-en-v1.5"),
            max_model_calls=int(os.getenv("MAX_MODEL_CALLS", "150")),
            corpus_path=Path(os.getenv("CORPUS_PATH", "data/papers.jsonl")),
            top_k=int(os.getenv("TOP_K", "8")),
        )
