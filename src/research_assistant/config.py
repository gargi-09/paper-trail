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

LOCAL_PROVIDERS = {"ollama"}
LOCAL_RPM = 600.0  # effectively unpaced; the call budget still applies


@dataclass(frozen=True)
class Settings:
    planner_model: str
    synth_model: str
    judge_model: str
    embeddings: str
    max_model_calls: int
    corpus_path: Path
    top_k: int  # papers handed to the synthesizer
    # Requests/minute to pace each model at, e.g. "gemini-3.8-flash=4,gemini-3.5-flash-lite=12".
    # Keep these below the provider's limit (free-tier limits are per model).
    model_rpm: dict[str, float]
    default_rpm: float
    # Retries on transient provider errors (Google's 503 "high demand"), with backoff.
    max_retries: int = 4
    # Backup models: used only when the main model fails (busy or out of quota). Free-tier
    # models are served from separate capacity, so one is often up while the other is busy.
    planner_backup: str | None = None
    synth_backup: str | None = None

    def rpm_for(self, spec: str) -> float:
        provider, _, model = spec.partition(":")
        if model in self.model_rpm:
            return self.model_rpm[model]
        # A local model (Ollama) has no provider quota; it's only limited by the machine.
        return LOCAL_RPM if provider in LOCAL_PROVIDERS else self.default_rpm

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            planner_model=os.getenv("PLANNER_MODEL", "google_genai:gemini-3.1-flash-lite"),
            synth_model=os.getenv("SYNTH_MODEL", "google_genai:gemini-3.5-flash-lite"),
            judge_model=os.getenv("JUDGE_MODEL", "google_genai:gemma-4-26b-a4b-it"),
            embeddings=os.getenv("EMBEDDINGS", "hf:BAAI/bge-small-en-v1.5"),
            max_model_calls=int(os.getenv("MAX_MODEL_CALLS", "150")),
            corpus_path=Path(os.getenv("CORPUS_PATH", "data/papers.jsonl")),
            top_k=int(os.getenv("TOP_K", "8")),
            model_rpm=_parse_rpm(os.getenv("MODEL_RPM", "gemini-3.1-flash-lite=12,gemini-3.5-flash-lite=12,gemma-4-26b-a4b-it=8,gemini-3.8-flash=4")),
            default_rpm=float(os.getenv("DEFAULT_RPM", "4")),
            max_retries=int(os.getenv("MODEL_MAX_RETRIES", "4")),
            planner_backup=os.getenv("PLANNER_BACKUP_MODEL", "google_genai:gemini-3.5-flash-lite") or None,
            synth_backup=os.getenv("SYNTH_BACKUP_MODEL", "google_genai:gemini-3.1-flash-lite") or None,
        )


def _parse_rpm(raw: str) -> dict[str, float]:
    pairs = (item.split("=", 1) for item in raw.split(",") if "=" in item)
    return {k.strip(): float(v) for k, v in pairs}
