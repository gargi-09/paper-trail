"""A small on-disk LLM response cache for eval runs (LangChain ``BaseCache``).

Why: with free-tier quotas of tens of requests per day, re-running experiments
must not re-buy identical answers. LangChain checks the cache *before* the
rate limiter, so cache hits cost nothing and don't touch the call budget.

It also makes experiments better controlled: arms that send the same prompt
(e.g. the planner, or the synthesizer in verify vs. no-verify) replay the exact
same response, so any score difference comes from the changed component, not
from sampling noise.

Key = sha256(model/params string + serialized prompt). Changing the model,
the prompt, or the retrieved papers changes the key, so stale answers are
never reused for a different input.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, Generation

DEFAULT_DIR = Path(".cache/llm")
_ALLOWED = [ChatGeneration, ChatGenerationChunk, Generation, AIMessage, AIMessageChunk]


class DiskLLMCache(BaseCache):
    def __init__(self, directory: Path | str = DEFAULT_DIR):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, prompt: str, llm_string: str) -> Path:
        digest = hashlib.sha256(f"{llm_string}\x00{prompt}".encode("utf-8")).hexdigest()
        return self.dir / f"{digest}.json"

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        path = self._path(prompt, llm_string)
        if not path.exists():
            self.misses += 1
            return None
        self.hits += 1
        # Only rebuild model-response classes from disk, nothing else.
        return [loads(g, allowed_objects=_ALLOWED) for g in json.loads(path.read_text(encoding="utf-8"))]

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        path = self._path(prompt, llm_string)
        path.write_text(json.dumps([dumps(g) for g in return_val]), encoding="utf-8")

    def clear(self, **kwargs: Any) -> None:
        for p in self.dir.glob("*.json"):
            p.unlink()
