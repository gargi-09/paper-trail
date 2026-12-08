"""Usage limits for the public demo: protect a free-tier model quota.

Three layers, cheapest first:
1. Answer cache: the same question + settings is served from disk, free,
   without touching any limit.
2. Daily cap (all visitors combined): persisted per UTC date in a small JSON
   file, so restarts don't reset it. Fails closed: when the cap is reached
   ``try_reserve`` refuses, and the app offers the precomputed examples instead.
3. Per-session limit: enforced by the app (Streamlit session state).

Plus the model-call budget inside the rate limiter (research_assistant.budget),
which still caps raw model requests even if this layer has a bug.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


class DailyLimit:
    def __init__(self, limit: int, path: Path | str = Path(".cache/usage/daily.json")):
        self.limit = limit
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # Streamlit serves sessions from threads of one process

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def used_today(self) -> int:
        return int(self._read().get(_today(), 0))

    def remaining(self) -> int:
        return max(0, self.limit - self.used_today())

    def try_reserve(self) -> bool:
        """Atomically take one unit of today's allowance. False = limit reached (fail closed)."""
        with self._lock:
            data = self._read()
            today = _today()
            used = int(data.get(today, 0))
            if used >= self.limit:
                return False
            self.path.write_text(json.dumps({today: used + 1}), encoding="utf-8")  # drops old days
            return True

    def release(self) -> None:
        """Give back one unit (the question failed before answering, e.g. the provider was busy)."""
        with self._lock:
            data = self._read()
            today = _today()
            used = int(data.get(today, 0))
            if used > 0:
                self.path.write_text(json.dumps({today: used - 1}), encoding="utf-8")


class AnswerCache:
    """Disk cache of RunRecords keyed by normalized question + settings."""

    def __init__(self, directory: Path | str = Path(".cache/answers")):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(question: str, retrieval_mode: str, verify: bool, prompt: str, engine: str = "pipeline") -> str:
        norm = " ".join(question.lower().split())
        parts = [norm, retrieval_mode, verify, prompt]
        if engine != "pipeline":  # appended only for other engines, so existing pipeline entries still hit
            parts.append(engine)
        raw = json.dumps(parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> dict | None:
        p = self.dir / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, key: str, record: dict) -> None:
        (self.dir / f"{key}.json").write_text(json.dumps(record), encoding="utf-8")
