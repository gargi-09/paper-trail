"""Cost and quota controls for model calls: a hard call cap plus per-model pacing.

Both live in LangChain's *rate limiter* hook, on purpose. In langchain-core the
rate limiter is consulted only after the response cache misses, i.e. exactly
when a real network request is about to be sent. (Callbacks, by contrast,
fire even on cache hits.) So:

- ``CallBudget``: one shared counter per process / eval arm. When the cap is
  reached the next request raises ``BudgetExceeded`` *before* anything is sent
  (fails closed). Cached replays are free and never count.
- ``BudgetedRateLimiter``: one per model (Gemini free-tier quotas are per
  project *per model*), pacing requests below that model's requests/minute
  limit, and charging the shared budget for each real request.
"""

from __future__ import annotations

import threading

from langchain_core.rate_limiters import InMemoryRateLimiter


class BudgetExceeded(RuntimeError):
    """Raised when a model request would exceed the configured cap."""


class CallBudget:
    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self.used = 0
        self._lock = threading.Lock()  # evals may run examples concurrently

    def spend(self) -> None:
        with self._lock:
            if self.used >= self.max_calls:
                raise BudgetExceeded(f"Model call cap reached ({self.max_calls}); refusing further calls.")
            self.used += 1

    def reset(self) -> None:
        with self._lock:
            self.used = 0

    @property
    def remaining(self) -> int:
        return self.max_calls - self.used


class BudgetedRateLimiter(InMemoryRateLimiter):
    """Token-bucket pacing for one model + a charge to the shared budget."""

    def __init__(self, budget: CallBudget | None, requests_per_minute: float):
        super().__init__(requests_per_second=requests_per_minute / 60.0, max_bucket_size=1)
        self.budget = budget

    def acquire(self, *, blocking: bool = True) -> bool:
        if self.budget is not None:
            self.budget.spend()  # check the cap first: never wait for a call we'll refuse
        return super().acquire(blocking=blocking)

    async def aacquire(self, *, blocking: bool = True) -> bool:
        if self.budget is not None:
            self.budget.spend()
        return await super().aacquire(blocking=blocking)
