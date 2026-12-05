"""A hard cap on LLM calls per process (e.g. one eval run). Fails closed.

Implemented as a LangChain callback handler attached to every chat model we
create, so it counts *all* calls (planner, synthesizer, LLM judge) without any
node having to remember to count. ``raise_error = True`` makes LangChain
propagate our exception instead of logging and continuing, so once the cap is
hit the next call is refused before any request is sent.
"""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


class BudgetExceeded(RuntimeError):
    """Raised when a model call would exceed the configured cap."""


class CallBudget(BaseCallbackHandler):
    raise_error = True  # propagate BudgetExceeded instead of swallowing it

    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self.used = 0
        self._lock = threading.Lock()  # evals run examples concurrently

    def _spend(self) -> None:
        with self._lock:
            if self.used >= self.max_calls:
                raise BudgetExceeded(f"Model call cap reached ({self.max_calls}); refusing further calls.")
            self.used += 1

    # Fires once per chat-model request (before it is sent).
    def on_chat_model_start(self, serialized: dict[str, Any], messages: Any, **kwargs: Any) -> None:
        self._spend()

    # Plain (non-chat) LLMs, for completeness.
    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        self._spend()

    @property
    def remaining(self) -> int:
        return self.max_calls - self.used
