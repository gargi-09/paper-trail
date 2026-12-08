"""Pacing rules and the per-model cache switch used by the model comparison."""

from __future__ import annotations

from dataclasses import replace

from research_assistant.budget import CallBudget
from research_assistant.config import LOCAL_RPM, Settings
from research_assistant.graph.resources import ModelFactory


def settings() -> Settings:
    return replace(Settings.from_env(), model_rpm={"gemini-3.5-flash-lite": 12.0}, default_rpm=4.0)


def test_rpm_for_listed_cloud_local_and_unlisted_models():
    s = settings()
    assert s.rpm_for("google_genai:gemini-3.5-flash-lite") == 12.0  # listed
    assert s.rpm_for("google_genai:some-new-model") == 4.0  # unlisted cloud model: cautious default
    assert s.rpm_for("ollama:llama3.1:8b") == LOCAL_RPM  # local: no provider quota


def test_use_cache_false_sets_cache_off_on_that_model_only():
    models = ModelFactory(settings(), CallBudget(5))
    cached = models.structured("ollama:llama3.1:8b", dict, "x")
    uncached = models.structured("ollama:llama3.1:8b", dict, "y", use_cache=False)

    def chat_model(runnable):  # dig the chat model out of the structured-output chain
        seen = [runnable]
        while seen:
            r = seen.pop()
            if hasattr(r, "cache") and hasattr(r, "rate_limiter"):
                return r
            for attr in ("bound", "first", "steps", "middle"):
                v = getattr(r, attr, None)
                seen.extend(v if isinstance(v, list) else [v] if v is not None else [])
        raise AssertionError("no chat model found")

    assert chat_model(cached).cache is None  # uses the global cache
    assert chat_model(uncached).cache is False  # bypasses it


def test_unit_tests_do_not_send_traces_to_langsmith():
    # .env turns tracing on for real runs; tests/conftest.py turns it off here.
    from langsmith.utils import tracing_is_enabled

    import research_assistant.config  # noqa: F401  (loads .env)

    assert not tracing_is_enabled()
