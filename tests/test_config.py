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


# --- backup models -------------------------------------------------------------
from langchain_core.runnables import RunnableLambda, RunnableWithFallbacks  # noqa: E402

from research_assistant.graph.resources import with_backup  # noqa: E402


class Busy(Exception):
    """Stands in for Google's 503 'high demand'."""


def busy(_):
    raise Busy("503 UNAVAILABLE")


def test_backup_answers_when_main_model_is_busy():
    seen = []
    backup = RunnableLambda(lambda x: seen.append(x) or "backup answer")
    assert with_backup(RunnableLambda(busy), backup, "planner").invoke("q") == "backup answer"
    assert seen == ["q"]  # the backup got the same input


def test_backup_is_not_called_when_main_model_answers():
    backup = RunnableLambda(busy)  # would fail the test if called
    assert with_backup(RunnableLambda(lambda x: "main answer"), backup, "planner").invoke("q") == "main answer"


def test_both_busy_raises_the_main_models_error():
    import pytest

    with pytest.raises(Busy):
        with_backup(RunnableLambda(busy), RunnableLambda(busy), "planner").invoke("q")


def test_factory_adds_a_backup_only_when_it_is_a_different_model():
    models = ModelFactory(settings(), CallBudget(5))
    assert isinstance(models.structured("ollama:a", dict, "x", backup="ollama:b").bound, RunnableWithFallbacks)
    for backup in (None, "ollama:a"):  # no backup, or the "backup" is the same model
        assert not isinstance(models.structured("ollama:a", dict, "x", backup=backup).bound, RunnableWithFallbacks)


def test_spent_budget_stops_the_backup_too():
    import pytest

    from research_assistant.budget import BudgetExceeded

    models = ModelFactory(settings(), CallBudget(0))  # nothing left: no request may be sent
    with pytest.raises(BudgetExceeded):
        models.structured("ollama:a", dict, "x", backup="ollama:b").invoke("q")
