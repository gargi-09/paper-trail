"""Tests for data prep: filters, date logic, cleaning, topic rules, sampling."""

from __future__ import annotations

import json

from research_assistant.prep import (
    clean_text,
    iter_candidates,
    paper_date,
    parse_authors,
    record_to_paper,
    sample_per_topic,
    topic_scores,
)


def make_record(**overrides):
    """A realistic snapshot record (field names match the real file)."""
    rec = {
        "id": "2405.01234",
        "submitter": "A. Author",
        "authors": "Ada Lovelace and Alan Turing",
        "title": "Reducing Hallucination in\n  Retrieval-Augmented Generation",
        "comments": None,
        "journal-ref": None,
        "doi": None,
        "report-no": None,
        "categories": "cs.CL cs.AI",
        "license": "http://creativecommons.org/licenses/by/4.0/",
        "abstract": "  We study hallucination in RAG systems.\nOur method reduces it.\n",
        "versions": [
            {"version": "v1", "created": "Thu, 2 May 2024 10:00:00 GMT"},
            {"version": "v2", "created": "Mon, 3 Feb 2025 10:00:00 GMT"},
        ],
        "update_date": "2025-02-04",
        "authors_parsed": [["Lovelace", "Ada", ""], ["Turing", "Alan", ""]],
    }
    rec.update(overrides)
    return rec


# --- cleaning ---------------------------------------------------------------
def test_clean_text_collapses_wraps():
    assert clean_text("  a\n  b \t c ") == "a b c"
    assert clean_text(None) == ""


def test_parse_authors_prefers_parsed_field():
    assert parse_authors(make_record()) == ["Ada Lovelace", "Alan Turing"]


def test_parse_authors_falls_back_to_raw_string():
    rec = make_record(authors_parsed=None, authors="A. One, B. Two and C. Three")
    assert parse_authors(rec) == ["A. One", "B. Two", "C. Three"]


# --- dates ------------------------------------------------------------------
def test_date_uses_first_version_not_update_date():
    # v1 in 2024 even though update_date is 2025.
    assert paper_date(make_record()).isoformat() == "2024-05-02"


def test_old_paper_revised_recently_is_excluded():
    # Submitted 2019, revised 2024: update_date alone would wrongly include it.
    rec = make_record(
        versions=[{"version": "v1", "created": "Tue, 1 Jan 2019 00:00:00 GMT"}],
        update_date="2024-06-01",
    )
    assert record_to_paper(rec) is None


def test_date_falls_back_to_update_date():
    assert paper_date(make_record(versions=[])).isoformat() == "2025-02-04"


# --- filters ----------------------------------------------------------------
def test_category_must_match_exactly():
    # "cs.CLX" style near-misses and other categories are rejected.
    assert record_to_paper(make_record(categories="cs.AI cs.LG")) is None
    assert record_to_paper(make_record(categories="cs.CL")) is not None


def test_paper_fields_and_url():
    p = record_to_paper(make_record())
    assert p.url == "https://arxiv.org/abs/2405.01234"
    assert p.title == "Reducing Hallucination in Retrieval-Augmented Generation"
    assert p.latest_version == "v2"
    assert p.categories == ["cs.CL", "cs.AI"]
    assert set(p.topics) == {"rag", "hallucination"}


# --- topics -----------------------------------------------------------------
def test_single_weak_mention_is_not_enough():
    # One abstract mention scores 1 < MIN_TOPIC_SCORE.
    assert topic_scores("A parser", "We briefly mention hallucination.") == {}


def test_title_mention_is_enough():
    assert "agents" in topic_scores("Agentic Workflows for QA", "We build a system.")


def test_rl_agent_does_not_count_as_llm_agent():
    assert "agents" not in topic_scores("An RL agent", "The agent explores. The agent learns.")


# --- streaming + sampling ---------------------------------------------------
def test_iter_candidates_skips_bad_lines():
    lines = [
        json.dumps(make_record()),
        "{not valid json cs.CL",
        json.dumps(make_record(id="2406.00001", categories="math.CO")),
    ]
    assert [p.id for p in iter_candidates(lines)] == ["2405.01234"]


def test_sampling_is_capped_and_deterministic():
    recs = [
        make_record(id=f"2405.{i:05d}", title=f"Agentic system {i}", abstract="We build tools.")
        for i in range(20)
    ]
    papers = list(iter_candidates(json.dumps(r) for r in recs))
    a = sample_per_topic(papers, per_topic=5, seed=1)
    b = sample_per_topic(list(reversed(papers)), per_topic=5, seed=1)
    assert len(a) == 5
    assert [p.id for p in a] == [p.id for p in b]  # input order doesn't matter
