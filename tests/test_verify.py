"""Unit tests for the deterministic verifier (the heart of the trust story)."""

from __future__ import annotations

from research_assistant.graph.nodes.verify import normalize_id, verify_answer

REAL = {"2405.00001", "2405.00002", "2405.00003"}  # papers in the dataset
RETRIEVED = {"2405.00001", "2405.00002"}  # what this run retrieved


def run(claims):
    return verify_answer(claims, RETRIEVED, REAL.__contains__)


def claim(*ids, text="x"):
    return {"text": text, "citations": list(ids)}


def codes(result):
    return sorted(e.split(":")[0] for e in result["errors"])


def test_valid_answer_passes():
    r = run([claim("2405.00001"), claim("2405.00001", "2405.00002")])
    assert r["passed"] and r["errors"] == []
    assert r["cited_ids"] == ["2405.00001", "2405.00002"]


def test_no_claims_fails():
    r = run([])
    assert not r["passed"] and codes(r) == ["no_claims"]


def test_claim_without_citation_fails():
    r = run([claim("2405.00001"), claim()])
    assert not r["passed"] and codes(r) == ["uncited_claim"]


def test_all_claims_uncited_fails_twice():
    r = run([claim()])
    assert codes(r) == ["no_citations", "uncited_claim"]


def test_real_but_not_retrieved_fails():
    # 2405.00003 exists, but the model never saw its abstract in this run.
    r = run([claim("2405.00003")])
    assert not r["passed"] and codes(r) == ["not_retrieved"]


def test_fabricated_id_fails_both_checks():
    r = run([claim("2499.99999")])
    assert not r["passed"] and codes(r) == ["nonexistent_id", "not_retrieved"]


def test_one_bad_citation_fails_whole_answer():
    r = run([claim("2405.00001"), claim("2499.99999")])
    assert not r["passed"]


def test_id_formatting_is_normalized_not_guessed():
    assert normalize_id(" arXiv:2405.00001v3 ") == "2405.00001"
    assert normalize_id("https://arxiv.org/abs/2405.00002") == "2405.00002"
    assert run([claim("arXiv:2405.00001v2")])["passed"]
    # A near-miss is NOT corrected to a real ID.
    assert not run([claim("2405.0001")])["passed"]


def test_verifier_is_deterministic():
    claims = [claim("2405.00001"), claim("2499.99999")]
    assert run(claims) == run(claims)
