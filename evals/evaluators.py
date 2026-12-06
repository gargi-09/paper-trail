"""Evaluators for the research assistant.

Code evaluators (deterministic, free, run on every example):
  citation_validity      1 if the user was shown NO bad citation (every cited ID
                         was retrieved and exists). An abstention shows no
                         citations, so it scores 1: nothing false was shown.
  hallucinated_citations count of bad cited IDs shown to the user.
  attempted_bad_citations count of bad IDs in the model's draft (before verify);
                         attempted - shown = what verify caught.
  correct_abstention     1 if the agent abstained exactly when it should.
  cites_expected_papers  answerable/multi only: cited >= min_relevant_cited of
                         the expected papers (None for abstain categories).

LLM-as-judge (one call per *answered* example; skipped for abstentions):
  faithfulness           are all claims supported by the cited abstracts? (0-1)
  helpfulness            does the answer actually address the question? (0-1)

Why both kinds: code evaluators check structure we can define exactly
(citations, abstention). Whether a sentence is *supported* by an abstract is a
judgment call, which is what an LLM judge is for. We keep the judge cheap and
narrow, and never let it override the deterministic checks.

Evaluator signatures follow LangSmith's convention: parameters named
``inputs``, ``outputs``, ``reference_outputs`` are filled in by ``evaluate()``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from research_assistant.corpus import Corpus

ABSTAINED = {"fallback", "abstained_by_model"}


def _bad(ids: list[str], outputs: dict, corpus: Corpus) -> list[str]:
    retrieved = set(outputs.get("retrieved_ids", []))
    return [c for c in ids if c not in retrieved or not corpus.exists(c)]


def _bad_citations(outputs: dict, corpus: Corpus) -> list[str]:
    """Bad IDs actually SHOWN to the user (after verify/fallback)."""
    return _bad(outputs.get("citations", []), outputs, corpus)


def make_code_evaluators(corpus: Corpus) -> list:
    def citation_validity(outputs: dict) -> dict:
        bad = _bad_citations(outputs, corpus)
        return {"key": "citation_validity", "score": int(not bad),
                "comment": f"bad: {bad}" if bad else "all shown citations valid"}

    def hallucinated_citations(outputs: dict) -> dict:
        bad = _bad_citations(outputs, corpus)
        return {"key": "hallucinated_citations", "score": len(bad), "comment": str(bad)}

    def attempted_bad_citations(outputs: dict) -> dict:
        # Bad IDs in the model's DRAFT, before verify. attempted - shown = caught by verify.
        bad = _bad(outputs.get("draft_citations", []), outputs, corpus)
        return {"key": "attempted_bad_citations", "score": len(bad), "comment": str(bad)}

    def correct_abstention(outputs: dict, reference_outputs: dict) -> dict:
        abstained = outputs.get("status") in ABSTAINED
        if reference_outputs["should_abstain"] is None:  # either behavior acceptable
            return {"key": "correct_abstention", "score": None, "comment": f"not scored; abstained={abstained}"}
        should = bool(reference_outputs["should_abstain"])
        return {"key": "correct_abstention", "score": int(abstained == should),
                "comment": f"abstained={abstained}, should_abstain={should}"}

    def cites_expected_papers(outputs: dict, reference_outputs: dict) -> dict:
        if reference_outputs["should_abstain"] is not False or not reference_outputs["relevant_ids"]:
            return {"key": "cites_expected_papers", "score": None, "comment": "n/a (no expected papers)"}
        hit = set(outputs.get("citations", [])) & set(reference_outputs["relevant_ids"])
        need = reference_outputs["min_relevant_cited"]
        return {"key": "cites_expected_papers", "score": int(len(hit) >= need),
                "comment": f"cited {sorted(hit)} of expected {reference_outputs['relevant_ids']} (need {need})"}

    return [citation_validity, hallucinated_citations, attempted_bad_citations,
            correct_abstention, cites_expected_papers]


# --- LLM-as-judge -------------------------------------------------------------
class JudgeScores(BaseModel):
    faithfulness_reasoning: str = Field(description="Check each claim against the cited abstracts.")
    faithfulness: float = Field(ge=0, le=1, description="1 = every claim is supported by its cited abstracts; 0 = mostly unsupported.")
    helpfulness_reasoning: str = Field(description="Does the answer address what was asked?")
    helpfulness: float = Field(ge=0, le=1, description="1 = directly and fully answers the question; 0 = does not address it.")


JUDGE_SYSTEM = """You are grading an AI research assistant's answer. You will see the question, the answer (a list of claims with arXiv citations), and the abstracts of the cited papers.

Faithfulness: judge ONLY against the cited abstracts shown. A claim is supported if its cited abstract(s) state or directly imply it. A citation to a paper marked "(NOT FOUND)" supports nothing.
Helpfulness: does the answer address the user's actual question, at a useful level of detail for abstracts-only evidence?

Reason first, then score. Use 1.0, 0.75, 0.5, 0.25, or 0.0."""


def make_judge_evaluator(corpus: Corpus, judge_runnable: Any):
    """``judge_runnable`` = chat_model.with_structured_output(JudgeScores)."""

    def llm_judge(inputs: dict, outputs: dict) -> dict:
        if outputs.get("status") in ABSTAINED or not outputs.get("citations"):
            return {"results": []}  # nothing to judge; abstention is scored by code
        cited = []
        for cid in outputs["citations"]:
            p = corpus.get(cid)
            cited.append(f"[{cid}] {p.title}\n{p.abstract}" if p else f"[{cid}] (NOT FOUND)")
        scores: JudgeScores = judge_runnable.invoke([
            ("system", JUDGE_SYSTEM),
            ("human", f"Question: {inputs['question']}\n\nAnswer:\n{outputs['final_answer']}\n\n"
                      f"Cited abstracts:\n\n" + "\n\n".join(cited)),
        ])
        return {"results": [
            {"key": "faithfulness", "score": scores.faithfulness, "comment": scores.faithfulness_reasoning},
            {"key": "helpfulness", "score": scores.helpfulness, "comment": scores.helpfulness_reasoning},
        ]}

    return llm_judge
