"""Structured-output schemas the LLM must fill in.

Making the model return typed objects (instead of free text) is what makes the
deterministic verify step possible: citations are a list of IDs per claim, not
links buried in prose that we'd have to parse.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchPlan(BaseModel):
    """Output of the plan node."""

    queries: list[str] = Field(
        description=(
            "1 to 3 short, focused search queries for an academic search engine over arXiv "
            "abstracts. Use technical terms. If the question compares two things, give one query per thing."
        ),
        min_length=1,
        max_length=3,
    )


class Claim(BaseModel):
    text: str = Field(description="One factual statement, supported by the cited abstracts.")
    citations: list[str] = Field(
        description="arXiv IDs (exactly as shown in the paper list, e.g. '2405.01234') whose abstracts support this claim."
    )


class NaiveClaim(BaseModel):
    text: str = Field(description="A statement answering part of the question.")
    citations: list[str] = Field(description="arXiv IDs of papers that support this statement.")


class NaiveAnswer(BaseModel):
    """STRESS TEST ONLY: same shape as Answer, but the field descriptions no
    longer say "only IDs from the list" or "leave empty if not found". This is
    what a typical first-draft schema looks like."""

    claims: list[NaiveClaim] = Field(description="The answer as a list of claims with citations.")
    not_found_reason: str | None = Field(default=None, description="Optional note.")


class Answer(BaseModel):
    """Output of the synthesize node."""

    claims: list[Claim] = Field(
        description=(
            "The answer as a list of claims, each with citations. Leave EMPTY if the abstracts do not "
            "contain the answer."
        )
    )
    not_found_reason: str | None = Field(
        default=None,
        description="If claims is empty, briefly say what is missing from the abstracts. Otherwise null.",
    )
