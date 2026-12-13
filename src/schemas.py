"""Typed graph state and Pydantic v2 models for the Talent Market Scout Agent.

LLM-bound models are consumed via ``llm.with_structured_output``; salary and
skill statistics are computed deterministically in Python, never by an LLM.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CountryCode = Literal["at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
                      "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za"]
WorkMode = Literal["onsite", "hybrid", "remote", "unspecified"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "principal", "unspecified"]
RunStatus = Literal["intake", "clarify", "planning", "fetching", "analyzing", "synthesizing", "done", "failed"]


class BaseSchema(BaseModel):
    """Strip whitespace and reject unexpected keys so LLM output stays grounded."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ClarificationCheck(BaseSchema):
    """Intake verdict: search now, or pause via ``interrupt()`` and ask one question."""

    needs_clarification: bool
    confidence: float = Field(ge=0.0, le=1.0)
    missing_fields: list[str] = Field(default_factory=list)
    question: list[str] = Field(default_factory=list)
    normalized_role: str | None = None
    location_hint: str | None = None
    reasoning: str = Field(description="Grounded sentences supporting the verdict.")

    @model_validator(mode="after")
    def _question_required(self) -> ClarificationCheck:
        if self.needs_clarification and not self.question:
            raise ValueError("needs_clarification=True requires a question")
        return self


class SearchPlan(BaseSchema):
    """One Adzuna search attempt plus fallback keywords for the broaden retry loop."""

    role: str
    country: CountryCode
    what: str = Field(description="Keywords passed to Adzuna 'what'.")
    where: str | None = Field(default=None, description="City or region for Adzuna 'where'.")
    queries: list[str] = Field(default_factory=list, description="Broader keyword variants.")
    results_per_page: int = Field(default=50, ge=1, le=50)
    max_pages: int = Field(default=2, ge=1, le=5)
    sort_by: Literal["relevance", "date", "salary"] = "relevance"
    broaden_round: int = Field(default=0, ge=0, le=2, description="Retry counter, max 2.")
    rationale: str = Field(description="Why these filters and keywords were chosen.")


class JobPosting(BaseSchema):
    """Normalized Adzuna posting; salaries are annualized in ``adzuna_tool``."""

    id: str
    title: str
    country: CountryCode
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: str | None = Field(default=None, description="ISO-8601 timestamp from Adzuna.")
    contract_time: str | None = None
    contract_type: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_is_predicted: bool = False
    redirect_url: str | None = None

    @property
    def salary_midpoint(self) -> float | None:
        """Midpoint of the disclosed range, else whichever bound exists."""
        if self.salary_min is None or self.salary_max is None:
            return self.salary_min or self.salary_max
        return (self.salary_min + self.salary_max) / 2


class SalaryStats(BaseSchema):
    """Deterministic salary statistics computed from postings in Python."""

    currency: str | None = None
    sample_size: int = Field(ge=0, description="Postings with usable salary data.")
    total_postings: int = Field(ge=0)
    disclosure_share: float = Field(ge=0.0, le=1.0)
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    minimum: float | None = None
    maximum: float | None = None


class SkillCount(BaseSchema):
    """Deduplicated skill frequency across analyzed postings."""

    skill: str
    count: int = Field(ge=1)
    share: float = Field(ge=0.0, le=1.0, description="Share of postings mentioning the skill.")


class PostingExtraction(BaseSchema):
    """Structured extraction from one posting, produced by a parallel ``Send`` batch."""

    job_id: str = Field(description="Adzuna id copied verbatim from the posting.")
    title: str
    company: str | None = None
    seniority: Seniority = "unspecified"
    work_mode: WorkMode = "unspecified"
    role_family: str | None = None
    skills: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    highlights: str | None = None
    concerns: list[str] = Field(default_factory=list)

    @field_validator("skills", "requirements")
    @classmethod
    def _dedupe(cls, values: list[str]) -> list[str]:
        unique: dict[str, str] = {}
        for value in values:
            if value.strip():
                unique.setdefault(value.strip().lower(), value.strip())
        return list(unique.values())


class BatchExtraction(BaseSchema):
    """One structured call covering several postings, each item keyed by job_id."""

    items: list[PostingExtraction]


class BriefInsight(BaseSchema):
    """One synthesised finding with its evidence strength and support."""

    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_count: int = Field(ge=0)


class RunNotes(BaseSchema):
    """Audit trail of clarifications and assumptions made during the run."""

    questions_asked: list[str]
    answers_given: list[str]
    postings_analysed: int = Field(ge=0)
    assumptions: list[str]


class MarketRecommendations(BaseSchema):
    """Actionable hiring guidance synthesized from grounded statistics and insights."""

    suggested_title: str
    salary_band: str
    lead_skills: list[str]
    nice_to_have_skills: list[str]
    notes: list[str]


class BriefNarrative(BaseSchema):
    """LLM-authored half of the brief; statistics and run notes are pinned in Python."""

    summary: str
    insights: list[BriefInsight]
    recommendations: MarketRecommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseSchema):
    """Final deliverable rendered in the Gradio UI and exported as JSON/Markdown."""

    summary: str
    insights: list[BriefInsight]
    recommendations: MarketRecommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: RunNotes
    salary: SalaryStats
    top_skills: list[SkillCount]
    markdown: str | None = Field(default=None, description="Rendered Markdown copy for export.")


class ScoutState(TypedDict, total=False):
    """LangGraph state shared by all nodes. ``analyses`` and ``errors`` use
    ``operator.add`` so parallel ``Send`` branches append instead of overwriting."""

    request: str
    clarified_request: str
    clarification: ClarificationCheck | None
    clarification_response: str | None
    search_plan: SearchPlan | None
    search_attempts: int
    postings: list[JobPosting]
    analyses: Annotated[list[PostingExtraction], operator.add]
    salary_stats: SalaryStats | None
    skill_counts: list[SkillCount]
    recommendations: MarketRecommendations | None
    brief: MarketBrief | None
    errors: Annotated[list[str], operator.add]
    status: RunStatus
