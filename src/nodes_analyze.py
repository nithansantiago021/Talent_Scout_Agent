"""Parallel extraction batches, deterministic analytics, and brief synthesis.

Salary and skill numbers are computed here in Python and pinned onto the final
``MarketBrief`` so the LLM can never drift from the grounded statistics.
"""

from __future__ import annotations

import statistics
from typing import Any

from langgraph.types import Send

from src.nodes_intake import get_llm
from src.prompts import build_extraction_messages, build_synthesis_messages
from src.schemas import (
    JobPosting,
    MarketBrief,
    PostingExtraction,
    SalaryStats,
    ScoutState,
    SkillCount,
)

EXTRACT_NODE = "extract_batch"


def fanout_batches(state: ScoutState, batch_size: int = 12) -> list[Send]:
    """Split postings into ``Send`` fan-out tasks for parallel extraction."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    postings = state.get("postings") or []
    return [
        Send(EXTRACT_NODE, {"batch": postings[start:start + batch_size]})
        for start in range(0, len(postings), batch_size)
    ]


def extract_batch_node(state: dict[str, Any]) -> dict[str, Any]:
    """Extract every posting in one batch; a bad posting only costs its own item."""
    batch: list[JobPosting] = state.get("batch") or []
    try:
        structured = get_llm().with_structured_output(PostingExtraction)
    except Exception as exc:
        return {"analyses": [], "errors": [f"Extraction setup failed: {exc}"]}
    extracted: list[PostingExtraction] = []
    errors: list[str] = []
    for posting in batch:
        try:
            extraction = structured.invoke(build_extraction_messages(posting))
        except Exception as exc:
            errors.append(f"Extraction failed for posting {posting.id}: {exc}")
            continue
        # Pin the source id so batch output stays linkable even if the LLM drifts.
        extracted.append(extraction.model_copy(update={"job_id": posting.id}))
    update: dict[str, Any] = {"analyses": extracted}
    if errors:
        update["errors"] = errors
    return update


def compute_salary_stats(postings: list[JobPosting]) -> SalaryStats:
    """Salary statistics from disclosed (non-predicted) salary midpoints."""
    total = len(postings)
    disclosed = [p for p in postings if not p.salary_is_predicted and p.salary_midpoint is not None]
    values = sorted(v for p in disclosed if (v := p.salary_midpoint) is not None)
    currency = next((p.salary_currency for p in postings if p.salary_currency), None)
    if not disclosed:
        return SalaryStats(currency=currency, sample_size=0, total_postings=total, disclosure_share=0.0)
    if len(values) == 1:
        median = p25 = p75 = values[0]
    else:
        median = statistics.median(values)
        p25, _, p75 = statistics.quantiles(values, n=4, method="inclusive")
    return SalaryStats(
        currency=currency,
        sample_size=len(values),
        total_postings=total,
        disclosure_share=round(len(values) / total, 4),
        median=round(median, 2),
        p25=round(p25, 2),
        p75=round(p75, 2),
        minimum=round(values[0], 2),
        maximum=round(values[-1], 2),
    )


def compute_skill_counts(extractions: list[PostingExtraction],
                         top_n: int = 15) -> list[SkillCount]:
    """Case-insensitive skill frequency across analysed postings."""
    total = len(extractions)
    if not total or top_n <= 0:
        return []
    counts: dict[str, int] = {}
    labels: dict[str, str] = {}
    for extraction in extractions:
        seen: set[str] = set()
        for skill in extraction.skills:
            display = skill.strip()
            key = display.casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            labels.setdefault(key, display)
            counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    return [
        SkillCount(skill=labels[key], count=count, share=round(min(count / total, 1.0), 4))
        for key, count in ranked
    ]


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render the brief deterministically for the Gradio UI and file export."""
    stats, recs, notes = brief.salary, brief.recommendations, brief.run_notes
    currency = stats.currency or ""
    lines = [f"# {recs.suggested_title} — Market Brief", "", brief.summary.strip(), "", "## Salary", ""]
    if stats.median is None:
        lines.append("Insufficient disclosed salary data.")
    else:
        lines.append(f"- Median: {_money(stats.median, currency)}")
        if stats.p25 is not None and stats.p75 is not None:
            lines.append(f"- 25th–75th percentile: {_money(stats.p25, currency)} – {_money(stats.p75, currency)}")
        if stats.minimum is not None and stats.maximum is not None:
            lines.append(f"- Range: {_money(stats.minimum, currency)} – {_money(stats.maximum, currency)}")
        lines.append(
            f"- Disclosure: {stats.disclosure_share:.0%} of {stats.total_postings} postings "
            f"({stats.sample_size} with disclosed pay)"
        )
    lines += ["", "## Top skills", ""]
    if brief.top_skills:
        lines += ["| Skill | Postings | Share |", "| --- | ---: | ---: |"]
        lines += [f"| {_cell(s.skill)} | {s.count} | {s.share:.0%} |" for s in brief.top_skills]
    else:
        lines.append("No skills extracted.")
    lines += ["", "## Insights", ""]
    lines += [f"- **{_cell(i.finding)}** — {i.confidence} confidence, {i.postings_count} postings"
              for i in brief.insights] or ["No insights."]
    lines += [
        "", "## Recommendations", "",
        f"- **Suggested title:** {recs.suggested_title}",
        f"- **Salary band:** {recs.salary_band}",
        f"- **Lead skills:** {', '.join(recs.lead_skills) or '—'}",
        f"- **Nice to have:** {', '.join(recs.nice_to_have_skills) or '—'}",
    ]
    lines += [f"- {note}" for note in recs.notes]
    lines += ["", "## Hiring outlook", "", f"**{brief.hiring_outlook}** — {brief.outlook_reason}"]
    lines += ["", "## Run notes", "", f"- Postings analysed: {notes.postings_analysed}"]
    if notes.questions_asked:
        lines.append("- Questions asked: " + "; ".join(notes.questions_asked))
    if notes.answers_given:
        lines.append("- Answers given: " + "; ".join(notes.answers_given))
    lines += [f"- Assumption: {assumption}" for assumption in notes.assumptions]
    return "\n".join(lines).strip() + "\n"


def synthesize_node(state: ScoutState) -> dict[str, Any]:
    """Compute stats deterministically, write the brief, and attach Markdown."""
    postings = state.get("postings") or []
    extractions = state.get("analyses") or []
    salary_stats = compute_salary_stats(postings)
    skill_counts = compute_skill_counts(extractions)
    base: dict[str, Any] = {"salary_stats": salary_stats, "skill_counts": skill_counts}
    if not extractions:
        return {**base, "errors": ["Synthesis skipped: no postings were extracted."], "status": "failed"}
    clarification = state.get("clarification")
    questions = list(clarification.question) if clarification else []
    answers = [state["clarification_response"]] if state.get("clarification_response") else []
    request = (state.get("clarified_request") or state.get("request") or "").strip()
    try:
        brief = (
            get_llm()
            .with_structured_output(MarketBrief)
            .invoke(build_synthesis_messages(
                request,
                salary_stats=salary_stats,
                skill_counts=skill_counts,
                extractions=extractions,
                questions_asked=questions,
                answers_given=answers,
            ))
        )
    except Exception as exc:
        return {**base, "errors": [f"Synthesis failed: {exc}"], "status": "failed"}
    # Pin deterministic evidence so the deliverable cannot drift from Python stats.
    brief = brief.model_copy(update={
        "salary": salary_stats,
        "top_skills": skill_counts,
        "run_notes": brief.run_notes.model_copy(update={
            "questions_asked": questions,
            "answers_given": answers,
            "postings_analysed": len(extractions),
        }),
    })
    brief = brief.model_copy(update={"markdown": render_brief_markdown(brief)})
    return {
        "salary_stats": salary_stats,
        "skill_counts": skill_counts,
        "recommendations": brief.recommendations,
        "brief": brief,
        "status": "done",
    }


def _money(value: float | None, currency: str) -> str:
    if value is None:
        return "not disclosed"
    return f"{currency + ' ' if currency else ''}{value:,.0f}"


def _cell(value: str) -> str:
    """Keep Markdown table/label content on one safe line."""
    return " ".join(value.replace("|", "\\|").split())
