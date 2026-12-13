"""End-to-end graph tests using stubbed LLMs and fixture/empty Adzuna data.

Every test patches both module-level ``get_llm`` bindings and keeps Adzuna
offline via ``USE_FIXTURE=1`` or an empty fake tool, so no live calls occur.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver

from src.graph import MAX_FETCH_ATTEMPTS, build_graph, resume_scout, start_scout
from src.nodes_analyze import (
    compute_salary_stats,
    compute_skill_counts,
    extract_batch_node,
    fanout_batches,
    render_brief_markdown,
)
from src.schemas import (
    BatchExtraction,
    BriefInsight,
    ClarificationCheck,
    JobPosting,
    MarketBrief,
    MarketRecommendations,
    PostingExtraction,
    RunNotes,
    SalaryStats,
    SearchPlan,
)

CLEAR = ClarificationCheck(
    needs_clarification=False, confidence=0.95,
    normalized_role="data analyst", reasoning="Role and market are explicit.",
)
ASK = ClarificationCheck(
    needs_clarification=True, confidence=0.4,
    question=["Which country?", "Which city?"],
    missing_fields=["market"], reasoning="No geography given.",
)


def _plan(**overrides: Any) -> SearchPlan:
    values = {
        "role": "data analyst", "country": "in", "what": "data analyst",
        "where": "Bangalore", "results_per_page": 6, "max_pages": 1,
        "rationale": "stub plan",
    }
    values.update(overrides)
    return SearchPlan(**values)


def _brief() -> MarketBrief:
    return MarketBrief(
        summary="SQL-heavy market with disclosed pay.",
        insights=[BriefInsight(finding="SQL dominates.", confidence="High", postings_count=6)],
        recommendations=MarketRecommendations(
            suggested_title="Data Analyst", salary_band="INR 8L-10L",
            lead_skills=["SQL"], nice_to_have_skills=["Python"], notes=["Move quickly."],
        ),
        hiring_outlook="Competitive", outlook_reason="Demand is steady.",
        run_notes=RunNotes(questions_asked=[], answers_given=[], postings_analysed=0, assumptions=[]),
        salary=SalaryStats(sample_size=0, total_postings=0, disclosure_share=0.0),
        top_skills=[],
    )


class FakeLLM:
    """Serve canned structured outputs and record messages per schema."""

    def __init__(self, verdict: ClarificationCheck, plan: SearchPlan | None = None,
                 brief: MarketBrief | None = None) -> None:
        self.outputs = {
            ClarificationCheck: verdict,
            SearchPlan: plan or _plan(),
            PostingExtraction: PostingExtraction(
                job_id="ignored", title="Data Analyst", skills=["SQL", "Python"]
            ),
            MarketBrief: brief or _brief(),
        }
        self.calls: dict[type, list[Any]] = {}

    @staticmethod
    def _batch(messages: list[Any]) -> BatchExtraction:
        """Echo one extraction per posting id found in the batched payload."""
        body = messages[1].content
        postings = json.loads(body[body.index("["):])
        return BatchExtraction(items=[
            PostingExtraction(job_id=posting["id"], title="Data Analyst", skills=["SQL", "Python"])
            for posting in postings
        ])

    def with_structured_output(self, schema: type) -> Any:
        fake = self

        class _Runner:
            def invoke(self, messages: list[Any]) -> Any:
                fake.calls.setdefault(schema, []).append(messages)
                if schema is BatchExtraction:
                    return fake._batch(messages)
                return fake.outputs[schema]

        return _Runner()


@contextmanager
def _stubbed_llm(fake: FakeLLM):
    """Patch both stage modules that imported ``get_llm`` directly."""
    with patch("src.nodes_intake.get_llm", return_value=fake), \
            patch("src.nodes_analyze.get_llm", return_value=fake):
        yield


def _graph():
    return build_graph(MemorySaver())


def test_clear_request_runs_end_to_end(monkeypatch):
    """Clear intake reaches a done brief with pinned, reproducible analytics."""
    monkeypatch.setenv("USE_FIXTURE", "1")
    with _stubbed_llm(FakeLLM(CLEAR)):
        out = start_scout("data analyst in Bangalore", "clear-e2e", graph=_graph())

    state, brief = out["state"], out["brief"]
    assert out["paused"] is False and out["questions"] == []
    assert out["status"] == "done" and brief is not None
    assert len(state["postings"]) == 6 and len(state["analyses"]) == 6

    # Brief salary/skills are pinned to the Python-computed values, not the LLM's.
    assert brief.salary == state["salary_stats"] == compute_salary_stats(state["postings"])
    assert brief.salary.total_postings == 6
    assert brief.salary.disclosure_share == round(brief.salary.sample_size / 6, 4)
    assert brief.top_skills == state["skill_counts"] == compute_skill_counts(state["analyses"])
    assert [s.skill for s in brief.top_skills] == ["Python", "SQL"]  # deterministic tie order
    assert all(s.count == 6 and s.share == 1.0 for s in brief.top_skills)

    assert brief.run_notes.postings_analysed == 6
    assert brief.markdown and brief.markdown.startswith("# Data Analyst")
    assert "## Salary" in brief.markdown and "| SQL | 6 | 100% |" in brief.markdown
    assert brief.markdown == render_brief_markdown(brief)  # stable, deterministic render


def test_ambiguous_request_pauses_then_resumes(monkeypatch):
    """Clarification pauses on one thread and resumes to completion on it."""
    monkeypatch.setenv("USE_FIXTURE", "1")
    fake, graph = FakeLLM(ASK), _graph()

    with _stubbed_llm(fake):
        paused = start_scout("find me a data analyst", "clarify-e2e", graph=graph)
    assert paused["paused"] is True and paused["brief"] is None
    assert paused["questions"] == ["Which country?", "Which city?"]
    assert paused["status"] == "clarify"

    with _stubbed_llm(fake):
        done = resume_scout("Bangalore, India", "clarify-e2e", graph=graph)
    assert done["paused"] is False and done["questions"] == []
    assert done["status"] == "done" and done["brief"] is not None
    assert done["state"]["clarification_response"] == "Bangalore, India"
    assert "find me a data analyst" in done["state"]["clarified_request"]
    assert "Bangalore, India" in done["state"]["clarified_request"]
    assert done["state"]["brief"] is done["brief"]


def test_send_batches_split_and_merge_analyses(monkeypatch):
    """fanout_batches chunks postings; operator.add merges every batch result."""
    monkeypatch.setenv("USE_FIXTURE", "1")
    postings = [JobPosting(id=str(i), title="Data Analyst", country="in") for i in range(30)]
    sends = fanout_batches({"postings": postings})
    assert [len(send.arg["batch"]) for send in sends] == [10, 10, 10]
    assert {send.node for send in sends} == {"extract_batch"}

    fake = FakeLLM(CLEAR, plan=_plan(results_per_page=30))
    with _stubbed_llm(fake):
        out = start_scout("data analyst in Bangalore", "batch-e2e", graph=_graph())

    state = out["state"]
    assert out["status"] == "done" and out["brief"] is not None
    assert len(state["postings"]) == 30
    # Three Send batches merged (last-write-wins would leave 10, not 30).
    assert len(state["analyses"]) == 30
    # One fast batch call per Send, not one call per posting.
    assert len(fake.calls[BatchExtraction]) == 3
    assert PostingExtraction not in fake.calls
    assert out["brief"].run_notes.postings_analysed == 30
    assert all(s.count == 30 for s in out["brief"].top_skills)


def test_batch_failure_falls_back_per_posting():
    """A failed batch call degrades to one call per posting, losing nothing."""

    class _NoBatchLLM(FakeLLM):
        def with_structured_output(self, schema: type) -> Any:
            if schema is BatchExtraction:
                raise RuntimeError("batch unsupported")
            return super().with_structured_output(schema)

    batch = [JobPosting(id=str(i), title="Data Analyst", country="in") for i in range(3)]
    with patch("src.nodes_analyze.get_llm", return_value=_NoBatchLLM(CLEAR)):
        out = extract_batch_node({"batch": batch})

    assert [analysis.job_id for analysis in out["analyses"]] == ["0", "1", "2"]
    assert out["errors"] and "Batch extraction failed" in out["errors"][0]


def test_empty_results_retry_then_stop(monkeypatch):
    """Empty searches re-plan for MAX_FETCH_ATTEMPTS rounds, then end cleanly."""
    monkeypatch.setenv("USE_FIXTURE", "1")

    class _EmptyTool:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, payload: dict[str, Any]) -> list[JobPosting]:
            self.calls += 1
            return []

    tool, fake = _EmptyTool(), FakeLLM(CLEAR)
    with patch("src.nodes_intake.search_adzuna_jobs", tool), _stubbed_llm(fake):
        out = start_scout("data analyst in Bangalore", "retry-e2e", graph=_graph())

    state = out["state"]
    assert out["paused"] is False and out["brief"] is None
    assert state["search_attempts"] == MAX_FETCH_ATTEMPTS == 3
    assert state["postings"] == [] and tool.calls == MAX_FETCH_ATTEMPTS
    assert len(fake.calls[SearchPlan]) == MAX_FETCH_ATTEMPTS
    rounds = ["Broaden round: 0 of 2", "Broaden round: 1 of 2", "Broaden round: 2 of 2"]
    for messages, marker in zip(fake.calls[SearchPlan], rounds):
        assert marker in messages[1].content
