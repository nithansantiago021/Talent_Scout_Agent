"""Intake, clarification, planning, and fetching nodes for the scout graph.

LLM stages use ``with_structured_output`` so nodes only ever handle validated
Pydantic objects; Adzuna failures land in ``state['errors']`` instead of
crashing the run.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.types import interrupt

from src.adzuna_tool import AdzunaError, dedupe_postings, search_adzuna_jobs
from src.prompts import build_intake_messages, build_planner_messages
from src.schemas import ClarificationCheck, JobPosting, ScoutState, SearchPlan

DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "openai": "gpt-5.4-mini"}
FAST_MODELS = {"groq": "openai/gpt-oss-20b", "openai": "gpt-5.4-mini"}


def get_llm(temperature: float = 0.0, fast: bool = False) -> BaseChatModel:
    """Build the chat model selected by LLM_PROVIDER/LLM_MODEL.

    Supported providers are ``groq`` (default) and ``openai``. Provider SDKs
    are imported lazily so the graph can start without every extra installed.
    ``fast=True`` is for high-volume batch work: it reads ``LLM_FAST_MODEL`` and
    otherwise falls back to the cheaper ``FAST_MODELS`` entry for the provider.
    """
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    models = FAST_MODELS if fast else DEFAULT_MODELS
    model = os.getenv("LLM_FAST_MODEL" if fast else "LLM_MODEL", "").strip() or models.get(provider, "")
    if not model:
        raise ValueError(f"Set LLM_MODEL for provider {provider!r}; supported: {sorted(DEFAULT_MODELS)}.")
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY", "").strip():
            raise RuntimeError("GROQ_API_KEY is not set; add it to .env or change LLM_PROVIDER.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature, max_retries=1, timeout=15.0,
                        max_tokens=2048 if fast else 4096)
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError("OPENAI_API_KEY is not set; add it to .env or change LLM_PROVIDER.")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError("Install langchain-openai to use LLM_PROVIDER=openai.") from exc
        return ChatOpenAI(model=model, temperature=temperature)
    raise ValueError(f"Unsupported LLM_PROVIDER {provider!r}; expected 'groq' or 'openai'.")


UMBRELLA_ROLES = frozenset({
    "engineer", "developer", "analyst", "manager", "consultant", "specialist",
    "designer", "director",
})
BROAD_LOCATIONS = frozenset({
    "texas", "california", "india", "uk", "united kingdom", "usa", "united states",
    "australia",
})
SCOPE_MARKERS = ("remote", "statewide", "nationwide")


def _apply_ambiguity_guardrails(request: str, verdict: ClarificationCheck) -> ClarificationCheck:
    """Force clarification for umbrella titles or country/state-only markets.

    Deterministic backstop: the model may call a request clear, but a bare title
    or a market with no city and no remote/statewide scope still needs a question.
    """
    role = (verdict.normalized_role or "").strip().lower()
    hint = (verdict.location_hint or "").strip().lower()
    text = f"{hint} {request}".lower()
    questions = [*verdict.question]
    fields = [*verdict.missing_fields]
    triggered = False
    if role in UMBRELLA_ROLES:
        questions.append(f"Which discipline of {role} should I search for (e.g. backend, data, civil)?")
        fields.append("role")
        triggered = True
    if hint in BROAD_LOCATIONS and not any(marker in text for marker in SCOPE_MARKERS):
        label = verdict.location_hint or hint
        questions.append(f"Which city or region in {label} should I target, or is remote acceptable?")
        fields.append("market")
        triggered = True
    if not triggered:
        return verdict
    unique = list(dict.fromkeys(question.strip() for question in questions if question.strip()))[:3]
    return verdict.model_copy(update={
        "needs_clarification": True,
        "question": unique,
        "missing_fields": list(dict.fromkeys(fields)),
    })


def _structured(llm: Any, schema: type) -> Any:
    """Prefer JSON-schema structured output; fall back for non-Groq/test stubs.

    ``method="json_schema"`` avoids Groq's ``tool_use_failed`` 400s; models and
    stubs that reject the kwarg simply get the default structured call.
    """
    try:
        return llm.with_structured_output(schema, method="json_schema")
    except TypeError:
        return llm.with_structured_output(schema)


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Classify the request as clear enough to search or needing clarification."""
    request = (state.get("request") or "").strip()
    if not request:
        return {"errors": ["Intake failed: empty request."], "status": "failed"}
    try:
        verdict = _structured(get_llm(), ClarificationCheck).invoke(build_intake_messages(request))
    except Exception as exc:  # LLM/config failure must not kill the graph
        return {"errors": [f"Intake failed: {exc}"], "status": "failed"}
    verdict = _apply_ambiguity_guardrails(request, verdict)
    update: dict[str, Any] = {
        "clarification": verdict,
        "status": "clarify" if verdict.needs_clarification else "planning",
    }
    if not verdict.needs_clarification:
        update["clarified_request"] = request
    return update


def clarify_node(state: ScoutState) -> dict[str, Any]:
    """Pause via ``interrupt()`` with the LLM's questions and fold in the answer."""
    clarification = state.get("clarification")
    questions = list(clarification.question) if clarification else []
    request = (state.get("request") or "").strip()
    if not questions:
        return {"clarified_request": request, "status": "planning"}
    answer = _answer_text(interrupt(questions))
    clarified = request if not answer else f"{request}\n\nClarification answers: {answer}"
    return {
        "clarification_response": answer,
        "clarified_request": clarified,
        "status": "planning",
    }


def plan_node(state: ScoutState) -> dict[str, Any]:
    """Map the clarified request to a validated ``SearchPlan``."""
    request = (state.get("clarified_request") or state.get("request") or "").strip()
    if not request:
        return {"errors": ["Planning failed: no request available."], "status": "failed"}
    try:
        plan = _structured(get_llm(), SearchPlan).invoke(build_planner_messages(
            request,
            clarification=state.get("clarification"),
            clarification_response=state.get("clarification_response"),
            broaden_round=state.get("search_attempts") or 0,
            previous_plan=state.get("search_plan"),
        ))
    except Exception as exc:
        return {"errors": [f"Planning failed: {exc}"], "status": "failed"}
    return {"search_plan": plan, "status": "fetching"}


def fetch_node(state: ScoutState) -> dict[str, Any]:
    """Fetch up to ``max_pages`` Adzuna pages, deduplicate, and count the attempt."""
    plan = state.get("search_plan")
    if plan is None:
        return {"errors": ["Fetch failed: no search plan."], "status": "failed"}
    collected: list[JobPosting] = []
    errors: list[str] = []
    for page in range(1, plan.max_pages + 1):
        try:
            batch = search_adzuna_jobs.invoke({
                "country": plan.country,
                "what": plan.what,
                "where": plan.where,
                "results_per_page": plan.results_per_page,
                "page": page,
                "sort_by": plan.sort_by,
            })
        except AdzunaError as exc:
            errors.append(f"Adzuna fetch failed on page {page}: {exc}")
            break
        collected.extend(batch)
        if len(batch) < plan.results_per_page:
            break  # short page means this was the last page
    postings = dedupe_postings(collected)
    update: dict[str, Any] = {
        "postings": postings,
        "search_attempts": int(state.get("search_attempts") or 0) + 1,
        "status": "analyzing" if postings else "fetching",
    }
    if errors:
        update["errors"] = errors
    return update


def _answer_text(answer: object) -> str:
    """Coerce an ``interrupt()`` resume value into a readable answer string."""
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, dict):
        return "; ".join(f"{key}: {value}" for key, value in answer.items())
    if isinstance(answer, (list, tuple)):
        return "; ".join(str(item).strip() for item in answer)
    return str(answer).strip()
