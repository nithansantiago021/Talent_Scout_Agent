"""LangGraph wiring, routing, and start/resume helpers for the scout graph.

The compiled graph pauses inside ``clarify`` when intake asks questions and
resumes from the same ``thread_id`` checkpoint once the user answers.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send

from src.nodes_analyze import (
    EXTRACT_NODE,
    extract_batch_node,
    fanout_batches,
    synthesize_node,
)
from src.nodes_intake import clarify_node, fetch_node, intake_node, plan_node
from src.schemas import ScoutState

MAX_FETCH_ATTEMPTS = 3


def route_after_intake(state: ScoutState) -> str:
    """Clarify only when the verdict asks for it and no answer is on file."""
    clarification = state.get("clarification")
    if state.get("status") == "failed" or clarification is None:
        return END
    if clarification.needs_clarification and not state.get("clarification_response"):
        return "clarify"
    return "plan"


def route_after_plan(state: ScoutState) -> str:
    """Fetch only when planning produced a usable SearchPlan."""
    if state.get("status") == "failed" or state.get("search_plan") is None:
        return END
    return "fetch"


def route_after_fetch(state: ScoutState) -> list[Send] | str:
    """Fan out extraction, broaden the search, or stop when retries run out."""
    if state.get("status") == "failed":
        return END
    if state.get("postings"):
        return fanout_batches(state)
    attempts = int(state.get("search_attempts") or 0)
    return "plan" if attempts < MAX_FETCH_ATTEMPTS else END


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Wire and compile the scout graph; defaults to an in-memory checkpointer."""
    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan", plan_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node(EXTRACT_NODE, extract_batch_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake,
                                  {"clarify": "clarify", "plan": "plan", END: END})
    builder.add_edge("clarify", "plan")
    builder.add_conditional_edges("plan", route_after_plan, {"fetch": "fetch", END: END})
    builder.add_conditional_edges("fetch", route_after_fetch, [EXTRACT_NODE, "plan", END])
    builder.add_edge(EXTRACT_NODE, "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())


_DEFAULT_GRAPH: CompiledStateGraph | None = None


def start_scout(request: str, thread_id: str,
                graph: CompiledStateGraph | None = None) -> dict[str, Any]:
    """Start a run and report whether it paused for clarification or finished."""
    compiled = _resolve_graph(graph)
    result = compiled.invoke({"request": request}, config=_config(thread_id))
    return _outcome(result, thread_id)


def resume_scout(answer: str, thread_id: str,
                 graph: CompiledStateGraph | None = None) -> dict[str, Any]:
    """Resume a paused run with the user's answer on the same thread."""
    compiled = _resolve_graph(graph)
    result = compiled.invoke(Command(resume=answer), config=_config(thread_id))
    return _outcome(result, thread_id)


def _resolve_graph(graph: CompiledStateGraph | None) -> CompiledStateGraph:
    """Reuse one default graph so ``start_scout`` and ``resume_scout`` share checkpoints."""
    global _DEFAULT_GRAPH
    if graph is not None:
        return graph
    if _DEFAULT_GRAPH is None:
        _DEFAULT_GRAPH = build_graph()
    return _DEFAULT_GRAPH


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _outcome(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    """Shape paused runs as questions and finished runs as state plus brief."""
    pending = result.get("__interrupt__") or ()
    return {
        "paused": bool(pending),
        "thread_id": thread_id,
        "questions": _interrupt_questions(pending),
        "brief": result.get("brief"),
        "status": result.get("status", "unknown"),
        "state": result,
    }


def _interrupt_questions(pending: object) -> list[str]:
    """Flatten interrupt payloads (normally a list of questions) into strings."""
    questions: list[str] = []
    for item in pending if isinstance(pending, (list, tuple)) else ():
        value = getattr(item, "value", item)
        if isinstance(value, (list, tuple)):
            questions.extend(str(question) for question in value)
        elif value is not None:
            questions.append(str(value))
    return questions
