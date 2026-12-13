"""Session state and Gradio callbacks for the Talent Market Scout UI.

One compiled graph with a ``MemorySaver`` is shared by the whole process; each
browser session only owns a ``thread_id`` held in ``gr.State``. ``_submit``,
``_resume``, and ``_reset`` are wired as event handlers in ``app.py``.
"""

from __future__ import annotations

import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
from pydantic_core import to_jsonable_python

from src.graph import build_graph, resume_scout, start_scout
from src.nodes_analyze import render_brief_markdown
from src.schemas import MarketBrief

STATUS_IDLE = "### Ready\nDescribe the role and market you want to scout."
ANSWER_PLACEHOLDER = "Answer the questions above, then submit."
EXPORT_DIR = Path(tempfile.mkdtemp(prefix="talent-scout-"))


def _load_env() -> None:
    """Load .env without overriding variables already exported in the shell."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # dotenv is optional; shell env vars still work
        return
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)


_load_env()

GRAPH = build_graph()


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def _new_thread() -> str:
    """Fresh checkpoint namespace for one session's run."""
    return f"scout-{uuid.uuid4().hex[:12]}"


def _thread_for(thread_id: str | None) -> str:
    """Reuse the session thread, minting one on the first submit."""
    return (thread_id or "").strip() or _new_thread()


# --------------------------------------------------------------------------- #
# Render helpers
# --------------------------------------------------------------------------- #
def _errors_md(errors: list[str]) -> str:
    return "" if not errors else "### Errors\n" + "\n".join(f"- {error}" for error in errors)


def _run_notes_md(brief: MarketBrief) -> str:
    notes = brief.run_notes
    lines = [f"**Postings analysed:** {notes.postings_analysed}"]
    lines += [f"- **Question:** {question}" for question in notes.questions_asked]
    lines += [f"- **Answer:** {answer}" for answer in notes.answers_given]
    lines += [f"- **Assumption:** {assumption}" for assumption in notes.assumptions]
    return "\n".join(lines)


def _jsonable_state(state: dict[str, Any]) -> dict[str, Any]:
    """Serialize graph state for display, dropping non-JSON interrupt bookkeeping."""
    safe = {key: value for key, value in state.items() if not key.startswith("__")}
    try:
        return to_jsonable_python(safe)
    except Exception:  # never let an exotic value break the UI
        return {"status": state.get("status"), "errors": list(state.get("errors") or [])}


# --------------------------------------------------------------------------- #
# Exports (.md and .json)
# --------------------------------------------------------------------------- #
def _markdown_text(brief: MarketBrief) -> str:
    """Prefer the stored render, falling back to the deterministic renderer."""
    return brief.markdown or render_brief_markdown(brief)


def _json_text(brief: MarketBrief) -> str:
    """Structured brief as pretty JSON, matching the displayed deliverable."""
    return brief.model_dump_json(indent=2)


def _write_exports(brief: MarketBrief, thread_id: str) -> list[str]:
    """Write the .md and .json deliverables side by side; return both paths."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", thread_id).strip("-") or "scout-run"
    md_path, json_path = EXPORT_DIR / f"{stem}.md", EXPORT_DIR / f"{stem}.json"
    md_path.write_text(_markdown_text(brief), encoding="utf-8")
    json_path.write_text(_json_text(brief), encoding="utf-8")
    return [str(md_path), str(json_path)]


# --------------------------------------------------------------------------- #
# Callbacks (outputs: thread, status, questions, answer, brief, json, notes, errors, files)
# --------------------------------------------------------------------------- #
def _render(outcome: dict[str, Any], thread_id: str) -> tuple[Any, ...]:
    """Map a start/resume outcome onto the nine UI outputs."""
    brief: MarketBrief | None = outcome.get("brief")
    state = outcome.get("state") or {}
    errors = _errors_md(list(state.get("errors") or []))
    if outcome.get("paused"):
        questions = "\n".join(
            f"{index}. {question}" for index, question in enumerate(outcome.get("questions") or [], 1)
        )
        payload = {"thread_id": thread_id, "status": outcome.get("status"), "questions": questions}
        return (thread_id, "### Clarification needed\nAnswer below to continue this run.",
                questions, "", "", payload, "", errors, None)
    if brief is None:
        status = f"### Run ended without a brief\nStatus: `{outcome.get('status', 'unknown')}`"
        return thread_id, status, "", "", "", _jsonable_state(state), "", errors, None
    return (
        thread_id,
        f"### Brief ready\nOutlook: **{brief.hiring_outlook}**",
        "",
        "",
        _markdown_text(brief),
        brief.model_dump(mode="json", exclude={"markdown"}),
        _run_notes_md(brief),
        errors,
        _write_exports(brief, thread_id),
    )


def _failure(thread_id: str, exc: Exception) -> tuple[Any, ...]:
    """Keep the previous panels intact when a callback raises."""
    message = _errors_md([f"{type(exc).__name__}: {exc}"])
    return (thread_id, "### Run failed", gr.skip(), gr.skip(), gr.skip(), gr.skip(),
            gr.skip(), message, gr.skip())


def _submit(request: str, thread_id: str) -> tuple[Any, ...]:
    """Start a new run, creating a fresh thread id when the session has none."""
    thread_id = _thread_for(thread_id)
    if not (request or "").strip():
        message = _errors_md(["Enter a hiring request first."])
        return (thread_id, "### Waiting for a request", gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), message, gr.skip())
    try:
        outcome = start_scout(request.strip(), thread_id, graph=GRAPH)
    except Exception as exc:
        return _failure(thread_id, exc)
    return _render(outcome, thread_id)


def _resume(answer: str, thread_id: str) -> tuple[Any, ...]:
    """Send the clarification answer back into the paused thread."""
    thread_id = (thread_id or "").strip()
    if not thread_id:
        message = _errors_md(["Start a new run before answering."])
        return ("", "### No active run", gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), message, gr.skip())
    if not (answer or "").strip():
        message = _errors_md(["Type an answer to the clarification questions."])
        return (thread_id, "### Waiting for an answer", gr.skip(), gr.skip(), gr.skip(),
                gr.skip(), gr.skip(), message, gr.skip())
    try:
        outcome = resume_scout(answer.strip(), thread_id, graph=GRAPH)
    except Exception as exc:
        return _failure(thread_id, exc)
    return _render(outcome, thread_id)


def _reset() -> tuple[Any, ...]:
    """Clear the session view and allocate a fresh thread for the next run."""
    return _new_thread(), STATUS_IDLE, "", "", "", None, "", "", None
