"""The "How to Use" tab: workflow, pause/resume, samples, and provenance.

Content here is documentation, not logic: it must stay truthful to the graph in
``src/graph.py`` and to the deterministic pins in ``src/nodes_analyze.py``.
"""

from __future__ import annotations

import gradio as gr

from ui.theme import badge, card, card_grid

SAMPLE_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Clear request",
        "Senior data analyst in Bangalore, India — compare disclosed salaries and core skills.",
    ),
    (
        "Needs clarification",
        "find me a nurse",
    ),
    (
        "Market variant",
        "Machine learning engineer in Toronto, Canada. Remote roles only.",
    ),
    (
        "Pay-focused",
        "Warehouse operative in Manchester, UK. Salary is the priority.",
    ),
)

WORKFLOW = (
    ("1. Describe the market", "Name a role and a market. The intake model decides whether it can search now."),
    ("2. Clarify if needed", "Thin requests pause via an interrupt. Answer on the same thread and the run continues."),
    ("3. Plan and fetch", "A planner model returns one SearchPlan; Adzuna is queried and retried with broader keywords."),
    ("4. Extract in batches", "A fast model reads 10 postings per call; every extraction keeps its posting id."),
    ("5. Write the brief", "The narrative is synthesized over salary and skill numbers computed in Python."),
)

PROVENANCE = (
    ("Median, 25th-75th percentile, range", "Python"),
    ("Pay-disclosure share and sample size", "Python"),
    ("Deduplicated skill counts and shares", "Python"),
    ("Status, retry count, errors, run notes Q&A", "Graph state"),
    ("Per-posting skills, requirements, concerns", "Batch extraction"),
    ("Summary, insights, recommendations, outlook", "Synthesis"),
    ("Final Markdown deliverable", "Python renderer"),
)

SOURCE_TONE = {"Python": "py", "Python renderer": "py", "Graph state": "neutral",
               "Batch extraction": "llm", "Synthesis": "llm"}


def _workflow_cards() -> str:
    """One panel per pipeline stage."""
    return card_grid(*[card(title, body) for title, body in WORKFLOW])


def _sample_prompts_md() -> str:
    """Copy-ready prompts, including one that intentionally triggers a pause."""
    lines = ["| Scenario | Prompt |", "| --- | --- |"]
    lines += [f"| {scenario} | `{prompt}` |" for scenario, prompt in SAMPLE_PROMPTS]
    return "\n".join(lines)


def _provenance_md() -> str:
    """State which numbers are deterministic and which are model-written."""
    lines = ["| Output | Produced by |", "| --- | --- |"]
    lines += [
        f"| {output} | {badge(source, SOURCE_TONE[source])} |"
        for output, source in PROVENANCE
    ]
    return "\n".join(lines)


def guide_tab() -> None:
    """Render the How to Use tab. Call it inside an open ``gr.Blocks``."""
    with gr.Tab("How to Use"):
        gr.HTML(
            '<div class="tsc-hero"><h1>How to use the scout</h1>'
            "<p>Ask for one role in one market, answer any clarification, read a grounded brief.</p>"
            f'<div class="tsc-badges">{badge("Workflow", "neutral")}'
            f'{badge("Pause and resume", "neutral")}{badge("Provenance", "neutral")}</div></div>'
        )

        gr.Markdown("## The workflow")
        gr.HTML(_workflow_cards())

        gr.Markdown("## Clarification pause and resume")
        gr.Markdown(
            "When the market or role is too vague, the graph **pauses** instead of guessing. "
            "The question list appears above the answer box and the run waits on this session's "
            "`thread_id`.\n\n"
            "1. Read the questions (role, market, or scope only).\n"
            "2. Type one answer in **Clarification answer** and press **Submit answer**.\n"
            "3. The same checkpoint resumes: your answer joins the request, the search runs, and "
            "the brief appears without losing the earlier work.\n\n"
            "**New run** throws the paused thread away and starts clean, which is exactly what you "
            "want for a different role or market."
        )

        gr.Markdown("## Sample prompts")
        gr.Markdown(_sample_prompts_md())
        gr.Markdown(
            "The second prompt is deliberately underspecified: it should pause and ask for a "
            "market. Reply with something like `Dublin, Ireland` to watch the resume flow."
        )

        gr.Markdown("## Deterministic numbers vs. model narrative")
        gr.Markdown(_provenance_md())
        gr.Markdown(
            "Salary statistics and skill counts are computed in Python from the fetched postings "
            "and pinned onto the brief, so the deliverable cannot drift from the evidence. The "
            "model writes prose only, and the final Markdown is rendered deterministically."
        )

        gr.Markdown("## Reading the results")
        gr.Markdown(
            "- The brief column shows the rendered Markdown: salary, top skills, insights, "
            "recommendations, outlook, and run notes.\n"
            "- **Run notes** records the clarification Q&A, postings analysed, and assumptions.\n"
            "- **Structured JSON** is the full graph state, useful when a run ends early.\n"
            "- **Exports** holds the same brief as `.md` and `.json` for sharing.\n"
            "- Errors are shown inline; a failed refinement never hides a previous answer."
        )
