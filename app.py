"""Gradio entrypoint: wires the Market Scout and How to Use tabs from ``ui/``.

This file is deliberately a wiring sheet — layout and events only. Business
logic lives in ``src/`` and callbacks/exports in ``ui/handlers.py``. Gradio 6
moved ``theme`` and ``css`` off ``Blocks``, so both are passed to ``launch``.
"""

from __future__ import annotations

import gradio as gr

from ui.guide_tab import guide_tab
from ui.handlers import ANSWER_PLACEHOLDER, STATUS_IDLE, _reset, _resume, _submit
from ui.theme import CSS, THEME, badge

HEADER = (
    '<div class="tsc-hero"><h1>Talent Market Scout</h1>'
    "<p>Grounded hiring intelligence from live Adzuna postings: deterministic numbers, "
    "model narrative.</p>"
    f'<div class="tsc-badges">{badge("Adzuna data", "py")}'
    f'{badge("Structured LLM", "llm")}{badge("Clarify and resume", "neutral")}</div></div>'
)


def build_ui() -> gr.Blocks:
    """Compose both tabs and bind the nine session outputs to their events."""
    with gr.Blocks(title="Talent Market Scout") as demo:
        gr.HTML(HEADER)
        with gr.Tabs():
            with gr.Tab("Market Scout"):
                thread_state = gr.State("")
                with gr.Row():
                    with gr.Column(scale=2):
                        request = gr.Textbox(
                            label="Hiring request",
                            lines=3,
                            placeholder="e.g. Senior data analyst in Bangalore, India",
                        )
                        with gr.Row():
                            run_btn = gr.Button("Scout market", variant="primary")
                            reset_btn = gr.Button("New run", variant="secondary")
                        status = gr.Markdown(STATUS_IDLE, elem_classes=["tsc-prose"])
                        questions = gr.Markdown(elem_classes=["tsc-prose"])
                        answer = gr.Textbox(
                            label="Clarification answer",
                            lines=2,
                            placeholder=ANSWER_PLACEHOLDER,
                        )
                        resume_btn = gr.Button("Submit answer", variant="secondary")
                        errors = gr.Markdown(elem_classes=["tsc-prose"])
                    with gr.Column(scale=3):
                        brief_md = gr.Markdown(elem_classes=["tsc-prose"])
                with gr.Accordion("Run notes", open=False):
                    notes = gr.Markdown(elem_classes=["tsc-prose"])
                with gr.Accordion("Structured JSON", open=False):
                    structured = gr.JSON()
                files = gr.File(
                    label="Exports (.md and .json)",
                    file_count="multiple",
                    interactive=False,
                )
            guide_tab()

        # Keep this order in sync with ui.handlers._render / _failure / _reset.
        outputs = [
            thread_state, status, questions, answer,
            brief_md, structured, notes, errors, files,
        ]
        run_btn.click(_submit, [request, thread_state], outputs)
        request.submit(_submit, [request, thread_state], outputs)
        resume_btn.click(_resume, [answer, thread_state], outputs)
        answer.submit(_resume, [answer, thread_state], outputs)
        reset_btn.click(_reset, None, outputs)
    return demo


demo = build_ui()
demo.queue()

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
