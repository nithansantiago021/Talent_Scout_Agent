"""Vibrant, high-contrast Gradio theme and the shared CSS kit.

Everything visual lives here: ``THEME`` carries Gradio's design tokens and
``CSS`` defines the small class vocabulary (``tsc-hero``, ``tsc-card``,
``tsc-badge``, ``tsc-prose`` tables) reused by ``ui/guide_tab.py`` and
``app.py``. Gradio 6 moved ``theme``/``css`` off ``Blocks``, so both are passed
to ``demo.launch(...)``.
"""

from __future__ import annotations

from html import escape
from typing import Literal

import gradio as gr

Tone = Literal["py", "llm", "neutral"]

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.cyan,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "Consolas", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
    spacing_size=gr.themes.sizes.spacing_md,
).set(
    # Bold violet-to-cyan identity that still keeps body text at AA contrast.
    body_background_fill="linear-gradient(150deg, #f7f5ff 0%, #eef6ff 50%, #f1fffb 100%)",
    body_background_fill_dark="linear-gradient(150deg, #0b1020 0%, #101a33 50%, #0b1d1a 100%)",
    block_background_fill="#ffffff",
    block_background_fill_dark="#151c2f",
    block_border_width="1px",
    block_border_color="rgba(124, 58, 237, 0.18)",
    block_border_color_dark="rgba(129, 140, 248, 0.30)",
    block_radius="16px",
    block_shadow="0 1px 2px rgba(15, 23, 42, 0.05), 0 10px 30px rgba(79, 70, 229, 0.07)",
    block_shadow_dark="0 1px 2px rgba(0, 0, 0, 0.45), 0 10px 30px rgba(2, 6, 23, 0.65)",
    block_label_background_fill="rgba(124, 58, 237, 0.10)",
    block_label_text_color="#5b21b6",
    block_label_text_color_dark="#c4b5fd",
    block_label_text_weight="600",
    input_border_color="rgba(100, 116, 139, 0.30)",
    input_border_color_focus="#7c3aed",
    button_primary_background_fill="linear-gradient(135deg, #7c3aed 0%, #06b6d4 100%)",
    button_primary_background_fill_hover="linear-gradient(135deg, #6d28d9 0%, #0891b2 100%)",
    button_primary_text_color="#ffffff",
    button_primary_border_color="transparent",
    button_secondary_background_fill="rgba(124, 58, 237, 0.10)",
    button_secondary_text_color="#5b21b6",
    button_secondary_text_color_dark="#c4b5fd",
    button_secondary_border_color="rgba(124, 58, 237, 0.30)",
    link_text_color="#6d28d9",
    link_text_color_dark="#a5b4fc",
    table_odd_background_fill="rgba(124, 58, 237, 0.05)",
    table_even_background_fill="transparent",
    table_border_color="rgba(148, 163, 184, 0.40)",
    table_row_focus="rgba(6, 182, 212, 0.16)",
    checkbox_background_color_selected="#7c3aed",
    slider_color="#06b6d4",
)

CSS = """
/* Hero band above the tabs */
.tsc-hero {
  border-radius: 20px;
  padding: 22px 26px;
  margin-bottom: 6px;
  color: #ffffff;
  background: linear-gradient(135deg, #4c1d95 0%, #7c3aed 45%, #06b6d4 100%);
  box-shadow: 0 12px 34px rgba(76, 29, 149, 0.32);
}
.tsc-hero h1 { margin: 0; font-size: 1.7rem; letter-spacing: -0.02em; }
.tsc-hero p { margin: 6px 0 0; opacity: 0.92; font-size: 0.95rem; }

/* Badges: solid, saturated pills that stay legible in both colour modes */
.tsc-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.tsc-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 11px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  text-transform: uppercase;
  color: #ffffff;
  white-space: nowrap;
}
.tsc-badge--py { background: #0d9488; }
.tsc-badge--llm { background: #7c3aed; }
.tsc-badge--neutral { background: #475569; }

/* Cards and grids */
.tsc-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 14px;
  margin: 10px 0 4px;
}
.tsc-card {
  border: 1px solid var(--border-color-primary, rgba(124, 58, 237, 0.20));
  border-radius: 16px;
  padding: 16px 18px;
  background: var(--block-background-fill, #ffffff);
  color: var(--body-text-color, #0f172a);
  box-shadow: 0 6px 18px rgba(79, 70, 229, 0.08);
}
.tsc-card h3 { margin: 0 0 4px; font-size: 1rem; letter-spacing: -0.01em; }
.tsc-card p { margin: 0; font-size: 0.9rem; line-height: 1.55; opacity: 0.88; }
.tsc-card .tsc-badges { margin-top: 8px; }
.tsc-card code { font-size: 0.82rem; padding: 1px 5px; border-radius: 6px; }

/* Ordered workflow steps */
.tsc-steps { margin: 8px 0 0; padding-left: 20px; line-height: 1.7; }
.tsc-steps li { margin-bottom: 6px; }

/* Markdown prose: tables, headings, and inline code */
.tsc-prose table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
  margin: 10px 0;
}
.tsc-prose th {
  text-align: left;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-size: 0.72rem;
  background: rgba(124, 58, 237, 0.12);
}
.tsc-prose th, .tsc-prose td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--border-color-primary, rgba(148, 163, 184, 0.35));
}
.tsc-prose tr:nth-child(even) td { background: rgba(124, 58, 237, 0.04); }
.tsc-prose h1, .tsc-prose h2 { letter-spacing: -0.02em; }
.tsc-prose h2 { border-bottom: 2px solid rgba(6, 182, 212, 0.35); padding-bottom: 4px; }
.tsc-prose code {
  background: rgba(124, 58, 237, 0.10);
  color: inherit;
  padding: 1px 5px;
  border-radius: 6px;
}
"""


def badge(label: str, tone: Tone = "neutral") -> str:
    """Inline provenance pill; ``tone`` says where the number came from."""
    return f'<span class="tsc-badge tsc-badge--{tone}">{escape(label)}</span>'


def card(title: str, body: str, badges: str = "") -> str:
    """Rounded panel with an optional row of pre-rendered badges."""
    pills = f'<div class="tsc-badges">{badges}</div>' if badges else ""
    return (
        f'<div class="tsc-card"><h3>{escape(title)}</h3>'
        f"<p>{escape(body)}</p>{pills}</div>"
    )


def card_grid(*cards: str) -> str:
    """Lay out already-built ``card()`` panels on a responsive grid."""
    return f'<div class="tsc-grid">{"".join(cards)}</div>'
