"""Reusable Gradio UI package for the Talent Market Scout Agent.

``theme`` owns all visual tokens and the shared CSS classes, ``guide_tab``
renders the in-app documentation, and ``handlers`` owns session state, the
graph callbacks, and the ``.md``/``.json`` exports. ``app.py`` only wires them.
"""

from __future__ import annotations

from ui.guide_tab import guide_tab
from ui.theme import CSS, THEME, badge, card, card_grid

__all__ = ["CSS", "THEME", "badge", "card", "card_grid", "guide_tab"]
