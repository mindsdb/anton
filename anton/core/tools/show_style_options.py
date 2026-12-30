"""`show_style_options`: a few catalog styles as live cards to pick from (ENG-5738).

The cards are an inline widget (`artifacts.styles.cards`) built in code, with
no model call. A pick reaches the agent as an ordinary widget Submit ("Use
Swiss", then the widget's state); the agent passes the chosen slug as
`style` to `generate_artifact`. "Don't ask me again" is remembered here, in
code, before the turn runs (`remember_choice`, through `memorize`): a
`never` rule carrying `cards.MARKER`, globally or for this project, and
`cards_off` checks for it before any cards are shown. Browsing, searching
and "Learn more" happen in the widget itself, with no turn; a search with no
result can ask for styles like its words, which `query` ranks first in a
fresh widget.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from anton.core.tools.registry import ToolOutcome

if TYPE_CHECKING:
    from anton.core.session import ChatSession

_log = logging.getLogger(__name__)

SHOW_STYLE_OPTIONS_PROMPT = """\
STYLE CARDS:
- Before building a deck, landing page, poster or event page, call `show_style_options` when \
the user gave no style, brand, site or template and the look is open. Otherwise build first; \
you may offer cards afterwards to restyle.
- After it, end your turn. The pick arrives as "Use <name>" with the widget state: pass its \
`chosen` slug as `style` to `generate_artifact` (`edit_artifact` to restyle). "Just pick for \
me": build without `style`. `Show me styles like "<words>"`: call it again with those words \
as `query`."""


def cards_off(session: "ChatSession") -> bool:
    """Whether the user asked, globally or in this project, never to be shown style cards."""
    from anton.core.artifacts.styles.cards import MARKER

    cortex = getattr(session, "_cortex", None)
    if cortex is None:
        return False
    for hc in (getattr(cortex, "global_hc", None), getattr(cortex, "project_hc", None)):
        try:
            if hc is not None and MARKER in (hc.recall_rules() or ""):
                return True
        except Exception:  # noqa: BLE001 — unreadable memory never blocks the cards
            _log.info("memory rules unreadable for the style cards check", exc_info=True)
    return False


async def remember_choice(session: "ChatSession", user_input: object) -> bool:
    """Remember "don't ask again" from a style-cards Submit; True when written.

    Deterministic, so it never depends on the model noticing: `memorize`
    stores the exact `cards.DONT_ASK_TEXT` at the scope the person picked."""
    from anton.core.artifacts.styles.cards import DONT_ASK_TEXT, parse_submission
    from anton.core.tools.tool_handlers import handle_memorize

    text = user_input if isinstance(user_input, str) else "\n".join(
        b.get("text", "") for b in user_input if isinstance(b, dict) and b.get("type") == "text"
    ) if isinstance(user_input, list) else ""
    scope = (parse_submission(text) or {}).get("dont_ask_again")
    if scope not in ("global", "project"):
        return False
    outcome = await handle_memorize(session, {"entries": [{"text": DONT_ASK_TEXT, "kind": "never", "scope": scope}]})
    return isinstance(outcome, ToolOutcome) and outcome.ok is True


async def handle_show_style_options(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    from anton.core.artifacts.file_io import write_artifact_text
    from anton.core.artifacts.internal_files import INLINE_STATE_FILENAME
    from anton.core.artifacts.styles.brand import house_style
    from anton.core.artifacts.styles.cards import ARTIFACT_NAME, build_page
    from anton.core.artifacts.styles.select import PAGE_KINDS, page_kind_of
    from anton.core.tools.generate_artifact.design import brand_of, candidates
    from anton.core.tools.tool_handlers import _track_artifact, resolve_artifact_store

    if cards_off(session):
        return ToolOutcome("The user asked not to be shown style cards: build now without `style`.", ok=True)
    brand = brand_of(session)
    house = house_style(brand)
    if house:
        return ToolOutcome(f"The org's house style is `{house}`: build now; it is applied for you.", ok=True)
    store = resolve_artifact_store(session)
    if store is None:
        return ToolOutcome("No workspace here for the cards: build now without `style`.", ok=False,
                           reason="store_unavailable")
    request = str(tc_input.get("request") or "").strip()
    kind = str(tc_input.get("page_kind") or "").strip().lower()
    kind = kind if kind in PAGE_KINDS else page_kind_of(request)
    query = str(tc_input.get("query") or "").strip()[:120]
    order = candidates(session, page_kind=kind, texts=(request,), query=query, every=True)
    if not order:
        return ToolOutcome("No catalog style fits here: build now without `style`.", ok=True)
    html, state = build_page(order, page_kind=kind, title=str(tc_input.get("title") or ""), brand=brand)
    slug = store.create(name=ARTIFACT_NAME, description=f"Style options for a {kind}", type="html-app",
                        primary="index.html", display="widget").slug
    # The state too, so `inspect_artifact` sees what is offered.
    folder, pool = store.folder_for(slug), getattr(session, "_scratchpads", None)
    write_artifact_text(folder, "index.html", html, pool)
    write_artifact_text(folder, INLINE_STATE_FILENAME, json.dumps(state, ensure_ascii=False), pool)
    _track_artifact(session, store, slug, summary=f"Showed style options for a {kind}")
    names = ", ".join(f"{o['name']} ({o['slug']})" for o in state["options"])
    return ToolOutcome(f"Showed style cards `{slug}`: {names}. End your turn and wait for the pick.", ok=True)


def _tool():
    from anton.core.artifacts.styles.select import PAGE_KINDS
    from anton.core.tools.tool_defs import ToolDef

    return ToolDef(
        name="show_style_options",
        description=(
            "Show catalog styles as cards in the chat for the user to pick a look before a page is "
            "built. No model call."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "request": {"type": "string", "description": "What the user wants built, in their words."},
                "page_kind": {"type": "string", "enum": list(PAGE_KINDS)},
                "title": {"type": "string", "description": "Short title of the page, shown on the cards."},
                "query": {"type": "string", "description": "Words for a look the user asked for, ranked first."},
            },
            "required": ["request"],
        },
        handler=handle_show_style_options,
        prompt=SHOW_STYLE_OPTIONS_PROMPT,
    )


SHOW_STYLE_OPTIONS_TOOL = _tool()

__all__ = ["SHOW_STYLE_OPTIONS_TOOL", "cards_off", "handle_show_style_options", "remember_choice"]
