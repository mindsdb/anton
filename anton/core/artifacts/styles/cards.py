"""The style cards widget (ENG-5738): a few live specimens to pick a look from.

`build_page` fills `card_template.html` with the chosen styles' tokens, a
mock of the page kind, and their display faces cut to basic Latin
(`card_fonts/`, made by `scripts/build_style_catalog.py --card-fonts` from
the verified woff2 files) as `data:` URIs: an inline widget makes no network
request. No model call: the page is ready in milliseconds.

The widget's state is the readable JSON a voice assistant can read and set:

    {"page_kind": "deck", "title": "Q3 results", "options": [{"slug": "swiss", "name": "Swiss"}],
     "chosen": null, "dont_ask_again": null}

Picking a card submits "Use <name>" ("Just pick for me" for the other
button), plus " — don't ask again (everywhere|in this project)" when the
person ticked it; `DONT_ASK_TEXT` is what is remembered then.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from . import catalog
from .brand import logo_bytes
from .render import tokens

SLUG_PREFIX = "style-options-"
ARTIFACT_NAME = "Style options"
MARKER = "[style-cards:off]"
DONT_ASK_TEXT = f"Don't ask me to choose a style before building an artifact; pick one yourself. {MARKER}"
MAX_CARDS = 4
PAGE_MAX_BYTES = 200 * 1024
# A logo larger than this stays out of the cards (the whole widget must fit its limit).
_CARD_LOGO_MAX_BYTES = 40 * 1024
_HERE = Path(__file__).parent
_FONTS_DIR = _HERE / "card_fonts"


def _font_file(family: str, weight: int) -> Path:
    return _FONTS_DIR / (re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-") + f"-{weight}.woff2")


def _face(style: dict) -> tuple[str, str, int]:
    """(@font-face rule or "", CSS family stack, weight) for the style's display type."""
    spec = style["fonts"]["display"]
    weight = max(spec["weights"]) if spec["weights"] else 700
    path = _font_file(spec["family"], weight) if spec["family"] else None
    if path is None or not path.is_file():
        return "", spec["stack"], weight
    name = f"card-{style['slug']}"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    rule = (f"@font-face{{font-family:'{name}';font-weight:{weight};font-display:block;"
            f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")
    return rule, f"'{name}', {spec['stack']}", weight


def _card(style: dict, brand: dict | None, logo: str | None) -> tuple[dict, str]:
    rule, display, weight = _face(style)
    values = tokens(style, brand)
    trait = style.get("card") or {}
    radius = f"{brand['radius']}px" if (brand or {}).get("radius") is not None else trait.get("radius", "")
    css_vars = {
        "bg": values["bg"], "fg": values["fg"], "surface": values["surface"], "accent": values["accent"],
        "on-accent": values["on-accent"], "edge": values["edge"], "display": display, "weight": str(weight),
        "body": style["fonts"]["body"]["stack"],
    }
    for key, value in (("radius", radius), ("border", trait.get("border", "")), ("shadow", trait.get("shadow", ""))):
        if value:
            css_vars[key] = value
    card = {
        "name": style["name"], "why": style["summary"],
        "swatches": [values["bg"], values["fg"], values["accent"], values["surface"]],
        "vars": css_vars,
    }
    if logo:
        card["logo"] = logo
    return card, rule


def _script_json(value: object) -> str:
    # Inside a <script>: a "</script>" in the person's title must not end it.
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")


def build_page(slugs: list[str], *, page_kind: str, title: str = "", brand: dict | None = None) -> tuple[str, dict]:
    """(the widget's HTML, its initial state) for these styles, at most `MAX_CARDS`."""
    styles = [s for s in (catalog.get(slug) for slug in slugs) if s][:MAX_CARDS]
    if not styles:
        raise ValueError("no known style to show")
    logo = None
    uri = (brand or {}).get("logo_data_uri")
    found = logo_bytes(uri) if uri else None
    if found and len(found[1]) <= _CARD_LOGO_MAX_BYTES:
        logo = uri
    cards, faces = {}, []
    for style in styles:
        card, rule = _card(style, brand, logo)
        cards[style["slug"]] = card
        if rule:
            faces.append(rule)
    state = {
        "page_kind": page_kind, "title": title.strip()[:120],
        "options": [{"slug": s["slug"], "name": s["name"]} for s in styles],
        "chosen": None, "dont_ask_again": None,
    }
    template = (_HERE / "card_template.html").read_text(encoding="utf-8")
    page = (template.replace("/*__FONTS__*/", "\n".join(faces))
            .replace("/*__CARDS__*/", _script_json(cards))
            .replace("/*__STATE__*/", _script_json(state)))
    if len(page.encode("utf-8")) > PAGE_MAX_BYTES:
        raise ValueError("the style cards would exceed the widget size limit")
    return page, state


def parse_submission(text: str) -> dict | None:
    """The state a style-cards Submit carried, or None when `text` is not one.

    A widget's Submit reaches the agent as its message, then
    "(About the artifact `<slug>`.)" and the state as a ```json block.
    """
    m = re.search(r"\(About the artifact `(" + re.escape(SLUG_PREFIX) + r"[^`\n]+)`\.\)\s*```json\n(.*?)\n```\s*$",
                  text or "", re.S)
    if m is None:
        return None
    try:
        state = json.loads(m.group(2))
    except ValueError:
        return None
    return state if isinstance(state, dict) else None


__all__ = [
    "ARTIFACT_NAME", "DONT_ASK_TEXT", "MARKER", "MAX_CARDS", "SLUG_PREFIX", "build_page", "parse_submission",
]
