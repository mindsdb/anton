"""The style cards widget (ENG-5738): the best few catalog styles, and every
other one to browse, to pick a look from.

`build_page` fills `card_template.html` with the ranking (`select.ranking`).
The first three are the top picks: a screenshot of the style's showroom page
(`card_previews/`, a dashboard for a dashboard or tool, a newspaper
otherwise), its palette with the brand applied, its signature moves, and its
display face cut to basic Latin and body face cut to the letters of its name
(`card_fonts/`). "Browse other styles" shows every style the org allows, in the same
order, each with a 240 px thumbnail for this page kind (`card_thumbs/`), its
moods and its details; search, filters and "Surprise me" run in the page.
All of it is `data:` URIs: an inline widget makes no network request. The
files are made by `scripts/build_style_catalog.py` (`--previews`, `--thumbs`,
`--card-fonts`) and named in each style's `card`. No model call: the page is
ready in milliseconds.

The widget's state is the readable JSON a voice assistant can read and set:

    {"title": "Q3 results", "options": [{"slug": "swiss", "name": "Swiss"}],
     "chosen": null, "dont_ask_again": null}

`options` holds the top picks only; `chosen` may be any style shown. Only
"Use this style" submits, as "Use <name>" ("Just pick for me" for the other
button), plus " — don't ask again (everywhere|in this project)" when the
person ticked it; `DONT_ASK_TEXT` is what is remembered then. A search with
no result offers `Show me styles like "<query>"`.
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
# The browser of every style makes this widget larger than the 200 KB the
# inline-pages skill asks of a hand-written one.
PAGE_MAX_BYTES = 340 * 1024
# The top picks (`TOP` in the template), shown large with their own faces.
TOP_PICKS = 3
_HERE = Path(__file__).parent
_FONTS_DIR = _HERE / "card_fonts"
_PREVIEWS_DIR = _HERE / "card_previews"
_THUMBS_DIR = _HERE / "card_thumbs"
# The showroom page each page kind is previewed on; any other kind: "daily".
_PREVIEW_APP = {"dashboard": "pulse", "tool": "pulse"}
# In the template's palette order (`PALETTE`).
_PALETTE = ("bg", "surface", "fg", "accent", "edge")
# The filter chips' short names for the catalog's families.
FAMILY_LABELS = {
    "Modernism": "Modernism", "Publishing": "Publishing", "Physical & industrial": "Physical & industrial",
    "Digital-native": "Digital-native", "Speculative futurism": "Futurism",
    "Digital archaeology": "Retro computing", "Original Studies": "Original studies",
}
# Signature moves: a top pick's, and (for size) each other style's.
_MAX_MOVES, _BROWSE_MOVES = 4, 2


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _face(file: str, faces: dict[str, str], weight: int) -> str:
    """The CSS family name of a card font file, its @font-face added to `faces` once; "" when absent."""
    path = _FONTS_DIR / file if file else None
    if path is None or not path.is_file():
        return ""
    name = "card-" + path.stem
    if name not in faces:
        faces[name] = (f"@font-face{{font-family:'{name}';font-weight:{weight};font-display:block;"
                       f"src:url({_data_uri(path, 'font/woff2')}) format('woff2')}}")
    return f"'{name}', "


def _moves(style: dict, most: int) -> list[str]:
    """What makes the style recognisable: its grammar, sentence by sentence, then its "do" rows."""
    moves: list[str] = []
    for move in [*re.split(r"(?<=[.!?])\s+", style["grammar"]), *style["do"]]:
        if move and move not in moves and len(moves) < most:
            moves.append(move)
    return moves


def _family(spec: dict) -> str:
    return spec["family"] or spec["stack"].split(",")[0].strip("' ")


def _entry(style: dict, page_kind: str, brand: dict | None, top: bool) -> dict:
    """What the browser and Learn more show of a style; a top pick's picture is its preview (`_top`),
    any other's a 240 px thumbnail."""
    values = tokens(style, brand)
    label = FAMILY_LABELS.get(style["family"], style["family"])
    thumb = _THUMBS_DIR / style["card"]["previews"][_PREVIEW_APP.get(page_kind, "daily")]
    return {
        "slug": style["slug"], "name": style["name"], "about": style["summary"],
        "family": label, "scheme": style["scheme"], "moods": style["moods"],
        # The rest a search matches (`select.query_score`): the family's own name too.
        "tags": [*([style["family"]] if label != style["family"] else []), *style["page_kinds"], *style["subjects"]],
        "thumb": "" if top or not thumb.is_file() else _data_uri(thumb, "image/webp"),
        "palette": [values[key] for key in _PALETTE], "moves": _moves(style, _MAX_MOVES if top else _BROWSE_MOVES),
        "display": _family(style["fonts"]["display"]), "body": _family(style["fonts"]["body"]),
    }


def _top(style: dict, page_kind: str, faces: dict[str, str]) -> dict:
    """A top pick's large preview and its own faces."""
    display, body = style["fonts"]["display"], style["fonts"]["body"]
    weight = max(display["weights"]) if display["weights"] else 700
    preview = _PREVIEWS_DIR / style["card"]["previews"][_PREVIEW_APP.get(page_kind, "daily")]
    return {
        "preview": _data_uri(preview, "image/webp") if preview.is_file() else "",
        "display": _face(style["card"]["font"], faces, weight) + display["stack"], "weight": weight,
        "body": _face(style["card"]["body_font"], faces, 400) + body["stack"],
    }


def _script_json(value: object) -> str:
    # Inside a <script>: a "</script>" in the person's title must not end it.
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("</", "<\\/").replace("<!--", "<\\!--")


def build_page(order: list[str], *, page_kind: str, title: str = "", brand: dict | None = None) -> tuple[str, dict]:
    """(the widget's HTML, its initial state) for the styles in `order`, best
    first: the first `TOP_PICKS` large, all of them in the browser.

    Within `PAGE_MAX_BYTES`, the brand logo dropped first if it must be."""
    styles = [s for s in (catalog.get(slug) for slug in order) if s]
    if not styles:
        raise ValueError("no known style to show")
    uri = (brand or {}).get("logo_data_uri")
    logo = uri if uri and logo_bytes(uri) else None
    faces: dict[str, str] = {}
    top = {s["slug"]: _top(s, page_kind, faces) for s in styles[:TOP_PICKS]}
    every = [_entry(s, page_kind, brand, s["slug"] in top) for s in styles]
    state = {
        "title": title.strip()[:120],
        "options": [{"slug": s["slug"], "name": s["name"]} for s in styles[:TOP_PICKS]],
        "chosen": None, "dont_ask_again": None,
    }
    template = (_HERE / "card_template.html").read_text(encoding="utf-8")
    page = (template.replace("/*__FONTS__*/", "\n".join(faces.values()))
            .replace("/*__STYLES__*/", _script_json(every))
            .replace("/*__TOP__*/", _script_json(top))
            .replace("/*__STATE__*/", _script_json(state)))
    for mark in (logo, None):
        filled = page.replace("/*__LOGO__*/", _script_json(mark or ""))
        if len(filled.encode("utf-8")) <= PAGE_MAX_BYTES:
            return filled, state
    raise ValueError("the style cards would exceed the widget size limit")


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
    "ARTIFACT_NAME", "DONT_ASK_TEXT", "FAMILY_LABELS", "MARKER", "SLUG_PREFIX", "TOP_PICKS", "build_page",
    "parse_submission",
]
