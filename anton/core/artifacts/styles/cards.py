"""The style cards widget (ENG-5738): a few catalog styles to pick a look from.

`build_page` fills `card_template.html` with the shortlist, up to six styles:
three shown, the next three revealed in the page itself. Each carries a screenshot
of the style's showroom page (`card_previews/`, a dashboard for a dashboard
or tool, a newspaper otherwise), its palette with the brand applied, its
signature moves, and its display face cut to basic Latin and body face cut to
the letters of its name (`card_fonts/`), all as `data:` URIs: an inline widget
makes no network request. Both are made by `scripts/build_style_catalog.py`
(`--previews`, `--card-fonts`) and named in each style's `card`. No model
call: the page is ready in milliseconds.

The widget's state is the readable JSON a voice assistant can read and set:

    {"title": "Q3 results", "options": [{"slug": "swiss", "name": "Swiss"}],
     "chosen": null, "dont_ask_again": null}

Only "Use this style" submits, as "Use <name>" ("Just pick for me" for the
other button), plus " — don't ask again (everywhere|in this project)" when
the person ticked it; `DONT_ASK_TEXT` is what is remembered then.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from . import catalog
from .brand import logo_bytes
from .render import tokens
from .select import MAX_SHORTLIST

SLUG_PREFIX = "style-options-"
ARTIFACT_NAME = "Style options"
MARKER = "[style-cards:off]"
DONT_ASK_TEXT = f"Don't ask me to choose a style before building an artifact; pick one yourself. {MARKER}"
PAGE_MAX_BYTES = 200 * 1024
# The styles shown at first (`FIRST` in the template); "More styles" reveals the rest.
_SHOWN = 3
_HERE = Path(__file__).parent
_FONTS_DIR = _HERE / "card_fonts"
_PREVIEWS_DIR = _HERE / "card_previews"
# The showroom page each page kind is previewed on; any other kind: "daily".
_PREVIEW_APP = {"dashboard": "pulse", "tool": "pulse"}
_PALETTE = (("bg", "Background"), ("surface", "Surface"), ("fg", "Ink"), ("accent", "Accent"), ("edge", "Rule"))
_MAX_MOVES = 4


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


def _moves(style: dict) -> list[str]:
    """What makes the style recognisable: its grammar, sentence by sentence, then its "do" rows."""
    moves: list[str] = []
    for move in [*re.split(r"(?<=[.!?])\s+", style["grammar"]), *style["do"]]:
        if move and move not in moves and len(moves) < _MAX_MOVES:
            moves.append(move)
    return moves


def _option(style: dict, page_kind: str, brand: dict | None, faces: dict[str, str]) -> dict:
    values = tokens(style, brand)
    display, body = style["fonts"]["display"], style["fonts"]["body"]
    weight = max(display["weights"]) if display["weights"] else 700
    preview = _PREVIEWS_DIR / style["card"]["previews"][_PREVIEW_APP.get(page_kind, "daily")]
    return {
        "name": style["name"], "about": style["summary"], "moves": _moves(style),
        "preview": _data_uri(preview, "image/webp") if preview.is_file() else "",
        "palette": [{"label": label, "value": values[key]} for key, label in _PALETTE],
        "on_accent": values["on-accent"],
        "display": {"family": display["family"] or display["stack"].split(",")[0].strip("' "),
                    "stack": _face(style["card"]["font"], faces, weight) + display["stack"], "weight": weight},
        "body": {"family": body["family"] or body["stack"].split(",")[0].strip("' "),
                 "stack": _face(style["card"]["body_font"], faces, 400) + body["stack"]},
    }


def _script_json(value: object) -> str:
    # Inside a <script>: a "</script>" in the person's title must not end it.
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")


def _fill(template: str, options: dict, faces: dict[str, str], state: dict, logo: str | None) -> str:
    return (template.replace("/*__FONTS__*/", "\n".join(faces.values()))
            .replace("/*__CARDS__*/", _script_json(options))
            .replace("/*__STATE__*/", _script_json(state))
            .replace("/*__LOGO__*/", _script_json(logo or "")))


def build_page(slugs: list[str], *, page_kind: str, title: str = "", brand: dict | None = None) -> tuple[str, dict]:
    """(the widget's HTML, its initial state) for these styles, at most `MAX_SHORTLIST`.

    Within `PAGE_MAX_BYTES`: past it the brand logo goes first, then the
    last styles, down to three."""
    styles = [s for s in (catalog.get(slug) for slug in slugs) if s][:MAX_SHORTLIST]
    if not styles:
        raise ValueError("no known style to show")
    uri = (brand or {}).get("logo_data_uri")
    logo = uri if uri and logo_bytes(uri) else None
    template = (_HERE / "card_template.html").read_text(encoding="utf-8")
    while True:
        faces: dict[str, str] = {}
        options = {s["slug"]: _option(s, page_kind, brand, faces) for s in styles}
        state = {
            "title": title.strip()[:120],
            "options": [{"slug": s["slug"], "name": s["name"]} for s in styles],
            "chosen": None, "dont_ask_again": None,
        }
        page = _fill(template, options, faces, state, logo)
        if len(page.encode("utf-8")) <= PAGE_MAX_BYTES:
            return page, state
        if logo:
            logo = None
        elif len(styles) > _SHOWN:
            styles.pop()
        else:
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
    "ARTIFACT_NAME", "DONT_ASK_TEXT", "MARKER", "SLUG_PREFIX", "build_page", "parse_submission",
]
