"""The web fonts an artifact page may load (ENG-5497, ENG-5738).

The verified list is `styles/fonts.json`: 44 Fontsource families, each at one
exact package version on jsDelivr, latin subset, one stylesheet per weight
with its sha384 SRI hash (and its woff2 file's), all under the SIL Open Font
License. A page loads a weight with one
`<link rel="stylesheet" href=... integrity=... crossorigin="anonymous">`; the
stylesheet names its woff2 beside it in the same pinned package. The style
section (`styles.render`) gives the builder the exact tags for the weights
its style uses, and the checks refuse any other font URL.

The hosts that show a page allow exactly these:

- cowork's web shell (`index-web.html`), whose policy a `srcdoc` preview
  inherits, allows jsDelivr in `style-src` and `font-src`;
- the render check (cowork-self-hosted `render-check/npm-packages.lock.json`)
  carries these packages, and serves jsDelivr only from what it carries;
- published, draft and desktop previews set no `style-src` or `font-src`.

So this list, the render check's lock and the generator's rules move
together. `scripts/check_web_fonts.py` re-fetches every URL and checks its
hash weekly and whenever the list changes.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

FONT_HOST = "https://cdn.jsdelivr.net/npm/"
FONTS_PATH = Path(__file__).with_name("styles") / "fonts.json"


class FontFile(NamedTuple):
    family: str
    weight: int
    css: str
    css_sri: str
    woff2: str
    woff2_sri: str


@lru_cache(maxsize=1)
def _fonts() -> dict[str, list[FontFile]]:
    out: dict[str, list[FontFile]] = {}
    for entry in json.loads(FONTS_PATH.read_text(encoding="utf-8")):
        out[entry["family"]] = [
            FontFile(entry["family"], int(w["weight"]), w["css"], w["css_sri"], w["woff2"], w["woff2_sri"])
            for w in entry["weights"]
        ]
    return out


def families() -> list[str]:
    return list(_fonts())


def weights(family: str) -> list[int]:
    return [f.weight for f in _fonts().get(family, ())]


def font_file(family: str, weight: int) -> FontFile | None:
    return next((f for f in _fonts().get(family, ()) if f.weight == weight), None)


@lru_cache(maxsize=1)
def _stylesheets() -> frozenset[str]:
    return frozenset(f.css for files in _fonts().values() for f in files)


def link_tag(file: FontFile) -> str:
    return f'<link rel="stylesheet" href="{file.css}" integrity="{file.css_sri}" crossorigin="anonymous">'


def is_web_font_stylesheet(url: str | None) -> bool:
    """Whether `url` is, exactly, one of the verified stylesheets."""
    return bool(url) and url.strip() in _stylesheets()


# A font stylesheet or file by where it comes from: a font service, or a
# font package on a CDN. Any of these but a verified stylesheet is refused.
_FONT_URL = re.compile(
    r"^(?:https?:)?//(?:fonts\.googleapis\.com|fonts\.gstatic\.com|fonts\.bunny\.net|use\.typekit\.net|"
    r"p\.typekit\.net|fonts\.cdnfonts\.com|api\.fontshare\.com|rsms\.me|[^/]+/npm/@fontsource)",
    re.I,
)


def is_font_url(url: str | None) -> bool:
    """Whether `url` points at a web font or a font stylesheet."""
    text = (url or "").strip()
    return bool(_FONT_URL.match(text)) or bool(re.search(r"\.(?:woff2?|ttf|otf|eot)(?:[?#]|$)", text, re.I) and
                                               re.match(r"^(?:https?:)?//", text))


WEB_FONTS_GUIDANCE = """\
- WEB FONTS: load exactly the `<link rel="stylesheet" ...>` tags the STYLE
  section lists (pinned Fontsource stylesheets on jsDelivr, each with its
  `integrity` and `crossorigin="anonymous"`), in `<head>`, copied whole, and
  set each family first in its `font-family` stack before the system
  fallbacks given there. No other font URL or host, no `@import` and no
  `@font-face` of your own. Without a STYLE section, or for a page that must
  work offline, keep system stacks."""
