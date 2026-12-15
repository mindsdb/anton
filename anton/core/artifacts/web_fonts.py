"""The web fonts an artifact page may load (ENG-5497).

Fontsource packages on jsDelivr, each at one exact version and under the SIL
Open Font License. A page loads one with a `<link rel="stylesheet">` to its
`index.css`, which names the font files beside it in the same package. The
hosts that show a page allow exactly these:

- cowork's web shell (`index-web.html`), whose policy a `srcdoc` preview
  inherits, allows jsDelivr in `style-src` and `font-src`;
- the render check (cowork-self-hosted `render-check/npm-packages.lock.json`)
  carries these packages, and serves jsDelivr only from what it carries;
- published, draft and desktop previews set no `style-src` or `font-src`.

So this list, the render check's lock and the generator's rules move
together: a font named here and not carried there leaves the page
unverified. cowork-self-hosted's e2e test reads the packages the rules name
and fails on one the lock does not carry.
"""

from __future__ import annotations

import re
import textwrap
from typing import NamedTuple

FONT_HOST = "https://cdn.jsdelivr.net/npm/"


class WebFont(NamedTuple):
    # NAME@VERSION, written whole so cowork-self-hosted's e2e test finds it.
    spec: str
    # The `font-family` name its stylesheet declares.
    family: str
    # display: titles and big numbers; text: body copy; mono: code and figures.
    role: str

    @property
    def stylesheet(self) -> str:
        return f"{FONT_HOST}{self.spec}/index.css"


WEB_FONTS: tuple[WebFont, ...] = (
    WebFont("@fontsource-variable/fraunces@5.3.2", "Fraunces Variable", "display"),
    WebFont("@fontsource/instrument-serif@5.3.1", "Instrument Serif", "display"),
    WebFont("@fontsource-variable/playfair-display@5.3.1", "Playfair Display Variable", "display"),
    WebFont("@fontsource/dm-serif-display@5.3.1", "DM Serif Display", "display"),
    WebFont("@fontsource-variable/bricolage-grotesque@5.3.2", "Bricolage Grotesque Variable", "display"),
    WebFont("@fontsource-variable/syne@5.3.1", "Syne Variable", "display"),
    WebFont("@fontsource-variable/space-grotesk@5.3.1", "Space Grotesk Variable", "display"),
    WebFont("@fontsource-variable/inter@5.3.2", "Inter Variable", "text"),
    WebFont("@fontsource-variable/source-sans-3@5.3.2", "Source Sans 3 Variable", "text"),
    WebFont("@fontsource-variable/dm-sans@5.3.1", "DM Sans Variable", "text"),
    WebFont("@fontsource-variable/manrope@5.3.2", "Manrope Variable", "text"),
    WebFont("@fontsource-variable/jetbrains-mono@5.3.1", "JetBrains Mono Variable", "mono"),
)

# A stylesheet of one of these packages at its exact version: `index.css` or
# another of its stylesheets (an axis or italic file), never a parent path.
_FONT_STYLESHEET = re.compile(
    "^" + re.escape(FONT_HOST)
    + "(?:" + "|".join(re.escape(f.spec) for f in WEB_FONTS) + ")"
    + r"/[\w.-]+\.css$"
)


def is_web_font_stylesheet(url: str | None) -> bool:
    """Whether `url` is the stylesheet of a listed font at its listed version."""
    return bool(url) and bool(_FONT_STYLESHEET.match(url.strip()))


def _names(role: str) -> str:
    return ", ".join(f"{f.family} `{f.spec}`" for f in WEB_FONTS if f.role == role)


WEB_FONTS_GUIDANCE = textwrap.fill(
    "- WEB FONTS: a report, landing page or deck may load these fonts, and no "
    "others, each with one "
    '`<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/<package>@<version>/index.css">` '
    "in `<head>` and its family name first in `font-family`, then a system "
    "stack. Display: " + _names("display") + ". Text: " + _names("text")
    + ". Mono: " + _names("mono") + ". A dashboard, or a page that must work "
    "offline, keeps system stacks. No other font host, no `@import` and no "
    "`@font-face` of your own.",
    width=78, subsequent_indent="  ", break_long_words=False, break_on_hyphens=False,
)
