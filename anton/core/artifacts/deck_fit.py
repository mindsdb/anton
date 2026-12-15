"""The host's fit script for slide decks (ENG-5521).

A deck is built on a fixed 1920x1080 stage that must be scaled and centred
to fit any window. The model used to write that code itself, and it kept
getting it wrong: a stage scaled by one axis, centred with `left: 50%`
and no matching translate, or scaled once before the frame had its size.
The slide then ran off the right and bottom of the preview.

So the host owns it. `ensure_deck_fit` puts one small script
(`deck_fit.js`) before the page's real `</body>`, replacing any copy
already there, never adding a second; `settle_deck_fit` also takes it off a
page that turns out not to be a deck. At run time the script finds the
stage:

* every element marked `data-deck-stage`, or else
* the outermost 1920x1080 elements (layout size, which a transform does not
  change) that are not pictures: a canvas, image, video, frame or SVG of
  that size, or a box holding only a canvas, video or frame, is not a
  stage (a box holding one image may be a title slide). Several of those
  are slides stacked in one parent, and the parent is fitted; slides
  stacked straight in the body are first moved into one host-owned wrapper
  (`data-anton-deck-wrap`), so the body and its fixed controls are never
  scaled and each slide keeps its own `translate` and `transform`. CSS
  written for them as children of the body (`body > .slide`) is copied,
  right after each such rule, for the slides inside the wrapper, wrapped in
  `:where()` so its specificity and cascade order do not change; a
  stylesheet from another origin cannot be read and is left as it is. A
  slide added to the body later joins the same wrapper. Slides one under
  another in normal flow are a scrolling page and are left alone.

It pins each stage with `position: fixed`, scales it from its top-left
corner by `min(width / 1920, height / 1080)` of the layout viewport
(`documentElement.clientWidth/clientHeight`, which a pinch-zoom does not
change), centres it, and hides the window's scrollbars. Parents that scale,
move, box or clip a fixed element (`zoom`, `scale`, `filter`,
`will-change`, `contain`, `clip-path`...) are put back to plain, and what
is left (a `container-type`, kept for the stage's cqw units) is measured
and corrected on the next pass. Controls next to the stage are lifted
above it; a large panel of them flush with one side of the window and
spanning most of it (speaker notes, a thumbnail strip) keeps its room and
the stage fits in the rest, while a centred dialog never takes room. A
full-screen request for the stage or a part of a slide goes to the whole
page (the browser's full-screen styles would undo the scale); a video or
canvas keeps its own.

It runs again on load, resize, fonts loading, and whenever the page's own
code changes a style or class (its own writes are compared first, so it
never loops). A stage marked or added later is found at once; on a busy
page an empty scan is reused for 300ms, with one more pass after it.
Elements that stop being a stage, and every inline style it changed, are
given back. While printing it steps aside, so `@page { size: 1920px
1080px }` prints one slide per page as before. A page with no stage is
left untouched.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["DECK_FIT_MARKER", "DECK_FIT_SCRIPT", "ensure_deck_fit", "has_deck_fit", "has_deck_stage",
           "is_component_page", "looks_like_deck", "remove_deck_fit", "settle_deck_fit", "strip_deck_fit"]

DECK_FIT_MARKER = "data-anton-deck-fit"

# The script itself lives in `deck_fit.js`, next to this file, so it can be
# read and reviewed as JavaScript. It must stay plain ES5 and never hold a
# closing script tag.
DECK_FIT_SCRIPT = (
    "<script " + DECK_FIT_MARKER + ">\n"
    + Path(__file__).with_name("deck_fit.js").read_text(encoding="utf-8")
    + "</script>"
)

# Any copy of the script, current or from an older anton.
_BLOCK_RE = re.compile(r"<script\b[^>]*\b" + DECK_FIT_MARKER + r"\b[^>]*>.*?</script\s*>", re.S | re.I)
# The same with the line breaks `ensure_deck_fit` puts around it, so a
# second call gives back exactly the first call's page.
_BLOCK_AFTER_RE = re.compile(_BLOCK_RE.pattern + r"\n?", re.S | re.I)
_BLOCK_LINE_RE = re.compile(r"\n?" + _BLOCK_RE.pattern + r"\n?", re.S | re.I)
# Where `</body>` may be: not inside a script, a style or a comment (an
# unclosed one runs to the end), so a `document.write("...</body>")` string
# never takes the script.
_SKIP_OR_BODY_RE = re.compile(
    r"<!--.*?(?:-->|\Z)|<script\b[^>]*>.*?(?:</script\s*>|\Z)|<style\b[^>]*>.*?(?:</style\s*>|\Z)|(</body\s*>)",
    re.S | re.I,
)

# A deck by its build: a 1920x1080 stage and slides. Read on the page, so an
# existing deck edited later is recognised whatever the request said.
_W_RE = re.compile(r"\b1920(?:px)?\b")
_H_RE = re.compile(r"\b1080(?:px)?\b")
# An element whose class list holds the word `slide` ("slider", "slideUp" do not count).
_SLIDE_CLASS_RE = re.compile(r"""\bclass\s*=\s*(?:"[^"]*\bslide\b(?!-)[^"]*"|'[^']*\bslide\b(?!-)[^']*'|slide\b(?!-))""", re.I)
# A `.slide` rule in CSS, or a slide made in JS.
_SLIDE_RULE_RE = re.compile(r"\.slide\b(?![-\w])\s*[{,.:>\[\s]", re.I)
_SLIDE_JS_RE = re.compile(r"""(?:className\s*=|classList\.(?:add|toggle)\()\s*['"][^'"]*\bslide\b(?!-)""", re.I)
_STAGE_ATTR_RE = re.compile(r"\bdata-deck-stage\b|\bdataset\.deckStage\b", re.I)


def has_deck_fit(html: str) -> bool:
    return bool(_BLOCK_RE.search(html or ""))


def strip_deck_fit(html: str) -> str:
    """HTML without any copy of the host's fit script."""
    return _BLOCK_RE.sub("", html or "")


def has_deck_stage(html: str) -> bool:
    """Whether the page marks its stage `data-deck-stage` (the host script's own text does not count)."""
    return bool(_STAGE_ATTR_RE.search(_BLOCK_RE.sub("", html or "")))


def is_component_page(html: str) -> bool:
    """Whether HTML was compiled from a CoworkPage program: never a deck, and never given the script.

    Its editable part is the program between the two markers alone; a
    script added outside it is refused by the editor and lost on the next build.
    """
    from anton.core.tools.generate_artifact.component_page import BEGIN, END

    return bool(html) and html.count(BEGIN) == 1 and html.count(END) == 1


def looks_like_deck(html: str) -> bool:
    """Whether HTML is a slide deck on a 1920x1080 stage, by its own content (the fit script does not count).

    A page that marks a stage, or holds 1920 and 1080 and more than one
    slide: two elements of class `slide`, or one with a `.slide` rule, or
    slides made in JS with a `.slide` rule. A 1920x1080 canvas next to a
    `slider`, or a wide photo next to a `slideUp` animation, is not one.
    """
    if not html or is_component_page(html):
        return False
    # The page's own signals only: a script added before (by an older,
    # looser check) is no reason to keep calling the page a deck.
    html = strip_deck_fit(html)
    if has_deck_stage(html):
        return True
    if not (_W_RE.search(html) and _H_RE.search(html)):
        return False
    classes = len(_SLIDE_CLASS_RE.findall(html))
    if classes >= 2:
        return True
    rule = bool(_SLIDE_RULE_RE.search(html))
    return rule and (classes >= 1 or bool(_SLIDE_JS_RE.search(html)))


def _body_end(html: str) -> int | None:
    """Where the page's real `</body>` starts: the last one outside scripts, styles and comments."""
    at = None
    for m in _SKIP_OR_BODY_RE.finditer(html):
        if m.group(1):
            at = m.start(1)
    return at


def ensure_deck_fit(html: str) -> str:
    """HTML with exactly one current fit script, right before the real `</body>`.

    Every older copy is removed first, so the call is idempotent and an
    edit that changed the script gets it back. A page without a `</body>`
    of its own (outside scripts, styles and comments) gets it at the end.
    """
    if not html:
        return html
    stripped = _BLOCK_LINE_RE.sub("", html)
    at = _body_end(stripped)
    if at is None:
        joiner = "" if stripped.endswith("\n") else "\n"
        return stripped + joiner + DECK_FIT_SCRIPT + "\n"
    head = stripped[:at]
    joiner = "" if not head or head.endswith("\n") else "\n"
    return head + joiner + DECK_FIT_SCRIPT + "\n" + stripped[at:]


def remove_deck_fit(html: str) -> str:
    """HTML without any copy of the fit script, nor the line break `ensure_deck_fit` put after it."""
    if not html or not has_deck_fit(html):
        return html
    return _BLOCK_AFTER_RE.sub("", html)


def settle_deck_fit(html: str, deck: bool) -> str:
    """The page with the fit script when it is a deck, and without it when it is not."""
    if deck:
        return ensure_deck_fit(html)
    return remove_deck_fit(html)
