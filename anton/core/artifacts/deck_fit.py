"""The host's fit script for slide decks (ENG-5521).

A deck is built on a fixed 1920x1080 stage that must be scaled and centred
to fit any window. The model used to write that code itself, and it kept
getting it wrong: a stage scaled by one axis, centred with `left: 50%`
and no matching translate, or scaled once before the frame had its size.
The slide then ran off the right and bottom of the preview.

So the host owns it. `ensure_deck_fit` puts one small script before
`</body>` (replacing any copy already there, never adding a second). At
run time it finds the stage:

* every element marked `data-deck-stage`, or else
* the outermost visible elements laid out at exactly 1920x1080 (layout
  size, which a transform does not change). Several of those are fitted
  only when they are all absolutely or fixed positioned (slides stacked
  on one another); slides in normal flow, one under the other, are a
  scrolling page and are left alone.

It pins each stage with `position: fixed`, scales it by
`min(innerWidth / 1920, innerHeight / 1080)` from its top-left corner and
centres it, and hides the window's scrollbars. It runs again on load,
resize, fonts loading, and whenever the page's own code changes a style or
class (its own writes are compared first, so it never loops). While
printing it steps aside, so `@page { size: 1920px 1080px }` prints one
slide per page as before. A page with no such stage is left untouched.
"""

from __future__ import annotations

import re

__all__ = ["DECK_FIT_MARKER", "DECK_FIT_SCRIPT", "ensure_deck_fit", "has_deck_fit", "looks_like_deck"]

DECK_FIT_MARKER = "data-anton-deck-fit"

DECK_FIT_SCRIPT = (
    "<script " + DECK_FIT_MARKER + ">\n"
    "/* Host-owned: scales the 1920x1080 deck stage to fit the window. Rewritten on every save. */\n"
    "(function () {\n"
    "  var W = 1920, H = 1080, printing = false, queued = false, mine = [], cache = [], scanned = 0;\n"
    "  var PROPS = ['position', 'left', 'top', 'right', 'bottom', 'margin', 'transform-origin', 'transform',\n"
    "    'translate', 'scale', 'rotate'];\n"
    "  function set(el, prop, value) {\n"
    "    var s = el.style;\n"
    "    if (s.getPropertyValue(prop) !== value || s.getPropertyPriority(prop) !== 'important') {\n"
    "      s.setProperty(prop, value, 'important');\n"
    "    }\n"
    "  }\n"
    "  function positioned(el) {\n"
    "    var p = getComputedStyle(el).position;\n"
    "    return p === 'absolute' || p === 'fixed';\n"
    "  }\n"
    "  function scan() {\n"
    "    var marked = document.querySelectorAll('[data-deck-stage]');\n"
    "    if (marked.length) return Array.prototype.slice.call(marked);\n"
    "    var found = [], all = document.body.getElementsByTagName('*');\n"
    "    for (var i = 0; i < all.length; i++) {\n"
    "      var el = all[i];\n"
    "      if (el.offsetWidth !== W || el.offsetHeight !== H) continue;\n"
    "      var inner = false;\n"
    "      for (var j = 0; j < found.length; j++) if (found[j].contains(el)) { inner = true; break; }\n"
    "      if (!inner) found.push(el);\n"
    "    }\n"
    "    if (found.length > 1) {\n"
    "      for (var k = 0; k < found.length; k++) if (!positioned(found[k])) return [];\n"
    "    }\n"
    "    return found;\n"
    "  }\n"
    "  function stages() {\n"
    "    var now = Date.now(), fresh = cache.length && now - scanned < 300;\n"
    "    for (var i = 0; fresh && i < cache.length; i++) {\n"
    "      var c = cache[i];\n"
    "      if (!document.contains(c) || c.offsetWidth !== W || c.offsetHeight !== H) fresh = false;\n"
    "    }\n"
    "    if (!fresh) { cache = scan(); scanned = now; }\n"
    "    return cache;\n"
    "  }\n"
    "  function release() {\n"
    "    for (var i = 0; i < mine.length; i++) {\n"
    "      for (var j = 0; j < PROPS.length; j++) mine[i].style.removeProperty(PROPS[j]);\n"
    "    }\n"
    "    mine = []; cache = [];\n"
    "    document.documentElement.style.removeProperty('overflow');\n"
    "    if (document.body) document.body.style.removeProperty('overflow');\n"
    "  }\n"
    "  function fit() {\n"
    "    queued = false;\n"
    "    if (printing || !document.body) return;\n"
    "    var list = stages();\n"
    "    if (!list.length) return;\n"
    "    var vw = window.innerWidth, vh = window.innerHeight;\n"
    "    if (!vw || !vh) return;\n"
    "    var k = Math.floor(Math.min(vw / W, vh / H) * 10000) / 10000;\n"
    "    var left = Math.round((vw - W * k) / 2) + 'px', top = Math.round((vh - H * k) / 2) + 'px';\n"
    "    set(document.documentElement, 'overflow', 'hidden');\n"
    "    set(document.body, 'overflow', 'hidden');\n"
    "    for (var i = 0; i < list.length; i++) {\n"
    "      var el = list[i];\n"
    "      if (mine.indexOf(el) < 0) mine.push(el);\n"
    "      for (var a = el.parentElement; a && a !== document.documentElement; a = a.parentElement) {\n"
    "        if (getComputedStyle(a).transform !== 'none') set(a, 'transform', 'none');\n"
    "      }\n"
    "      set(el, 'position', 'fixed');\n"
    "      set(el, 'left', left);\n"
    "      set(el, 'top', top);\n"
    "      set(el, 'right', 'auto');\n"
    "      set(el, 'bottom', 'auto');\n"
    "      set(el, 'margin', '0px');\n"
    "      set(el, 'transform-origin', '0px 0px');\n"
    "      set(el, 'transform', 'scale(' + k + ')');\n"
    "      set(el, 'translate', 'none');\n"
    "      set(el, 'scale', 'none');\n"
    "      set(el, 'rotate', 'none');\n"
    "    }\n"
    "  }\n"
    "  function later() {\n"
    "    if (queued) return;\n"
    "    queued = true;\n"
    "    (window.requestAnimationFrame || setTimeout)(function () { try { fit(); } catch (e) { queued = false; } });\n"
    "  }\n"
    "  function toPrint(on) {\n"
    "    printing = on;\n"
    "    if (on) release(); else later();\n"
    "  }\n"
    "  try {\n"
    "    window.addEventListener('resize', later);\n"
    "    window.addEventListener('load', later);\n"
    "    window.addEventListener('beforeprint', function () { toPrint(true); });\n"
    "    window.addEventListener('afterprint', function () { toPrint(false); });\n"
    "    var mq = window.matchMedia && window.matchMedia('print');\n"
    "    if (mq) {\n"
    "      var onPrint = function (e) { toPrint(e.matches); };\n"
    "      if (mq.addEventListener) mq.addEventListener('change', onPrint); else if (mq.addListener) mq.addListener(onPrint);\n"
    "    }\n"
    "    if (window.ResizeObserver) new ResizeObserver(later).observe(document.documentElement);\n"
    "    if (window.MutationObserver) {\n"
    "      new MutationObserver(later).observe(document.documentElement, {\n"
    "        attributes: true, attributeFilter: ['style', 'class', 'hidden', 'data-deck-stage'],\n"
    "        childList: true, subtree: true\n"
    "      });\n"
    "    }\n"
    "    if (document.fonts && document.fonts.ready) document.fonts.ready.then(later);\n"
    "    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', later); else later();\n"
    "  } catch (e) {}\n"
    "})();\n"
    "</script>"
)

# Any copy of the script, current or from an older anton.
_BLOCK_RE = re.compile(r"<script\b[^>]*\b" + DECK_FIT_MARKER + r"\b[^>]*>.*?</script\s*>", re.S | re.I)
# The same with the line breaks `ensure_deck_fit` puts around it, so a
# second call gives back exactly the first call's page.
_BLOCK_LINE_RE = re.compile(r"\n?" + _BLOCK_RE.pattern + r"\n?", re.S | re.I)
_BODY_END_RE = re.compile(r"</body\s*>", re.I)

# A deck by its build: a 1920x1080 stage and slides. Read on the page, so an
# existing deck edited later is recognised whatever the request said.
_W_RE = re.compile(r"\b1920(?:px)?\b")
_H_RE = re.compile(r"\b1080(?:px)?\b")
_SLIDE_RE = re.compile(r"slide", re.I)


def has_deck_fit(html: str) -> bool:
    return bool(_BLOCK_RE.search(html or ""))


def looks_like_deck(html: str) -> bool:
    """Whether HTML is a slide deck on a 1920x1080 stage (or already carries the fit script)."""
    if not html:
        return False
    if has_deck_fit(html) or "data-deck-stage" in html:
        return True
    return bool(_W_RE.search(html) and _H_RE.search(html) and _SLIDE_RE.search(html))


def ensure_deck_fit(html: str) -> str:
    """HTML with exactly one current fit script, right before `</body>`.

    Every older copy is removed first, so the call is idempotent and an
    edit that changed the script gets it back. A page without `</body>`
    gets it at the end.
    """
    if not html:
        return html
    stripped = _BLOCK_LINE_RE.sub("", html)
    ends = list(_BODY_END_RE.finditer(stripped))
    if not ends:
        joiner = "" if stripped.endswith("\n") else "\n"
        return stripped + joiner + DECK_FIT_SCRIPT + "\n"
    at = ends[-1].start()
    head = stripped[:at]
    joiner = "" if not head or head.endswith("\n") else "\n"
    return head + joiner + DECK_FIT_SCRIPT + "\n" + stripped[at:]
