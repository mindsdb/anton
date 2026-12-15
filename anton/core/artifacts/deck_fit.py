"""The host's fit script for slide decks (ENG-5521).

A deck is built on a fixed 1920x1080 stage that must be scaled and centred
to fit any window. The model used to write that code itself, and it kept
getting it wrong: a stage scaled by one axis, centred with `left: 50%`
and no matching translate, or scaled once before the frame had its size.
The slide then ran off the right and bottom of the preview.

So the host owns it. `ensure_deck_fit` puts one small script before the
page's real `</body>` (replacing any copy already there, never adding a
second). At run time it finds the stage:

* every element marked `data-deck-stage`, or else
* the outermost visible elements laid out at exactly 1920x1080 (layout
  size, which a transform does not change), never a canvas, image, video,
  frame or SVG: a 1920x1080 picture is not a stage. Several of those are
  fitted only when they are all absolutely or fixed positioned (slides
  stacked on one another), and then through their shared parent, so a deck
  that hides its other slides with a transform keeps doing so; slides in
  normal flow, one under the other, are a scrolling page and are left alone.

It pins each stage with `position: fixed`, scales it from its top-left
corner by `min(width / 1920, height / 1080)` of the layout viewport
(`documentElement.clientWidth/clientHeight`, which a pinch-zoom does not
change) and centres it, and hides the window's scrollbars. Whatever its
parents do to it (a `zoom`, a `scale`, a `filter` or `will-change` that
makes them the containing block of a fixed element) is measured and
corrected on the next pass, so the stage lands where it should. Controls
next to the stage in normal flow are lifted above it, so the stage, now
fixed, cannot cover them. A full-screen request for the stage, or for
something inside it, goes to the whole page instead: the browser's own
full-screen styles would otherwise undo the scale.

It runs again on load, resize, fonts loading, and whenever the page's own
code changes a style or class (its own writes are compared first, so it
never loops). Elements that stop being a stage are given back. While
printing it steps aside, so `@page { size: 1920px 1080px }` prints one
slide per page as before. A page with no stage is left untouched.
"""

from __future__ import annotations

import re

__all__ = ["DECK_FIT_MARKER", "DECK_FIT_SCRIPT", "ensure_deck_fit", "has_deck_fit", "has_deck_stage",
           "is_component_page", "looks_like_deck", "strip_deck_fit"]

DECK_FIT_MARKER = "data-anton-deck-fit"

DECK_FIT_SCRIPT = (
    "<script " + DECK_FIT_MARKER + ">\n"
    "/* Host-owned: scales the 1920x1080 deck stage to fit the window. Rewritten on every save. */\n"
    "(function () {\n"
    "  var W = 1920, H = 1080, printing = false, queued = false, held = false, mine = [], lifted = [], cache = [], scanned = -1e9;\n"
    "  var touched = [];\n"
    "  var SKIP = /^(CANVAS|IMG|VIDEO|IFRAME|SVG|OBJECT|EMBED|PICTURE|AUDIO)$/;\n"
    "  var CONTROL = 'button, a[href], input, select, textarea, [role=button], [onclick]';\n"
    "  var de = document.documentElement;\n"
    "  /* Every property this script sets remembers the page's own inline value, given back by restore(). */\n"
    "  function set(el, prop, value) {\n"
    "    var s = el.style;\n"
    "    if (s.getPropertyValue(prop) === value && s.getPropertyPriority(prop) === 'important') return;\n"
    "    if (!el.__deckOrig) { el.__deckOrig = {}; touched.push(el); }\n"
    "    if (!(prop in el.__deckOrig)) el.__deckOrig[prop] = [s.getPropertyValue(prop), s.getPropertyPriority(prop)];\n"
    "    s.setProperty(prop, value, 'important');\n"
    "  }\n"
    "  function restore(el) {\n"
    "    var orig = el.__deckOrig;\n"
    "    if (!orig) return;\n"
    "    for (var prop in orig) {\n"
    "      if (orig[prop][0]) el.style.setProperty(prop, orig[prop][0], orig[prop][1]); else el.style.removeProperty(prop);\n"
    "    }\n"
    "    el.__deckOrig = null;\n"
    "    var at = touched.indexOf(el);\n"
    "    if (at >= 0) touched.splice(at, 1);\n"
    "  }\n"
    "  function positioned(el) {\n"
    "    var p = getComputedStyle(el).position;\n"
    "    return p === 'absolute' || p === 'fixed';\n"
    "  }\n"
    "  function sized(el) { return el.offsetWidth === W && el.offsetHeight === H; }\n"
    "  function scan() {\n"
    "    var marked = document.querySelectorAll('[data-deck-stage]'), out = [], i, j;\n"
    "    if (marked.length) {\n"
    "      for (i = 0; i < marked.length; i++) {\n"
    "        var inside = false;\n"
    "        for (j = 0; j < marked.length; j++) if (j !== i && marked[j].contains(marked[i])) { inside = true; break; }\n"
    "        if (!inside) out.push(marked[i]);\n"
    "      }\n"
    "      return out;\n"
    "    }\n"
    "    var all = document.body.getElementsByTagName('*');\n"
    "    for (i = 0; i < all.length; i++) {\n"
    "      var el = all[i];\n"
    "      if (SKIP.test(el.tagName.toUpperCase()) || !sized(el)) continue;\n"
    "      var inner = false;\n"
    "      for (j = 0; j < out.length; j++) if (out[j].contains(el)) { inner = true; break; }\n"
    "      if (!inner) out.push(el);\n"
    "    }\n"
    "    if (out.length < 2) return out;\n"
    "    var parent = out[0].parentElement;\n"
    "    for (i = 0; i < out.length; i++) {\n"
    "      if (!positioned(out[i]) || out[i].parentElement !== parent) return [];\n"
    "    }\n"
    "    return parent && parent !== de ? [parent] : [];\n"
    "  }\n"
    "  function stages() {\n"
    "    var now = Date.now(), fresh = now - scanned < 300;\n"
    "    for (var i = 0; fresh && i < cache.length; i++) {\n"
    "      var c = cache[i];\n"
    "      if (!de.contains(c) || !(c.hasAttribute('data-deck-stage') || sized(c))) fresh = false;\n"
    "    }\n"
    "    if (!fresh) { cache = scan(); scanned = now; }\n"
    "    return cache;\n"
    "  }\n"
    "  function giveBack(el) {\n"
    "    restore(el);\n"
    "    el.__deckFit = null;\n"
    "  }\n"
    "  function release() {\n"
    "    for (var i = 0; i < mine.length; i++) mine[i].__deckFit = null;\n"
    "    while (touched.length) restore(touched[touched.length - 1]);\n"
    "    mine = []; lifted = []; cache = []; scanned = -1e9; held = false;\n"
    "  }\n"
    "  function viewport() {\n"
    "    var vw = de.clientWidth, vh = de.clientHeight;\n"
    "    if (document.compatMode === 'BackCompat' || !vw || !vh) { vw = window.innerWidth; vh = window.innerHeight; }\n"
    "    return [vw, vh];\n"
    "  }\n"
    "  function neutralise(el) {\n"
    "    for (var a = el.parentElement; a; a = a.parentElement) {\n"
    "      var cs = getComputedStyle(a);\n"
    "      if (cs.transform && cs.transform !== 'none') set(a, 'transform', 'none');\n"
    "      if (cs.translate && cs.translate !== 'none') set(a, 'translate', 'none');\n"
    "      if (cs.scale && cs.scale !== 'none') set(a, 'scale', 'none');\n"
    "      if (cs.rotate && cs.rotate !== 'none') set(a, 'rotate', 'none');\n"
    "      if (cs.zoom && cs.zoom !== '1' && cs.zoom !== 'normal') set(a, 'zoom', '1');\n"
    "      if (a === de) break;\n"
    "    }\n"
    "  }\n"
    "  function lift(el) {\n"
    "    for (var node = el; node && node !== de && node !== document.body; node = node.parentElement) {\n"
    "      var kids = node.parentElement ? node.parentElement.children : [];\n"
    "      for (var i = 0; i < kids.length; i++) {\n"
    "        var k = kids[i];\n"
    "        if (k === node || lifted.indexOf(k) >= 0 || mine.indexOf(k) >= 0) continue;\n"
    "        if (/^(SCRIPT|STYLE|LINK|META|TEMPLATE|NOSCRIPT)$/.test(k.tagName.toUpperCase())) continue;\n"
    "        if (getComputedStyle(k).position !== 'static') continue;\n"
    "        if (!(k.matches && (k.matches(CONTROL) || k.querySelector(CONTROL)))) continue;\n"
    "        var r = k.getBoundingClientRect(), v = viewport();\n"
    "        if (r.width * r.height > 0.25 * v[0] * v[1]) continue;\n"
    "        set(k, 'position', 'relative');\n"
    "        set(k, 'z-index', '1');\n"
    "        lifted.push(k);\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "  function intact(el, last) {\n"
    "    /* Only what this script set is measured: a transform the page just wrote is put back first. */\n"
    "    var st = el.style;\n"
    "    return st.getPropertyValue('transform') === 'scale(' + last.s + ')' && st.getPropertyPriority('transform') === 'important'\n"
    "      && st.getPropertyValue('left') === last.x + 'px' && st.getPropertyValue('top') === last.y + 'px'\n"
    "      && st.getPropertyValue('position') === 'fixed';\n"
    "  }\n"
    "  function place(el, vw, vh) {\n"
    "    var k = Math.floor(Math.min(vw / W, vh / H) * 10000) / 10000;\n"
    "    var L = Math.round((vw - W * k) / 2), T = Math.round((vh - H * k) / 2);\n"
    "    var last = el.__deckFit, s = k, x = L, y = T;\n"
    "    if (last && last.k === k && last.L === L && last.T === T && intact(el, last)) {\n"
    "      /* Measured against what was applied last time: correct for whatever the parents still do. */\n"
    "      var r = el.getBoundingClientRect(), f = r.width / (W * last.s);\n"
    "      if (f > 0.05 && f < 20 && Math.abs(f - 1) > 0.002) s = Math.floor(last.s / f * 10000) / 10000; else s = last.s;\n"
    "      x = Math.abs(r.left - L) > 0.5 ? Math.round(last.x + (L - r.left)) : last.x;\n"
    "      y = Math.abs(r.top - T) > 0.5 ? Math.round(last.y + (T - r.top)) : last.y;\n"
    "    }\n"
    "    el.__deckFit = { k: k, L: L, T: T, s: s, x: x, y: y };\n"
    "    set(el, 'position', 'fixed');\n"
    "    set(el, 'left', x + 'px');\n"
    "    set(el, 'top', y + 'px');\n"
    "    set(el, 'right', 'auto');\n"
    "    set(el, 'bottom', 'auto');\n"
    "    set(el, 'margin', '0px');\n"
    "    set(el, 'z-index', '0');\n"
    "    set(el, 'zoom', '1');\n"
    "    set(el, 'transform-origin', '0px 0px');\n"
    "    set(el, 'transform', 'scale(' + s + ')');\n"
    "    set(el, 'translate', 'none');\n"
    "    set(el, 'scale', 'none');\n"
    "    set(el, 'rotate', 'none');\n"
    "    if (!sized(el)) {\n"
    "      set(el, 'width', W + 'px');\n"
    "      set(el, 'height', H + 'px');\n"
    "      set(el, 'overflow', 'hidden');\n"
    "    }\n"
    "  }\n"
    "  function fit() {\n"
    "    queued = false;\n"
    "    if (printing || !document.body) return;\n"
    "    var list = stages();\n"
    "    for (var i = mine.length - 1; i >= 0; i--) {\n"
    "      if (list.indexOf(mine[i]) < 0) { giveBack(mine[i]); mine.splice(i, 1); }\n"
    "    }\n"
    "    if (!list.length) {\n"
    "      if (held) release();\n"
    "      return;\n"
    "    }\n"
    "    var v = viewport();\n"
    "    if (!v[0] || !v[1]) return;\n"
    "    held = true;\n"
    "    set(de, 'overflow', 'hidden');\n"
    "    set(document.body, 'overflow', 'hidden');\n"
    "    for (i = 0; i < list.length; i++) {\n"
    "      var el = list[i];\n"
    "      if (mine.indexOf(el) < 0) mine.push(el);\n"
    "      neutralise(el);\n"
    "      place(el, v[0], v[1]);\n"
    "      lift(el);\n"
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
    "  function onStage(el) {\n"
    "    var list = stages();\n"
    "    for (var i = 0; i < list.length; i++) if (list[i] === el || list[i].contains(el)) return true;\n"
    "    return false;\n"
    "  }\n"
    "  function wholePage(name) {\n"
    "    var proto = window.Element && Element.prototype, original = proto && proto[name];\n"
    "    if (typeof original !== 'function') return;\n"
    "    proto[name] = function () {\n"
    "      var target = this;\n"
    "      try { if (target !== de && onStage(target)) target = de; } catch (e) {}\n"
    "      return original.apply(target, arguments);\n"
    "    };\n"
    "  }\n"
    "  try {\n"
    "    wholePage('requestFullscreen');\n"
    "    wholePage('webkitRequestFullscreen');\n"
    "    window.addEventListener('resize', later);\n"
    "    window.addEventListener('load', later);\n"
    "    document.addEventListener('fullscreenchange', later);\n"
    "    window.addEventListener('beforeprint', function () { toPrint(true); });\n"
    "    window.addEventListener('afterprint', function () { toPrint(false); });\n"
    "    var mq = window.matchMedia && window.matchMedia('print');\n"
    "    if (mq) {\n"
    "      var onPrint = function (e) { toPrint(e.matches); };\n"
    "      if (mq.addEventListener) mq.addEventListener('change', onPrint); else if (mq.addListener) mq.addListener(onPrint);\n"
    "    }\n"
    "    if (window.ResizeObserver) new ResizeObserver(later).observe(de);\n"
    "    if (window.MutationObserver) {\n"
    "      new MutationObserver(later).observe(de, {\n"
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
    """Whether HTML is a slide deck on a 1920x1080 stage (or already carries the fit script).

    A page that marks a stage, or holds 1920 and 1080 and more than one
    slide: two elements of class `slide`, or one with a `.slide` rule, or
    slides made in JS with a `.slide` rule. A 1920x1080 canvas next to a
    `slider`, or a wide photo next to a `slideUp` animation, is not one.
    """
    if not html or is_component_page(html):
        return False
    if has_deck_fit(html) or has_deck_stage(html):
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
