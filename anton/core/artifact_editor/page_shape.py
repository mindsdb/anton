"""Is an HTML file still one whole page after an edit?

A patch line without its "-" is read as a line to keep, so a page replacement
that leaves some old lines unmarked places cleanly and yet saves part of the
old page beside the new one. Every script in such a file still parses and a
browser reports no error, so the shape is compared before saving.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

__all__ = ["page_damage"]

# A doctype or <html> inside these opens no page. Older Pythons parse the text ones as markup.
_OPAQUE = frozenset({"textarea", "title", "iframe", "noembed", "noframes", "xmp", "foreignobject"})
# These show nothing themselves, so a page may carry them after </html>.
_INVISIBLE = frozenset({"script", "style", "link", "meta", "noscript", "template"})
_OPENING_RE = re.compile(r"<!doctype\s+html|<html[\s>]", re.I)


class _Shape(HTMLParser):
    """How many pages the file holds, and what stands outside them."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pages = 0
        self.content_first = False
        self.content_after = False
        self._after_doctype = False
        self._ended = False
        self._inside: str | None = None  # the open _OPAQUE, script or style element

    @property
    def sound(self) -> bool:
        return self.pages == 1 and not self.content_first and not self.content_after

    def _content(self) -> None:
        self._after_doctype = False
        if not self.pages:
            self.content_first = True

    def handle_decl(self, decl: str) -> None:
        if self._inside is None and decl.lower().startswith("doctype"):
            self.pages += 1
            self._after_doctype = True

    def handle_starttag(self, tag: str, attrs) -> None:
        if self._inside is not None:
            return
        if tag == "html":
            # The <html> right after a doctype opens the same page.
            if not self._after_doctype:
                self.pages += 1
            self._after_doctype = False
            return
        self._content()
        if self._ended and tag not in _INVISIBLE:
            self.content_after = True
        if tag in _OPAQUE or tag in ("script", "style"):
            self._inside = tag

    def handle_endtag(self, tag: str) -> None:
        if self._inside is not None:
            if tag == self._inside:
                self._inside = None
            return
        self._content()
        if tag == "html":
            # A second </html> is the end of another page, even when only its scripts are left.
            self.content_after = self.content_after or self._ended
            self._ended = True

    def handle_data(self, data: str) -> None:
        if self._inside == "style":
            # An old page cut inside its <style> swallows the opening of the new one.
            self.pages += len(_OPENING_RE.findall(data))
        elif self._inside is None and data.strip("\ufeff \t\r\n\f"):
            self._content()
            self.content_after = self.content_after or self._ended


def _shape(text: str) -> _Shape:
    shape = _Shape()
    shape.feed(text)
    shape.close()
    return shape


def page_damage(before: str | None, after: str) -> str | None:
    """What the edit broke about the page, worded for the model, or None.

    Only damage the edit caused counts: a file that already had it, or that
    was never a whole page (a fragment, a template), can still be edited.
    """
    try:
        new = _shape(after)
        if new.sound:
            return None
        old = _shape(before or "")
    except (AssertionError, ValueError):  # html.parser on a malformed declaration
        return None
    if new.pages > max(1, old.pages):
        return "it would leave a second page in the file: another <!doctype html> or <html> after the first"
    if not new.pages:
        if old.pages and not old.content_first:
            return "it would leave the page without its opening <!doctype html> or <html>"
        return None
    if new.content_first and not (old.pages and old.content_first):
        return "it would leave content before the page starts: the file must open with <!doctype html> or <html>"
    if new.content_after and not old.content_after:
        return "it would leave content after the page's closing </html>"
    return None
