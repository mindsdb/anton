"""Is an HTML file still one whole page after an edit?

A patch line without its "-" is read as a line to keep, so a page replacement
that leaves some old lines unmarked places cleanly and yet saves part of the
old page with the new one after it. Every script in such a file still parses
and a browser reports no error, so the shape is compared before saving.
"""

from __future__ import annotations

from html.parser import HTMLParser

__all__ = ["page_damage"]

# Elements whose content is text to a browser. Older Pythons parse it as markup.
_TEXT_ELEMENTS = frozenset({"textarea", "title", "iframe", "noembed", "noframes", "xmp"})


class _Shape(HTMLParser):
    """Where a page opens, and how many pages the file holds."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.doctypes = 0
        self.roots = 0
        self.content_first = False
        self._text_element: str | None = None

    @property
    def pages(self) -> int:
        return max(self.doctypes, self.roots)

    @property
    def opens_as_page(self) -> bool:
        return self.pages > 0 and not self.content_first

    def _content(self) -> None:
        if not self.pages:
            self.content_first = True

    def handle_decl(self, decl: str) -> None:
        if self._text_element is None and decl.lower().startswith("doctype"):
            self.doctypes += 1

    def handle_starttag(self, tag: str, attrs) -> None:
        if self._text_element is not None:
            return
        if tag == "html":
            self.roots += 1
            return
        self._content()
        if tag in _TEXT_ELEMENTS:
            self._text_element = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self._text_element:
            self._text_element = None
        self._content()

    def handle_data(self, data: str) -> None:
        if data.strip("﻿ \t\r\n\f"):
            self._content()


def _shape(text: str) -> _Shape | None:
    shape = _Shape()
    try:
        shape.feed(text)
        shape.close()
    except (AssertionError, ValueError):  # html.parser on a malformed declaration
        return None
    return shape


def page_damage(before: str | None, after: str) -> str | None:
    """What the edit broke about the page, worded for the model, or None.

    Only damage the edit caused counts: a file that already had it, or that
    was never a whole page (a fragment, a template), can still be edited.
    """
    new = _shape(after)
    old = _shape(before) if before and before.strip() else None
    if new is None or (old is None and before and before.strip()):
        return None
    if new.pages > max(1, old.pages if old else 0):
        return "it would leave a second page in the file: another <!doctype html> or <html> after the first"
    if not new.opens_as_page and (old.opens_as_page if old else new.pages > 0):
        return "it would leave content before the page starts: the file must open with <!doctype html> or <html>"
    return None
