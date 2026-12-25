"""A turn's browser steps with their outcome, kept in memory for the site
lessons written after the turn.

Typed and selected values stay in this process: ``repr`` leaves them out, and
nothing here logs or sends them.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from anton.core.browser.config import SiteLessonsConfig

#: Signals a step gets when it runs.
VALUE_NOT_APPLIED = "value_not_applied"
PAGE_UNCHANGED = "page_unchanged"

#: Sites that live under a path of a bigger site: (host without ``www.``,
#: path prefix). The key is ``host + prefix``.
COMPOSITE_SITES: tuple[tuple[str, str], ...] = (
    ("google.com", "/travel/flights"),
)


def site_key(url: str | None) -> str | None:
    """The lessons key of the site ``url`` is on: its exact lowercase host, or
    a composite site's host and path. None for a page that is not on the web."""
    try:
        parts = urlsplit(url or "")
    except ValueError:
        return None
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme not in ("http", "https") or not host or host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    bare = host.removeprefix("www.")
    path = parts.path or "/"
    for composite_host, prefix in COMPOSITE_SITES:
        if bare == composite_host and (path == prefix or path.startswith(prefix + "/")):
            return composite_host + prefix
    return host


@dataclass
class StepRecord:
    """One browser step and what came of it."""

    action: str
    url_before: str
    url_after: str
    #: The element the step acted on, from the page shown before it.
    role: str = ""
    name: str = ""
    #: Text typed or option picked: memory only.
    value: str = field(default="", repr=False)
    #: The key a press step pressed.
    key: str = ""
    #: Whether the element was checked before the step (None: not checkable).
    checked_before: bool | None = None
    #: "ok", or the reason code of a step that did not run as asked.
    result: str = "ok"
    signals: tuple[str, ...] = ()
    from_run: bool = False
    #: The user's own steps while they held the browser.
    by_user: bool = False

    @property
    def site(self) -> str | None:
        return site_key(self.url_after or self.url_before)


@dataclass
class LessonJob:
    """What the after-turn writer needs from a turn that used the browser."""

    steps: list[StepRecord]
    user_texts: list[str] = field(repr=False)
    config: SiteLessonsConfig


def user_texts(history: list | None) -> list[str]:
    """The text of every user message in ``history``, tool results left out."""
    texts = []
    for message in history or []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
        if isinstance(content, str) and content.strip():
            texts.append(content.strip())
    return texts
