"""Site lessons in a cloud turn: read from the user's read only mount, and
the writer's changes kept for the ``site_lessons`` event.

The pod is untrusted and holds no write access to the lessons. The host
checks every reported file again before it stores one.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from anton.core.browser.lesson_store import FileLessonStorage


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReportedLessonStorage:
    """Reads lesson files from ``folder`` and records saves instead of
    writing them. A record names the hash of the stored text the writer built
    from, so the host stores it only over that same text."""

    def __init__(self, folder: Path) -> None:
        self._files = FileLessonStorage(folder)
        self._saved: dict[str, str] = {}
        self._records: dict[str, dict] = {}

    def load(self, site: str) -> str | None:
        if site in self._saved:
            return self._saved[site]
        return self._files.load(site)

    def save(self, site: str, text: str, *, expected: str | None) -> bool:
        # A later save of the same site builds on this turn's own text, so
        # the base stays the one taken from the stored file.
        record = self._records.get(site)
        base = record["base"] if record is not None else (text_hash(expected) if expected is not None else None)
        self._records[site] = {"site": site, "text": text, "base": base}
        self._saved[site] = text
        return True

    def drain(self) -> list[dict]:
        records = list(self._records.values())
        self._records.clear()
        return records
