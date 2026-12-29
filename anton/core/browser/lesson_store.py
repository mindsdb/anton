"""Per-site lessons: one Markdown file per site, behind a small storage
interface so another host can keep them elsewhere.

A file holds up to three URL shortcuts and three paths (one per kind of
goal each) and up to ten pitfalls. Each line carries its metadata in a trailing comment,
which the agent never sees. A line the parser cannot read is skipped, so a
broken manual edit costs that line only.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qsl, quote, unquote, urlsplit

from anton.core.memory.hippocampus import _entry_text, rewrite_if_unchanged

logger = logging.getLogger(__name__)

MAX_TEMPLATES = 3
MAX_PATHS = 3
MAX_PITFALLS = 10
#: Address forms the writer remembers having seen, newest kept.
MAX_URL_SHAPES = 20
#: Failed this many times in a row, a template is not shown for TEMPLATE_PAUSE.
TEMPLATE_MAX_FAILS = 2
TEMPLATE_PAUSE = timedelta(days=30)

_HEADER = "# Site lessons: "
_TEMPLATE = "## URL template"
_PATHS = "## Paths"
_PITFALLS = "## Pitfalls"
_SECTIONS = (_TEMPLATE, _PATHS, _PITFALLS)
_FILE_CHARS = re.compile(r"[a-z0-9.-]+")
_LINE = re.compile(r"^- (?P<text>.*?)\s*<!--(?P<meta>[^>]*)-->\s*$")
#: Two lowercase words joined by a hyphen, as in an item's slug.
_SLUG = re.compile(r"[a-z]-[a-z]")


def filename(site: str) -> str | None:
    """The lessons file of ``site``: the key with ``/`` as ``~``, or None for
    a key with any character outside ``[a-z0-9.-]``."""
    parts = site.split("/")
    if not site or site.startswith(".") or not all(_FILE_CHARS.fullmatch(p) for p in parts):
        return None
    return "~".join(parts) + ".md"


@dataclass
class Lesson:
    text: str
    created: date
    last_success: date
    #: Where on the site: the first path section, element role and name.
    place: str = ""
    #: The kind of goal a path serves, or what a URL shortcut opens.
    goal: str = ""
    #: Failures in a row (templates).
    fails: int = 0
    #: A template is not shown before this day.
    until: date | None = None


@dataclass
class SiteLessons:
    site: str
    #: URL shortcuts: templates of addresses that cut part of the way.
    templates: list[Lesson] = field(default_factory=list)
    paths: list[Lesson] = field(default_factory=list)
    pitfalls: list[Lesson] = field(default_factory=list)
    #: The forms (url_shape) of the addresses the writer already looked at.
    url_shapes: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.templates and not self.paths and not self.pitfalls


class LessonStorage(Protocol):
    """Where a host keeps lesson files, as text by site key."""

    def load(self, site: str) -> str | None: ...

    def save(self, site: str, text: str, *, expected: str | None) -> bool:
        """Store ``text`` unless the stored text is no longer ``expected``
        (None: no file); returns whether it was stored."""
        ...


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


class FileLessonStorage:
    """Lesson files in one folder. A file whose header names another site is
    neither read nor overwritten."""

    def __init__(self, folder: Path) -> None:
        self._dir = folder

    def _path(self, site: str) -> Path | None:
        name = filename(site)
        return self._dir / name if name else None

    def load(self, site: str) -> str | None:
        path = self._path(site)
        if path is None:
            return None
        try:
            text = _read(path)
        except (OSError, UnicodeDecodeError) as exc:
            logger.info("site lessons unreadable: %s", type(exc).__name__)
            return None
        if text is not None and _header_site(text) != site:
            logger.info("site lessons file refused: its header names another site")
            return None
        return text

    def save(self, site: str, text: str, *, expected: str | None) -> bool:
        path = self._path(site)
        if path is None:
            return False
        return rewrite_if_unchanged(path, text, read=_read, snapshot=expected)


def _header_site(text: str) -> str | None:
    first = text.split("\n", 1)[0].strip()
    return first[len(_HEADER):].strip() if first.startswith(_HEADER) else None


def _parse_meta(meta: str) -> dict[str, str]:
    pairs = {}
    for token in meta.split():
        key, sep, value = token.partition(":")
        if sep:
            pairs[key] = unquote(value)
    return pairs


def _parse_line(line: str) -> Lesson | None:
    match = _LINE.match(line.strip())
    if match is None or not match.group("text").strip():
        return None
    meta = _parse_meta(match.group("meta"))
    try:
        created = date.fromisoformat(meta["created"])
        return Lesson(
            text=match.group("text").strip(),
            created=created,
            last_success=date.fromisoformat(meta.get("last_success", meta["created"])),
            place=meta.get("place", ""),
            goal=meta.get("goal", ""),
            fails=int(meta.get("fails", "0")),
            until=date.fromisoformat(meta["until"]) if meta.get("until") else None,
        )
    except (KeyError, ValueError):
        return None


def _varying_section(segment: str) -> bool:
    """A path section that names one item, not a kind of page: a code
    ("BER-PAR", "2027") or a slug ("pestana-palace.html")."""
    return any(c.isupper() or c.isdigit() for c in segment) or _SLUG.search(segment) is not None


def url_shape(url: str) -> str:
    """A short digest of an address's form: host, path with coded sections
    and slugs as wildcards, and query keys. The same form means the same kind
    of address, and the digest keeps the address itself off disk."""
    parts = urlsplit(url)
    path = "/".join("*" if _varying_section(seg) else seg for seg in parts.path.split("/"))
    keys = ",".join(sorted({k for k, _ in parse_qsl(parts.query, keep_blank_values=True)}))
    form = f"{(parts.hostname or '').lower()}{path}?{keys}"
    return hashlib.sha256(form.encode()).hexdigest()[:16]


def parse(site: str, text: str | None) -> SiteLessons:
    """The lessons in a file's text. Lines it cannot read are skipped, and
    caps apply to what is left."""
    lessons = SiteLessons(site=site)
    section = None
    for line in (text or "").splitlines():
        stripped = line.strip()
        if section is None and stripped.startswith("<!--") and stripped.endswith("-->"):
            shapes = _parse_meta(stripped[4:-3]).get("url_shapes", "")
            add_url_shapes(lessons, [s for s in shapes.split(",") if re.fullmatch(r"[0-9a-f]+", s)])
            continue
        if stripped.startswith("## "):
            section = stripped if stripped in _SECTIONS else None
            continue
        lesson = _parse_line(stripped) if stripped.startswith("- ") and section else None
        if lesson is None:
            continue
        if section == _TEMPLATE:
            add_template(lessons, lesson)
        elif section == _PATHS:
            add_path(lessons, lesson)
        else:
            add_pitfall(lessons, lesson)
    return lessons


def _meta(lesson: Lesson, *, with_goal: bool) -> str:
    pairs = []
    if lesson.place:
        pairs.append(("place", lesson.place))
    if with_goal and lesson.goal:
        pairs.append(("goal", lesson.goal))
    pairs += [("created", lesson.created.isoformat()), ("last_success", lesson.last_success.isoformat())]
    if lesson.fails:
        pairs.append(("fails", str(lesson.fails)))
    if lesson.until is not None:
        pairs.append(("until", lesson.until.isoformat()))
    return " ".join(f"{key}:{quote(value, safe='')}" for key, value in pairs)


def _line(lesson: Lesson, *, with_goal: bool = False) -> str:
    return f"- {_entry_text(lesson.text)} <!-- {_meta(lesson, with_goal=with_goal)} -->"


def render(lessons: SiteLessons) -> str:
    """The file's text."""
    out = [f"{_HEADER}{lessons.site}"]
    shapes = [s for s in lessons.url_shapes if re.fullmatch(r"[0-9a-f]+", s)]
    if shapes:
        out.append(f"<!-- url_shapes:{','.join(shapes)} -->")
    out += ["", _TEMPLATE] + [_line(t, with_goal=True) for t in lessons.templates]
    out += ["", _PATHS] + [_line(p, with_goal=True) for p in lessons.paths]
    out += ["", _PITFALLS] + [_line(p) for p in lessons.pitfalls]
    return "\n".join(out) + "\n"


def _evict_oldest(items: list[Lesson], cap: int) -> None:
    while len(items) > cap:
        items.remove(min(items, key=lambda lesson: lesson.last_success))


def _same_goal(a: Lesson, b: Lesson) -> bool:
    goal = a.goal.strip().casefold()
    return bool(goal) and goal == b.goal.strip().casefold()


def add_path(lessons: SiteLessons, lesson: Lesson) -> None:
    """Add a path; one with the same kind of goal is replaced."""
    lessons.paths = [p for p in lessons.paths if not _same_goal(lesson, p)]
    lessons.paths.append(lesson)
    _evict_oldest(lessons.paths, MAX_PATHS)


def add_template(lessons: SiteLessons, lesson: Lesson) -> None:
    """Add a URL shortcut. The same template keeps its record; another one
    for the same goal replaces the old."""
    if any(t.text == lesson.text for t in lessons.templates):
        return
    lessons.templates = [t for t in lessons.templates if not _same_goal(lesson, t)]
    lessons.templates.append(lesson)
    _evict_oldest(lessons.templates, MAX_TEMPLATES)


def add_url_shapes(lessons: SiteLessons, shapes: list[str]) -> None:
    for shape in shapes:
        if shape in lessons.url_shapes:
            lessons.url_shapes.remove(shape)
        lessons.url_shapes.append(shape)
    del lessons.url_shapes[:-MAX_URL_SHAPES]


def add_pitfall(lessons: SiteLessons, lesson: Lesson) -> None:
    lessons.pitfalls = [p for p in lessons.pitfalls if p.text.casefold() != lesson.text.casefold()]
    lessons.pitfalls.append(lesson)
    _evict_oldest(lessons.pitfalls, MAX_PITFALLS)


def template_failed(template: Lesson, today: date) -> None:
    """Count a failure; the second in a row pauses the shortcut."""
    if template.until is not None and template.until <= today:
        # The pause is over: counting starts again.
        template.fails, template.until = 0, None
    template.fails += 1
    if template.fails >= TEMPLATE_MAX_FAILS:
        template.until = today + TEMPLATE_PAUSE


def template_worked(template: Lesson, today: date) -> None:
    template.fails, template.until, template.last_success = 0, None, today


def render_hints(lessons: SiteLessons, today: date) -> str:
    """The lessons as the agent reads them, without metadata. A paused
    shortcut is left out. Empty when there is nothing to show."""
    parts = []
    shortcuts = [t for t in lessons.templates if t.until is None or t.until <= today]
    if shortcuts:
        parts.append("URL shortcuts (fill the {placeholders} from the task):\n" + "\n".join(
            f"- {t.goal}: {t.text}" if t.goal else f"- {t.text}" for t in shortcuts
        ))
    if lessons.paths:
        parts.append("Paths that worked:\n" + "\n".join(
            f"- {p.goal}: {p.text}" if p.goal else f"- {p.text}" for p in lessons.paths
        ))
    if lessons.pitfalls:
        parts.append("Pitfalls:\n" + "\n".join(f"- {p.text}" for p in lessons.pitfalls))
    return "\n".join(parts)
