"""A turn's browser steps with their outcome, kept in memory for the site
lessons written after the turn.

Typed and selected values stay in this process: ``repr`` leaves them out, and
nothing here logs or sends them.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

from anton.memory.history_store import strip_user_stamp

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
    #: (input key, value) pairs this turn gave automatic runs.
    run_inputs: list[tuple[str, str]] = field(default_factory=list, repr=False)


def _compacted_goal(text: str) -> str:
    """The goal section of a compacted record of earlier turns: the user's
    task in other words. The rest is the agent's own account of its work."""
    lines, goal = text.splitlines(), []
    for i, line in enumerate(lines):
        if line.startswith("## Goal"):
            for rest in lines[i + 1:]:
                if rest.startswith("## "):
                    break
                goal.append(rest)
            break
    return "\n".join(goal).strip()


def user_texts(history: list | None, notes: tuple[str, ...] = (), compacted: str = "") -> list[str]:
    """The text of every user message in ``history`` without its send-time
    stamp. Tool results are left out, and so are the harness's own notes in
    the user's turn (text starting with one of ``notes``, or a bracketed note
    appended to the user's text with all that follows it): their words and
    numbers are not the user's. Of a compacted record of earlier turns (text
    starting with ``compacted``) only its goal section is kept."""
    texts = []
    for message in history or []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block.get("text")
            text = strip_user_stamp(text).strip() if isinstance(text, str) else ""
            if compacted and text.startswith(compacted):
                text = _compacted_goal(text)
            if notes and text.startswith(notes):
                continue
            for note in notes:
                if note.startswith("[") and note in text:
                    text = text[:text.index(note)].strip()
            if text:
                texts.append(text)
    return texts


# ── wasted stretches ───────────────────────────────────────────────────────

#: Kinds of wasted stretch.
REPEAT = "repeat"
LOOP = "loop"
UNDONE_CHOICE = "undone_choice"
SEARCH_REDONE = "search_redone"

#: Moving a calendar by a month changes its label, and repeating it is how a
#: date further out is reached.
_CALENDAR_NAV = re.compile(r"\b(next|previous|prev|earlier|later)\b.*\bmonths?\b|\bmonths?\b.*\b(next|previous|prev)\b", re.IGNORECASE)
#: Opening and closing details is reading, not a loop.
_TOGGLE_NAME = re.compile(r"\b(show|hide|expand|collapse|more|less|details)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Stretch:
    """Steps ``start`` to ``end`` (indices into the turn's steps) wasted on one site."""

    signal: str
    start: int
    end: int
    site: str | None


def _counts(record: StepRecord) -> bool:
    """A step that says something about the site: it ran, and the agent took it."""
    return record.result == "ok" and not record.by_user


def _visits(records: list[StepRecord]) -> list[list[int]]:
    """Runs of step indices on one site. A step of the user's ends a visit."""
    visits: list[list[int]] = []
    current: list[int] = []
    site: str | None = None
    for i, record in enumerate(records):
        if record.by_user:
            if current:
                visits.append(current)
            current, site = [], None
            continue
        if record.site != site and current:
            visits.append(current)
            current = []
        site = record.site
        if site is not None:
            current.append(i)
    if current:
        visits.append(current)
    return visits


def _bare_url(url: str) -> str:
    return url.split("#", 1)[0]


def _path(url: str) -> str:
    return urlsplit(url).path or "/"


def _chain_key(record: StepRecord) -> tuple[str, str] | None:
    """The (action, element name) a loop repeats, or None for a step that
    repeats by nature: a calendar month, a details toggle, a scroll."""
    if record.action == "scroll" or _CALENDAR_NAV.search(record.name) or _TOGGLE_NAME.search(record.name):
        return None
    return record.action, record.name


def _repeats(records: list[StepRecord], visit: list[int]) -> list[tuple[int, int]]:
    """The same step on the same element with the same value, again with no
    change to the page."""
    found = []
    steps = [i for i in visit if _counts(records[i])]
    for prev, cur in zip(steps, steps[1:]):
        a, b = records[prev], records[cur]
        same = (a.action, a.role, a.name, a.value, a.key) == (b.action, b.role, b.name, b.value, b.key)
        if same and PAGE_UNCHANGED in b.signals and not _CALENDAR_NAV.search(b.name):
            found.append((prev, cur))
    return found


def _url_loops(records: list[StepRecord], visit: list[int]) -> list[tuple[int, int]]:
    """A → B → A where A and B are the same page with other parameters: a
    filter set and taken back, from the step that left A, so A itself stays
    a good address. A detail page and back is reading."""
    found = []
    trail: list[tuple[str, int]] = []
    for i in visit:
        record = records[i]
        if not _counts(record):
            continue
        if not trail and record.url_before:
            trail.append((_bare_url(record.url_before), i))
        url = _bare_url(record.url_after)
        if trail and trail[-1][0] == url:
            continue
        if len(trail) >= 2 and trail[-2][0] == url and _path(trail[-1][0]) == _path(url):
            found.append((trail[-1][1], i))
        trail.append((url, i))
    return found


def _chain_loops(records: list[StepRecord], visit: list[int]) -> list[tuple[int, int]]:
    """A chain of two or more (action, element name) steps on one address,
    taken again right after itself: a form filled twice."""
    found = []
    steps = [i for i in visit if _counts(records[i])]
    keys = [_chain_key(records[i]) for i in steps]
    n = len(steps)
    i = 0
    while i < n:
        hit = None
        for size in range(2, (n - i) // 2 + 1):
            first, second = keys[i:i + size], keys[i + size:i + 2 * size]
            if None in first or first != second:
                continue
            urls = {_bare_url(records[steps[j]].url_before) for j in range(i, i + 2 * size)}
            if len(urls) == 1:
                hit = (steps[i], steps[i + 2 * size - 1])
                break
        if hit is not None:
            found.append(hit)
            i += 1
            while i < n and steps[i] <= hit[1]:
                i += 1
        else:
            i += 1
    return found


def _undone_choices(records: list[StepRecord], visit: list[int]) -> list[tuple[int, int]]:
    """A box ticked and then unticked, or a select set and then changed, on
    the same page of one visit."""
    found = []
    set_at: dict[tuple[str, str, str], int] = {}
    picked: dict[tuple[str, str, str], tuple[int, str]] = {}
    for i in visit:
        record = records[i]
        if not _counts(record):
            continue
        key = (_path(record.url_before), record.role, record.name)
        if record.action == "click" and record.checked_before is not None:
            if record.checked_before is False:
                set_at[key] = i
            elif key in set_at:
                found.append((set_at.pop(key), i))
        elif record.action == "select":
            earlier = picked.get(key)
            if earlier is not None and earlier[1] != record.value and VALUE_NOT_APPLIED not in records[earlier[0]].signals:
                found.append((earlier[0], i))
            picked[key] = (i, record.value)
    return found


def _path_form(url: str) -> str:
    """Host and path with coded sections as wildcards: one form for every
    route and date of a results page."""
    parts = urlsplit(url)
    path = "/".join("*" if any(c.isupper() or c.isdigit() for c in seg) else seg for seg in parts.path.split("/"))
    return f"{(parts.hostname or '').lower()}{path}"


#: Roles of the fields a search form is filled in with.
_FORM_ROLES = frozenset({"combobox", "option", "textbox", "searchbox", "spinbutton"})


def _form_step(record: StepRecord) -> bool:
    return record.action in ("type", "select") or record.role in _FORM_ROLES


def _redone_searches(records: list[StepRecord], visit: list[int]) -> list[tuple[int, int]]:
    """A search made again after changing its form: the same form of address
    reached twice with other values, with a form field used in between and
    either a typed value or other coded path sections (another route), from
    the first search up to the step before the second. A filter or a sort
    set on the results page changes only the query and types nothing."""
    found = []
    last: dict[str, tuple[int, str]] = {}
    used_form: set[str] = set()
    typed: set[str] = set()
    previous = ""
    for i in visit:
        record = records[i]
        if not _counts(record):
            continue
        if _form_step(record):
            used_form |= set(last)
        if record.action == "type":
            typed |= set(last)
        # A step that opens a new tab has no address after it: the next step
        # is where its address shows up.
        url = _bare_url(record.url_after)
        arrived, previous = bool(url) and url != previous, url
        if not arrived:
            continue
        form = _path_form(url)
        earlier = last.get(form)
        if (
            earlier is not None and earlier[1] != url and form in used_form
            and (form in typed or _path(earlier[1]) != _path(url))
        ):
            found.append((earlier[0], i - 1))
        last[form] = (i, url)
        used_form.discard(form)
        typed.discard(form)
    return found


def flag_wasted(records: list[StepRecord]) -> list[Stretch]:
    """The stretches of a turn's steps that were wasted on a site, by five
    signals: a value the site did not take, a repeat without effect, a loop,
    a choice made and then undone, and a search redone. Tool failures never
    count, and a visit's scrolls count only when something else in it is
    flagged."""
    stretches: list[Stretch] = []
    for visit in _visits(records):
        site = records[visit[0]].site
        found: list[Stretch] = [
            Stretch(VALUE_NOT_APPLIED, i, i, site)
            for i in visit if _counts(records[i]) and VALUE_NOT_APPLIED in records[i].signals
        ]
        found += [Stretch(REPEAT, a, b, site) for a, b in _repeats(records, visit)]
        found += [Stretch(LOOP, a, b, site) for a, b in _url_loops(records, visit) + _chain_loops(records, visit)]
        found += [Stretch(UNDONE_CHOICE, a, b, site) for a, b in _undone_choices(records, visit)]
        found += [Stretch(SEARCH_REDONE, a, b, site) for a, b in _redone_searches(records, visit)]
        if all(records[s.start].action == "scroll" and records[s.end].action == "scroll" for s in found):
            found = []
        stretches += found
    return sorted(stretches, key=lambda s: (s.start, s.end, s.signal))


# ── visits per site ────────────────────────────────────────────────────────

_PLACEHOLDER = re.compile(r"\{[^{}/?&=#]*\}")


def place(url: str, role: str, name: str) -> str:
    """Where on a site a step acts: the address's first path section and the
    element's role and name."""
    section = next((part for part in _path(url).split("/") if part), "")
    return f"/{section} {role} {name}".strip()


def _segment_matches(pattern: str, value: str) -> bool:
    parts = _PLACEHOLDER.split(pattern)
    regex = "[^/]+".join(re.escape(p) for p in parts)
    return re.fullmatch(regex, value) is not None


def template_matches(template: str, url: str) -> bool:
    """Whether ``url`` is ``template`` with its ``{placeholders}`` filled: the
    same host, the path with each placeholder standing for some text, and
    every query key of the template, with the same value where it is literal."""
    t, u = urlsplit(template), urlsplit(url)
    if (t.hostname or "").lower() != (u.hostname or "").lower():
        return False
    t_parts, u_parts = t.path.split("/"), u.path.split("/")
    if len(t_parts) != len(u_parts) or not all(_segment_matches(a, b) for a, b in zip(t_parts, u_parts)):
        return False
    url_query = parse_qs(u.query, keep_blank_values=True)
    for key, values in parse_qs(t.query, keep_blank_values=True).items():
        if key not in url_query:
            return False
        if not _PLACEHOLDER.search(values[0]) and url_query[key][0] != values[0]:
            return False
    return True


@dataclass
class SiteVisit:
    """What a turn showed about one site."""

    site: str
    steps: list[int] = field(default_factory=list)
    #: No flagged step after the last step on which the site produced an
    #: address, and the last step found the page answering.
    ended_well: bool = False
    #: (step index, address) for each distinct address the site produced in
    #: the visit, by a step that ran, in order: where a shortcut can come from.
    addresses: list[tuple[int, str]] = field(default_factory=list)
    #: The stored URL shortcuts a navigate of this visit matched, and those of
    #: them that failed.
    templates_used: set[str] = field(default_factory=set)
    templates_failed: set[str] = field(default_factory=set)
    failed_places: set[str] = field(default_factory=set)
    passed_places: set[str] = field(default_factory=set)


#: Steps whose address the site did not produce for the task: the agent's
#: own navigate, and looking around the page.
_NO_SUCCESS_STEPS = frozenset({"navigate", "scroll", "wait"})
#: Steps that change the address by the agent's hand, not by the page.
_ADDRESS_STEPS = frozenset({"navigate", "back"})


def _query_size(url: str) -> int:
    return len(parse_qs(urlsplit(url).query, keep_blank_values=True))


def _page_down(record: StepRecord) -> bool:
    """A step that found the page not answering, or an address that would not
    open: a visit ending on it did not end well, whatever it reached before."""
    return record.result == "browser_page_blocked" or (record.action == "navigate" and record.result == "browser_bad_input")


def host_visits(
    records: list[StepRecord], stretches: list[Stretch], templates: dict[str, list[str]] | None = None,
) -> dict[str, SiteVisit]:
    """Per site key, what the turn's steps on it showed: the addresses the
    site produced, whether the visit ended well, which stored URL shortcuts
    were used and failed, and the places that failed or worked. A site
    visited twice in a turn gets one entry; its later visit decides how it
    ended."""
    flagged = {i for s in stretches for i in range(s.start, s.end + 1)}
    visits: dict[str, SiteVisit] = {}
    seen_by_site: dict[str, set[str]] = {}
    for indices in _visits(records):
        site = records[indices[0]].site
        if site is None:
            continue
        visit = visits.setdefault(site, SiteVisit(site=site))
        visit.steps += indices
        success_at = None
        site_templates = (templates or {}).get(site, [])
        used_at: dict[str, int] = {}
        seen = seen_by_site.setdefault(site, set())
        for i in indices:
            record = records[i]
            if not _counts(record):
                continue
            where = place(record.url_before, record.role, record.name) if record.name else None
            if where is not None:
                (visit.failed_places if i in flagged else visit.passed_places).add(where)
            if record.action not in _NO_SUCCESS_STEPS and record.url_after:
                success_at = i
            url = _bare_url(record.url_after)
            # The agent built a navigate's address, and back returns to one
            # seen before: a later step that only stays there did not produce it.
            if record.action in _ADDRESS_STEPS:
                seen.add(url)
            elif record.action not in _NO_SUCCESS_STEPS and url and url not in seen and site_key(url) == site:
                seen.add(url)
                visit.addresses.append((i, url))
            matched = [t for t in site_templates if record.action == "navigate" and template_matches(t, record.url_after)]
            for template in matched:
                used_at[template] = i
            if not matched and record.action in _ADDRESS_STEPS:
                # The agent went back to a plainer address by hand: the
                # shortcut's results were not the ones it wanted. A click into
                # a result is not this.
                for template, at in used_at.items():
                    if _query_size(record.url_after) < _query_size(records[at].url_after):
                        visit.templates_failed.add(template)
        visit.templates_used |= set(used_at)
        for template, at in used_at.items():
            if any(i in flagged for i in indices if i > at):
                visit.templates_failed.add(template)
        visit.ended_well = (
            success_at is not None and not _page_down(records[indices[-1]])
            and not any(i in flagged for i in indices if i >= success_at)
        )
    for visit in visits.values():
        visit.passed_places -= visit.failed_places
    return visits
