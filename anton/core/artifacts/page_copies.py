"""Each artifact's main page as it was when the turn began.

A follow-up edit can break or drop a view that worked before the turn. The
check after each cell and generate_artifact's browser check send the
render-check service the page kept here (`previous_html`), and the service
compares the two (`render_check.Comparison`). When an edit breaks a page
past its repair cells, anton puts the copy back (`TurnPages.restore`); a
rebuild that ends without a page puts back the page as the run found it,
the copy when no earlier edit this turn changed it (`TurnPages.write_back`).
What the turn broke, blanked, removed, shrank or put back closes the
agent's final message (`TurnPages.end_lines`).

Copies are kept only with the render-check service configured: without it
nothing compares them. A page out of repair cells is also kept as its last
check left it, with or without the service, and a later change to it is
written back (`TurnPages.hold`, `TurnPages.put_held_back`). `ChatSession`
holds one `TurnPages` per turn.
"""

from __future__ import annotations

import logging
import os
import stat
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from anton.core.artifacts import render_check
from anton.core.artifacts.render_check import (
    Comparison,
    ComparisonNotes,
    agree,
    comparison_notes,
    joined,
    state_label,
)
from anton.core.artifacts.staging import CheckoutRefused
from anton.utils.nofollow import read_bytes_nofollow, replace_bytes_nofollow

if TYPE_CHECKING:
    from anton.core.artifacts.render_check import RenderStatus
    from anton.core.backends.sandbox import CellSandbox
    from anton.core.tools.tool_handlers import PageKey

_log = logging.getLogger(__name__)

# The most page text one turn keeps. Pages are taken newest first while
# they fit, so a page that does not fit goes without a copy: it is neither
# compared nor put back.
MAX_TURN_COPY_BYTES = 64 * 1024 * 1024

# The artifact types of a fullstack app, whose page the render-check service
# does not load.
FULLSTACK_TYPES = frozenset({"fullstack-stateless-app", "fullstack-stateful-app"})


def display_name(metadata, slug: str) -> str:
    """The artifact's name for a line the user reads, else its slug."""
    return metadata.name if metadata is not None and metadata.name.strip() else slug


def main_page_name(folder: Path, primary: str | None) -> str | None:
    """The artifact's main page in FOLDER, as the cell check picks it: its
    primary when that is an `.html` file there, else `index.html`, else its
    first `.html` content file by name. None without a page. The primary
    and `index.html` are looked up directly; only without either is the
    folder walked."""
    from anton.core.artifacts.store import iter_content_files

    for name in (primary, "index.html"):
        if name is not None and _is_content_page(folder, name):
            return name
    pages = (
        path.relative_to(folder).as_posix()
        for path, _ in iter_content_files(folder)
        if path.suffix.lower() == ".html"
    )
    return min(pages, key=lambda rel: page_order(rel, primary), default=None)


def page_order(rel: str, primary: str | None) -> tuple:
    """The sort key that puts an artifact's main page first among its pages:
    its primary, else `index.html`, else the first by name."""
    return (rel != primary, rel != "index.html", rel)


def _is_content_page(folder: Path, name: str) -> bool:
    """Whether NAME, a path relative to FOLDER, is an `.html` file that
    `iter_content_files` would yield: a regular file reached through real
    folders, never a link, outside the housekeeping names and bytecode.
    Each part must be listed under its exact name, as the walk lists it,
    also where the file system ignores case."""
    from anton.core.artifacts.internal_files import NON_CONTENT_NAMES, is_bytecode_name

    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts) or parts[0] in NON_CONTENT_NAMES:
        return False
    if any(is_bytecode_name(part) for part in parts) or PurePosixPath(name).suffix.lower() != ".html":
        return False
    path = folder
    try:
        for index, part in enumerate(parts):
            if part not in os.listdir(path):
                return False
            path = path / part
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) if index == len(parts) - 1 else stat.S_ISDIR(mode)):
                return False
    except OSError:
        return False
    return True


def _read_page(path: Path, *, cell_sandbox: CellSandbox | None) -> bytes | None:
    """PATH's bytes, read the way `render_check.check_file` reads a page
    (`render_check.read_page_bytes`), or None when it can't be read so."""
    try:
        return render_check.read_page_bytes(path, cell_sandbox=cell_sandbox)
    except OSError:
        return None


def _decoded(data: bytes | None) -> str | None:
    """DATA as UTF-8 text, or None when there is none or it is not UTF-8."""
    if data is None:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


class _Shown(NamedTuple):
    """What the agent was last shown about a page this turn, set by set: the
    `blank` and `removed` labels, and each shrunk view by its state and name,
    whatever its counts."""

    blank: tuple[str, ...]
    removed: tuple[str, ...]
    shrunk: tuple[tuple[str | None, str], ...]


def turn_pages_of(session) -> TurnPages | None:
    """SESSION's `TurnPages` for this turn, or None when it keeps none (a
    test double)."""
    turn_pages = getattr(session, "_turn_pages", None)
    return turn_pages if isinstance(turn_pages, TurnPages) else None


class TurnPages:
    """One turn's copies of the artifacts' main pages, the render check's
    latest comparison of each page with its copy, and the pages anton put
    back.

    The check after a cell runs in a worker thread while the session
    records on the event loop, so one lock guards the state.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Held for a whole `capture`, so a second call (a cell and a
        # generate_artifact run in parallel tool calls) waits for the copies
        # instead of finding none.
        self._capture_lock = threading.Lock()
        self._captured = False
        # Each page's bytes, validated as UTF-8 when read. Kept as bytes, not
        # text: a `str` holding one character past U+FFFF, such as an emoji,
        # takes four bytes for every character of the page.
        self._copies: dict[PageKey, bytes] = {}
        # Each page's latest comparison whose previous page the service
        # checked, in the order the turn's last lines name the pages.
        self._comparisons: dict[PageKey, Comparison] = {}
        # Per page, what the agent was last shown, set by set.
        self._shown: dict[PageKey, _Shown] = {}
        self._restored: dict[PageKey, None] = {}
        # Each page out of repair cells, byte for byte as the latest check
        # that left it so found it (`hold`).
        self._held: dict[PageKey, bytes] = {}

    def capture(self, store, *, cell_sandbox: CellSandbox | None) -> None:
        """Keep the main page of every artifact but a fullstack app, the
        first time this turn something may change one. Later calls keep
        nothing, so a page made this turn has no copy and every copy is the
        page as the turn found it. Newest pages first, up to
        `MAX_TURN_COPY_BYTES`; a page that can't be read the way the check
        reads it, or isn't UTF-8, gets none. Nothing without the render-check
        service. Blocks on file reads: call it off the event loop."""
        if render_check.configured_url() is None:
            return
        with self._capture_lock:
            if self._captured:
                return
            try:
                self._read_copies(store, cell_sandbox=cell_sandbox)
            finally:
                # A later capture would copy pages the turn may have edited
                # by then: no copies is safer than late ones.
                self._captured = True

    @property
    def captured(self) -> bool:
        """Whether this turn already took its copies (or tried and failed)."""
        return self._captured

    def _read_copies(self, store, *, cell_sandbox: CellSandbox | None) -> None:
        """`capture`'s reads, under its lock."""
        from anton.core.tools.tool_handlers import PageKey

        candidates: list[tuple[int, int, PageKey, Path]] = []
        try:
            folders = list(store.iter_folders())
        except OSError:
            return
        for slug, child in folders:
            if not (child / "metadata.json").is_file():
                continue
            metadata = store.read_metadata(slug)
            if metadata is None or metadata.type in FULLSTACK_TYPES:
                continue
            name = main_page_name(child, metadata.primary)
            if name is None:
                continue
            try:
                info = (child / name).lstat()
            except OSError:
                continue
            candidates.append((info.st_mtime_ns, info.st_size, PageKey(slug=slug, page=name), child / name))
        copies: dict[PageKey, bytes] = {}
        total = 0
        for _, size, key, path in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
            # A page that cannot fit is not read at all; the read is still
            # measured, since the page may have grown since.
            fits = size <= render_check.MAX_PAGE_BYTES and total + size <= MAX_TURN_COPY_BYTES
            data = _read_page(path, cell_sandbox=cell_sandbox) if fits else None
            if _decoded(data) is None or total + len(data) > MAX_TURN_COPY_BYTES:
                _log.debug("no copy of %s/%s for this turn", key.slug, key.page)
                continue
            total += len(data)
            copies[key] = data
        with self._lock:
            self._copies.update(copies)

    def previous(self, key: PageKey) -> str | None:
        """KEY's page as the turn found it, as text, or None without a copy."""
        data = self.copy_bytes(key)
        return None if data is None else data.decode("utf-8")

    def main_previous(self, slug: str) -> tuple[PageKey, str] | None:
        """SLUG's main page as the turn found it, with its key, or None."""
        with self._lock:
            key = next((key for key in self._copies if key.slug == slug), None)
        if key is None:
            return None
        previous = self.previous(key)
        return None if previous is None else (key, previous)

    def _known(self, key: PageKey, comparison: Comparison | None) -> Comparison | None:
        """COMPARISON when the service checked the previous page, else the
        turn's latest one for KEY that it did. Call under the lock."""
        if comparison is not None and comparison.informative:
            return comparison
        return self._comparisons.get(key)

    def should_restore(self, key: PageKey, comparison: Comparison | None) -> bool:
        """Whether to put KEY back after its check failed with no repair
        cells left: yes with a copy, unless the comparison shows the page
        failed before the turn and no view broke since. Without a comparison
        that says something, yes."""
        with self._lock:
            if key not in self._copies:
                return False
            known = self._known(key, comparison)
        return known is None or not (known.previous_status == "failed" and not known.has_new_problem)

    def status_before(self, key: PageKey, comparison: Comparison | None) -> RenderStatus:
        """How the page as the turn found it fared in the render check:
        COMPARISON's `previous_status` whenever the service checked the
        previous page, however far the new page's check got (that status
        describes the previous page alone), else the turn's latest
        comparison that says something, else `unverified`."""
        if comparison is not None and comparison.previous != "not_checked" and comparison.previous_status is not None:
            return comparison.previous_status
        with self._lock:
            known = self._comparisons.get(key)
        if known is None or known.previous_status is None:
            return "unverified"
        return known.previous_status

    def has_restored(self) -> bool:
        """Whether anton put a page back this turn."""
        with self._lock:
            return bool(self._restored)

    def copy_bytes(self, key: PageKey) -> bytes | None:
        """KEY's page as the turn found it, byte for byte, or None."""
        with self._lock:
            return self._copies.get(key)

    def read_current(self, key: PageKey, store) -> bytes | None:
        """KEY's page on disk, read under the store root, never through a
        link, never past `render_check.MAX_PAGE_BYTES`; None when it can't
        be read so. Blocks on a file read: call it off the event loop."""
        root, folder = store.root_for(key.slug)
        try:
            return read_bytes_nofollow(root, folder / key.page, limit=render_check.MAX_PAGE_BYTES)
        except (OSError, ValueError):
            return None

    def _on_disk_is(self, key: PageKey, store, data: bytes) -> bool:
        """Whether KEY's page on disk is DATA, byte for byte. The page is
        read (`read_current`) only when its `lstat` size matches; a page
        that can't be stat'ed or read differs. Blocks on file I/O."""
        _root, folder = store.root_for(key.slug)
        try:
            if os.lstat(folder / key.page).st_size != len(data):
                return False
        except OSError:
            return False
        return self.read_current(key, store) == data

    def _write(self, key: PageKey, store, data: bytes) -> bool:
        """Write DATA over KEY's page through a rename that never follows a
        link. Whether it did; a failure is logged. With staging it writes the
        staged copy, checked out first."""
        try:
            folder = store.checkout(key.slug).folder
            root, _folder = store.root_for(key.slug)
            replace_bytes_nofollow(root, folder / key.page, data)
        except (OSError, ValueError, CheckoutRefused):
            _log.warning("could not put %s/%s back", key.slug, key.page, exc_info=True)
            return False
        return True

    def restore(self, key: PageKey, store) -> bool:
        """Put KEY's copy back, byte for byte, through a rename that never
        follows a link. Whether it did; a failure is logged. The page then
        reads as put back in the turn's last lines, and its comparison and
        the lines the agent saw about it are forgotten: they described the
        page anton replaced."""
        data = self.copy_bytes(key)
        if data is None or not self._write(key, store, data):
            return False
        with self._lock:
            self._restored[key] = None
            self._comparisons.pop(key, None)
            self._shown.pop(key, None)
        return True

    def write_back(self, key: PageKey, store, data: bytes) -> bool:
        """Put DATA, the page as a generate_artifact run found it, back over
        KEY's page, unless the page on disk already is DATA. Whether it
        wrote; a failure is logged. The page goes back to a version the turn
        made, not to how the turn found it, so it does not read as put back
        and its comparisons stay. Blocks on file I/O: call it off the event
        loop."""
        if self._on_disk_is(key, store, data):
            return False
        return self._write(key, store, data)

    def hold(self, keys: Iterable[PageKey], store) -> None:
        """Keep each of KEYS' pages as it is on disk now, after a check that
        left it out of repair cells, over any earlier hold: a later change
        to it goes back to this (`put_held_back`). A page that can't be read
        (`read_current`) keeps its earlier hold, or none. Blocks on file
        reads: call it off the event loop."""
        for key in keys:
            data = self.read_current(key, store)
            if data is None:
                _log.debug("no hold of %s/%s for this turn", key.slug, key.page)
                continue
            with self._lock:
                self._held[key] = data

    def put_held_back(self, keys: Iterable[PageKey], store) -> frozenset[PageKey]:
        """Write each of KEYS' held pages (`hold`) back over a change made to
        it since, through a rename that never follows a link. The pages
        written back: not a page with no hold, one already as held, or one
        whose write failed (logged). Blocks on file I/O: call it off the
        event loop."""
        written: set[PageKey] = set()
        for key in keys:
            with self._lock:
                data = self._held.get(key)
            if data is not None and not self._on_disk_is(key, store, data) and self._write(key, store, data):
                written.add(key)
        return frozenset(written)

    def is_as_found(self, key: PageKey, store) -> bool:
        """Whether KEY's page on disk is, byte for byte, its copy. False
        without a copy or when the page can't be read (`read_current`).
        Blocks on a file read: call it off the event loop."""
        data = self.copy_bytes(key)
        return data is not None and self._on_disk_is(key, store, data)

    def restore_if_changed(self, key: PageKey, store) -> bool:
        """`restore`, unless the page on disk already is its copy: for the
        outcomes of a generate_artifact run, which may have left it alone."""
        if self.is_as_found(key, store):
            return False
        return self.restore(key, store)

    def record(self, comparisons: Mapping[PageKey, Comparison], *, edited: Iterable[PageKey] = ()) -> None:
        """Keep each page's latest comparison that says something; one whose
        previous page the service did not check leaves the earlier one. A
        page compared after anton put it back, or in EDITED (rewritten by a
        cell, whatever its check said), was edited since, so it no longer
        reads as put back."""
        with self._lock:
            for key, comparison in comparisons.items():
                if not comparison.informative:
                    continue
                self._comparisons[key] = comparison
                self._restored.pop(key, None)
            for key in edited:
                self._restored.pop(key, None)

    def notes_to_show(self, key: PageKey, comparison: Comparison | None) -> ComparisonNotes:
        """What COMPARISON names for the agent (`comparison_notes`), less each
        of the `blank`, `removed` and `shrank` sets it was already shown for
        KEY this turn: a view drawn late reads as blank, or with few marks,
        on every check, and the same line on every cell would send the agent
        back to fix it each time. A shrunk view counts as shown by its state
        and name, whatever its counts. A changed set is shown whole, and a
        set that didn't change stays quiet. `broke` always stays: the page
        failed, and its repair cells bound the edits. A comparison that says
        nothing changes nothing."""
        notes = comparison_notes(comparison)
        if comparison is None or not comparison.informative:
            return notes
        shown = _Shown(
            blank=tuple(notes.blank), removed=tuple(notes.removed),
            shrunk=tuple(dict.fromkeys((view.pressed, view.view) for view in comparison.shrunk_views)),
        )
        with self._lock:
            last = self._shown.get(key)
            self._shown[key] = shown
        if last is None:
            return notes
        return notes._replace(
            blank=[] if shown.blank == last.blank else notes.blank,
            removed=[] if shown.removed == last.removed else notes.removed,
            shrank=[] if shown.shrunk == last.shrunk else notes.shrank,
        )

    def end_lines(self, store, *, checks: Mapping[PageKey, RenderStatus]) -> list[str]:
        """The lines that close the turn's final message, written by anton
        whatever the reply claims: each page put back, and what the turn
        broke, blanked, removed or shrank on each compared page, each named
        by its tab or toggle as the person sees it. A page whose last check
        in CHECKS passed gets no line for a view that broke: that check may
        have seen it fixed without comparing."""
        with self._lock:
            restored = list(self._restored)
            comparisons = dict(self._comparisons)
        lines: list[str] = []
        for key in dict.fromkeys([*restored, *comparisons]):
            name = _artifact_name(store, key.slug)
            if key in restored:
                lines.append(
                    f"“{name}”: the edit could not be made safely, so the page is back as it was before this turn."
                )
                continue
            notes = comparison_notes(comparisons[key])
            if notes.broke and checks.get(key) != "passed":
                lines.append(
                    f"“{name}”: {joined(notes.broke)} drew before this turn and "
                    f"{agree(notes.broke, 'fails', 'fail')} now."
                )
            if notes.blank:
                lines.append(
                    f"“{name}”: {joined(notes.blank)} showed a graphic before this turn and "
                    f"{agree(notes.blank, 'shows', 'show')} none now."
                )
            if notes.removed:
                lines.append(
                    f"“{name}” no longer has {joined(notes.removed)}: this turn removed "
                    f"{agree(notes.removed, 'it', 'them')}."
                )
            # By the state alone: the view's id and its counts are for the
            # agent, and the line is for the person.
            shrank = list(dict.fromkeys(state_label(view.pressed) for view in comparisons[key].shrunk_views))
            if shrank:
                lines.append(
                    f"“{name}”: {joined(shrank)} {agree(shrank, 'shows', 'show')} fewer than half of what "
                    f"{agree(shrank, 'it', 'they')} showed before this turn."
                )
        return lines


def _artifact_name(store, slug: str) -> str:
    """The artifact's name for a line the user reads, else its slug."""
    return display_name(store.read_metadata(slug) if store is not None else None, slug)
