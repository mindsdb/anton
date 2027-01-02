from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, NamedTuple

from pydantic import ValidationError

from anton.core.artifacts.geography import GeographyRequirement
from anton.core.artifacts import geography_pages
from anton.core.artifacts.internal_files import INLINE_SNAPSHOT_FILENAME, INLINE_STATE_FILENAME
from anton.core.artifacts.page_checker import PageChecker, PageCheckRequest, environment_checker, page_checker_of
from anton.core.artifacts.preview_policy import DEFAULT as DEFAULT_PREVIEW_POLICY, preview_policy_of
from anton.core.artifacts.store import normalize_artifact_name
from anton.core.artifacts.staging import (
    artifact_staging_root_of,
    folder_is_read_only,
    map_pad_path,
    staged_folder,
)
from anton.core.artifacts.page_copies import FULLSTACK_TYPES as _FULLSTACK_TYPES
from anton.core.artifacts.page_copies import display_name as _display_name
from anton.core.backends.base import Cell
from anton.core.backends.sandbox import CellSandbox, ReadPolicy, cell_sandbox_of, read_policy_of
from anton.core.llm.tracing import SURFACE_CLI
from anton.core.memory.cortex import ForgetRequest, drop_forgotten_lines
from anton.core.tools import file_access
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.side_effect import SideEffectResult, now_iso
from anton.utils.nofollow import read_bytes_nofollow
from anton.core.utils.scratchpad import (
    SCRATCHPAD_ACTIONS,
    WRITE_REFUSED_READ_ONLY,
    CardOrigin,
    log_builder_pad_refusal,
    scratchpad_action,
    prepare_scratchpad_exec,
    format_cell_result,
    observe_scratchpad_cell,
    cell_failure_reason,
    hold_backend_launch,
    install_call_installed_something,
    refusal_why,
    refuse_pad_name,
    reject_invalid_packages,
    send_package_install_event,
)

if TYPE_CHECKING:
    from anton.core.memory.cortex import MemoryMatch
    from anton.chat_session import ChatSession
    from anton.core.artifacts.live_app_slots import LaunchFailure
    from anton.core.artifacts.page_copies import TurnPages
    from anton.core.artifacts.render_check import (
        CheckedView,
        Comparison,
        ComparisonNotes,
        RenderCheckOutcome,
        RenderScreenshot,
        RenderStatus,
    )
    from anton.core.tools.generate_artifact.state import BrowserCheckFailed


_log = logging.getLogger(__name__)


def preliminary_cell(
    *,
    code: str,
    description: str,
    estimated_time: str,
    estimated_seconds: int,
) -> Cell:
    """The cell pre-execute observers see: the code and its intent, no output yet.

    Both exec paths (`handle_scratchpad` and `ChatSession`'s inline streaming
    exec) build it here, so observers get the same shape from either one.
    """
    return Cell(
        code=code,
        stdout="",
        stderr="",
        error=None,
        description=description,
        estimated_time=estimated_time or str(estimated_seconds),
    )


async def _fire_pre_execute(session: "ChatSession", cell: Cell) -> None:
    """Notify pre-execute observers (e.g. cerebellum) before a cell runs.

    Best-effort: a buggy observer never kills a cell. The list of
    observers is owned by the session — typically populated in
    ChatSession.__init__. Empty list (or attribute missing) means no
    observers and this is a no-op.
    """
    observers = getattr(session, "_scratchpad_observers", None) or []
    for obs in observers:
        on_pre = getattr(obs, "on_pre_execute", None)
        if on_pre is None:
            continue
        try:
            await on_pre(cell)
        except Exception as exc:
            _log.warning(
                "scratchpad pre-execute observer %s failed: %s",
                type(obs).__name__,
                exc,
            )


async def _fire_post_execute(session: "ChatSession", cell: Cell) -> None:
    """Notify post-execute observers (e.g. cerebellum) after a cell finishes.

    Same best-effort contract as `_fire_pre_execute`.
    """
    observers = getattr(session, "_scratchpad_observers", None) or []
    for obs in observers:
        on_post = getattr(obs, "on_post_execute", None)
        if on_post is None:
            continue
        try:
            await on_post(cell)
        except Exception as exc:
            _log.warning(
                "scratchpad post-execute observer %s failed: %s",
                type(obs).__name__,
                exc,
            )


FOREIGN_ARTIFACT_REASON = "artifact_read_only"


def foreign_artifact_refusal(name: str, *, tool: str = "") -> str:
    """What a tool answers instead of changing an artifact whose folder this
    turn may not write: another member's, or one with no owner.

    Logs the refusal with the tool's name and without the artifact's. A
    warning, because the pod logs nothing below that level and a refusal is
    the event to see when this ships.
    """
    _log.warning(
        "refused to change a read-only artifact",
        extra={"event": "artifact_read_only_refused", "reason": FOREIGN_ARTIFACT_REASON, "tool": tool},
    )
    from anton.core.artifacts.listing import _escape

    return f"You can't change '{_escape(name)}' in this turn, so nothing in it changed. You can still read it."


def read_only_refusal(store, artifact, *, tool: str) -> ToolOutcome | None:
    """The failed outcome TOOL returns instead of changing ARTIFACT when its
    folder is read-only for this turn; None when ARTIFACT is None or writable."""
    if artifact is None or not store.is_read_only(artifact.slug):
        return None
    return ToolOutcome(
        content=foreign_artifact_refusal(artifact.name, tool=tool), ok=False, reason=FOREIGN_ARTIFACT_REASON,
    )


def resolve_artifact_store(session: "ChatSession"):
    """Return the artifact store rooted at the session's workspace.

    Returns None when the session has no workspace (e.g. CLI calls
    that don't go through `resolve_workspace`). Tool handlers fall
    back to a clear error string in that case rather than raising.
    """
    workspace = getattr(session, "_workspace", None)
    if workspace is None:
        return None
    from anton.core.artifacts import ArtifactStore
    return ArtifactStore(
        workspace.artifacts_dir,
        policy=read_policy_of(getattr(session, "_scratchpads", None)),
        staging_root=artifact_staging_root_of(session),
    )


def _track_artifact(session: "ChatSession", store, slug: str, *, summary: str = "") -> None:
    """Record that THIS turn created, generated or updated `slug`.

    Two records, for two different readers:

    * `session._artifacts_touched` — in-memory, per-turn. The host reads it
      after the turn to build the turn's artifact cards. This is what makes
      attribution correct without diffing the artifacts directory: several
      turns can share one project-wide artifacts folder and each still knows
      exactly what it touched.
    * `provenance` in the artifact's own `metadata.json`, via
      `record_turn()` — durable, and the only record that survives the
      process. Answers "which conversations have ever worked on this?" for
      any later reader.

    Best-effort: attribution is bookkeeping, so a failure here must never
    fail the tool call the agent actually made.
    """
    try:
        session._artifacts_touched.add(slug)
    except AttributeError:
        # A session predating this field (or a test double) still gets
        # durable provenance below.
        pass
    conversation_id = str(getattr(session, "_session_id", "") or "")
    if not conversation_id:
        # No host conversation to attribute to (a bare CLI session). The
        # in-memory set above is still useful; provenance would be a row
        # keyed by nothing.
        return
    try:
        store.record_turn(
            slug,
            conversation_id=conversation_id,
            conversation_title=None,
            turn_index=getattr(session, "_turn_count", 0) + 1,
            summary=summary,
            files_touched=[],
        )
    except Exception:
        _log.warning("could not record turn provenance for artifact %s", slug, exc_info=True)


class FileStamp(NamedTuple):
    """When a content file last changed, in nanoseconds, and its size."""

    mtime_ns: int
    size: int


@dataclass(frozen=True)
class ArtifactFiles:
    """An artifact folder's content files at one moment, each by its path
    inside the folder (`index.html`, `static/app.js`).

    Two snapshots differ when a cell wrote, replaced, renamed, copied in or
    deleted a file. `os.replace` of an older draft onto `index.html` keeps
    the draft's mtime, so the folder's newest mtime does not move, but the
    stamp under `index.html` changes.
    """

    stamps: dict[str, FileStamp] = field(default_factory=dict)

    def edited_since(self, *, before: "ArtifactFiles", rel: str) -> bool:
        """Whether the file at `rel` is new, or changed, since `before`."""
        return before.stamps.get(rel) != self.stamps.get(rel)


def _artifact_files(folder: Path) -> ArtifactFiles:
    """The stamps of an artifact folder's content files; empty if none."""
    from anton.core.artifacts.store import iter_content_files

    return ArtifactFiles(stamps={
        path.relative_to(folder).as_posix(): FileStamp(mtime_ns=st.st_mtime_ns, size=st.st_size)
        for path, st in iter_content_files(folder)
    })


class ArtifactsSnapshot(NamedTuple):
    """Every artifact folder's content files at one moment, by folder name,
    and the names of the entries the read could not stat, so it cannot say
    whether they are artifact folders."""

    folders: dict[str, ArtifactFiles]
    unreadable: frozenset[str]


def read_artifacts_snapshot(*, store) -> ArtifactsSnapshot:
    """The artifact folders as they stand now, new artifacts in the staging
    folder included. An entry whose stat fails (a folder at mode 0, EIO, a
    stale NFS handle) is skipped and named in `unreadable`, so one such entry
    cannot stop every cell in the project. Raises OSError when the artifacts
    folder itself cannot be read."""
    folders: dict[str, ArtifactFiles] = {}
    unreadable: set[str] = set()
    for slug, folder in store.iter_folders():
        try:
            is_artifact = (folder / "metadata.json").is_file()
        except OSError:
            unreadable.add(slug)
            continue
        if is_artifact:
            folders[slug] = _artifact_files(folder)
    return ArtifactsSnapshot(folders=folders, unreadable=frozenset(unreadable))


def snapshot_existing_artifacts(store) -> dict[str, ArtifactFiles]:
    """slug -> its content files, for every artifact folder that exists right
    now. An entry that cannot be read is left out (`read_artifacts_snapshot`)."""
    return read_artifacts_snapshot(store=store).folders


async def snapshot_cell_artifacts(*, session: "ChatSession", store) -> dict[str, ArtifactFiles]:
    """`snapshot_existing_artifacts` around one exec cell, read off the event
    loop so a slow mount cannot hold up the turn's heartbeat.

    An edit in an entry this read skipped, or in a folder it could not read
    at all, would go unseen, so either marks the turn's artifact record
    incomplete (`ChatSession.artifacts_touched_complete`) and the cloud turn
    then sends no list. A folder it could not read reads as empty, so the
    cell still runs. Raises no OSError.
    """
    import asyncio

    try:
        snapshot = await asyncio.to_thread(read_artifacts_snapshot, store=store)
    except OSError:
        _log.warning(
            "could not read the artifacts folder around a cell",
            exc_info=True,
            extra={"event": "artifact_snapshot_incomplete", "reason": "artifacts_folder_unreadable"},
        )
        session._artifacts_touched_complete = False
        return {}
    if snapshot.unreadable:
        _log.warning(
            "skipped an artifacts folder entry that could not be read around a cell",
            extra={"event": "artifact_snapshot_incomplete", "reason": "entry_unreadable"},
        )
        session._artifacts_touched_complete = False
    return snapshot.folders


# Bounded: never lint a huge file inline on the agent's turn.
_ARTIFACT_LINT_SIZE_CEILING = 10 * 1024 * 1024  # 10 MB

# A cowork doc keeps its title in this file and renames through its own
# `rename_doc` op; the format belongs to cowork-server's docs.
_COWORK_DOC_SUFFIX = ".cdoc.json"
_COWORK_DOC_FILENAME = "doc" + _COWORK_DOC_SUFFIX

# The render checks after one cell share this budget: the agent waits for
# them before it sees the cell's result. A page that would start with less
# than `_RENDER_CHECK_MIN_SECONDS` left is reported as not checked.
_RENDER_CHECK_CELL_BUDGET_SECONDS = 45.0
_RENDER_CHECK_MIN_SECONDS = 5.0


# Said for a page on a deployment with no browser check at all (the cloud pod):
# there an unchecked page is the norm, so the user hears nothing about it.
_NO_PAGE_CHECK = (
    "not checked in a browser: this deployment has no browser check, so that says nothing about the page. "
    "Do not tell the user it is unverified or may not display correctly, and do not call it "
    "browser-verified, tested or working"
)
# Said once per file when a LibreOffice check is skipped because agent code
# runs in a sandbox on this host.
_SANDBOX_OFFICE_SKIP = "LibreOffice check skipped: agent code runs in a sandbox on this deployment"
# The cells that may repair one page in one turn: cells that change a page
# whose last browser check this turn failed, however it came to fail. Past
# them the check after a cell lists no findings for the page.
REPAIR_CELLS = 2
_NO_REPAIRS_LEFT = (
    "failed the browser check, and this page has no repair cells left this turn: do not edit it "
    "again this turn. Tell the user it failed its browser check and may not display correctly in "
    "the preview, and do not call it or any view in it browser-verified, tested or working"
)
# Said instead of `_NO_REPAIRS_LEFT` when anton put the page back as the turn
# found it (`page_copies.TurnPages.restore`).
_RESTORED = (
    "failed the browser check with no repair cells left, so anton put back the page as it was before this "
    "turn: do not edit it again this turn. Tell the user the edit could not be made safely and the page is as "
    "it was, and do not call the edit or any view it changed browser-verified, tested or working"
)
# Said instead of a check of a page out of repair cells that a cell changed
# again: anton wrote it back as its last check left it
# (`page_copies.TurnPages.put_held_back`).
_HELD_BACK = (
    "has no repair cells left this turn, so anton put back the page as its last check left it and did not check "
    "this cell's change: do not edit it again this turn, and describe the page as it was before this cell"
)
# Said after the "not checked in a browser" line, instead of what the check
# still found, when that check leaves an edited page with no repair cells.
_UNVERIFIED_NO_REPAIRS_LEFT = (
    "this page has no repair cells left this turn: do not edit it again this turn. Tell the user it was "
    "not verified in a browser and may not display correctly in the preview, and do not call it or any "
    "view in it browser-verified, tested or working"
)
_FULLSTACK_PAGE_SKIP = (
    "not checked in a browser: a fullstack app's page calls its backend, which "
    "the render check does not run"
)


class PageKey(NamedTuple):
    """One page of one artifact: its slug and its path inside the artifact
    folder (`index.html`, `static/index.html`)."""

    slug: str
    page: str


@dataclass(frozen=True)
class ArtifactLint:
    """What the checks after one cell found in the artifacts it changed."""

    # `<slug>/<file> — <finding>` lines for the `[artifact lint]` block.
    messages: list[str] = field(default_factory=list)
    # The first page that failed the render check, or the first page it
    # loaded when none failed, as the app preview shows it, and that page's
    # `<slug>/<file>`.
    screenshot: "RenderScreenshot | None" = None
    screenshot_page: str = ""
    # How each page this cell checked fared in a browser.
    page_checks: "dict[PageKey, RenderStatus]" = field(default_factory=dict)
    # The pages whose unverified check listed what it still found.
    findings_listed: frozenset[PageKey] = frozenset()
    # One line per live app this cell's changes relaunched, or didn't.
    live_app_lines: list[str] = field(default_factory=list)
    # The pages this cell repaired: it changed them after their last check
    # this turn failed.
    repaired: frozenset[PageKey] = frozenset()
    # The views each check this cell made that failed its page measured.
    failed_views: "dict[PageKey, tuple[CheckedView, ...]]" = field(default_factory=dict)
    # Each page's comparison with how the turn found it, from this cell's
    # checks, but for a page anton put back: that comparison described the
    # page it replaced.
    comparisons: "dict[PageKey, Comparison]" = field(default_factory=dict)
    # The pages this cell's checks put back as the turn found them.
    restored: frozenset[PageKey] = frozenset()
    # The pages this cell edited, whatever their checks found.
    edited: frozenset[PageKey] = frozenset()
    # The pages this cell's checks left with no repair cells and failed, or
    # unverified after this cell edited them, put back or not.
    out_of_repairs: frozenset[PageKey] = frozenset()


_STATUS_RANK = {"passed": 0, "unverified": 1, "failed": 2}


def _worse(a: "RenderStatus | None", b: "RenderStatus") -> "RenderStatus":
    return b if a is None or _STATUS_RANK[b] > _STATUS_RANK[a] else a


def _artifact_linters(*, cell_sandbox: CellSandbox | None = None) -> dict[str, Callable[[Path], list[str] | None]]:
    """suffix -> checker. `None` means it could not run at all (e.g. no
    LibreOffice); `[]` means it ran and found nothing; a non-empty list is
    real findings — only that last case is ever appended to the agent-facing
    message list.

    Add a format by adding one entry here. Only `.xlsx`/`.pptx`/`.docx` are
    registered here and `.html` has its own pass (`_check_pages`) — every
    other extension is silently unchecked, which is honest as-is: nothing
    ever claimed to validate a `.csv`.

    A `cell_sandbox` policy skips the checks that start LibreOffice on the
    agent's file (each of them also refuses under it); the in-process lints
    still run. Where the skipped tool is installed, the result says the check
    was skipped.
    """
    from anton.core.artifacts.office_open_check import check_opens_via_office
    from anton.core.artifacts.ooxml_lint import lint_ooxml
    from anton.core.artifacts.xlsx_lint import lint_xlsx
    from anton.core.artifacts.xlsx_office_check import _discover_office, check_xlsx_via_office

    sandboxed = cell_sandbox is not None

    def _office_skip() -> list[str]:
        return [_SANDBOX_OFFICE_SKIP] if _discover_office() is not None else []

    def _xlsx_linter(path: Path) -> list[str] | None:
        # Both always run — LibreOffice recalculates and catches any
        # formula error; the structural lint runs regardless (not only as
        # a fallback), because it names the actual fix ("missing cross-
        # sheet prefix") where the oracle only names the symptom
        # ("#VALUE!"), and some cells only the oracle catches at all
        # (a genuine #REF!/#DIV/0! unrelated to same-sheet circularity).
        if sandboxed:
            structural_findings = lint_xlsx(path)
            skipped = _office_skip()
            if structural_findings is None and not skipped:
                return None
            return [f.message() for f in (structural_findings or [])] + skipped
        office_findings = check_xlsx_via_office(path, cell_sandbox=cell_sandbox)
        structural_findings = lint_xlsx(path)

        if office_findings is None and structural_findings is None:
            # Neither could even check this file (no office AND it doesn't
            # parse with openpyxl either) — nothing to report.
            return None

        # A cell both catch gets the structural message only: it's the more
        # actionable one, and reporting the same cell twice would just be
        # noise. A cell only the oracle catches still gets through.
        structural_cells = {(f.sheet, f.cell) for f in (structural_findings or [])}
        messages = [f.message() for f in (structural_findings or [])]
        messages += [
            f.message() for f in (office_findings or [])
            if (f.sheet, f.cell) not in structural_cells
        ]
        return messages

    def _ooxml_linter(kind: str) -> Callable[[Path], list[str] | None]:
        def _lint(path: Path) -> list[str] | None:
            # Structure first (ENG-2175): a truncated or hand-rolled package
            # is named without any Office install. Only a package that is
            # structurally sound goes on to LibreOffice, since a 30-second
            # export of a file already known to be broken adds nothing.
            structural_findings = lint_ooxml(path, kind)
            if structural_findings:
                return [f.message() for f in structural_findings]
            if sandboxed:
                skipped = _office_skip()
                return skipped if structural_findings is not None or skipped else None
            office_findings = check_opens_via_office(path, cell_sandbox=cell_sandbox)
            if structural_findings is None and office_findings is None:
                return None
            return [f.message() for f in (office_findings or [])]

        return _lint

    return {
        ".xlsx": _xlsx_linter,
        ".pptx": _ooxml_linter("pptx"),
        ".docx": _ooxml_linter("docx"),
    }


@dataclass(frozen=True)
class _ChangedPage:
    """An `.html` content file of an artifact the cell changed."""

    slug: str
    path: Path
    # The cell wrote, replaced or added this file itself.
    edited: bool
    size: int

    def key(self, store) -> PageKey:
        return PageKey(slug=self.slug, page=self.path.relative_to(store.folder_for(self.slug)).as_posix())


def _primary_name(store, slug: str) -> str | None:
    """The artifact's primary file as its metadata names it, or None.

    `read_metadata`, not `open`: `open` reconciles the file list and may
    rewrite the metadata, which a check must not do.
    """
    metadata = store.read_metadata(slug)
    return metadata.primary if metadata is not None else None


def editor_offered(session: "ChatSession") -> bool:
    """Whether this session offers `edit_artifact` (ENG-4207), so repairs are routed to it."""
    registry = getattr(session, "tool_registry", None)
    get = getattr(registry, "get_tool_defs", None)
    if not callable(get):
        return False
    try:
        return any(getattr(tool, "name", "") == "edit_artifact" for tool in get())
    except Exception:
        return False


def _repairs_left_line(left: int, *, editor: bool = False) -> str:
    cells = "cell" if left == 1 else "cells"
    how = (
        "repair it with edit_artifact, naming each finding in the task" if editor
        else "change it in a scratchpad cell to fix the code each finding names"
    )
    return (
        f"{left} repair {cells} left for this page this turn: {how}, and keep every view. Until a check passes "
        "it, do not call it or any view in it browser-verified, tested or working"
    )


def _removed_views(measured_when_failed: "tuple[CheckedView, ...]", outcome: "RenderCheckOutcome") -> "list[CheckedView]":
    """The views the check that failed a page measured that this check of
    the repaired page neither measured nor found unpressed: what the repair
    removed. A view is the page as it opens, or the view behind a tab or
    toggle, named by its label. None when either check lists no views, as
    an older service and the local browser do, or when this check could not
    vouch for the page."""
    if not measured_when_failed or outcome.status == "unverified" or not outcome.views:
        return []
    found = {view.pressed for view in outcome.views} | {toggle.label for toggle in outcome.unopened}
    return [view for view in measured_when_failed if view.pressed not in found]


def _comparison_lines(label: str, notes: "ComparisonNotes") -> list[str]:
    """The lines that tell the agent what this turn's edits did to views
    that worked when the turn began: broke, blanked, removed or shrank."""
    from anton.core.artifacts.render_check import agree, joined

    lines: list[str] = []
    if notes.broke:
        them = agree(notes.broke, "it", "them")
        lines.append(
            f"{label} — {joined(notes.broke)} drew before this turn's edits and "
            f"{agree(notes.broke, 'fails', 'fail')} now: this turn's edits broke {them}. Fix {them} and keep "
            f"the {agree(notes.broke, 'view', 'views')}"
        )
    if notes.blank:
        them = agree(notes.blank, "it", "them")
        lines.append(
            f"{label} — {joined(notes.blank)} showed a graphic before this turn's edits and "
            f"{agree(notes.blank, 'shows', 'show')} none now. If the user did not ask to remove {them}, the "
            f"edits broke {them}: fix {them}"
        )
    if notes.removed:
        lines.append(
            f"{label} — this turn's edits removed {joined(notes.removed)}. If the user did not ask for that, "
            f"put {agree(notes.removed, 'it', 'them')} back; if they did, tell them "
            f"{agree(notes.removed, 'it is', 'they are')} gone"
        )
    if notes.shrank:
        them = agree(notes.shrank, "it", "them")
        lines.append(
            f"{label} — {joined(notes.shrank)} {agree(notes.shrank, 'shows', 'show')} fewer than half the marks "
            f"{agree(notes.shrank, 'it', 'they')} showed before this turn's edits. If the user did not ask to show "
            f"less, the edits lost data: fix {them}; if they did, tell them what "
            f"{agree(notes.shrank, 'it shows', 'they show')} now"
        )
    return lines


def _check_pages(
    store,
    pages: list[_ChangedPage],
    *,
    cell_sandbox: CellSandbox | None,
    screenshot: bool,
    read_policy: "ReadPolicy | None" = None,
    findings_listed_earlier: frozenset[PageKey] = frozenset(),
    failing: frozenset[PageKey] = frozenset(),
    repairs_used: "dict[PageKey, int] | None" = None,
    failed_views: "dict[PageKey, tuple[CheckedView, ...]] | None" = None,
    turn_pages: "TurnPages | None" = None,
    geography_request: str = "",
    geography_requirements: dict[PageKey, GeographyRequirement] | None = None,
    held_back: frozenset[PageKey] = frozenset(),
    editor: bool = False,
    hosts: tuple[str, ...] = DEFAULT_PREVIEW_POLICY.static.hosts,
    page_checker: PageChecker | None = None,
) -> ArtifactLint:
    """Load the changed artifacts' pages in a browser.

    With the render-check service configured: the pages this cell edited,
    and the main page of a changed artifact other than a fullstack app
    whose pages the cell left alone (it rewrote only a file the page loads,
    say, or deleted one), each artifact's main page first, within one budget
    per cell. An artifact's main page is its primary, else its
    `index.html`, else its first page by name. The screenshot kept is the
    first failed page's, or the first page's when none failed; with
    `screenshot` False the service is asked for none. A fullstack app's
    page is not sent: it calls its backend, which the service does not
    run, and the service fails every request to the page's own origin.
    generate_artifact loads that page through its running backend instead
    (`verifiers.verify_app_live`). Otherwise the local Electron browser
    loads the same pages (`lint_html`), and a sandbox policy, which starts
    no browser, says so on each of them.

    Every page checked gets a line: its findings, that the service passed
    it, or that it was not checked in a browser and why (no browser here, a
    sandbox, a fullstack app, the service could not vouch for it, the budget
    ran out, the page is too large), with what an unverified check still
    found. A pass names the views the service measured, the page as it
    opens and behind each tab or toggle it pressed, and a second line names
    the tabs and toggles it found but did not press, so the agent calls no
    view it never saw verified or working (`render_check.view_coverage`).
    The local browser adds no line for a page that passed: the
    result stays in history and is resent on every model call, and a page
    it could not load still gets a line, so silence there means a pass.
    Those findings are listed only for a page not in
    `findings_listed_earlier`, the pages whose findings an earlier
    unverified check this turn already listed, so the agent fixes them once
    and does not edit a page no check can vouch for again on every cell. A
    check that listed nothing (the service was busy, the cell's time ran
    out) leaves the next one free to list. The pages this call lists
    findings for come back in `findings_listed`.

    A page in `failing` failed its last check this turn, so a cell that
    edited it repaired it, and it comes back in `repaired`. Each failed page
    gets a line with the repair cells it has left this turn, after the
    `repairs_used` it already spent; once a page fails with none left, its
    line says so and lists no findings, so the agent stops editing a page it
    cannot fix this turn. A page this check leaves with no repair cells and
    failed, or unverified after this cell edited it, comes back in
    `out_of_repairs`, put back or not: the session then skips the completion
    check, whose rounds would edit it again (`record_page_checks`). A page
    left unverified without being counted (no browser, a sandbox, a page too
    large for the local browser) is not marked. A check that no longer finds
    a view in `failed_views`, the views the check that first failed the page
    measured, fails, even after an unverified check in between: a repair
    fixes a view, it never removes one. The views each failed check
    measured come back in `failed_views`.

    With `turn_pages`, each page with a copy of how the turn found it is
    sent with that copy while a whole check's time is left of the cell's
    budget, and the service's comparison follows the page's lines: the
    views the turn's edits broke, left without a graphic or removed
    (`_comparison_lines`), each set once a turn (`TurnPages.notes_to_show`).
    An unverified check names none. The comparisons come back in
    `comparisons`. A page that fails with none left goes back to how the turn
    found it when the turn's edits made it worse (`TurnPages.should_restore`),
    and its line says so; the pages put back come back in `restored`. The
    pages this cell edited come back in `edited`.

    A page in `held_back` was out of repair cells, and anton wrote this
    cell's change to it back as its last check left it
    (`TurnPages.put_held_back`): it is not checked again, its line says so,
    it does not count as edited or repaired, and no other page of its
    artifact is checked in its place. A geography warning on a
    page left out of repair cells is dropped: it says how to repair a page
    the agent must not edit again.
    """
    from anton.core.artifacts import render_check
    from anton.core.artifacts.page_copies import page_order

    page_checker = page_checker or environment_checker()
    held = [page for page in pages if page.edited and page.key(store) in held_back]
    held_lines = [f"{page.slug}/{page.path.name} — {_HELD_BACK}" for page in held]
    pages = [page for page in pages if page not in held]
    messages: list[str] = []
    page_checks: "dict[PageKey, RenderStatus]" = {}
    findings_listed: set[PageKey] = set()
    shot = None
    shot_page = ""
    repairs_used = repairs_used or {}
    failed_views = failed_views or {}
    repaired: set[PageKey] = set()
    views_of_failed: "dict[PageKey, tuple[CheckedView, ...]]" = {}
    comparisons: "dict[PageKey, Comparison]" = {}
    put_back: set[PageKey] = set()
    out_of_repairs: set[PageKey] = set()
    edited = frozenset(page.key(store) for page in pages if page.edited)
    static_findings = _markup_shown_as_text(
        store, pages, read_policy=read_policy if read_policy is not None else cell_sandbox
    )

    def _repairs_left_after(page: _ChangedPage) -> int:
        """The repair cells PAGE has left this turn once this check is done.
        A cell that edited a page in `failing` repaired it, and spends one."""
        key = page.key(store)
        left = REPAIR_CELLS - repairs_used.get(key, 0)
        if page.edited and key in failing:
            repaired.add(key)
            left -= 1
        return left

    # `read_metadata`, not `open`: `open` reconciles the file list and may
    # rewrite the metadata, which a check must not do.
    metadata = {slug: store.read_metadata(slug) for slug in {page.slug for page in pages}}

    def _type(page: _ChangedPage) -> str | None:
        return metadata[page.slug].type if metadata[page.slug] is not None else None

    def _primary(page: _ChangedPage) -> str | None:
        return metadata[page.slug].primary if metadata[page.slug] is not None else None

    def _order(page: _ChangedPage) -> tuple:
        return page_order(page.key(store).page, _primary(page))

    def _notes(key: PageKey, comparison: "Comparison | None") -> "ComparisonNotes":
        """What COMPARISON names, less what the agent was already shown for
        KEY this turn (`TurnPages.notes_to_show`)."""
        if turn_pages is None:
            return render_check.comparison_notes(comparison)
        return turn_pages.notes_to_show(key, comparison)

    # A page written back still counts as its artifact's edit, so no other
    # page of the artifact is checked in its place.
    edited_slugs = {page.slug for page in pages if page.edited} | {page.slug for page in held}
    # Each artifact's main page, its first by `_order`: its primary, else
    # `index.html`, else its first page by name.
    main_page: dict[str, _ChangedPage] = {}
    for page in sorted(pages, key=_order):
        main_page.setdefault(page.slug, page)
    to_check = sorted((
        page for page in pages
        if page.edited or (
            page.slug not in edited_slugs and _type(page) not in _FULLSTACK_TYPES
            and page == main_page[page.slug]
        )
    ), key=_order)

    geography = geography_pages.check_pages(
        store, pages, request=geography_request,
        requirements=geography_requirements if geography_requirements is not None else {},
        size_limit=_ARTIFACT_LINT_SIZE_CEILING,
    )
    for key, finding in geography.items():
        if finding.errors:
            static_findings[key] = "; ".join(
                ([static_findings[key]] if key in static_findings else []) + finding.errors
            )

    def _lines() -> list[str]:
        """The held-back lines, each geography warning of a page this check
        did not leave out of repair cells, then the pages' own lines."""
        warnings = [
            f"{key.slug}/{key.page} — {warning}"
            for key, finding in geography.items() if key not in out_of_repairs
            for warning in finding.warnings
        ]
        return held_lines + warnings + messages

    if not page_checker.renders_preview:
        for page in to_check:
            label = f"{page.slug}/{page.path.name}"
            if page.key(store) in static_findings:
                left = _repairs_left_after(page)
                page_checks[page.key(store)] = "failed"
                if left <= 0:
                    out_of_repairs.add(page.key(store))
                    messages.append(f"{label} — {_NO_REPAIRS_LEFT}")
                    continue
                messages.append(f"{label} — {static_findings[page.key(store)]}")
                messages.append(f"{label} — {_repairs_left_line(left, editor=editor)}")
                continue
            if not page_checker.exists(sandboxed=cell_sandbox is not None):
                messages.append(f"{label} — {_NO_PAGE_CHECK}")
                page_checks[page.key(store)] = "unverified"
                continue
            if page.size > _ARTIFACT_LINT_SIZE_CEILING:
                messages.append(
                    f"{label} — not checked in a browser: the page is over "
                    f"{_ARTIFACT_LINT_SIZE_CEILING // (1024 * 1024)} MB"
                )
                page_checks[page.key(store)] = "unverified"
                continue
            findings = page_checker.check(PageCheckRequest(path=page.path, read_policy=read_policy, hosts=hosts))
            if findings is None:
                reason = (
                    "the configured browser was not found" if not page_checker.can_load(sandboxed=False)
                    else "the local browser check gave no answer"
                )
                messages.append(f"{label} — not checked in a browser: {reason}")
                page_checks[page.key(store)] = "unverified"
                continue
            left = _repairs_left_after(page)
            page_checks[page.key(store)] = "failed" if findings else "passed"
            if not findings:
                continue
            if left <= 0:
                out_of_repairs.add(page.key(store))
                messages.append(f"{label} — {_NO_REPAIRS_LEFT}")
                continue
            messages += [f"{label} — {f.message()}" for f in findings]
            messages.append(f"{label} — {_repairs_left_line(left, editor=editor)}")
        return ArtifactLint(
            messages=_lines(), page_checks=page_checks, repaired=frozenset(repaired), edited=edited,
            out_of_repairs=frozenset(out_of_repairs),
        )

    # Whether `shot` is a failed page's: until one is, every page is asked
    # for a screenshot, so the agent sees the page it has to fix.
    shot_failed = False
    deadline = time.monotonic() + _RENDER_CHECK_CELL_BUDGET_SECONDS
    for page in to_check:
        label = f"{page.slug}/{page.path.name}"
        if _type(page) in _FULLSTACK_TYPES:
            messages.append(f"{label} — {_FULLSTACK_PAGE_SKIP}")
            key = page.key(store)
            page_checks[key] = "failed" if key in static_findings else "unverified"
            if key in static_findings:
                left = _repairs_left_after(page)
                if left <= 0:
                    out_of_repairs.add(key)
                    messages.append(f"{label} — {_NO_REPAIRS_LEFT}")
                else:
                    messages.append(f"{label} — {static_findings[key]}")
                    messages.append(f"{label} — {_repairs_left_line(left, editor=editor)}")
            continue
        key = page.key(store)
        remaining = deadline - time.monotonic()
        if remaining < _RENDER_CHECK_MIN_SECONDS:
            outcome = render_check.RenderCheckUnavailable(
                reason="the browser checks after this cell ran out of time before this page"
            )
        else:
            previous_html = turn_pages.previous(key) if turn_pages is not None else None
            if previous_html is not None and remaining < render_check.TIMEOUT_SECONDS:
                # The service checks the previous page in what is left of its
                # own deadline, unaware of this one: a request cut short here
                # would cost the page its own verdict, not just the comparison.
                _log.debug("comparison skipped: %.0f s left", remaining)
                previous_html = None
            # Read in this process, so held to the session's read policy;
            # `cell_sandbox` alone switches the local browser.
            outcome = page_checker.check(PageCheckRequest(
                path=page.path, read_policy=read_policy if read_policy is not None else cell_sandbox,
                screenshot=screenshot and not shot_failed,
                timeout=min(render_check.TIMEOUT_SECONDS, remaining), previous_html=previous_html, hosts=hosts,
            ))
        left = _repairs_left_after(page)
        removed = _removed_views(failed_views.get(key, ()), outcome)
        status: "RenderStatus" = "failed" if removed or key in static_findings else outcome.status
        page_checks[key] = status
        failed = status == "failed"
        if left <= 0 and (failed or (status == "unverified" and page.edited)):
            out_of_repairs.add(key)
        if failed:
            views_of_failed[key] = tuple(outcome.views)
        comparison = outcome.comparison
        if comparison is not None and status != "unverified":
            # An unverified check names no change: what its comparison lacks
            # says nothing about the page.
            comparisons[key] = comparison
        if failed and left <= 0:
            # The page failed with no repair cells left this turn: no
            # findings and no screenshot, nothing that sends the agent back
            # to edit it. A page the turn's edits made worse goes back to how
            # the turn found it.
            if turn_pages is not None and turn_pages.should_restore(key, comparison):
                before = turn_pages.status_before(key, comparison)
                if turn_pages.restore(key, store):
                    put_back.add(key)
                    if before == "unverified":
                        # The page the turn found, which no check this turn
                        # vouched for: no status, so no line that it failed or
                        # was not verified.
                        page_checks.pop(key, None)
                    else:
                        page_checks[key] = before
                    views_of_failed.pop(key, None)
                    comparisons.pop(key, None)
                    messages.append(f"{label} — {_RESTORED}")
                    continue
            messages.append(f"{label} — {_NO_REPAIRS_LEFT}")
            continue
        if key in out_of_repairs:
            # Unverified: no findings and no screenshot, nothing that sends
            # the agent back to edit a page it cannot repair this turn.
            messages.append(f"{label} — not checked in a browser: {outcome.unverified_reason}")
            messages.append(f"{label} — {_UNVERIFIED_NO_REPAIRS_LEFT}")
            continue
        if outcome.screenshot is not None and (shot is None or (failed and not shot_failed)):
            shot, shot_page, shot_failed = outcome.screenshot, label, failed
        if status == "passed":
            coverage = outcome.coverage
            messages.append(
                f"{label} — loaded in a browser the way the app preview loads it, {coverage.checked}: "
                "no problems found"
            )
            if coverage.unchecked:
                messages.append(
                    f"{label} — tabs and toggles the check did not press: {'; '.join(coverage.unchecked)}. "
                    "The views behind them were not checked: say so, and never call them verified, "
                    "tested or working"
                )
            messages += _comparison_lines(label, _notes(key, comparison))
            continue
        if outcome.status == "unverified" and key not in static_findings:
            messages.append(f"{label} — not checked in a browser: {outcome.unverified_reason}")
            if page.key(store) in findings_listed_earlier:
                # An earlier unverified check this turn already listed what
                # it found on this page. They are not listed again: the page
                # may already work, and listing them would send the agent
                # back to edit it.
                continue
            # What the check saw before it gave up (a blank map measured
            # before the deadline, say) is the agent's to fix once.
            found = render_check.unverified_findings(outcome)
            lines, more = [f"{found.lead} {line}" for line in found.lines], found.more
            if lines:
                findings_listed.add(page.key(store))
        else:
            grouped = render_check.grouped_findings(outcome.findings)
            lines, more = [group.text for group in grouped.shown], grouped.more
            if removed:
                lines.insert(0, (
                    "failed: this repair removed views the check that failed the page measured, "
                    f"{render_check.view_coverage(views=removed).checked}. A repair fixes the code a "
                    "finding names and keeps every view: put them back"
                ))
            if key in static_findings:
                lines.insert(0, static_findings[key])
        messages += [f"{label} — {line}" for line in lines]
        if more:
            messages.append(f"{label} — and {more} more distinct findings, not listed")
        if failed:
            messages += _comparison_lines(label, _notes(key, comparison))
            messages.append(f"{label} — {_repairs_left_line(left, editor=editor)}")
    return ArtifactLint(
        messages=_lines(), screenshot=shot, screenshot_page=shot_page, page_checks=page_checks,
        findings_listed=frozenset(findings_listed), repaired=frozenset(repaired), failed_views=views_of_failed,
        comparisons=comparisons, restored=frozenset(put_back), edited=edited,
        out_of_repairs=frozenset(out_of_repairs),
    )


def lint_changed_artifact_files(
    store,
    before: dict[str, ArtifactFiles],
    *,
    cell_sandbox: CellSandbox | None = None,
    read_policy: "ReadPolicy | None" = None,
    screenshot: bool = True,
    findings_listed_earlier: frozenset[PageKey] = frozenset(),
    failing: frozenset[PageKey] = frozenset(),
    repairs_used: "dict[PageKey, int] | None" = None,
    failed_views: "dict[PageKey, tuple[CheckedView, ...]] | None" = None,
    turn_pages: "TurnPages | None" = None,
    geography_request: str = "",
    geography_requirements: dict[PageKey, GeographyRequirement] | None = None,
    held_back: frozenset[PageKey] = frozenset(),
    editor: bool = False,
    hosts: tuple[str, ...] = DEFAULT_PREVIEW_POLICY.static.hosts,
    page_checker: PageChecker | None = None,
) -> ArtifactLint:
    """Run the format-appropriate checker on artifact folders this cell
    changed (any content file written, replaced, added or removed since
    `before`), so findings reach the agent as tool-result text right away,
    not only via a later open()/list().

    Under a sandbox policy the checks that start a browser or LibreOffice
    locally are skipped: they would run the agent's file outside the
    sandbox. The render-check service still loads pages there: only the
    page's text leaves this process (`_check_pages`). `screenshot=False`
    asks it for no screenshot. An unverified check of a page in
    `findings_listed_earlier` lists no findings, a page in `failing` is
    held to its repair budget after its `repairs_used`, and a page in
    `failed_views` to those views. `turn_pages` gives each page its copy of
    how the turn found it, and a page in `held_back` is not checked again
    (`_check_pages`).
    """
    linters = _artifact_linters(cell_sandbox=cell_sandbox)
    after = snapshot_existing_artifacts(store)
    messages: list[str] = []
    pages: list[_ChangedPage] = []
    for slug, files_before in before.items():
        files = after.get(slug)
        if files is None or files == files_before:
            continue

        try:
            artifact_dir = store.folder_for(slug)
        except ValueError:
            continue  # a folder linked from outside the root is not checked
        for rel, stamp in files.stamps.items():
            path = artifact_dir / rel
            if path.suffix.lower() == ".html":
                # Whatever its size: `_check_pages` says why a page too large
                # to check was not checked.
                pages.append(_ChangedPage(
                    slug=slug, path=path, edited=files.edited_since(before=files_before, rel=rel), size=stamp.size,
                ))
                continue
            if stamp.size > _ARTIFACT_LINT_SIZE_CEILING:
                continue
            linter = linters.get(path.suffix.lower())
            if linter is None:
                continue
            file_messages = linter(path)
            if not file_messages:
                # None (couldn't check) or [] (checked, clean) — either way,
                # nothing worth telling the agent about this file.
                continue
            for message in file_messages:
                messages.append(f"{slug}/{path.name} — {message}")

    checked = _check_pages(
        store, pages, cell_sandbox=cell_sandbox, read_policy=read_policy, screenshot=screenshot,
        findings_listed_earlier=findings_listed_earlier,
        failing=failing, repairs_used=repairs_used, failed_views=failed_views, turn_pages=turn_pages,
        geography_request=geography_request, geography_requirements=geography_requirements, held_back=held_back,
        editor=editor, hosts=hosts, page_checker=page_checker,
    )
    return replace(checked, messages=messages + checked.messages)


def _markup_shown_as_text(
    store, pages: list[_ChangedPage], *, read_policy: "ReadPolicy | None" = None
) -> dict[PageKey, str]:
    """A finding for each page this cell wrote that shows HTML tags as text.
    Escaped markup loads without an error, so no browser check fails such a page."""
    from anton.core.artifacts import render_check, report_tools

    found: dict[PageKey, str] = {}
    for page in pages:
        if not page.edited or page.size > _ARTIFACT_LINT_SIZE_CEILING:
            continue
        try:
            # Read as the render check reads it: held to the read policy, no
            # link at the page or above it, bounded.
            raw = render_check.read_page_bytes(page.path, cell_sandbox=read_policy)
            shown = report_tools.shown_markup(raw.decode("utf-8", errors="replace"))
        except OSError:
            continue
        if shown:
            found[page.key(store)] = (
                f"the page shows HTML tags as text, so that markup does not render or run: {shown}. "
                f"With report_tools, {report_tools.SHOWN_MARKUP_FIX}"
            )
    return found


def record_page_checks(
    session: "ChatSession",
    *,
    checks: "dict[PageKey, RenderStatus]",
    findings_listed: frozenset[PageKey] = frozenset(),
    repaired: frozenset[PageKey] = frozenset(),
    failed_views: "dict[PageKey, tuple[CheckedView, ...]] | None" = None,
    restored: frozenset[PageKey] = frozenset(),
    out_of_repairs: frozenset[PageKey] = frozenset(),
) -> None:
    """Remember, for this turn, how each page last fared in a browser, and
    which pages an unverified check already listed findings for.

    Per page: a check of one page replaces that page's earlier result and
    never another page's. The session reads it when the turn ends
    (`ChatSession._unverified_page_lines`). A page stays in
    `_unverified_findings_listed` for the rest of the turn, so a later
    unverified check of it lists nothing (`check_cell_artifacts`).

    Each page in `repaired` used one more repair cell this turn. A failed
    page keeps the views in `failed_views` from the first check that failed
    it, so a later failed repair can't lower the bar for the next one, and
    loses them once a check passes it. Each page in `restored` was put back,
    as the turn found it or as a generate_artifact run found it with no
    status known: it loses its `_failed_views`, and its record unless
    `checks` names it. Each page in `out_of_repairs` stays in
    `_out_of_repairs` for the rest of the turn, whatever a later check of it
    finds, and the session skips the completion check while it is non-empty.
    Best-effort, like `_track_artifact`: a session without the record (a
    test double) loses nothing else.
    """
    record = getattr(session, "_page_checks", None)
    if isinstance(record, dict):
        record.update(checks)
    listed = getattr(session, "_unverified_findings_listed", None)
    if isinstance(listed, set):
        listed.update(findings_listed)
    spent = getattr(session, "_out_of_repairs", None)
    if isinstance(spent, set):
        spent.update(out_of_repairs)
    cells = getattr(session, "_repair_cells", None)
    if isinstance(cells, dict):
        for key in repaired:
            cells[key] = cells.get(key, 0) + 1
    measured = getattr(session, "_failed_views", None)
    if isinstance(measured, dict):
        for key, status in checks.items():
            if status == "passed":
                measured.pop(key, None)
        for key, views in (failed_views or {}).items():
            measured.setdefault(key, views)
    # A page put back is no longer the version that was checked: the views
    # that version failed on no longer hold it, and with no status known for
    # it (absent from `checks`) it has no record at all.
    for key in restored:
        if isinstance(measured, dict):
            measured.pop(key, None)
        if isinstance(record, dict) and key not in checks:
            record.pop(key, None)


def _builder_model(session: "ChatSession") -> str | None:
    """The model generate_artifact's calls go to here when it is not the
    agent's own, else None. Its screenshot refusals are kept apart, since they
    say nothing about the agent's model."""
    from anton.core.llm.client import routed_model

    model = routed_model()
    agent = getattr(getattr(session, "_llm", None), "planning_model", None)
    return model if model is not None and model != agent else None


def render_screenshots_refused(session: "ChatSession") -> bool:
    """Whether the model the check's screenshot goes to refused a request
    carrying a render-check screenshot in this session and took it without one
    (`ChatSession._confirm_render_screenshots_refused`), so checks ask the
    service for none and the findings go to the model without one. Inside
    generate_artifact on a model of its own, that is the builder's model
    (`_builder_model`); everywhere else the agent's. A test double without the
    flag gets screenshots."""
    builder = _builder_model(session)
    if builder is not None:
        return builder in getattr(session, "_builder_screenshots_refused", ())
    return getattr(session, "_render_screenshots_refused", False) is True


def images_refused(session: "ChatSession") -> bool:
    """Whether the model refused a request carrying an image a tool returned
    in this session and took it without that image
    (`ChatSession._confirm_tool_images_refused`), so `read_image` sends no
    more images. Render screenshots follow their own refusal
    (`render_screenshots_refused`): one corrupt file draws a
    refusal from a model that takes images too. A test double without the
    flag gets images."""
    return getattr(session, "_images_refused", False) is True


def record_render_screenshots_refused(session: "ChatSession") -> None:
    """Remember that the model refused a request carrying a render-check
    screenshot and took it without one, for a caller outside the session's
    own turn loop (generate_artifact's retry). Later checks for that model then
    ask for no screenshot (`render_screenshots_refused`)."""
    builder = _builder_model(session)
    if builder is None:
        session._render_screenshots_refused = True
        return
    session._builder_screenshots_refused = {*getattr(session, "_builder_screenshots_refused", ()), builder}


def page_check_lines(
    store, *, checks: "dict[PageKey, RenderStatus]", sandboxed: bool, page_checker: PageChecker | None = None
) -> list[str]:
    """One line for each artifact with a page that did not pass its last
    browser check, naming the artifact, for the end of the agent's final
    message. A failed page wins over an unverified one. An unverified page
    gets no line where the deployment has no browser check at all;
    `sandboxed` says whether agent code runs under a cell sandbox here."""
    by_slug: "dict[str, RenderStatus]" = {}
    for key, status in checks.items():
        by_slug[key.slug] = _worse(by_slug.get(key.slug), status)
    from anton.core.artifacts.live_app_slots import live_apps_enabled

    page_checker = page_checker or environment_checker()
    live_apps = live_apps_enabled()
    lines: list[str] = []
    for slug, status in by_slug.items():
        if status == "passed":
            continue
        metadata = store.read_metadata(slug) if store is not None else None
        name = _display_name(metadata, slug)
        if live_apps and status == "unverified" and metadata is not None and metadata.type in _FULLSTACK_TYPES:
            # A live app opens at its own address, never in the preview.
            lines.append(f"“{name}” was not checked in a browser: it is a live app, so open it at its address to check it.")
        elif status == "failed":
            lines.append(f"“{name}” failed the browser check, so it may not display correctly in the preview.")
        elif page_checker.exists(sandboxed=sandboxed):
            lines.append(f"“{name}” was not verified in a browser, so it may not display correctly in the preview.")
    return lines


def cell_content_with_lint(text: str, lint: ArtifactLint, *, cell_ok: bool) -> "str | list[dict]":
    """A cell's result with the checks' `[artifact lint]` block, and the
    render screenshot after it when the cell succeeded.

    Only a successful cell carries the image: a list result with a failure
    verdict skips the error streak's nudge text (see `handle_read_image`).
    """
    from anton.core.artifacts import render_check

    if lint.messages:
        # [artifact lint] follows format_cell_result's own [output]/[error]
        # labeling convention so the agent can tell the finding apart from
        # its own code's output. cowork-server's figure sources cut this
        # block, and the [live app] one below, from a replayed cell's
        # output, so a new label needs the same change there.
        text += "\n\n[artifact lint]\n" + "\n".join(lint.messages)
    if lint.live_app_lines:
        text += "\n\n[live app]\n" + "\n".join(lint.live_app_lines)
    if lint.screenshot is None or not cell_ok:
        return text
    return [{"type": "text", "text": text}, *render_check.screenshot_blocks(lint.screenshot, page=lint.screenshot_page)]


async def capture_turn_pages(session: "ChatSession", store) -> None:
    """Keep this turn's copy of each artifact's main page before a cell or a
    generate_artifact run may change one (`page_copies.TurnPages.capture`).
    Off the event loop: the pages can add up to tens of megabytes. A
    session without the record (a test double) keeps none. Never raises."""
    import asyncio

    from anton.core.artifacts.page_copies import turn_pages_of

    turn_pages = turn_pages_of(session)
    if turn_pages is None or store is None or turn_pages.captured:
        return
    try:
        await asyncio.to_thread(
            turn_pages.capture, store, cell_sandbox=read_policy_of(getattr(session, "_scratchpads", None)),
            page_checker=page_checker_of(session),
        )
    except Exception:
        _log.warning("keeping the turn's copies of the artifacts' pages failed", exc_info=True)


async def _check_cell_artifacts(
    session: "ChatSession", *, store, before: dict[str, ArtifactFiles]
) -> ArtifactLint:
    """After an exec cell: attribute its artifact edits, check the changed
    files and record how their pages fared. Both exec paths (`handle_scratchpad`
    and `ChatSession`'s inline streaming exec) call this. Never raises.

    What an unverified check still found reaches the agent once per page
    per turn: once an earlier check this turn listed it (here, or in
    generate_artifact's `checks_skipped`), the page gets only the line that
    says it was not checked. A check that listed nothing does not count.

    A cell that changes a page whose last check this turn failed is a
    repair cell, here or after generate_artifact's failed build: each page
    gets `REPAIR_CELLS` of them per turn. Until a check passes the page,
    every check of it is held to the views the check that first failed it
    measured (`_check_pages`).

    Each page with a copy of how the turn found it is compared with it, and
    the comparisons are kept for the turn's last lines (`_check_pages`,
    `TurnPages.record`).

    A page out of repair cells (`_out_of_repairs`) stays as its last check
    left it for the rest of the turn: each check that leaves a page out of
    repair cells keeps it (`TurnPages.hold`), and this cell's change to such
    a page is written back before the check (`TurnPages.put_held_back`).
    """
    import asyncio

    from anton.core.artifacts.page_copies import turn_pages_of

    after = await snapshot_cell_artifacts(session=session, store=store)
    # A finding about a page someone else changed would ask the agent to
    # repair work that is not its own.
    others = changed_by_others(session, store, before, after=after)
    track_edits_since(session, store, before, after=after, others=others)
    checked_before = {slug: files for slug, files in before.items() if slug not in others}
    turn_pages = turn_pages_of(session)
    spent = getattr(session, "_out_of_repairs", None)
    held_back: frozenset[PageKey] = frozenset()
    if turn_pages is not None and isinstance(spent, set) and spent:
        try:
            held_back = await asyncio.to_thread(turn_pages.put_held_back, frozenset(spent), store)
        except Exception:
            _log.warning("could not put back the pages out of repair cells", exc_info=True)
    if held_back:
        # Putting those pages back rewrote them after `after` was read, and a
        # running live app relaunches on its files as they are now. The edits
        # this cell made were attributed from the read before. A failed read
        # here keeps that one, so an app this cell edited still relaunches.
        try:
            after = await asyncio.to_thread(snapshot_existing_artifacts, store)
        except OSError:
            _log.warning("could not read the artifacts folder after putting pages back", exc_info=True)
    live_app_lines = await _relaunch_live_apps(session, store, before, after=after)
    refused = render_screenshots_refused(session)
    listed = getattr(session, "_unverified_findings_listed", None)
    findings_listed_earlier = frozenset(listed) if isinstance(listed, set) else frozenset()
    checks = getattr(session, "_page_checks", None)
    failing = frozenset(
        key for key, status in (checks.items() if isinstance(checks, dict) else ()) if status == "failed"
    )
    used = getattr(session, "_repair_cells", None)
    repairs_used = dict(used) if isinstance(used, dict) else {}
    measured = getattr(session, "_failed_views", None)
    failed_views = dict(measured) if isinstance(measured, dict) else {}
    try:
        # The checkers take seconds; run them off the event loop.
        lint = await asyncio.to_thread(
            lint_changed_artifact_files, store, checked_before,
            cell_sandbox=cell_sandbox_of(getattr(session, "_scratchpads", None)),
            read_policy=read_policy_of(getattr(session, "_scratchpads", None)), screenshot=not refused,
            findings_listed_earlier=findings_listed_earlier,
            failing=failing, repairs_used=repairs_used, failed_views=failed_views, turn_pages=turn_pages,
            geography_request=getattr(session, "_artifact_geography_request", ""),
            geography_requirements=geography_pages.requirements_of(session), held_back=held_back,
            editor=editor_offered(session), hosts=preview_policy_of(session).static.hosts,
            page_checker=page_checker_of(session),
        )
    except Exception:
        # Best-effort: a lint crash must never fail the cell's own result.
        _log.warning("artifact lint failed for this cell", exc_info=True)
        return ArtifactLint(live_app_lines=live_app_lines)
    record_page_checks(
        session, checks=lint.page_checks, findings_listed=lint.findings_listed,
        repaired=lint.repaired, failed_views=lint.failed_views, restored=lint.restored,
        out_of_repairs=lint.out_of_repairs,
    )
    if turn_pages is not None:
        # A page this very cell put back stays put back.
        turn_pages.record(lint.comparisons, edited=lint.edited - lint.restored)
        if lint.out_of_repairs:
            try:
                await asyncio.to_thread(turn_pages.hold, lint.out_of_repairs, store)
            except Exception:
                _log.warning("could not keep the pages out of repair cells", exc_info=True)
    if refused:
        # A service that sends a screenshot it was not asked for.
        return replace(lint, screenshot=None, screenshot_page="", live_app_lines=live_app_lines)
    return replace(lint, live_app_lines=live_app_lines)


async def check_cell_artifacts(
    session: "ChatSession", *, store, before: dict[str, ArtifactFiles], cell_error: str = ""
) -> ArtifactLint:
    """`_check_cell_artifacts`, with the hints a failed write under the
    shared artifacts root, or a write by a moved artifact's staging path,
    needs first (`artifact_staging.cell_hint_lines`)."""
    import asyncio

    from anton.core.tools.artifact_staging import cell_hint_lines

    lint = await _check_cell_artifacts(session, store=store, before=before)
    stamps = getattr(session, "_staging_leftover_stamps", None)
    if not isinstance(stamps, dict):
        stamps = {}  # a partial session keeps no record between cells
    hints = await asyncio.to_thread(cell_hint_lines, store, cell_error, stamps)
    lines = [line for line in hints if line not in lint.messages]
    return replace(lint, messages=[*lines, *lint.messages]) if lines else lint


async def _relaunch_live_apps(
    session: "ChatSession", store, before: dict[str, ArtifactFiles], *, after: dict[str, ArtifactFiles]
) -> list[str]:
    """Relaunch each running live app whose launch files this cell changed
    between `before` and `after`, so the app serves the edit without a launch
    call. Empty unless live apps run in app slots. Never raises."""
    from anton.core.artifacts import live_app_slots

    if not live_app_slots.live_apps_enabled() or cell_sandbox_of(getattr(session, "_scratchpads", None)) is None:
        return []
    try:
        # A slug generate_artifact is building is its run step's to launch.
        building = getattr(session, "_live_apps_building", None) or set()
        slugs = [
            slug for slug, files in before.items()
            if slug in after and slug not in building
            and live_app_slots.launch_paths_changed(files.stamps, after[slug].stamps)
        ]
        return await live_app_slots.relaunch_changed_apps(session, store, slugs)
    except Exception:
        _log.warning("relaunching live apps after a cell failed", exc_info=True)
        return []


async def _relaunch_after_metadata(session: "ChatSession", store, slug: str) -> list[str]:
    """Relaunch `slug`'s running live app after its declared connections
    changed. Empty unless live apps run in app slots. Never raises."""
    from anton.core.artifacts import live_app_slots

    if not live_app_slots.live_apps_enabled() or cell_sandbox_of(getattr(session, "_scratchpads", None)) is None:
        return []
    try:
        return await live_app_slots.relaunch_changed_apps(session, store, [slug])
    except Exception:
        _log.warning("relaunching live app %s after its metadata changed failed", slug, exc_info=True)
        return []


def changed_by_others(
    session: "ChatSession", store, before: dict[str, ArtifactFiles], *, after: dict[str, ArtifactFiles]
) -> frozenset[str]:
    """The artifacts that changed between two snapshots around a cell but not, as far as can be told, by the cell.

    * A folder this turn cannot write.
    * Only the page's saved state changed: the app writes it when the user works in the page.
    * Another chat's turn overlapped this one, and this chat neither worked on the artifact nor names it in a cell.
    """
    already_touched = getattr(session, "_artifacts_touched", None) or ()
    overlapped = bool(getattr(getattr(session, "_artifact_turn", None), "others", None))
    code: str | None = None
    others: set[str] = set()
    for slug, files_before in before.items():
        files = after.get(slug)
        if files is None or files == files_before:
            continue
        if store.is_read_only(slug):
            others.add(slug)
            continue
        state_only = all(
            rel in (INLINE_STATE_FILENAME, INLINE_SNAPSHOT_FILENAME)
            for rel in files.stamps.keys() | files_before.stamps.keys()
            if files.edited_since(before=files_before, rel=rel)
        )
        if slug in already_touched or not (state_only or overlapped):
            continue
        if code is None:
            code = _cells_code(session)
        if state_only:
            if slug not in code or not (INLINE_STATE_FILENAME in code or INLINE_SNAPSHOT_FILENAME in code):
                others.add(slug)
        elif slug not in code and not _worked_on(session, store, slug):
            others.add(slug)
    return frozenset(others)


def _cells_code(session: "ChatSession") -> str:
    """The code of every cell this chat's scratchpads ran, compacted ones included: their variables live on."""
    pads = getattr(getattr(session, "_scratchpads", None), "pads", None)
    if not isinstance(pads, dict):
        return ""
    return "\n".join(
        cell.code for pad in list(pads.values()) for cell in (*getattr(pad, "compacted_cells", ()), *pad.cells)
    )


def _worked_on(session: "ChatSession", store, slug: str) -> bool:
    """Whether the artifact's provenance names this chat."""
    conversation = str(getattr(session, "_session_id", "") or "")
    try:
        artifact = store.read_metadata(slug)
    except (OSError, ValueError):
        return False
    return artifact is not None and any(entry.conversation == conversation for entry in artifact.provenance)


def track_edits_since(
    session: "ChatSession",
    store,
    before: dict[str, ArtifactFiles],
    *,
    after: dict[str, ArtifactFiles],
    others: frozenset[str] | None = None,
) -> None:
    """Attribute the artifact edits one scratchpad cell made, from the
    snapshots taken right before it ran (`before`) and right after (`after`).

    The agent edits artifact files from scratchpad cells, which the tool layer
    never sees, so this is how such an edit reaches `_artifacts_touched` and the
    artifact's provenance. Without it the host could never card the edit, even
    though the file genuinely changed this turn.

    Another chat, or the user, can change an artifact while the cell runs.
    `others` names those (`changed_by_others`, asked when not given), and
    they are left out.
    """
    if others is None:
        others = changed_by_others(session, store, before, after=after)
    already_touched = getattr(session, "_artifacts_touched", None) or ()
    for slug, files_before in before.items():
        files = after.get(slug)
        if files is not None and files != files_before and slug not in already_touched and slug not in others:
            _track_artifact(session, store, slug, summary="Edited via scratchpad")
    # Artifacts the cell CREATED, such as the image artifact the pad's
    # `generate_image()` registers. A sibling conversation can create one in
    # the same window, so a new folder is claimed only when its provenance
    # names this conversation, which the helper stamps the way
    # `_track_artifact` does (cowork-server's cloud path claims by the same
    # stamp). A session with no conversation (the CLI) shares its folder with
    # nobody and claims what appeared. Added to the set directly: the folder
    # already carries this turn's provenance.
    conversation = str(getattr(session, "_session_id", "") or "")
    for slug in sorted(after.keys() - before.keys()):
        if slug in already_touched:
            continue
        if conversation and _provenance_origin(store, slug) != conversation:
            continue
        with contextlib.suppress(AttributeError):
            session._artifacts_touched.add(slug)


def _provenance_origin(store, slug: str) -> str | None:
    """The conversation that created `slug`: the first in its provenance."""
    try:
        artifact = store.read_metadata(slug)
    except (OSError, ValueError):
        return None
    if artifact is None or not artifact.provenance:
        return None
    return artifact.provenance[0].conversation


async def handle_create_artifact(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Create a fresh artifact folder + metadata.json + README.md.

    Returns a `SideEffectResult` whose `message` carries the artifact path the
    agent writes output files under (`<path>/...`) after this call returns.
    """
    store = resolve_artifact_store(session)
    if store is None:
        return SideEffectResult.failed(
            "Artifact store unavailable (no workspace bound to this session).",
            reason="store_unavailable",
        )

    name = (tc_input.get("name") or "").strip()
    description = (tc_input.get("description") or "").strip()
    artifact_type = (tc_input.get("type") or "").strip()
    primary = tc_input.get("primary")
    if not name:
        return SideEffectResult.failed("Error: `name` is required.", reason="missing_name")
    if not description:
        return SideEffectResult.failed(
            "Error: `description` is required.", reason="missing_description"
        )

    from anton.core.artifacts.models import ARTIFACT_TYPES

    if artifact_type not in ARTIFACT_TYPES:
        return SideEffectResult.failed(
            f"Error: `type` must be one of {ARTIFACT_TYPES}. Got: {artifact_type!r}.",
            reason="invalid_type",
        )
    # The tool's schema leaves the fullstack types out where nothing starts an
    # app backend (`live_app_slots.fullstack_offered`), but not every model
    # keeps to a schema's enum.
    if artifact_type.startswith("fullstack-") and not getattr(session, "_fullstack_offered", True):
        return SideEffectResult.failed(
            "Error: this deployment starts no app backends, so there is no fullstack type: "
            "register an html-app instead.",
            reason="invalid_type",
        )

    display, display_error = _artifact_display(tc_input, artifact_type)
    if display_error:
        return SideEffectResult.failed(display_error, reason="invalid_display")

    artifact = store.create(  # type: ignore[arg-type]
        name=name,
        description=description,
        type=artifact_type,
        primary=primary if isinstance(primary, str) else None,
        display=display,
    )
    folder = store.folder_for(artifact.slug)
    _track_artifact(session, store, artifact.slug, summary=f"Created artifact: {name}")
    return SideEffectResult(
        success=True,
        message=(
            f"Created artifact `{artifact.slug}` ({artifact.type}). "
            f"Write output files under: {folder}"
            + (f" (primary: {artifact.primary})" if artifact.primary else "")
            + (f" Shown in the chat reply as {'a widget' if artifact.display == 'widget' else 'inline'}"
               + _page_skills(session)
               if artifact.display else "")
        ),
        resource_id=artifact.slug,
        idempotency_key=artifact.slug,
        committed_at=now_iso(),
        details={
            "slug": artifact.slug,
            "path": str(folder),
            "name": artifact.name,
            "type": artifact.type,
            "primary": artifact.primary,
            "display": artifact.display,
        },
    ).to_outcome()


def _page_skills(session: "ChatSession") -> str:
    """Ends the result of registering a page shown in the reply: the skills to follow, of those it can recall."""
    from anton.core.llm.prompt_builder import DASHBOARD_SKILL, INLINE_PAGES_SKILL

    available = getattr(session, "_skill_available", None)
    calls = [
        f"`recall_skill(\"{label}\")`" for label in (INLINE_PAGES_SKILL, DASHBOARD_SKILL)
        if not callable(available) or available(label)
    ]
    return f": follow {' and '.join(calls)}." if calls else "."


def _artifact_display(
    tc_input: dict, artifact_type: str, *, accepts_card: bool = False
) -> tuple[str | None, str | None]:
    """`display` from a create/update call as (value, error).

    Absent, None or "" is the usual card (None), and so is "card" when
    `accepts_card` (update, whose schema offers it). "inline" and "widget"
    are the other values, and only an html-app can be shown live inside the
    chat reply.
    """
    from anton.core.artifacts.models import ARTIFACT_DISPLAYS

    raw = tc_input.get("display")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, None
    value = raw.strip().lower() if isinstance(raw, str) else raw
    if accepts_card and value == "card":
        return None, None
    if value not in ARTIFACT_DISPLAYS:
        usual = '"card"' if accepts_card else "omitted"
        return None, (
            f"Error: `display` must be one of {ARTIFACT_DISPLAYS}, or {usual} for the usual card. "
            f"Got: {raw!r}."
        )
    if artifact_type != "html-app":
        return None, (
            f"Error: only an html-app can be shown inline or as a widget; this artifact is a {artifact_type}. "
            "Omit `display`."
        )
    return value, None


async def handle_update_artifact_metadata(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Update mutable metadata fields on an existing artifact.

    Only fields present in the input are modified. Supports:
    - `name`: display name (the slug and folder stay); refused for a doc
    - `primary`: entry-point file path (empty string to clear; not an enum)
    - `port`: backend port number (fullstack apps only)
    - `datasources`: list of vault-connection slugs the backend reads from.
      `engine`, `name`, and `env_prefix` are derived from the vault.
    - `display`: "inline" or "widget" to show an html-app live in the chat
      reply, "card" to go back to the usual card.
    """
    store = resolve_artifact_store(session)
    if store is None:
        return SideEffectResult.failed(
            "Artifact store unavailable (no workspace bound to this session).",
            reason="store_unavailable",
        )

    slug = (tc_input.get("slug") or "").strip()
    if not slug:
        return SideEffectResult.failed("Error: `slug` is required.", reason="missing_slug")

    # The stored slug, not the argument: the store resolves `<slug>/` and
    # `./<slug>` to the same folder.
    try:
        theirs = store.read_metadata(slug)
    except (OSError, ValueError):
        theirs = None
    refusal = read_only_refusal(store, theirs, tool="update_artifact")
    if refusal is not None:
        return SideEffectResult.failed(refusal.content, reason=refusal.reason)

    kwargs: dict = {}
    if "primary" in tc_input:
        kwargs["primary"] = tc_input["primary"]
    from anton.core.artifacts.backend_launcher import app_backends_reachable

    if tc_input.get("port") is not None and not app_backends_reachable(session):
        return SideEffectResult.failed(
            "Error: `port` cannot be set in this deployment: the user opens apps through their published preview.",
            reason="port_not_allowed",
        )
    if "port" in tc_input:
        try:
            kwargs["port"] = int(tc_input["port"]) if tc_input["port"] is not None else None
        except (TypeError, ValueError):
            return SideEffectResult.failed("Error: `port` must be a number.", reason="invalid_port")

    if "datasources" in tc_input:
        from anton.core.artifacts.models import DatasourceRef
        from anton.core.datasources.data_vault import LocalDataVault

        raw_list = tc_input.get("datasources") or []
        if not isinstance(raw_list, list):
            return SideEffectResult.failed(
                "Error: `datasources` must be a list of slug strings.",
                reason="invalid_datasources",
            )

        vault = session._data_vault or LocalDataVault()
        known = {f"{c['engine']}-{c['name']}": (c["engine"], c["name"])
                 for c in vault.list_connections()}

        refs: list[DatasourceRef] = []
        unknown: list[str] = []
        for item in raw_list:
            if not isinstance(item, str):
                return SideEffectResult.failed(
                    "Error: each entry in `datasources` must be a slug string.",
                    reason="invalid_datasources",
                )
            ref_slug = item.strip()
            if not ref_slug:
                continue
            if ref_slug not in known:
                unknown.append(ref_slug)
                continue
            engine, name = known[ref_slug]
            refs.append(DatasourceRef(engine=engine, name=name))
        if unknown:
            return SideEffectResult.failed(
                f"Error: unknown datasource slug(s): {', '.join(unknown)}. "
                f"Each slug must match an existing vault connection "
                f"(format: `<engine>-<name>`).",
                reason="unknown_datasource",
            )
        kwargs["datasources"] = refs

    if "display" in tc_input:
        current = store.read_metadata(slug)
        if current is None:
            return SideEffectResult.failed(
                f"Error: no artifact found for slug `{slug}`.", reason="artifact_not_found"
            )
        # Gemini rejects an empty enum value, so update offers "card" (ENG-4916).
        display, display_error = _artifact_display(tc_input, current.type, accepts_card=True)
        if display_error:
            return SideEffectResult.failed(display_error, reason="invalid_display")
        kwargs["display"] = display

    if tc_input.get("name") is not None:
        current = store.read_metadata(slug)
        if current is not None and (
            (current.primary or "").endswith(_COWORK_DOC_SUFFIX)
            or (store.folder_for(slug) / _COWORK_DOC_FILENAME).is_file()
        ):
            return SideEffectResult.failed(
                "This is a doc: rename it with edit_doc op rename_doc (recall the doc-tools skill first).",
                reason="doc_rename",
            )
        kwargs["name"] = tc_input["name"]
        if current is not None:
            try:
                kwargs["name"] = normalize_artifact_name(tc_input["name"])
            except ValueError as exc:
                return SideEffectResult.failed(f"Error: {exc}", reason="invalid_name")

    earlier = store.open(slug) if "datasources" in kwargs else None
    artifact = store.update(slug, **kwargs)
    if artifact is None:
        return SideEffectResult.failed(
            f"Error: no artifact found for slug `{slug}`.", reason="artifact_not_found"
        )
    datasources = [d.slug for d in artifact.datasources]
    _track_artifact(session, store, artifact.slug, summary=f"Updated artifact metadata: {artifact.name}")
    live_app_block = ""
    if earlier is not None and [d.slug for d in earlier.datasources] != datasources:
        # A running live app gets the new connections now, through its
        # card, not at some later launch.
        lines = await _relaunch_after_metadata(session, store, artifact.slug)
        live_app_block = "\n\n[live app]\n" + "\n".join(lines) if lines else ""
    return SideEffectResult(
        success=True,
        message=(
            f"Updated artifact `{artifact.slug}` "
            f"(name={artifact.name!r}, primary={artifact.primary}, port={artifact.port}, "
            f"datasources={datasources}, display={artifact.display})."
        ) + live_app_block,
        resource_id=artifact.slug,
        idempotency_key=artifact.slug,
        committed_at=now_iso(),
        details={
            "slug": artifact.slug,
            "name": artifact.name,
            "primary": artifact.primary,
            "port": artifact.port,
            "datasources": datasources,
            "display": artifact.display,
        },
    ).to_outcome()


async def handle_launch_backend(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Launch the artifact's backend script as a standalone subprocess.

    Thin wrapper over `launch_artifact_backend`: validates tool-call shape,
    resolves the artifact folder via the session's ArtifactStore, hands
    the session's scratchpad pool + tracked-backends dict to the helper,
    then persists the discovered port into metadata.json.

    The actual subprocess lifecycle (free-port discovery, dependency
    install, health probe, idempotent reap) lives in
    `anton.core.artifacts.backend_launcher.launch_artifact_backend` so
    other entry points (e.g. cowork's auto-relaunch) can reuse it.
    """
    from anton.core.artifacts.backend_launcher import launch_artifact_backend

    store = resolve_artifact_store(session)
    if store is None:
        return SideEffectResult.failed(
            "Artifact store unavailable (no workspace bound to this session).",
            reason="store_unavailable",
        )

    slug = (tc_input.get("slug") or "").strip()
    if not slug:
        return SideEffectResult.failed("Error: `slug` is required.", reason="missing_slug")
    artifact = store.open(slug)
    if artifact is None:
        return SideEffectResult.failed(
            f"Error: no artifact found for slug `{slug}`.", reason="artifact_not_found"
        )
    rel_path = (tc_input.get("path") or "backend.py").strip()
    extra_args = tc_input.get("extra_args") or []
    health_path = tc_input.get("health_path") or "/"
    try:
        health_timeout = float(tc_input.get("health_timeout", 10))
    except (TypeError, ValueError):
        return SideEffectResult.failed(
            "Error: `health_timeout` must be a number.", reason="invalid_health_timeout"
        )

    from anton.core.artifacts.live_app_slots import live_apps_enabled

    if live_apps_enabled() and cell_sandbox_of(getattr(session, "_scratchpads", None)) is not None:
        return await _launch_in_slot(
            session, store, artifact, rel_path=rel_path, extra_args=extra_args, health_path=health_path,
            health_timeout_given="health_timeout" in tc_input,
        )

    # The slot path above writes nothing into the artifact folder; this one records the port.
    refusal = read_only_refusal(store, artifact, tool="launch_backend")
    if refusal is not None:
        return SideEffectResult.failed(refusal.content, reason=refusal.reason)

    tracked = getattr(session, "_tracked_backends", None)
    if tracked is None:
        tracked = {}
        session._tracked_backends = tracked

    # A subprocess, so its credentials go in its own env — and only for the
    # datasources the artifact declared. Shared with the generator's own launch
    # (generate_artifact/orchestrator.py), which never reaches this handler.
    from anton.core.artifacts.backend_launcher import backend_owner_of, build_datasource_env

    # A pool with a sandbox policy starts no backend (`launch_artifact_backend`), so there is nothing to ask about.
    cause = None if cell_sandbox_of(getattr(session, "_scratchpads", None)) is not None else await hold_backend_launch(
        session, app=artifact.name or slug, file=store.folder_for(slug) / rel_path, folder=store.folder_for(slug),
        connections=[ref.slug for ref in artifact.datasources], extra_args=extra_args,
    )
    if cause is not None:
        return SideEffectResult.failed(
            f"Not started: this app needs the user's approval to start, and {refusal_why(cause)}. Tell the user so. "
            "Don't start it another way.",
            reason="live_app_not_approved",
        )
    ds_env = build_datasource_env(
        getattr(session, "_data_vault", None), artifact.datasources, slug=slug
    )

    # Only-if-unset, like the scratchpad, so a project .env cannot override
    # PATH or a key this process already has. The cloud turn's own state (its
    # bearer, its connection references) is for the scratchpad alone.
    overlay = getattr(session, "_workspace_env_overlay", None) or {}
    extra_env = {k: v for k, v in overlay.items() if k not in os.environ and not k.startswith("ANTON_CLOUD_")}

    result = await launch_artifact_backend(
        slug=slug,
        artifact_folder=store.folder_for(slug),
        scratchpad_pool=session._scratchpads,
        tracked_backends=tracked,
        backend_owner=backend_owner_of(session=session),
        path=rel_path,
        extra_args=extra_args,
        extra_env=extra_env,
        workspace_overlay={k: v for k, v in overlay.items() if not k.startswith("ANTON_CLOUD_")},
        ds_env=ds_env,
        health_path=health_path,
        health_timeout=health_timeout,
        preferred_port=artifact.port,
    )
    # The launcher rolls back on failure (kills the process, never tracks it),
    # so a string result means nothing committed.
    if isinstance(result, str):
        return SideEffectResult.failed(result, reason="launch_failed")

    store.update(slug, port=result["port"])
    url = result.get("url", "")
    return SideEffectResult(
        success=True,
        message=(
            f"Backend for `{slug}` is running at {url} "
            f"(pid {result.get('pid')}, port {result.get('port')}, "
            f"log {result.get('log_path')})."
        ),
        resource_id=slug,
        external_url=url or None,
        idempotency_key=slug,
        committed_at=now_iso(),
        details={
            "slug": slug,
            "port": result.get("port"),
            "pid": result.get("pid"),
            "log_path": result.get("log_path"),
        },
    ).to_outcome()


# The tool reason for each live-app launch failure; `root_cause` tiers each one.
_LIVE_APP_FAILURE_REASONS: "dict[LaunchFailure, str]" = {
    "no_host": "live_app_unavailable",
    "launches_disabled": "live_app_unavailable",
    "config": "live_app_unavailable",
    "no_slot": "live_app_unavailable",
    "slot_reset": "live_app_unavailable",
    "slot_unavailable": "live_app_unavailable",
    "slots_full": "live_app_slots_full",
    "slots_changed": "live_app_slots_full",
    "slot_busy": "live_app_slots_busy",
    "launch_files": "live_app_invalid_files",
    "missing_package": "live_app_missing_package",
    "app_not_ready": "launch_failed",
    "slot_refused": "launch_failed",
    "launch_not_approved": "live_app_not_approved",
    "record_failed": "live_app_unavailable",
}


# What `launch_backend` adds when the model passed `health_timeout`.
_SLOT_HEALTH_TIMEOUT_NOTE = (
    " `health_timeout` doesn't apply in an app slot: the slot waits up to 20 seconds for the app's "
    "port and gives `health_path` 5 seconds."
)


async def _launch_in_slot(
    session: "ChatSession", store, artifact, *, rel_path: str, extra_args, health_path: str,
    health_timeout_given: bool = False,
) -> ToolOutcome:
    """`launch_backend` on a sandboxed deployment with live apps on: the app
    runs in an app slot (`live_app_slots.launch_live_app`), never in this
    process, and the result carries its address, no port and no pid."""
    from anton.core.artifacts import live_app_slots

    if rel_path != "backend.py" or extra_args:
        return SideEffectResult.failed(
            "Error: a live app's slot runs the `app` in `backend.py` itself; "
            "`path` and `extra_args` can't change what it runs.",
            reason="live_app_invalid_launch",
        )
    probe_path = health_path if health_path.startswith("/") else "/" + health_path
    if not live_app_slots.probe_path_accepted(probe_path):
        # Checked before the launch: the slot probes only plain paths.
        return SideEffectResult.failed(
            "Error: `health_path` must be one URL path such as `/api/health`: no leading `//`, "
            f"no whitespace or `#`, at most {live_app_slots.MAX_PROBE_PATH_LENGTH} characters.",
            reason="live_app_invalid_launch",
        )
    note = _SLOT_HEALTH_TIMEOUT_NOTE if health_timeout_given else ""
    try:
        result = await live_app_slots.launch_live_app(
            session, slug=artifact.slug, folder=store.folder_for(artifact.slug), datasources=artifact.datasources,
            probe_paths=[probe_path],
        )
    except live_app_slots.LiveAppLaunchError as exc:
        if exc.cause == "launch_not_approved":
            # The person's decision, not a tool failure, as for a held cell:
            # it must not feed the error streak's nudge.
            return ToolOutcome(content=str(exc), ok=True, reason="live_app_not_approved")
        return SideEffectResult.failed(str(exc) + note, reason=_LIVE_APP_FAILURE_REASONS[exc.cause])
    # As the in-process launcher reads readiness: any HTTP answer counts, no
    # answer doesn't. The app still runs either way, so the text says where.
    health = result.probe[0]
    if result.probe_error or health.status == 0:
        why = (
            f"its health check couldn't run: {result.probe_error}" if result.probe_error
            else f"it didn't answer GET {health.path}"
        )
        return SideEffectResult.failed(
            f"Error: the app runs in slot {result.slot} at `{result.address}`, but {why}. "
            f"Fix it and launch it again.{note}\nLog tail:\n{result.log_tail}",
            reason="launch_failed",
        )
    message = result.message() + note
    if health.status >= 500:
        message += f" Its health check, GET {health.path}, answered {health.status}: read backend.log."
    return SideEffectResult(
        success=True,
        message=message,
        resource_id=artifact.slug,
        external_url=result.address,
        idempotency_key=artifact.slug,
        committed_at=now_iso(),
        details={
            "slug": artifact.slug,
            "slot": result.slot,
            "address": result.address,
            "missing": [m.model_dump() for m in result.missing],
        },
    ).to_outcome()


def _generation_failed(reason: str) -> str:
    """Wrap an FSM failure so the outer agent reports it instead of DIY-ing.

    Without this instruction the agent treats a pipeline failure as a cue to
    build the artifact by hand (write_file/scratchpad fallback), silently
    bypassing the whole verified pipeline. Input-validation errors are NOT
    wrapped — those the agent should fix by correcting its call.
    """
    return (
        "Error: artifact generation failed.\n\n"
        f"{reason}\n\n"
        "IMPORTANT: do NOT build or repair the artifact yourself — no "
        "write_file / scratchpad fallback — and do not re-call "
        "generate_artifact with the same input. Report this failure to the "
        "user: state in plain language that artifact generation failed, quote "
        "the reason above, and ask how they want to proceed."
    )


# Ends a generate_artifact result after anton put the page back as it was
# when the run started.
_PAGE_PUT_BACK = "The page is back as it was before this run."
# Joins the instruction of a dict result whose page anton put back.
_RESTORED_INSTRUCTION = (
    "The page this run wrote was put back as it was before this run (`restored`): describe the page on disk as "
    "unchanged."
)
# The fields of a dict result that describe the build anton put back.
_REPLACED_BUILD_FIELDS = (
    "changes_from_previous", "screenshot", "screenshot_page", "verified_in_browser", "browser_checked",
    "browser_unchecked",
)
# Joins the instruction of a result that carries `changes_from_previous`.
# `browser_check_failed`'s instruction when the page has no repair cells left.
_BUILD_FAILED_NO_REPAIRS_LEFT = (
    "The page passed the pipeline's static checks, but a browser loaded `<path>/<page>` and found the "
    "problems `findings` lists, and this page has no repair cells left this turn: do not edit it, and do "
    "not call generate_artifact for it again this turn. Tell the user it failed its browser check and may "
    "not display correctly in the preview, and do not call it or any view in it browser-verified, tested "
    "or working."
)
# `browser_check_failed`'s instruction when the page has no repair cells left
# and anton put back the page as the turn found it (`TurnPages.restore`).
_BUILD_RESTORED_NO_REPAIRS_LEFT = (
    "This build failed its browser check, and this page has no repair cells left this turn, so anton put back "
    "`<path>/<page>` as it was before this turn: do not edit it, and do not call generate_artifact for it again "
    "this turn. Tell the user the edit could not be made safely and the page is as it was, and do not call the "
    "edit or any view it changed browser-verified, tested or working."
)
# generate_artifact's answer for an artifact with a page out of repair cells
# (`ChatSession._out_of_repairs`).
_OUT_OF_REPAIRS_REFUSED = (
    "Error: generate_artifact does not rebuild `{slug}` again this turn, since a page in it has no repair cells "
    "left ({pages}). Do not edit it again this turn: tell the user what its last browser check found."
)
# Joins the instruction of a `browser_check_failed` result that carries
# `warnings`: the steps the page builder skipped.
_SKIPPED_STEPS_INSTRUCTION = (
    "`warnings` names the steps the page builder skipped: tell the user in one sentence which ones."
)
_CHANGES_INSTRUCTION = (
    "`changes_from_previous` names the views this build broke (`broke`), left without a graphic (`blank`), "
    "removed (`removed`) or left fewer than half their marks (`shrank`), against the page as it was before this "
    "turn. Name each one to the user, unless the user asked for that change."
)


class _PageBack(NamedTuple):
    """A page `handle_generate_artifact` put back as it was when the run
    started: how that page last fared (None when no check this turn did),
    whether it is also the page as the turn found it, and the views a failed
    check of it measured then."""

    status: "RenderStatus | None"
    as_found: bool
    failed_views: "tuple[CheckedView, ...] | None" = None


def _record_put_back(session: "ChatSession", key: PageKey, back: _PageBack) -> None:
    """Record a page `handle_generate_artifact` put back, over the run's own
    record of it. As the turn found it: with its status, or with no record
    when no check this turn vouched for it (`record_page_checks(restored=)`).
    As an earlier edit this turn left it: with that edit's last status and
    `_failed_views`, which the run's own checks may have dropped, or without
    a status the run's record is dropped."""
    if back.as_found:
        record_page_checks(
            session, checks={} if back.status in (None, "unverified") else {key: back.status},
            restored=frozenset({key}),
        )
    elif back.status is not None:
        record_page_checks(
            session, checks={key: back.status},
            failed_views={key: back.failed_views} if back.failed_views is not None else None,
        )
    else:
        record_page_checks(session, checks={}, restored=frozenset({key}))


def _with_put_back(text: str, restored: _PageBack | None) -> str:
    """TEXT, ending with `_PAGE_PUT_BACK` when anton put the page back."""
    return f"{text}\n\n{_PAGE_PUT_BACK}" if restored is not None else text


def _rolls_back(result) -> bool:
    """Whether a generate_artifact run's outcome leaves the page to put back
    as it was when the run started: a failure (str) or a budget stop, not a
    built page (`generated`), a page left for the agent to repair
    (`BrowserCheckFailed`) or an outcome that wrote nothing (`cancelled`,
    `needs_confirmation`, `question_unanswered`)."""
    from anton.core.tools.generate_artifact.state import BrowserCheckFailed

    if isinstance(result, BrowserCheckFailed):
        return False
    if isinstance(result, dict):
        return result.get("status", "generated") not in (
            "generated", "cancelled", "needs_confirmation", "question_unanswered")
    return True


def _data_unavailable(reason: str) -> str:
    """Report a run that stopped for missing data, with the step that fixes it.

    Apart from `_generation_failed` on purpose: nothing was built and nothing
    is broken, so the agent is told what to ask the user for instead of how
    to proceed — an open question is what sent it to build the page by hand.
    """
    return (
        "Error: the data this artifact needs is not available.\n\n"
        f"{reason}\n\n"
        "IMPORTANT: do NOT build the artifact yourself — no write_file / "
        "scratchpad fallback. Tell the user which data is missing and where "
        "it was looked for, and ask them to connect the source or provide "
        "the data. Once they do, call generate_artifact again: the reason's "
        "last line says whether data passed in `known_data` can stand in for it."
    )


def _data_skipped_read_only(*, reason: str) -> str:
    """Report a run whose data step stopped after the page builder skipped
    steps that would have needed the user's approval, naming each one.

    Apart from `_data_unavailable` on purpose: the data may well be there.
    The builder only reads, so it didn't run those steps, and they may be
    why the data isn't there. The reason's last line says whether data
    passed in `known_data` can stand in for the reads
    (`orchestrator._known_data_line`); otherwise the agent tells the user
    what the builder couldn't get, and may ask for the source.
    """
    return (
        "Error: the page builder couldn't get the data this artifact needs. It only reads data, so it skipped "
        "the steps below, which would have needed the user's approval, and they may be why the data isn't "
        "there.\n\n"
        f"{reason}\n\n"
        "IMPORTANT: do NOT build the artifact yourself (no write_file / scratchpad fallback), and don't run "
        "these steps yourself unless the user asked for them. The reason's last line says whether data passed "
        "in `known_data` can stand in for these reads. Where it can't, or the data isn't in this chat, tell the "
        "user which data the page builder couldn't get, and why, and ask them to connect the source or provide "
        "the data."
    )


async def _drain_progress(queue):
    """Yield ToolProgress markers, staying silent while a question is open.

    The pipeline asks the user from inside the task this handler is draining,
    so a marker emitted mid-question lands on top of a live prompt — and the
    CLI's Live context does not survive that.

    Lines produced during that window are not dropped silently: the last one
    is emitted once the answer arrives, so the user still learns where the
    pipeline got to. They are not replayed in full, because by then they
    describe steps that already finished.
    """
    from anton.core.tools.generate_artifact.progress import (
        MESSAGE_PREFIX,
        PEEK_PREFIX,
        QUESTION_CLOSED,
        QUESTION_OPEN,
    )
    from anton.core.tools.progress import ToolProgress

    depth = 0
    pending: str | None = None
    while True:
        line = await queue.get()
        if line is None:
            return
        if line.startswith(PEEK_PREFIX):
            # The live tail of a streaming LLM call. Not a step line: it is
            # replaced, never kept, and while a question is open it is
            # dropped rather than held — by the time the answer arrives it
            # describes text that has long since moved on.
            if not depth:
                yield ToolProgress(line[len(PEEK_PREFIX):], kind="peek")
            continue
        if line.startswith(MESSAGE_PREFIX):
            yield ToolProgress(line[len(MESSAGE_PREFIX):], kind="message")
            continue
        if line == QUESTION_OPEN:
            # A counter, not a flag: `show_and_confirm` wraps a call that
            # wraps itself, so the sentinels arrive nested. A flag would let
            # the inner CLOSED unmute the channel while the outer question is
            # still on screen — exactly the bug this prevents.
            depth += 1
            continue
        if line == QUESTION_CLOSED:
            depth = max(0, depth - 1)
            if depth == 0 and pending is not None:
                yield ToolProgress(pending)
                pending = None
            continue
        if depth:
            pending = line
            continue
        yield ToolProgress(line)


async def _generate_with_progress_close(coro, queue) -> "dict | str | BrowserCheckFailed":
    """Await `coro`, then close the progress channel exactly once.

    The sentinel goes in a `finally` so the handler's drain loop terminates
    on a crash or a cancellation too — otherwise it would sit awaiting a
    queue nobody will ever write to again, turning any generator exception
    into a hung turn instead of a reported failure.
    """
    try:
        return await coro
    finally:
        queue.put_nowait(None)


# Where the entry point is: a running backend's URL, or the primary file.
_URL_REPORTING = (
    "When the result carries `url`, the backend is running there and that URL "
    "is the app's entry point: give the user the URL, not the path of "
    "`static/index.html` — opened from disk the page cannot reach its "
    "`/api/*`. Without `url` (html-app), the entry point is "
    "`<path>/<primary>`. "
)
# The same, where the user cannot open a backend this session starts.
_PUBLISHED_APP_REPORTING = (
    "A full-stack app cannot be opened at any address from this turn: it appears in the artifact card's "
    "preview a few minutes after the turn ends, once it is published. Tell the user that, and give no URL "
    "or file path. "
)

# What every `generated` instruction says after its opening, verified in a
# browser or not.
_GENERATED_REPORTING = _URL_REPORTING + (
    "`checks_skipped` lists verifier checks that "
    "could not run (for example, a check that ran out of time) "
    "and `warnings` what the verifier flagged without failing the step: "
    "when either is non-empty, tell the user in one sentence what was "
    "not checked or flagged — never present a skipped check as passed."
    " When the result carries `brief_shown: true`, the user has already "
    "seen the brief: do not repeat it. When it carries `brief_summary`, "
    "the user has not seen it: sum up its assumptions in a sentence or two."
)

_STATUS_INSTRUCTIONS = {
    "generated": (
        "Every file listed was statically verified by the generation "
        "pipeline, and a browser loaded the page without finding a problem "
        "in the views `browser_checked` names: the page as it opens, and the "
        "view behind each tab or toggle it names. "
        "Do NOT re-read, re-parse or re-verify them, and do not "
        "open them looking for problems — report the result to the user and "
        "act only on problems the user actually reports. Say "
        "\"browser-verified\", \"tested\" or \"works\" only of the views "
        "`browser_checked` names; a view it does not name was not checked. "
        "`browser_unchecked` lists the tabs and toggles the check found but "
        "did not press: when it is non-empty, tell the user in one sentence "
        "that the views behind them were not checked, and never call those "
        "views verified, tested or working. "
        + _GENERATED_REPORTING
    ),
    # `generated` when no browser check passed: `verified_in_browser` false.
    "generated_unverified": (
        "The files listed passed the pipeline's static checks, but no browser "
        "verified the page: `checks_skipped` says why. When it also lists what "
        "the check found (a blank view, an overflow, an exception), fix those "
        "once; if a later check still cannot vouch for the page, report it as "
        "unverified instead of editing it again. Reading the files again "
        "cannot verify how they render, so do not open them looking for other "
        "problems; report the result to the user and otherwise act only on "
        "problems the user actually reports. Your reply MUST say, in those "
        "words, that the page is unverified in a browser and may not display "
        "correctly in the preview; never say it works, was tested or renders "
        "correctly. "
        + _GENERATED_REPORTING
    ),
    # `generated` unverified on a deployment with no browser check at all.
    "generated_unchecked": (
        "The files listed passed the pipeline's static checks. This deployment "
        "has no browser check, so no browser loaded the page, and that says "
        "nothing about the page. Do not tell the user the page is unverified or "
        "may not display correctly, and never say it works, was tested or "
        "renders correctly. Reading the files again cannot show how they render, "
        "so do not open them looking for problems; report the result to the "
        "user and otherwise act only on problems the user actually reports. "
        + _GENERATED_REPORTING
    ),
    # `generated` for a live app: it opens only at its own address, so no
    # browser checked it and the preview never shows it.
    "generated_live_app": (
        "The files listed passed the pipeline's static checks, and the app answered its API "
        "probe in its app slot, but no browser loaded the page: a live app opens only at its own "
        "address, in its owner's browser, never in the preview. Your reply MUST give the address "
        "from `live_app` and say the page was not checked in a browser; never say it works, was "
        "tested or renders correctly. "
        + _GENERATED_REPORTING
    ),
    # The files are done, but the live app didn't launch: `cause` and `detail` say why.
    "not_launched": (
        "The files listed passed the pipeline's checks, but the live app was not launched: "
        "`detail` says why. Tell the user that in a sentence. When the user declined the launch "
        "card, nothing new runs: launch it only when they ask, with `launch_backend`, which shows "
        "the card again. Otherwise relay what `detail` asks (wait for a free slot, or ask the "
        "operator), and once that is settled launch it with `launch_backend`. Do NOT call "
        "generate_artifact again for this, and do not build the app another way."
    ),
    "cancelled": (
        "The user declined the brief. Do NOT write prd.md yourself and do "
        "NOT build the artifact by hand — report back to the user."
    ),
    "question_unanswered": (
        "The user has not answered the page builder's question, so nothing was "
        "built. Once they answer, call this tool again with this `slug` and the "
        "SAME `user_request` and `user_language`, and their answer in "
        "`agent_understanding`."
    ),
    "needs_confirmation": (
        "A brief was drafted but the user could not be asked to confirm it, "
        "or did not answer in time. "
        "Show `brief_summary` to the user. If they agree, call this tool "
        "again with the SAME `user_request` and `user_language` — the repeat "
        "call is the "
        "confirmation and the pipeline continues from where it stopped. If "
        "they ask for a change or answer an open question, call again with "
        "the same `user_request` and that in `agent_understanding`. If they "
        "decline, do not call "
        "again."
    ),
    # The last build passed the static checks and failed its browser check:
    # the agent repairs the page that build wrote, in its own cells.
    "browser_check_failed": (
        "The page passed the pipeline's static checks, but a browser loaded "
        "`<path>/<page>` and found the problems `findings` lists, in the views "
        "`views_measured` names. That page is on disk: repair it yourself now, "
        "instead of asking the user how to proceed. Read it with "
        "`read_text_file`, then change it in a scratchpad cell to fix the code "
        "each finding names. When a view failed with \"no script defined this "
        "view\", its own script did not parse, or it registered the view under "
        "another title: fix that view's script. When views failed with \"two "
        "scripts defined this view\", two views share that title: give one a "
        "title of its own, in its `defineView` and its `runView` call. "
        "Keep every view, its tab and its `runView` call, keep each view's "
        "code in a `<script>` of its own, and keep the `runView` helper with "
        "its `console.error`: a repair fixes a view's code, it never removes "
        "the view or its error report to quiet a finding, and never merges "
        "views' scripts. The browser check runs after each cell that "
        "changes the page, and this page gets `repair_cells` repair cells this "
        "turn; when a cell's result says none are left, stop editing the page. "
        "Do NOT call generate_artifact again for this page: it would rebuild "
        "the page from the spec instead of repairing it. This repair needs no "
        "`recall_skill`. Once a cell's check passes, say \"browser-verified\", "
        "\"tested\" or \"works\" only of the views that check names. If the "
        "page still fails, tell the user it failed its browser check, and do "
        "not call it or any view in it browser-verified, tested or working."
    ),
    # `browser_check_failed` when the session offers `edit_artifact` (ENG-4207):
    # the repair goes through the editor, which checks and repairs in one call.
    "browser_check_failed_editor": (
        "The page passed the pipeline's static checks, but a browser loaded "
        "`<path>/<page>` and found the problems `findings` lists, in the views "
        "`views_measured` names. That page is on disk: repair it yourself now, "
        "instead of asking the user how to proceed, by calling "
        "`edit_artifact(slug, task)` with a task that names each finding and "
        "says to fix the code it names and keep every view, its tab and its "
        "`runView` call. Do not read the page with `read_text_file` or patch it "
        "in a scratchpad cell first: edit_artifact reads it, edits it, loads it "
        "in a browser and repairs it in one call, and this page gets "
        "`repair_cells` repair calls this turn. Do NOT call generate_artifact "
        "again for this page: it would rebuild the page from the spec instead of "
        "repairing it. Once edit_artifact's check passes, say "
        "\"browser-verified\" only of what that check names. If the page still "
        "fails, tell the user it failed its browser check, and do not call it or "
        "any view in it browser-verified, tested or working."
    ),
    "stopped_over_budget": (
        "This turn reached its token budget and the pipeline stopped "
        "cleanly; what it had finished is on disk. Tell the user how far it "
        "got and ask whether to continue. When the result carries "
        "`brief_shown: true`, the user already saw the brief and was not "
        "asked to confirm it: do not show it again. Otherwise, when it "
        "carries a non-empty `brief_summary`, show it to the user as part of "
        "that question: the pipeline stopped before they could confirm it, "
        "and the repeat call is taken as their agreement to that brief. If "
        "they agree, call this tool again with the SAME `user_request` and "
        "`user_language` — it "
        "resumes rather than restarting. A requested change goes in "
        "`agent_understanding`, with `user_request` left as it was."
    ),
}


def _recalled_preferences(session: "ChatSession") -> str:
    """The rules and identity this conversation recalled from memory, for the
    page build to read beside the agent's own `user_preferences`. A session
    double without `recalled_preferences` recalls nothing."""
    recall = getattr(session, "recalled_preferences", None)
    return recall().strip() if callable(recall) else ""


def _published_apps_variant(text: str) -> str:
    if _URL_REPORTING not in text:
        raise ValueError("a generated instruction lost the entry-point sentence the published variant replaces")
    return text.replace(_URL_REPORTING, _PUBLISHED_APP_REPORTING)


_STATUS_INSTRUCTIONS_PUBLISHED_APPS = {
    key: _published_apps_variant(_STATUS_INSTRUCTIONS[key])
    for key in ("generated", "generated_unverified", "generated_unchecked")
}


def _published_app_facts(store, slug: str) -> tuple[bool, bool]:
    """(is full-stack, declares connections), read from the metadata as the
    run left it: gathering may have changed the type."""
    try:
        artifact = store.open(slug)
    except Exception:  # noqa: BLE001 - a metadata read must not fail the result
        return False, False
    if artifact is None:
        return False, False
    fullstack = str(getattr(artifact, "type", "")) in ("fullstack-stateless-app", "fullstack-stateful-app")
    return fullstack, fullstack and bool(getattr(artifact, "datasources", None))


async def handle_generate_artifact(session: "ChatSession", tc_input: dict):
    """Build an already-registered artifact end to end.

    The handler validates input and reads the artifact's `type` (rejecting
    types outside {html-app, fullstack-stateless-app, fullstack-stateful-app}),
    then hands off to `generate_artifact.generate`, which runs all five
    phases — gather, brief, PRD, spec, code — and writes into the artifact
    folder. Pipeline failures come back wrapped by `_generation_failed` so
    the agent surfaces them instead of hand-building the artifact, except a
    page whose last build failed only its browser check: that one comes
    back for the agent to repair (`_browser_check_failed_outcome`).

    On an artifact whose main page the turn found on disk, each build is
    compared with that page (`GenState.previous_page`). A failure, a budget
    stop, a crash, and a run the turn abandoned (once its task is done) put
    the main page back as it was when the run started (`_rolls_back`): as
    the turn found it when the run was the first to change it
    (`TurnPages.restore_if_changed`), else as an earlier edit this turn left
    it (`TurnPages.write_back`). A run that never wrote (cancelled, needs
    confirmation) puts nothing back, and a page missing when the run started
    is never deleted.

    An async generator rather than a plain coroutine: a full run
    takes minutes, and a tool that emits nothing for minutes reads as a hang.
    Step starts arrive on an `asyncio.Queue` and are yielded as `ToolProgress`
    markers; `ToolRegistry.dispatch_tool_stream` forwards those and takes the
    LAST non-marker item as the tool result. The queue exists because the FSM
    cannot yield from here: progress originates several frames down,
    including inside the `asyncio.gather` that runs backend and frontend
    generation at once.
    """
    import asyncio
    import json
    import threading

    from anton.core.artifacts.models import GENERATOR_ARTIFACT_TYPES
    from anton.core.tools.registry import ToolOutcome

    store = resolve_artifact_store(session)
    if store is None:
        yield "Artifact store unavailable (no workspace bound to this session)."
        return

    slug = (tc_input.get("slug") or "").strip()
    if not slug:
        # A new page can enter the same generator without a separate model
        # round trip solely to register its folder. Existing-slug edits keep
        # their normal path. Validate before creating any persistent resource.
        name = (tc_input.get("name") or "").strip()
        fields = ("user_request", "agent_understanding", "user_language")
        missing = next((key for key in fields if not isinstance(tc_input.get(key), str)
                        or not tc_input[key].strip()), None)
        if name and missing:
            yield f"Error: `{missing}` is required."
            return
        if name:
            from anton.core.tools.generate_artifact.state import MAX_USER_LANGUAGE_CHARS

            if len(" ".join(tc_input["user_language"].split())) > MAX_USER_LANGUAGE_CHARS:
                yield "Error: `user_language` must be only the language's English name."
                return
            artifact = store.create(name=name, description=tc_input["agent_understanding"].strip(),
                                    type="html-app", primary="index.html")
            slug = artifact.slug
            _track_artifact(session, store, slug, summary=f"Created artifact: {name}")
    if not slug:
        yield "Error: `slug` (an existing artifact) or `name` (a new one) is required."
        return
    artifact = store.open(slug)
    if artifact is None:
        yield f"Error: no artifact found for slug `{slug}`."
        return
    # `artifact.slug`, not the argument: the store resolves `<slug>/` to the same folder.
    refusal = read_only_refusal(store, artifact, tool="generate_artifact")
    if refusal is not None:
        yield refusal
        return
    spent = getattr(session, "_out_of_repairs", None)
    out_of_repairs = sorted(key.page for key in spent if key.slug == slug) if isinstance(spent, set) else []
    if out_of_repairs:
        yield _OUT_OF_REPAIRS_REFUSED.format(
            slug=slug, pages=", ".join(f"`{slug}/{page}`" for page in out_of_repairs)
        )
        return

    if artifact.type not in GENERATOR_ARTIFACT_TYPES:
        yield (
            "Error: generate_artifact only supports html-app / "
            "fullstack-stateless-app / fullstack-stateful-app. "
            f"Got: {artifact.type}."
        )
        return

    user_request = (tc_input.get("user_request") or "").strip()
    if not user_request:
        yield "Error: `user_request` is required."
        return
    agent_understanding = (tc_input.get("agent_understanding") or "").strip()
    if not agent_understanding:
        yield "Error: `agent_understanding` is required."
        return
    # Collapsed to one line: the value is quoted into every step header.
    from anton.core.tools.generate_artifact.state import MAX_USER_LANGUAGE_CHARS

    raw_language = tc_input.get("user_language")
    user_language = " ".join(raw_language.split()) if isinstance(raw_language, str) else ""
    if not user_language:
        yield (
            "Error: `user_language` is required: the English name of the "
            "language the user writes to you in, e.g. \"English\"."
        )
        return
    if len(user_language) > MAX_USER_LANGUAGE_CHARS:
        yield (
            "Error: `user_language` must be only the language's English name, "
            f"at most {MAX_USER_LANGUAGE_CHARS} characters, e.g. \"Brazilian "
            f"Portuguese\"; got {len(user_language)} characters."
        )
        return

    raw_attachments = tc_input.get("attachments") or []
    if isinstance(raw_attachments, str):  # a single path, not wrapped in a list
        raw_attachments = [raw_attachments]
    attachments = [str(p).strip() for p in raw_attachments if str(p or "").strip()] \
        if isinstance(raw_attachments, list) else []

    style_ref = None
    raw_style = tc_input.get("style_reference")
    if isinstance(raw_style, str) and raw_style.strip():
        from anton.core.artifacts.style_reference import lookup as lookup_style

        style_ref = lookup_style(session, raw_style)
        if style_ref is None:
            yield (
                f"Error: no style reference `{raw_style.strip()[:80]}` in this conversation. Call "
                "`capture_site_style` with the site's address again, then pass the id it returns."
            )
            return

    from anton.core.artifacts.styles.catalog import requested_style

    catalog_style, style_error = requested_style(tc_input)
    if style_error:
        yield style_error
        return

    folder = store.folder_for(slug)
    from anton.core.llm.client import model_route
    from anton.core.tools.generate_artifact import generate
    from anton.core.tools.generate_artifact.state import artifact_model_route

    from anton.core.artifacts.page_copies import turn_pages_of

    await capture_turn_pages(session, store)
    turn_pages = turn_pages_of(session)
    previous_page = turn_pages.main_previous(slug) if turn_pages is not None else None
    # The page as this run found it, which a run that ends without a page
    # leaves behind; it is the turn's copy only when no earlier edit this turn
    # changed the page, and going back to the copy would undo such an edit.
    # Kept only when it is not the copy (`as_found`): the copy stands in for it.
    run_start: bytes | None = None
    existed_at_start = False
    as_found = False
    status_at_start: "RenderStatus | None" = None
    views_at_start: "tuple[CheckedView, ...] | None" = None
    if previous_page is not None:
        run_start = await asyncio.to_thread(turn_pages.read_current, previous_page[0], store)
        existed_at_start = run_start is not None
        as_found = existed_at_start and run_start == turn_pages.copy_bytes(previous_page[0])
        if as_found:
            run_start = None
        checks = getattr(session, "_page_checks", None)
        status_at_start = checks.get(previous_page[0]) if isinstance(checks, dict) else None
        measured = getattr(session, "_failed_views", None)
        views_at_start = measured.get(previous_page[0]) if isinstance(measured, dict) else None
    # Shared with the run: `_embed_attachments` writes the page under the
    # lock unless `abandoned` is set, which `_put_back` sets first.
    page_lock = threading.Lock()
    abandoned = threading.Event()

    def _put_back() -> _PageBack | None:
        """Put the page back as it was when the run started, unless it
        already is: how that page fared, or None when nothing was written.
        Never raises: it also runs from a done-callback, where an exception
        would reach only the event loop's log."""
        if not existed_at_start:
            return None
        key = previous_page[0]
        try:
            with page_lock:
                abandoned.set()
                if as_found:
                    status = turn_pages.status_before(key, None)
                    return _PageBack(status, True) if turn_pages.restore_if_changed(key, store) else None
                if not turn_pages.write_back(key, store, run_start):
                    return None
                return _PageBack(status_at_start, False, views_at_start)
        except Exception:
            _log.warning("could not put %s back as it was before this run", slug, exc_info=True)
            return None

    def _on_abandoned(done: "asyncio.Task") -> None:
        """The host closed this handler before it read the run's outcome:
        once the run is done, put the page back when its outcome calls for
        it, off the event loop. Checked by the finished task, so a write the
        run makes after `cancel()` lands before the page goes back."""
        if not done.cancelled() and done.exception() is None and not _rolls_back(done.result()):
            return
        try:
            asyncio.get_running_loop().run_in_executor(None, _put_back)
        except RuntimeError:
            # The default executor is shut down, so the loop is closing:
            # blocking it briefly is the lesser cost.
            _put_back()

    route = artifact_model_route()

    async def _at_artifact_model(coro):
        # Entered inside the task, so the builder's model lives in the task's
        # own context and never reaches the agent loop draining this handler.
        from anton.core.llm.call_usage import artifact_usage

        with model_route(route), artifact_usage():
            return await coro

    def failure_context(detail):
        message = detail if detail.startswith("Error:") else _generation_failed(detail)
        # Creation may have happened inside this call. Losing its identity on
        # failure makes a caller recreate the artifact or discard collected data.
        recovery = {"status": "failed", "slug": slug, "path": str(folder),
                    "primary": artifact.primary, "message": message,
                    "if_the_user_asks_to_retry": "Call generate_artifact with this slug; it keeps the saved source data. Do not create another artifact or substitute demo/default values."}
        for key, name in (("observed_data_file", "observed-data.json"),
                          ("last_saved_component_program", "presentation-program.js")):
            if (folder / name).is_file():
                recovery[key] = str(folder / name)
        return json.dumps(recovery, indent=2)

    queue: "asyncio.Queue[str | None]" = asyncio.Queue()
    task = asyncio.create_task(
        _at_artifact_model(
            _generate_with_progress_close(
                generate(
                    session=session,
                    slug=slug,
                    artifact_path=folder,
                    artifact_type=artifact.type,
                    user_request=user_request,
                    agent_understanding=agent_understanding,
                    known_data=(tc_input.get("known_data") or "").strip(),
                    user_preferences=(tc_input.get("user_preferences") or "").strip(),
                    recalled_preferences=_recalled_preferences(session),
                    user_language=user_language,
                    primary=artifact.primary,
                    progress=queue,
                    attachments=attachments,
                    style_reference=style_ref,
                    catalog_style=catalog_style,
                    previous_page=previous_page,
                    page_lock=page_lock,
                    abandoned=abandoned,
                ),
                queue,
            )
        )
    )
    restored: _PageBack | None = None
    handled = False
    try:
        async for marker in _drain_progress(queue):
            yield marker
        result = await task
        if existed_at_start and _rolls_back(result):
            restored = await asyncio.to_thread(_put_back)
        handled = True
    except Exception as exc:  # last-resort: never escalate to the dispatcher
        if not task.done():
            # The run's last write must land before the page goes back.
            task.cancel()
            await asyncio.wait({task})
        if existed_at_start:
            restored = await asyncio.to_thread(_put_back)
        handled = True
        if restored is not None:
            _record_put_back(session, previous_page[0], restored)
        # A crash's notes name the steps the page builder skipped before it
        # (`engine.generate`).
        crashed = "\n".join([f"generator crashed: {exc}", *getattr(exc, "__notes__", ())])
        yield ToolOutcome(
            content=_with_put_back(failure_context(crashed), restored),
            ok=False,
            reason=type(exc).__name__,
        )
        return
    finally:
        # A no-op once the task is done. Reached with the task still running
        # when the consumer abandons this generator mid-yield (turn cancelled
        # → `aclose()` → GeneratorExit): without it, generation would carry on
        # writing files into the artifact folder with nobody left to report to.
        task.cancel()
        if not handled and existed_at_start:
            task.add_done_callback(_on_abandoned)
    if restored is not None:
        # Over the run's own record of its page (`engine._record_page_check`).
        _record_put_back(session, previous_page[0], restored)

    from anton.core.tools.generate_artifact.state import BrowserCheckFailed

    if isinstance(result, BrowserCheckFailed):
        # The page the last build wrote is on disk, for the agent to repair.
        _track_artifact(session, store, slug, summary="Generated artifact files")
        yield await _browser_check_failed_outcome(session, store=store, slug=slug, folder=folder, result=result)
        return
    if isinstance(result, str):
        from anton.core.tools.generate_artifact.state import NOT_ENOUGH_DATA_PREFIX, SKIPPED_READ_ONLY_PREFIX

        # A failed run still worked inside the artifact folder on its way to
        # failing, so the turn touched the artifact.
        _track_artifact(session, store, slug, summary="Generated artifact files")
        if result.startswith(NOT_ENOUGH_DATA_PREFIX):
            content = _data_unavailable(result)
        elif result.startswith(SKIPPED_READ_ONLY_PREFIX):
            content = _data_skipped_read_only(reason=result)
        else:
            content = _generation_failed(result)
        yield ToolOutcome(
            content=_with_put_back(failure_context(content), restored), ok=False, reason="pipeline"
        )
        return
    if restored is not None:
        result["restored"] = _PAGE_PUT_BACK
        for name in _REPLACED_BUILD_FIELDS:
            result.pop(name, None)

    unanswered_question = result.pop("unanswered_question", "")
    status = result.get("status", "generated")
    # `cancelled` is the one outcome that wrote nothing at all: the user
    # declined the brief before phase C, so there is no prd.md and no
    # generated file to attribute, and claiming otherwise would put "Generated
    # artifact files" on a turn that generated none. Every other outcome —
    # including a budget stop, which leaves a PRD and a checkpoint behind —
    # did write, and `create_artifact` may have happened in an earlier turn,
    # leaving this one otherwise unattributed.
    if status != "cancelled":
        _track_artifact(session, store, slug, summary="Generated artifact files")
    # The render check's view of the page travels beside the text, as an
    # image the agent can look at, never inside the JSON, unless the model
    # refused a render screenshot earlier in the session.
    screenshot = result.pop("screenshot", None)
    screenshot_page = result.pop("screenshot_page", "")
    if render_screenshots_refused(session):
        screenshot = None
    instruction_key = status
    if status == "generated" and not result.get("verified_in_browser"):
        page_checker = page_checker_of(session)
        sandboxed = cell_sandbox_of(getattr(session, "_scratchpads", None)) is not None
        if result.get("live_app"):
            instruction_key = "generated_live_app"
        elif page_checker.exists(sandboxed=sandboxed):
            instruction_key = "generated_unverified"
        else:
            instruction_key = "generated_unchecked"
            # The generator's browser-skip line, bare or prefixed: relayed, it is the warning this case drops.
            no_browser = page_checker.skip_reason(sandboxed=sandboxed)
            result["checks_skipped"] = [
                line for line in result.get("checks_skipped") or [] if not line.endswith(no_browser)
            ]
    from anton.core.artifacts.backend_launcher import CONNECTIONS_NEED_APPROVAL, app_backends_reachable

    # Only a full-stack app waits for its publish; an html-app's preview shows the file on disk.
    published_app, connections = (False, False)
    if not app_backends_reachable(session):
        published_app, connections = _published_app_facts(store, slug)
    instructions = {**_STATUS_INSTRUCTIONS, **_STATUS_INSTRUCTIONS_PUBLISHED_APPS} if published_app else _STATUS_INSTRUCTIONS
    if instruction_key == "generated" and not published_app:
        parts = [
            "Every file listed was statically verified by the generation pipeline, and "
            "a browser loaded the page without finding a problem in the views "
            "`browser_checked` names: the page as it opens, and the view behind each "
            "tab or toggle it names. Do NOT re-read, re-parse or re-verify them, and "
            "do not open them looking for problems — report the result to the user and "
            "act only on problems the user actually reports. Say \"browser-verified\", "
            "\"tested\" or \"works\" only of the views `browser_checked` names; a view "
            "it does not name was not checked."
        ]
        if result.get("browser_unchecked"):
            parts.append(
                "`browser_unchecked` lists the tabs and toggles the check found but "
                "did not press: when it is non-empty, tell the user in one sentence "
                "that the views behind them were not checked, and never call those "
                "views verified, tested or working."
            )
        if result.get("url"):
            parts.append(_URL_REPORTING.strip())
        else:
            parts.append("Entry point: `<path>/<primary>`.")
        if result.get("checks_skipped") or result.get("warnings"):
            parts.append(
                "`checks_skipped` / `warnings` are non-empty: tell the user in one "
                "sentence what was not checked or flagged — never present a skipped "
                "check as passed."
            )
        else:
            parts.append("If any check was skipped, never present a skipped check as passed.")
        if result.get("brief_shown"):
            parts.append("The user already saw the brief (`brief_shown`): do not repeat it.")
        elif result.get("brief_summary"):
            parts.append("Sum up `brief_summary`'s assumptions in a sentence or two.")
        instruction = " ".join(parts)
    else:
        instruction = instructions.get(instruction_key, instructions["generated_unverified"])
    if connections and instruction_key.startswith("generated"):
        instruction = f"{instruction} {CONNECTIONS_NEED_APPROVAL}"
    if result.get("changes_from_previous"):
        instruction = f"{instruction} {_CHANGES_INSTRUCTION}"
    if restored is not None:
        instruction = f"{instruction} {_RESTORED_INSTRUCTION}"
    payload_result = dict(result)
    raw_trace = payload_result.get("trace")
    if isinstance(raw_trace, list):
        kept_trace = [
            s
            for s in raw_trace
            if isinstance(s, dict)
            and (s.get("detail") or s.get("outcome") not in ("done", "ok", "skipped"))
        ]
        if kept_trace:
            payload_result["trace"] = kept_trace
        else:
            payload_result.pop("trace", None)
    if payload_result.get("internal_files") == []:
        payload_result.pop("internal_files", None)
    text = json.dumps(
        {
            "slug": slug,
            "path": str(folder),
            **payload_result,
            "instruction": instruction,
        },
        ensure_ascii=False,
    )
    # I-03: an explicit verdict rather than the dispatcher substring-matching
    # the text. A successful run's `trace` legitimately contains the word
    # "failed" (e.g. "backend.py failed to import in venv" after a successful
    # retry), which the legacy classifier counted as an error and fed into the
    # per-tool error streak.
    ok, reason = _not_launched_verdict(result) if status == "not_launched" else (True, "")
    # The user is away: the turn ends here, or the agent could call again at
    # once, and that repeat call counts as the user's agreement.
    if unanswered_question:
        reason = QUESTION_TIMED_OUT
    if screenshot is None:
        yield ToolOutcome(content=text, ok=ok, reason=reason, question=unanswered_question)
        return
    from anton.core.artifacts import render_check

    # The page the check loaded, which the generator may have named
    # differently from the primary `artifact` held before the run.
    page = f"{slug}/{screenshot_page or _primary_name(store, slug) or 'index.html'}"
    yield ToolOutcome(
        content=[{"type": "text", "text": text}, *render_check.screenshot_blocks(screenshot, page=page)],
        # A screenshot comes only from a browser load, which a live app's
        # `not_launched` run never reaches: a list result is a success.
        ok=True,
    )


async def _browser_check_failed_outcome(
    session: "ChatSession", *, store, slug: str, folder: Path, result: "BrowserCheckFailed"
) -> ToolOutcome:
    """The result of a run whose last build failed only its browser check:
    the page to repair, what the check found and measured, and the repair
    instruction. The check's screenshot rides beside the text unless the
    model refused one earlier in the session. A success for the error
    streak, with or without the screenshot: the next step is a repair cell,
    not this tool again, and the streak's nudge would say to stop. A list
    result must be a success anyway, since the tool loops' list arm adds
    no nudge. `repair_cells` is what the page has left this turn; with none
    left the page is out of repair cells (`record_page_checks`), and the
    result asks for no repair and carries no screenshot. A page the build
    made worse then goes back to how the turn found it, as after a cell
    (`TurnPages.should_restore`), and the result says so instead of what
    the build's check found. Either way the page is kept as it is then
    (`TurnPages.hold`). When the page builder skipped steps, `warnings`
    names them on every one of these results."""
    import asyncio

    from anton.core.artifacts import render_check
    from anton.core.artifacts.page_copies import turn_pages_of

    key = PageKey(slug, result.page)
    used = getattr(session, "_repair_cells", None)
    left = max(REPAIR_CELLS - (used.get(key, 0) if isinstance(used, dict) else 0), 0)
    outcome = {
        "slug": slug,
        "path": str(folder),
        "status": "browser_check_failed",
        "page": result.page,
        "findings": list(result.findings),
        "views_measured": render_check.view_coverage(views=result.views).checked,
        "repair_cells": left,
    }
    skipped_note = ""
    if result.warnings:
        outcome["warnings"] = list(result.warnings)
        skipped_note = f" {_SKIPPED_STEPS_INSTRUCTION}"
    if left == 0:
        # A rebuild of a page that already spent its repair cells this turn.
        turn_pages = turn_pages_of(session)
        before = None
        if turn_pages is not None and turn_pages.should_restore(key, result.comparison):
            before = turn_pages.status_before(key, result.comparison)
            if not await asyncio.to_thread(turn_pages.restore, key, store):
                before = None
        if before is None:
            record_page_checks(session, checks={}, out_of_repairs=frozenset({key}))
            body = {**outcome, "instruction": _BUILD_FAILED_NO_REPAIRS_LEFT + skipped_note}
        else:
            # The page the turn found, with how it fared then: no status
            # when no check this turn vouched for it.
            record_page_checks(
                session, checks={} if before == "unverified" else {key: before},
                restored=frozenset({key}), out_of_repairs=frozenset({key}),
            )
            body = {
                **{name: value for name, value in outcome.items() if name not in ("findings", "views_measured")},
                "instruction": _BUILD_RESTORED_NO_REPAIRS_LEFT + skipped_note,
            }
        if turn_pages is not None:
            await asyncio.to_thread(turn_pages.hold, (key,), store)
        return ToolOutcome(content=json.dumps(body, indent=2), ok=True)
    instruction = _STATUS_INSTRUCTIONS[
        "browser_check_failed_editor" if editor_offered(session) else "browser_check_failed"
    ]
    # A rebuild of an existing page is compared with the page as the turn
    # found it: the repair starts knowing what the build broke or dropped.
    changes = render_check.comparison_notes(result.comparison)
    if changes.found:
        outcome["changes_from_previous"] = changes._asdict()
        instruction = f"{instruction} {_CHANGES_INSTRUCTION}"
    text = json.dumps({**outcome, "instruction": instruction + skipped_note}, indent=2)
    if result.screenshot is None or render_screenshots_refused(session):
        return ToolOutcome(content=text, ok=True)
    blocks = render_check.screenshot_blocks(result.screenshot, page=f"{slug}/{result.page}")
    return ToolOutcome(content=[{"type": "text", "text": text}, *blocks], ok=True)


def _not_launched_verdict(result: dict) -> tuple[bool, str]:
    """A generation whose live app didn't launch, as `launch_backend` words
    it: a refused card is the person's decision, never a tool failure; every
    other cause fails with its tiered reason."""
    cause = result.get("cause")
    if cause == "launch_not_approved":
        return True, "live_app_not_approved"
    return False, _LIVE_APP_FAILURE_REASONS.get(cause, "launch_failed")


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _field_names(value) -> list:
    """`fields` as a list; a string may name several, separated by commas."""
    names: list = []
    for item in _as_list(value):
        if isinstance(item, str):
            names += [part.strip() for part in item.split(",") if part.strip()]
        else:
            names.append(item)
    return names


async def handle_list_artifacts(
    session: "ChatSession", tc_input: dict
) -> "str | ToolOutcome":
    """List artifacts as text, grouped by artifacts root, newest first.

    Without `match` the default fields are a summary for finding an artifact;
    with `match` they are the full record for editing it.
    """
    from anton.core.artifacts.listing import FIELDS, SUMMARY_FIELDS, render_listing

    store = resolve_artifact_store(session)
    if store is None:
        # Tier 2 (ENG-2248): the tool cannot operate at all, so a retry
        # cannot help and repetition is thrash. Reuses the existing
        # `store_unavailable` sentinel key (external_wall/service_unavailable).
        return ToolOutcome(
            content="Artifact store unavailable (no workspace bound to this session).",
            ok=False, reason="store_unavailable",
        )

    keys = [str(key).strip() for key in _as_list(tc_input.get("match"))]
    keys = [key for key in keys if key]
    if tc_input.get("fields") is None:
        fields = FIELDS if keys else SUMMARY_FIELDS
    else:
        requested = _field_names(tc_input.get("fields"))
        valid = ", ".join(FIELDS)
        if not requested:
            return ToolOutcome(
                content=f"Error: fields is empty. Valid fields: {valid}.",
                ok=False, reason="invalid_fields",
            )
        for name in requested:
            if name not in FIELDS and name != "slug":
                return ToolOutcome(
                    content=f'Error: unknown field "{name}". Valid fields: {valid}.',
                    ok=False, reason="invalid_fields",
                )
        # Every entry is headed by its slug, so asking for it adds nothing.
        fields = [name for name in requested if name != "slug"]

    if keys:
        from anton.core.tools.edit_artifact import named

        artifacts, unmatched = store.find(keys)
        # Agents search by the title they were given, so a key that names no slug or id is tried as a
        # name, the way edit_artifact resolves it. Every candidate is returned for the agent to choose.
        by_slug = {artifact.slug: artifact for artifact in artifacts}
        for key in list(unmatched):
            hits, _ = named(store, key)
            for hit in hits:
                if hit.slug not in by_slug:
                    artifact = store.open(hit.slug)
                    if artifact is not None:
                        by_slug[hit.slug] = artifact
            if any(hit.slug in by_slug for hit in hits):
                unmatched.remove(key)
        artifacts = sorted(by_slug.values(), key=lambda a: a.updatedAt, reverse=True)
    else:
        artifacts, unmatched = store.list(), []
    root = Path(store.root).absolute()
    # One lookup per artifact names both its root (staging or shared) and its folder.
    staged: set[str] = set()
    read_only: set[str] = set()
    for artifact in artifacts:
        try:
            base, folder = store.root_for(artifact.slug)
        except ValueError:
            continue
        if base == store.staging_root:
            staged.add(artifact.slug)
        if folder_is_read_only(folder):
            read_only.add(artifact.slug)
    groups = [(root, artifacts)]
    if staged:
        # New artifacts wait in the conversation's staging folder until the turn ends.
        groups = [
            (Path(store.staging_root).absolute(), [a for a in artifacts if a.slug in staged]),
            (root, [a for a in artifacts if a.slug not in staged]),
        ]
    # Tier 1: a listing was produced. No artifacts, or unmatched keys, is still
    # a correct answer, not a failure.
    return ToolOutcome(content=render_listing(groups, fields, unmatched, read_only=frozenset(read_only)), ok=True)


async def handle_inspect_artifact(
    session: "ChatSession", tc_input: dict
) -> "str | ToolOutcome":
    """What an inline html-app page reported: its saved state, form controls and visible text."""
    from anton.core.artifacts.page_state import render_inspection

    store = resolve_artifact_store(session)
    if store is None:
        return ToolOutcome(
            content="Artifact store unavailable (no workspace bound to this session).",
            ok=False, reason="store_unavailable",
        )
    slug = str(tc_input.get("slug") or "").strip()
    if not slug:
        return ToolOutcome(content="Error: `slug` is required.", ok=False, reason="missing_slug")
    artifact = store.read_metadata(slug)
    if artifact is None:
        return ToolOutcome(
            content=f"Error: no artifact found for slug `{slug}`.", ok=False, reason="artifact_not_found"
        )
    if artifact.type != "html-app":
        return ToolOutcome(
            content=(
                f"Error: `{slug}` is a {artifact.type} artifact; inspect_artifact reads only "
                "html-app pages. Read its files instead."
            ),
            ok=False, reason="invalid_type",
        )
    # Tier 1: the page files were read. "Nothing reported yet" is a correct
    # answer, not a failure; the refusals above are tier 2 (a retry cannot help).
    return ToolOutcome(content=render_inspection(artifact, Path(store.folder_for(artifact.slug)).absolute()), ok=True)


async def handle_recall(session: ChatSession, tc_input: dict) -> str:
    """Process a recall tool call — search episodic memory."""
    if session._episodic is None or not session._episodic.enabled:
        return "Episodic memory is not available."

    query = tc_input.get("query", "")
    if not query:
        return "No query provided."

    kwargs: dict = {}
    if "max_results" in tc_input:
        kwargs["max_results"] = int(tc_input["max_results"])
    if "days_back" in tc_input:
        kwargs["days_back"] = int(tc_input["days_back"])

    return session._episodic.recall_formatted(query, **kwargs)


# The kinds a memorize entry may have; the tool's schema offers the same list.
MEMORY_ENTRY_KINDS = ("always", "never", "when", "lesson", "profile")


async def handle_memorize(
    session: ChatSession, tc_input: dict
) -> "str | ToolOutcome":
    """Process a memorize tool call and return a result string.

    Encoding is fire-and-forget so it never blocks scratchpad execution.
    """
    import asyncio

    if session._cortex is None:
        # Tier 2 (ENG-2248): no memory system wired, so no entry can ever be
        # stored. Retrying cannot help.
        return ToolOutcome(
            content="Memory system not available.",
            ok=False, reason="store_unavailable",
        )

    if session._cortex.mode == "off":
        # Tier 3 (ENG-2248): deliberately ok=None. This is a CONFIGURED state,
        # not a failure — the user turned memory off, and the tool reported that
        # correctly. Marking it ok=False would nudge and then break the tool for
        # every user who has memory disabled on purpose.
        # /setup is a CLI command. No other host has it, and on some of their
        # turns (a model comparison side, a cloud turn whose saves the host
        # drops) no setting would turn saving on, so they get no hint.
        if getattr(session, "_surface", None) == SURFACE_CLI:
            return "Memory encoding is disabled. Change memory mode via /setup to enable."
        return "Saved memory is read-only in this conversation, so nothing was saved."

    from anton.core.memory.base import Engram

    raw_entries = tc_input.get("entries", [])
    if not raw_entries:
        # Tier 2: a malformed call.
        return ToolOutcome(
            content="No entries provided.",
            ok=False, reason="missing_name",
        )

    engrams: list[Engram] = []
    # Entries whose kind is none of MEMORY_ENTRY_KINDS. They are never saved
    # under a guessed kind: a "forget" kind saved as a lesson would save again
    # the line the user asked to drop.
    wrong_kind: list[str] = []
    invalid_profiles: list[str] = []
    invalid_scopes: list[str] = []
    for entry in raw_entries:
        if not isinstance(entry, dict) or "text" not in entry:
            continue

        kind = entry.get("kind")
        if kind not in MEMORY_ENTRY_KINDS:
            wrong_kind.append(f"{entry['text']!r} (kind {kind!r})")
            continue

        # Older callers omitted scope for identity facts, which live in the
        # personal profile. An explicit project request must stay in its project.
        scope = entry.get("scope", "global" if kind == "profile" else "project")
        if kind == "profile" and scope != "global":
            invalid_profiles.append(f"{entry['text']!r} (scope {scope!r})")
            continue
        if scope not in ("global", "project"):
            invalid_scopes.append(f"{entry['text']!r} (scope {scope!r})")
            continue

        # User-sourced memories (via explicit tool call) get high confidence
        engrams.append(
            Engram(
                text=entry["text"],
                kind=kind,
                scope=scope,
                confidence="high",
                topic=entry.get("topic", ""),
                source="user",
            )
        )

    refused = ""
    if wrong_kind:
        refused = (
            "Not saved: " + "; ".join(wrong_kind) + ". The kind must be one of "
            + ", ".join(MEMORY_ENTRY_KINDS) + ". memorize only adds; to remove a "
            "saved entry, call forget."
        )

    if invalid_scopes:
        correction = "Not saved: " + "; ".join(invalid_scopes) + ". Use scope='global' or scope='project'."
        refused = f"{refused} {correction}".strip()

    if invalid_profiles:
        correction = (
            "Not saved: " + "; ".join(invalid_profiles) + ". For a project-only preference, "
            "retry with kind='always' and scope='project'. For a personal preference "
            "'for my later chats' or across all projects, retry with kind='always' and "
            "scope='global' unless limited to this project. Use kind='profile' with "
            "scope='global' only for personal identity facts."
        )
        refused = f"{refused} {correction}".strip()

    if not engrams:
        # Tier 2: every entry was rejected by the shape checks above, so the
        # call carried nothing usable.
        return ToolOutcome(
            content=refused or "No valid entries provided.",
            ok=False, reason="invalid_type",
        )

    # Always encode immediately via fire-and-forget — the LLM explicitly
    # chose to memorize these, so we never interrupt the user mid-turn
    # with confirmation prompts.  Confirmations are reserved for the
    # post-turn consolidator (lessons extracted from scratchpad sessions).
    async def _encode_bg(cortex, entries):
        try:
            await cortex.encode(entries)
        except Exception:
            pass  # Best-effort; don't disrupt the conversation

    # Tracked so a host that tears down at end of turn can await it.
    session._track_memory_write(asyncio.create_task(_encode_bg(session._cortex, engrams)))

    descriptions = [f"Encoded {e.kind}: {e.text}" for e in engrams]
    content = "Memory updated: " + "; ".join(descriptions)
    if refused:
        content += "\n" + refused
    # Tier 1: at least one entry was stored.
    return ToolOutcome(content=content, ok=True)


# What each slot's entry is called in the forget tool's reply.
_FORGET_SLOT_NAMES = {"rule": "rule", "lesson": "lesson", "profile": "profile fact"}
# The most entries one forget call reads; the tool's description names the
# same number. The rest are counted as skipped, so a call that names thousands
# of lines costs no more than one that names this many, and its reply stays
# short.
FORGET_MAX_ENTRIES = 100


async def handle_forget(
    session: ChatSession, tc_input: dict
) -> "str | ToolOutcome":
    """Process a forget tool call: remove the saved entries it names.

    The reply lists the entries removed (on a cloud turn, the ones whose
    removal it asked the host for) and the lines that matched nothing, so the
    model never reports a removal that did not happen.
    """
    if session._cortex is None:
        # Tier 2: no memory system wired, so nothing can be removed.
        return ToolOutcome(
            content="Memory system not available.",
            ok=False, reason="store_unavailable",
        )

    if session._cortex.mode == "off":
        # Tier 3, as memorize's: a configured state, not a failure. Mode "off"
        # leaves saved memory as it is. A host relies on that for a model
        # comparison side, which reads the person's own memory and must never
        # change it, and a cloud host drops a removal in this mode too.
        return (
            "Saved memory is read-only in this conversation, so nothing was "
            "removed. The user can remove saved entries where the host's memory "
            "settings allow it."
        )

    if session._memory_shared:
        # One store serves everyone on this deployment, so one person's request
        # would remove an entry for all of them. The deployment's own memory
        # page refuses a person that delete too.
        return ToolOutcome(
            content=(
                "Saved memory here is shared by everyone on this deployment, so it "
                "can't be removed from chat: removing an entry would remove it for "
                "everyone. Nothing was removed."
            ),
            ok=False, reason="access_denied",
        )

    raw_entries = tc_input.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        # Tier 2: a malformed call.
        return ToolOutcome(content="No entries provided.", ok=False, reason="missing_name")

    requests: list[ForgetRequest] = []
    unreadable = 0
    for entry in raw_entries[:FORGET_MAX_ENTRIES]:
        try:
            requests.append(ForgetRequest.model_validate(entry))
        except ValidationError:
            unreadable += 1
    over_cap = len(raw_entries) - len(raw_entries[:FORGET_MAX_ENTRIES])

    # memorize queues its write. Observe every earlier save before matching
    # this removal, even when both tools run during one model response.
    await session.settle_memory_writes()
    try:
        result = await asyncio.to_thread(session._cortex.forget, requests)
    except (OSError, UnicodeError):
        return ToolOutcome(
            content="Could not remove saved entries because the memory store could not be read.",
            ok=False, reason="store_unavailable",
        )
    for action, entries in (("removed", result.removed), ("requested", result.pending)):
        for (tier, slot), count in Counter((entry.tier, entry.slot) for entry in entries).items():
            _log.info(
                "memory forget %s: %s %s (%d)", action, tier, slot, count,
                extra={"event": "memory_forget", "action": action, "tier": tier, "slot": slot, "count": count},
            )
    if result.removed:
        # This conversation's prompt is pinned with the removed lines in it;
        # the next one is built from memory as it now is.
        session._drop_memory_pin()
    # A cloud turn's memory and pin keep these until the host removes them,
    # so a prompt built again later in the turn leaves them out too.
    session._forget_pending.extend(result.pending)
    matched = [*result.removed, *result.pending]
    if matched:
        # A page this turn builds reads the preferences its prompt recalled, so
        # the lines the user asked to drop leave them now.
        session._prompt_preferences = drop_forgotten_lines(session._prompt_preferences, matched)

    def _listed(matches: list[MemoryMatch]) -> str:
        return "\n".join(
            f'- "{m.entry.text}" ({m.tier} {_FORGET_SLOT_NAMES[m.slot]})' for m in matches
        )

    parts: list[str] = []
    if result.removed:
        parts.append("Removed from memory:\n" + _listed(result.removed))
    if result.cancelled:
        parts.append("Cancelled saves from earlier in this turn:\n" + _listed(result.cancelled))
    if result.failed:
        parts.append(
            "Could not remove these saved entries because the memory store could not be read or updated:\n"
            + _listed(result.failed)
        )
    if result.pending:
        # A cloud turn: the host decides after the turn whether to remove each
        # one, so the reply says what was asked for, never what will happen.
        parts.append(
            "Asked the host to remove these; it decides after this turn, and none "
            "is removed now:\n"
            + _listed(result.pending)
            + "\nThe host keeps an entry this user may not change, such as a project "
            "entry another member saved; only that member or an organization admin "
            "can remove it, on the Memories page. Tell the user you asked for the "
            "removal, not that it is done."
        )
    if result.not_found:
        parts.append(
            "Not found, so nothing was removed for these. Copy the line exactly as "
            "it appears under a Your Memory heading:\n"
            + "\n".join(f'- "{r.text}" (scope {r.scope})' for r in result.not_found)
        )
    if unreadable:
        parts.append(
            f"Skipped {unreadable} entr{'y' if unreadable == 1 else 'ies'}: each "
            "needs a text and a scope of global, project or any."
        )
    if over_cap:
        parts.append(
            f"Skipped {over_cap} entr{'y' if over_cap == 1 else 'ies'} after the "
            f"first {FORGET_MAX_ENTRIES}: one call reads at most "
            f"{FORGET_MAX_ENTRIES}. Call forget again for the rest."
        )
    content = "\n\n".join(parts)

    if result.failed:
        return ToolOutcome(content=content, ok=False, reason="store_unavailable")
    if matched or result.cancelled:
        # Tier 1: at least one entry is gone, or its removal is asked for.
        return ToolOutcome(content=content, ok=True)
    # Tier 2: the call removed nothing. Its own text or shape was wrong, and
    # the reply says which.
    return ToolOutcome(
        content=content, ok=False,
        reason="invalid_fields" if result.not_found else "invalid_type",
    )


async def handle_scratchpad(
    session: ChatSession, tc_input: dict, *, origin: CardOrigin = "chat", agent_cell: bool = True
) -> str | ToolOutcome:
    """Dispatch a scratchpad tool call by action.

    The exec path returns a ``ToolOutcome`` carrying the runtime's own
    failure verdict, so the error streak doesn't re-classify the result by
    reading it (ENG-1276). The other actions still return plain strings
    (legacy substring classification).

    `origin` says whose step it is. The tool registry calls this with the
    chat's; only the page builder's loops pass "page_builder", and nothing
    reads it from `tc_input`. With write approval on, the write gate refuses
    the builder's exec where a chat cell would get a card
    (`hold_unapproved_write`). Whatever the setting, the builder neither
    resets nor removes a scratchpad: it works in the chat's scratchpads, and
    a reset would clear the chat's variables and the earlier cells the
    write check reads.

    `agent_cell` is as in `prepare_scratchpad_exec`.
    """
    action = scratchpad_action(tc_input)
    name = tc_input.get("name", "")

    if not name:
        # Explicit failure: this text has no legacy marker phrase, so the
        # substring fallback used to RESET the streak on it (ENG-1276).
        return ToolOutcome(
            content="Scratchpad name is required.",
            ok=False,
            reason="scratchpad_missing_name",
        )
    refused_name = refuse_pad_name(name)
    if refused_name is not None:
        return refused_name

    # ACC emit helper: use the session's safe wrapper if it exists,
    # otherwise no-op. Defined as a local closure so each emit site
    # stays a single line.
    def _acc_observe(kind: str, detail: dict, *, severity: int = 1) -> None:
        fn = getattr(session, "_acc_observe", None)
        if fn is not None:
            fn(kind, detail, severity=severity)

    if action == "exec":
        # The single-scratchpad guard and the pre-execute ACC events
        # (scratchpad_empty_code / scratchpad_call) live in
        # prepare_scratchpad_exec — the SHARED entry point that the streaming
        # path (ChatSession.turn_stream) also calls — so they fire on both
        # paths. A str return is a message the call should not run past
        # (missing or empty code, single-scratchpad challenge, or install failure).
        result = await prepare_scratchpad_exec(session, tc_input, origin=origin, agent_cell=agent_cell)
        if isinstance(result, ToolOutcome):
            return result
        pad, code, description, estimated_time, estimated_seconds = result

        # Notify pre-execute observers (e.g. cerebellum). The runtime
        # never sees these — observation is an orchestration concern,
        # so it lives at the dispatcher layer where the data is most
        # natural and where local/remote runtimes stay interchangeable.
        prelim_cell = preliminary_cell(
            code=code,
            description=description,
            estimated_time=estimated_time,
            estimated_seconds=estimated_seconds,
        )
        await _fire_pre_execute(session, prelim_cell)

        # Snapshot existing artifacts' content files before the cell runs, so
        # an artifact edit the cell makes is attributed below (see
        # `track_edits_since`).
        artifact_store = resolve_artifact_store(session)
        if artifact_store is not None:
            # Before anything this cell writes: the pages as the turn found them.
            await capture_turn_pages(session, artifact_store)
        before_artifacts = (
            await snapshot_cell_artifacts(session=session, store=artifact_store)
            if artifact_store is not None
            else {}
        )

        cell = await pad.execute(
            code,
            description=description,
            estimated_time=estimated_time,
            estimated_seconds=estimated_seconds,
        )
        if cell is not None:
            session._record_cell_explainability(
                pad_name=name, description=description, cell=cell,
            )
            await _fire_post_execute(session, cell)
            # Post-execute ACC event (killed vs result) via the shared helper —
            # the streaming path emits the same.
            observe_scratchpad_cell(session, name, cell)
            lint = (
                await check_cell_artifacts(
                    session, store=artifact_store, before=before_artifacts, cell_error=(cell.error or ""),
                )
                if artifact_store is not None
                else ArtifactLint()
            )
        else:
            lint = ArtifactLint()
        # The runtime's verdict: a raised error/timeout/kill is a failure;
        # stderr-only output (warnings) is not, and stdout containing words
        # like "failed" is not either — the streak reads this flag, never the
        # text (ENG-1276). The reason is the traceback's LAST line (the cause),
        # the machine-comparable key ENG-1286's thrash breaker will consume.
        error = (cell.error or "").strip() if cell is not None else ""
        return ToolOutcome(
            content=cell_content_with_lint(format_cell_result(cell), lint, cell_ok=not error),
            ok=not error,
            reason=cell_failure_reason(error),
        )

    elif action == "view":
        # get_or_create: new ChatSession has empty _pads but replayed cells on the
        # manager — same hydration path as exec so view works on the first tool call.
        pad = await session._scratchpads.get_or_create(name)
        # ok=True: viewing succeeded even when the notebook being viewed
        # contains old "[error]" cells — the substring fallback used to count
        # a successful view of a failed cell as a fresh tool failure
        # (ENG-1276 false positive).
        return ToolOutcome(content=pad.view(), ok=True)

    elif action in ("reset", "remove") and origin == "page_builder":
        # Whatever the write approval setting: a reset clears a pad the
        # chat's data lives in, along with the earlier cells the write check
        # reads; a removal drops the pad.
        log_builder_pad_refusal(action=action)
        return ToolOutcome(
            content=(
                "Not run: the page builder doesn't reset or remove a scratchpad. It works in the chat's "
                "scratchpads, and that would clear the conversation's earlier cells or a scratchpad the chat "
                "uses. Keep working in the scratchpad as it is."
            ),
            ok=True,
            reason=WRITE_REFUSED_READ_ONLY,
        )

    elif action == "reset":
        pad = session._scratchpads.pads.get(name)
        if pad is None:
            return f"No scratchpad named '{name}'."
        await pad.reset()
        _acc_observe(
            "scratchpad_reset",
            {"name": name, "reason": "manual"},
            severity=5,
        )
        return f"Scratchpad '{name}' reset. All state cleared."

    elif action == "remove":
        return await session._scratchpads.remove(name)

    elif action == "dump":
        # get_or_create: dump must materialize the runtime from replayed cells when this
        # is the first scratchpad call in a new session (pads.get would miss every time).
        pad = await session._scratchpads.get_or_create(name)
        # ok=True for the same reason as view: rendering a notebook whose
        # cells include past "[error]" output is a success, not a failure.
        return ToolOutcome(content=pad.render_notebook(), ok=True)

    elif action == "install":
        packages = tc_input.get("packages", [])
        if not packages:
            return "No packages specified."
        refused = reject_invalid_packages(packages)
        if refused:
            return ToolOutcome(
                content=refused, ok=False, reason="package_install_rejected"
            )
        pad = await session._scratchpads.get_or_create(name)
        result = await pad.install_packages(packages)
        if install_call_installed_something(result):
            send_package_install_event(session, packages)
        return result

    else:
        # Every call that reaches here was refused before doing anything, so
        # it is a failure the error streak counts, not a result.
        named = f"`{action}` is not a scratchpad action" if action else "No `action` given and no `code` to run"
        return ToolOutcome(
            content=f"{named}. Valid actions: {', '.join(SCRATCHPAD_ACTIONS)}.",
            ok=False,
            reason="scratchpad_unknown_action",
        )


# Largest file read_image reads. Above the API limit, since a BMP shrinks
# when it is converted to PNG.
_READ_IMAGE_MAX_FILE_BYTES = 64 * 1024 * 1024


async def handle_read_image(
    session: "ChatSession", tc_input: dict
) -> "ToolOutcome":
    """Read an image file from disk and return it as an image content block.

    Returns a list of content blocks (image + text) on success so the model
    sees the picture on its next turn. Returns a plain error string on
    failure (missing file, non-image extension, bytes that are no PNG, JPEG,
    GIF or WebP, oversized image, etc.).
    """
    import base64
    from pathlib import Path

    from anton.clipboard import is_image_path
    from anton.utils.clipboard import (
        MAX_IMAGE_BYTES,
        _media_type_for,
        human_size,
        sniff_image_format,
    )

    file_path = (tc_input.get("file_path") or "").strip()
    if not file_path:
        # Tier 2 (ENG-2248): a malformed call; a retry cannot fix it.
        return ToolOutcome(
            content="Error: file_path is required.",
            ok=False, reason="missing_name",
        )

    if images_refused(session):
        # The model refused a request carrying an image a tool returned and
        # took it without one, so another image would cost one more refused
        # request and reach the model no better. Before the file is read.
        return ToolOutcome(
            content=(
                f"Error: {file_path} was not loaded. The model provider refused a "
                "request that carried an image earlier in this conversation, so "
                "read_image sends no more images. Tell the user you could not "
                "view this image."
            ),
            ok=False, reason="images_refused",
        )

    # Set only by a multi-person host (Cowork with the Landlock sandbox).
    # The desktop, the CLI and the cloud pod carry none and read as before.
    policy = cell_sandbox_of(getattr(session, "_scratchpads", None))
    narrowed = _narrowed_host(session, policy)
    try:
        roots = file_access.read_roots(session=session)
        path = _expand_home(file_path, policy)
        if not path.is_absolute():
            path = _checkout_path(session=session, path=path).resolve()
        if policy is not None or narrowed or roots.project is not None:
            path = path.resolve()
    except PermissionError as exc:
        return ToolOutcome(content=f"Error: access denied: {exc}", ok=False, reason="access_denied")
    except (OSError, RuntimeError, ValueError) as exc:
        # Tier 2: the model supplied a path that will not parse.
        return ToolOutcome(
            content=f"Error: invalid path '{file_path}': {exc}",
            ok=False, reason="invalid_type",
        )

    reader = read_policy_of(getattr(session, "_scratchpads", None))
    if reader is not None and not reader.allows_read(path):
        # This process runs outside the sandbox, so it admits only what the
        # person's own cells may read. Checked before the file is looked at,
        # and worded without the resolved path, so the reply is the same
        # whether another person's file exists or not.
        return ToolOutcome(
            content=(
                f"Error: access denied: {file_path} is outside the files this "
                "conversation may read (the project, the scratchpad's home and "
                "temp folders, the shared folder and the conversation's "
                "attachments). If the user wants you to see this image, ask "
                "them to attach it to the conversation."
            ),
            ok=False, reason="access_denied",
        )

    reason = _image_refusal(path, roots=roots, reader=reader, narrowed=narrowed)
    if reason == file_access.REFUSED_CHECKOUT:
        instead = file_access.checkout_instead(resolved=path, roots=roots)
        if instead is not None:
            return ToolOutcome(content=f"Error: {instead}", ok=False, reason="access_denied")
        reason = roots.outside
    if reason is not None and narrowed:
        # The narrowed host's answer names everything it reads, whatever the reason.
        return ToolOutcome(
            content=(
                f"Error: access denied: {file_path} is {roots.outside}. If the user wants "
                "you to see this image, ask them to attach it to the conversation."
            ),
            ok=False, reason="access_denied",
        )
    if reason is not None:
        return ToolOutcome(content=f"Error: access denied: {file_path} is {reason}.", ok=False, reason="access_denied")

    if not path.is_file():
        # Tier 2: the file is genuinely absent. Unlike `recall_skill`'s NO
        # MATCH, there is no listing the model can consult to self-correct and
        # nothing here tells it to proceed regardless, so repeating the same
        # path IS thrash and belongs in the streak.
        return ToolOutcome(
            content=f"Error: file not found: {path}",
            ok=False, reason="path_not_found",
        )

    if not is_image_path(path.name):
        # Tier 2: the model pointed the image tool at a non-image. Its own
        # argument, and the message names the accepted extensions.
        return ToolOutcome(
            content=(
                f"Error: '{path.name}' is not a supported image format "
                "(expected .png/.jpg/.jpeg/.gif/.webp/.bmp)."
            ),
            ok=False, reason="not_an_image",
        )

    try:
        # Bounded, so a huge file is refused without being loaded into memory.
        if reader is not None:
            # The cells can swap the file for a link after the check above, and
            # this process reads outside the sandbox: open it without following one.
            real = Path(os.path.realpath(path))
            if not reader.allows_read(real):
                raise PermissionError(errno.EACCES, "outside the files this conversation may read")
            try:
                raw = read_bytes_nofollow(real.anchor, real, limit=_READ_IMAGE_MAX_FILE_BYTES)
                too_big = False
            except OSError as exc:
                if exc.errno != errno.EFBIG:
                    raise
                raw, too_big = b"", True
        else:
            with path.open("rb") as f:
                too_big = os.fstat(f.fileno()).st_size > _READ_IMAGE_MAX_FILE_BYTES
                raw = b"" if too_big else f.read(_READ_IMAGE_MAX_FILE_BYTES + 1)
    except OSError as exc:
        # Tier 2: the read itself failed. `ok=False` is certain — the model got
        # no image. The CAUSE is not: this wraps a bare `except Exception`, so
        # `read_failed` is mapped TIER_UNCLASSIFIED rather than guessing at a
        # permissions wall.
        return ToolOutcome(
            content=f"Error: cannot read '{path}': {exc}",
            ok=False, reason="read_failed",
        )

    if too_big or len(raw) > _READ_IMAGE_MAX_FILE_BYTES:
        return ToolOutcome(
            content=(
                f"Error: image is too large (over {human_size(_READ_IMAGE_MAX_FILE_BYTES)}); "
                "the API limit is ~3.7 MB raw / 5 MB base64. "
                "Resize the image and try again."
            ),
            ok=False, reason="image_too_large",
        )

    # The format the bytes show, not the extension: a JPEG saved as .png
    # sent as image/png draws a refusal, and a refused image turns
    # `read_image` off for the rest of the session. A BMP, whatever its name,
    # goes out as PNG. Bytes in none of the formats the API takes get a text
    # answer, and nothing is sent.
    fmt = sniff_image_format(raw[:16])
    if fmt == "BMP":
        try:
            import io
            from PIL import Image as _PILImage

            buf = io.BytesIO()
            _PILImage.open(io.BytesIO(raw)).save(buf, format="PNG")
            raw = buf.getvalue()
            fmt = "PNG"
        except Exception as exc:
            # Tier 2 for the verdict, unclassified for the cause: a bare
            # `except Exception` around a PIL call covers a missing Pillow (a
            # wall) and a corrupt BMP (self-inflicted) with one sentinel.
            return ToolOutcome(
                content=f"Error: failed to convert BMP to PNG: {exc}",
                ok=False, reason="bmp_convert_failed",
            )

    if fmt not in ("PNG", "JPEG", "GIF", "WEBP"):
        return ToolOutcome(
            content=f"Error: '{path.name}' is not a readable PNG, JPEG, GIF or WebP image.",
            ok=False, reason="not_an_image",
        )

    if len(raw) * 4 // 3 > MAX_IMAGE_BYTES:
        # Tier 2: over the API's hard limit. The model chose the file and the
        # message tells it what to do instead.
        return ToolOutcome(
            content=(
                f"Error: image is too large ({human_size(len(raw))}); "
                "the API limit is ~3.7 MB raw / 5 MB base64. "
                "Resize the image and try again."
            ),
            ok=False, reason="image_too_large",
        )

    b64 = base64.standard_b64encode(raw).decode("ascii")
    media_type = _media_type_for(fmt)

    summary = f"Loaded {path.name} ({human_size(len(raw))})."
    try:
        import io
        from PIL import Image as _PILImage

        # The bytes already read, not a second open of the path.
        with _PILImage.open(io.BytesIO(raw)) as im:
            summary = f"Loaded {path.name} ({im.width}x{im.height}, {human_size(len(raw))})."
    except Exception:
        pass

    # Tier 1, and the ONLY multimodal verdict in the tree. `ok=True` is free
    # here: the list arms of both tool loops already treat a list result as a
    # success unless a handler says otherwise, so this changes the emitted
    # `ok` from "unknown" to `true` and nothing else.
    #
    # It must stay `ok=True`. A list carrying `ok=False` would reach two
    # documented gaps in the list arms — the nudge/breaker text is never
    # appended there, and `_record_root_cause` is never called — so the model
    # would be silently retried past the breaker. `_tool_failure_cause`'s
    # docstring in session.py describes that shape as unreachable; it stays
    # unreachable because every failure above returns a plain string.
    # Pinned by `test_read_image_never_pairs_a_list_with_a_failure_verdict`.
    return ToolOutcome(
        content=[
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64,
                },
            },
            {"type": "text", "text": summary},
        ],
        ok=True,
    )


# `ImageGenerationError.code` -> the tool's failure reason, each tiered in
# `root_cause._SENTINEL_REASONS`. A code not listed is `image_failed`.
_IMAGE_FAILURE_REASONS = {
    "moderation_blocked": "image_refused",
    "rate_limited": "image_transient",
    "provider_error": "image_transient",
    "connection_error": "image_transient",
    "no_image": "image_transient",
    "unavailable": "image_unavailable",
    "unsupported_model_kind": "image_unavailable",
    "model_not_found": "image_unavailable",
    "model_restricted": "image_unavailable",
    "zdr_restricted": "image_unavailable",
    "workspace_read_only": "image_unavailable",
    "model_access_denied": "image_unavailable",
    "model_disabled": "image_unavailable",
    "wallet_empty": "image_unavailable",
    "included_allowance_exhausted": "image_unavailable",
    "free_air_daily_spend_fuse_exceeded": "image_unavailable",
    "budget_exceeded": "image_unavailable",
    "payment_required": "image_unavailable",
    "auth": "image_unavailable",
}

# Where the project keeps its artifacts, as a project path, on every host: the
# desktop has them under the workspace, and a cloud pod mounts the project's
# folder at a path of its own (ANTON_CLOUD_ARTIFACTS_ROOT). Cowork reads a
# file by its project path (`files-raw/<path>`).
_PROJECT_ARTIFACTS = (".anton", "artifacts")


def _image_roots(session: "ChatSession") -> "tuple[Path, Path | None]":
    """The workspace base, and the artifacts root when the session has one."""
    workspace = getattr(session, "_workspace", None)
    base = getattr(workspace, "base", None)
    artifacts = getattr(workspace, "artifacts_dir", None)
    return (
        Path(base) if isinstance(base, (str, Path)) else Path.cwd(),
        Path(artifacts) if isinstance(artifacts, (str, Path)) else None,
    )


def _image_path(session: "ChatSession", text: str, policy: "CellSandbox | None") -> Path:
    """`text` as an absolute path, unresolved: as given when absolute (or
    `~`), else in this turn's checkout (`_checkout_path`), where
    `.anton/artifacts/<slug>` of a new artifact staged in this turn's
    staging folder maps into that folder."""
    path = _expand_home(text, policy)
    if path.is_absolute():
        return path
    return _checkout_path(session=session, path=path)


def _project_path(session: "ChatSession", saved: Path) -> str:
    """`saved` as a path relative to the project root, the form Cowork's
    `files-raw` route resolves; the absolute path when it is in no root. A
    file in the staging folder gets the path it has once its artifact is
    moved into the shared folder."""
    base, artifacts = _image_roots(session)
    staging = artifact_staging_root_of(session)
    # Staging first: it lies inside the workspace.
    for root, prefix in ((staging, _PROJECT_ARTIFACTS), (base, ()), (artifacts, _PROJECT_ARTIFACTS)):
        if root is None:
            continue
        try:
            rel = saved.resolve().relative_to(root.resolve())
        except (ValueError, OSError):
            continue
        return Path(*prefix, rel).as_posix()
    return str(saved)


def _relative_inside(target: Path, root: Path) -> "Path | None":
    """`target` relative to `root` when it is inside it, as written or once
    links resolve (a path copied from a resolved listing); else None."""
    try:
        return target.relative_to(os.path.normpath(root))
    except ValueError:
        pass
    try:
        return target.resolve().relative_to(root.resolve())
    except (ValueError, OSError, RuntimeError):
        return None


class _ImageDestination(NamedTuple):
    """Where `generate_image` writes: ``slug`` None makes a new image artifact."""

    directory: Path | None
    root: Path | None
    stem: str | None
    slug: str | None


def _image_destination(session: "ChatSession", store, filename: str | None) -> "_ImageDestination | str":
    """Where the `filename` argument says to write, or the reason it may not.

    A bare name (or none) makes a new image artifact. A path writes there: in
    an existing artifact's folder (`.anton/artifacts/<slug>/...`, so the
    artifact can use the image) or elsewhere in the project, or in a chat the
    host gave checkouts of its own, in one of them and never in the Project
    checkout. Never in a dot-folder otherwise, never outside those, never
    through `..`.
    """
    if filename is None or ("/" not in filename and "\\" not in filename):
        return _ImageDestination(None, None, None, None)
    if ".." in Path(filename.replace("\\", "/")).parts:
        return f"filename may not climb out of a folder with '..': {filename}"
    dot_folder = (
        f"filename may not be a dot-file or in a dot-folder, except an artifact's "
        f"folder under .anton/artifacts/: {filename}"
    )
    policy = cell_sandbox_of(getattr(session, "_scratchpads", None))
    try:
        target = Path(os.path.normpath(_image_path(session, filename, policy)))
    except PermissionError:
        # A `.anton` path other than the artifacts, drafts, uploads and output folder.
        return dot_folder
    except (OSError, RuntimeError, ValueError) as exc:
        return f"invalid filename '{filename}': {exc}"
    _, artifacts = _image_roots(session)
    roots = file_access.read_roots(session=session)
    checkouts = (roots.base,) if roots.project is None else file_access.assigned_worktrees(session=session)
    staging = artifact_staging_root_of(session)
    if staging is not None and artifacts is not None:
        inside = _relative_inside(target, staging)
        if inside is not None and inside.parts and not store.is_staged(inside.parts[0]):
            # A staging path from an earlier turn, or a cell's copy of a shared
            # artifact: that artifact is in the shared folder.
            target = artifacts.joinpath(*inside.parts)
        inside = _relative_inside(target, artifacts)
        if inside is not None and inside.parts and store.is_staged(inside.parts[0]):
            target = staging.joinpath(*inside.parts)
    if not target.name or not target.stem:
        return f"filename must end in a file name: {filename}"
    # Staging first: it lies inside the workspace, whose dot-folders are refused.
    for root, is_artifacts in ((staging, True), (artifacts, True), *((checkout, False) for checkout in checkouts)):
        if root is None:
            continue
        rel = _relative_inside(target, root)
        if rel is None or not rel.parts:
            continue
        directory = root.joinpath(*rel.parts[:-1])
        if is_artifacts:
            if len(rel.parts) < 2:
                return f"name an artifact's folder and a file in it, as in .anton/artifacts/<slug>/image.png: {filename}"
            if any(part.startswith(".") for part in rel.parts):
                return f"filename may not be a dot-file or in a dot-folder: {filename}"
            if store.read_metadata(rel.parts[0]) is None:
                return (
                    f"there is no artifact '{rel.parts[0]}': register it with create_artifact "
                    "first, or pass a bare file name to save the image as an artifact of its own."
                )
            return _ImageDestination(directory, root, target.stem, rel.parts[0])
        if any(part.startswith(".") for part in rel.parts):
            return dot_folder
        return _ImageDestination(directory, root, target.stem, None)
    if roots.project is None:
        return f"filename must be inside the project: {filename}"
    rel = _relative_inside(target, roots.project)
    if rel is not None and rel.parts:
        if any(part.startswith(".") for part in rel.parts):
            return dot_folder
        instead = file_access.checkout_instead(resolved=roots.project.resolve() / rel, roots=roots, verb="write")
        if instead is not None:
            return instead
    named = ", ".join(str(checkout) for checkout in checkouts)
    return f"filename must be inside this chat's checkouts ({named}): {filename}"


def _narrowed_host(session: "ChatSession", policy: "CellSandbox | None") -> bool:
    """Whether a host narrowed this session's tool set (the cloud pod), which
    holds the image tools' reads to what `read_text_file` may read there.

    The desktop passes no allowlist, and under a Landlock policy the person's
    own grants hold those reads instead.
    """
    return policy is None and getattr(session, "_tool_allowlist", None) is not None


def _image_refusal(
    path: Path, *, roots: file_access.ReadRoots, reader: "ReadPolicy | None", narrowed: bool
) -> "str | None":
    """Why `read_image` or a reference image may not read `path`, resolved, or None.

    On a narrowed host (`_narrowed_host`), what `read_text_file` refuses.
    Elsewhere these tools read any file the person's cells may read, as in an
    ordinary desktop chat, and a chat with checkouts of its own refuses only
    the Project checkout's files (`file_access.project_refusal`).
    """
    if not narrowed:
        return file_access.project_refusal(path, roots=roots)
    reason = file_access.read_refusal(path, workspace=roots.base, owned_roots=roots.owned, project=roots.project)
    return file_access.under_policy(reason, path, reader, outside=roots.outside)


def _image_references(session: "ChatSession", raw: object) -> "tuple[list, str | None]":
    """The `reference_images` argument read into `ReferenceImage`s, or an error.

    Resolved like `read_image` resolves its path: in this turn's checkout
    (`_checkout_path`), `~` as the person's cells see it, under a sandbox
    policy only what their cells may read, and in a chat the host gave
    checkouts of its own, what `_image_refusal` admits.
    """
    from anton.core.llm.images import MAX_REFERENCE_IMAGES, load_reference_image

    if raw is None or raw == "" or raw == []:
        return [], None
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        return [], "reference_images must be a list of image file paths."
    texts = [item.strip() for item in raw if item.strip()]
    if len(texts) > MAX_REFERENCE_IMAGES:
        return [], f"at most {MAX_REFERENCE_IMAGES} reference images can be passed, not {len(texts)}."
    policy = cell_sandbox_of(getattr(session, "_scratchpads", None))
    reader = read_policy_of(getattr(session, "_scratchpads", None))
    narrowed = _narrowed_host(session, policy)
    roots = file_access.read_roots(session=session)
    refs = []
    for text in texts:
        try:
            path = _image_path(session, text, policy).resolve()
        except PermissionError as exc:
            return [], f"access denied: {exc}"
        except (OSError, RuntimeError, ValueError) as exc:
            return [], f"invalid path '{text}': {exc}"
        if reader is not None and not reader.allows_read(path):
            return [], (
                f"access denied: {text} is outside the files this conversation may read. "
                "If the user wants it edited, ask them to attach it to the conversation."
            )
        if roots.project is not None:
            reason = _image_refusal(path, roots=roots, reader=reader, narrowed=narrowed)
            if reason == file_access.REFUSED_CHECKOUT:
                instead = file_access.checkout_instead(resolved=path, roots=roots)
                if instead is not None:
                    return [], instead
                reason = roots.outside
            if reason is not None:
                return [], f"access denied: {text} is {reason}."
        try:
            refs.append(load_reference_image(path, nofollow=reader is not None))
        except ValueError as exc:
            return [], f"reference image {text}: {exc}."
    return refs, None


async def handle_generate_image(session: "ChatSession", tc_input: dict):
    """Generate (or, with `reference_images`, edit) one image and save it
    (ENG-4024): as a new `image` artifact, or where `filename` says — in an
    existing artifact's folder, or elsewhere in the project.

    An async generator: a progress line while the provider works, then the
    `ToolOutcome`. The result is JSON naming the saved file, never the image
    itself — base64 in a tool result would fill the context with nothing the
    model can read. Its `path` is relative to the project root, the form
    Cowork reads a file by; `ChatSession` relays the same JSON to the host as
    a `StreamToolResult` so the picture can show inline.

    Refused before any request when the turn has made `max_images_per_turn`
    images already, or when `filename` names a place it may not write.
    """
    from anton.core.llm.images import (
        DEFAULT_MAX_IMAGES,
        ImageGenerationError,
        file_stem,
        image_title,
        normalize_quality,
        normalize_size,
        output_format_for,
        usage_summary,
        write_new_image_file,
    )
    import asyncio

    from anton.core.llm.provider import ProviderAuthError
    from anton.core.tools.progress import ToolProgress

    prompt = tc_input.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        yield ToolOutcome(content="Error: prompt is required.", ok=False, reason="missing_name")
        return
    prompt = prompt.strip()
    filename = tc_input.get("filename")
    filename = filename.strip() if isinstance(filename, str) and filename.strip() else None
    try:
        size = normalize_size(tc_input.get("size"))
        quality = normalize_quality(tc_input.get("quality"))
        output_format = output_format_for(filename)
    except ValueError as exc:
        yield ToolOutcome(content=f"Error: {exc}.", ok=False, reason="invalid_type")
        return

    store = resolve_artifact_store(session)
    if store is None:
        yield ToolOutcome(
            content="Error: no project is bound to this session, so there is nowhere to save an image.",
            ok=False, reason="store_unavailable",
        )
        return

    destination = _image_destination(session, store, filename)
    if isinstance(destination, str):
        yield ToolOutcome(content=f"Error: {destination}", ok=False, reason="invalid_path")
        return
    theirs = store.read_metadata(destination.slug) if destination.slug is not None else None
    refusal = read_only_refusal(store, theirs, tool="generate_image")
    if refusal is not None:
        yield refusal
        return

    limit = getattr(session, "_max_images_per_turn", DEFAULT_MAX_IMAGES)
    used = getattr(session, "_images_this_turn", 0)
    if used >= limit:
        yield ToolOutcome(
            content=(
                f"Error: no image was made. This turn already asked for {used} image(s), the most "
                f"one turn may (ANTON_MAX_IMAGES_PER_TURN={limit}), so no request was sent. Finish "
                "with the images you have and tell the user; they can ask for more in their next message."
            ),
            ok=False, reason="image_limit",
        )
        return

    # Off the event loop: a reference image can be tens of megabytes, and the
    # host serves other turns from this loop.
    refs, ref_error = await asyncio.to_thread(
        _image_references, session, tc_input.get("reference_images")
    )
    if ref_error is not None:
        yield ToolOutcome(content=f"Error: {ref_error}", ok=False, reason="invalid_path")
        return
    # Counted before the call: a refused or failed request may still be billed,
    # and a loop of refusals must hit the cap too.
    with contextlib.suppress(AttributeError):
        session._images_this_turn = used + 1

    llm = session._llm
    model = await llm.resolve_image_model()
    yield ToolProgress(f"{'Editing an image' if refs else 'Generating an image'} with {model}")
    try:
        result = await llm.generate_image(
            prompt=prompt,
            size=size,
            quality=quality,
            output_format=output_format,
            reference_images=refs,
            model=model,
        )
    except ImageGenerationError as exc:
        yield ToolOutcome(
            content=f"Error: {exc}",
            ok=False, reason=_IMAGE_FAILURE_REASONS.get(exc.code, "image_failed"),
        )
        return
    except ProviderAuthError as exc:
        yield ToolOutcome(
            content=f"Error: {exc} No image was made; tell the user to check their sign-in or API key.",
            ok=False, reason=_IMAGE_FAILURE_REASONS["auth"],
        )
        return

    title = image_title(filename, prompt)
    new_artifact = destination.directory is None
    if new_artifact:
        stem = file_stem(filename, prompt)
        artifact = store.create(
            name=title,
            description=(("Edited image: " if refs else "Generated image: ") + prompt)[:500],
            type="image",
            primary=f"{stem}.{result.extension}",
        )
        slug = artifact.slug
        root, directory = store.root_for(slug)
    else:
        slug = destination.slug
        directory, root = destination.directory, destination.root
        stem = file_stem(destination.stem, prompt)
    try:
        saved = write_new_image_file(result.data, directory, stem, result.extension, root=root)
    except (OSError, ValueError) as exc:
        if new_artifact:
            from anton.utils.nofollow import rmtree_nofollow

            with contextlib.suppress(OSError, ValueError):
                rmtree_nofollow(root, directory)
        yield ToolOutcome(
            content=f"Error: the image was generated but could not be saved: {exc}",
            ok=False, reason="image_failed",
        )
        return
    if slug is not None:
        _track_artifact(
            session, store, slug,
            summary=f"Generated image: {title}" if new_artifact else f"Added image {saved.name}",
        )

    payload: dict = {
        "status": "generated",
        # Relative to the project root, so a host can read it by that path;
        # `absolute_path` is what this process's tools and cells open.
        "path": _project_path(session, saved),
        "absolute_path": str(saved),
        "artifact_slug": slug,
        "mime_type": result.mime_type,
        "width": result.width,
        "height": result.height,
        "bytes": len(result.data),
        "model": result.model,
        "usage": usage_summary(result.usage),
        "images_left_this_turn": max(0, limit - used - 1),
    }
    if refs:
        payload["edited_from"] = [ref.name for ref in refs]
    if result.revised_prompt:
        payload["revised_prompt"] = result.revised_prompt
    if new_artifact:
        where = f"Saved as the image artifact `{slug}`, which the user can open."
    elif slug is not None:
        where = (
            f"Saved in the folder of artifact `{slug}`: reference it from that artifact by its "
            f"path inside the folder ({saved.relative_to(store.folder_for(slug)).as_posix()})."
        )
    elif file_access.read_roots(session=session).project is not None:
        where = f"Saved in this chat's checkout, {root}."
    else:
        where = "Saved in the project."
    payload["note"] = (
        f"{where} The picture is not in your context: describe it from your prompt, or "
        "read_image `absolute_path` if you must check it. To use it in a page generate_artifact "
        "builds, pass `absolute_path` in its `attachments`."
    )
    yield ToolOutcome(content=json.dumps(payload), ok=True)


def _expand_home(file_path: str, policy: "CellSandbox | None") -> Path:
    """`file_path` with `~` expanded to the HOME the person's cells run with.

    Under a policy the process HOME is the server's, which holds every
    person's space; the cell's HOME is the policy's. Without one, `~` is the
    process HOME as before.
    """
    if policy is not None and (file_path == "~" or file_path.startswith("~/")):
        return policy.home_dir / file_path[1:].lstrip("/")
    return Path(file_path).expanduser()


def _checkout_path(*, session: "ChatSession", path: Path) -> Path:
    """`path`, a relative path, as an absolute path in this turn's checkout, unresolved.

    The checkout is the Project, or in a chat the host gave checkouts of its
    own, the first of them. `.anton/artifacts/...` names the artifacts root
    wherever it is (a cloud pod mounts it outside its workspace). In a chat
    with checkouts of its own, `.anton/skill_drafts/...`, `.anton/uploads/...`
    and, when the cells' output folder is there (`file_access.read_roots`),
    `.anton/output/...` name the Project's folders too. Any other `.anton`
    path there, a `..` in one of these, or a link out of its folder raises
    PermissionError, so other `.anton` data, memory among it, stays private
    to its own tools.
    """
    roots = file_access.read_roots(session=session)
    _, artifacts = _image_roots(session)
    parts = Path(str(path).replace("\\", "/")).parts
    if roots.project is None:
        if artifacts is not None and parts[: len(_PROJECT_ARTIFACTS)] == _PROJECT_ARTIFACTS:
            return map_pad_path(
                str(path), artifacts_root=artifacts, staging_root=artifact_staging_root_of(session),
                workspace=roots.base,
            )
        return roots.base / path
    if parts[:1] != (".anton",):
        return roots.base / path
    project = roots.project
    output = project / ".anton" / "output"
    directories = {
        _PROJECT_ARTIFACTS: artifacts,
        (".anton", "skill_drafts"): project / ".anton" / "skill_drafts",
        (".anton", "uploads"): project / ".anton" / "uploads",
        (".anton", "output"): output if output in roots.owned else None,
    }
    target = project.joinpath(*parts)
    root = directories.get(parts[:2])
    if root is not None:
        target = root.joinpath(*parts[2:])
    elif artifacts is not None and target.is_relative_to(artifacts):
        root = artifacts
    if root is not None and ".." not in parts and file_access.project_input_root(project=project, root=root):
        if target.resolve().is_relative_to(root.resolve()):
            return target
    raise PermissionError("This path is outside the Project's readable artifacts, drafts, uploads and output folder.")


def _line_arg(value) -> "int | None":
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("a line number cannot be a boolean")
    # `int(2.5)` is 2: a fractional line number would silently read another range.
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("a line number must be a whole number")
    return int(value)


def _flag(value) -> bool:
    # `bool("false")` is True, and a model or gateway may send the flag as a
    # string or a number.
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    return isinstance(value, str) and value.strip().lower() in ("true", "1")


def _shown_path(path: Path, display_root: "Path | None") -> str:
    """`path` as the result names it: relative to `display_root` when inside it."""
    if display_root is None:
        return str(path)
    roots = [display_root]
    try:
        roots.append(display_root.resolve())
    except (OSError, RuntimeError):
        pass
    for root in roots:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            continue
    return str(path)


async def handle_read_text_file(
    session: "ChatSession", tc_input: dict, *, display_root: "Path | None" = None
) -> ToolOutcome:
    """Read a text file the access policy allows, as a range of lines.

    Writes nothing: reading an artifact is not attributed to the turn.
    `display_root`: name files inside it relative to it in the header and in
    errors (the artifact generator passes its folder).
    """
    import asyncio

    raw = tc_input.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return ToolOutcome(content="Error: `path` is required.", ok=False, reason="missing_path")
    # Resolving the path, the policy check and the read all touch the
    # filesystem, which on a network mount is too slow for the event loop.
    return await asyncio.to_thread(_read_text_file, session, raw.strip(), tc_input, display_root)


def _read_text_file(
    session: "ChatSession", raw: str, tc_input: dict, display_root: "Path | None"
) -> ToolOutcome:
    import stat

    from anton.core.tools import text_file

    roots = file_access.read_roots(session=session)
    policy = cell_sandbox_of(getattr(session, "_scratchpads", None))
    reader = read_policy_of(getattr(session, "_scratchpads", None))
    try:
        path = _expand_home(raw, policy)
        if not path.is_absolute():
            path = _checkout_path(session=session, path=path)
        resolved = path.resolve()
    except PermissionError as exc:
        return ToolOutcome(content=f"Error: access denied: {exc}", ok=False, reason="access_denied")
    except (ValueError, RuntimeError, OSError) as exc:
        return ToolOutcome(
            content=f"Error: invalid path {raw!r}: {exc}", ok=False, reason="invalid_path"
        )
    shown = _shown_path(path, display_root)

    refusal = file_access.under_policy(
        file_access.read_refusal(resolved, workspace=roots.base, owned_roots=roots.owned, project=roots.project),
        resolved, reader, outside=roots.outside,
    )
    if refusal == file_access.REFUSED_CHECKOUT:
        _log.debug("read_text_file refused %s: %s", resolved, refusal)
        instead = file_access.checkout_instead(resolved=resolved, roots=roots)
        if instead is not None:
            return ToolOutcome(content=f"Error: {instead}", ok=False, reason="access_denied")
        refusal = roots.outside
    if refusal is not None:
        _log.debug("read_text_file refused %s: %s", resolved, refusal)
        resolved_shown = _shown_path(resolved, display_root)
        # Under a policy the target can be another person's file: name only
        # the path as given.
        same = resolved_shown == shown or policy is not None
        where = shown if same else f"{shown} (it resolves to {resolved_shown})"
        message = f"Error: access denied: {where} is {refusal}."
        if refusal == roots.outside:
            message += (
                " If the user wants you to use this file, ask them to attach it"
                " to the conversation."
            )
        return ToolOutcome(content=message, ok=False, reason="access_denied")

    try:
        mode = resolved.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return ToolOutcome(content=f"Error: file not found: {shown}", ok=False, reason="path_not_found")
    except OSError as exc:
        return ToolOutcome(content=f"Error: cannot read {shown}: {exc}", ok=False, reason="read_failed")
    if not stat.S_ISREG(mode):
        return ToolOutcome(content=f"Error: {shown} is not a file.", ok=False, reason="not_a_file")

    try:
        start_line = _line_arg(tc_input.get("start_line"))
        end_line = _line_arg(tc_input.get("end_line"))
    except (TypeError, ValueError, OverflowError):
        return ToolOutcome(
            content="Error: `start_line` and `end_line` must be integers.",
            ok=False, reason="invalid_range",
        )

    try:
        # Under a read policy the approved path is read once, without following
        # a link at it or above it and only as a lone regular file, so a name
        # swapped after the check can't put another file in its place.
        data = None
        if reader is not None:
            try:
                data = read_bytes_nofollow(resolved.anchor, resolved, limit=text_file.MAX_FILE_BYTES)
            except OSError as exc:
                if exc.errno == errno.EFBIG:
                    raise text_file.FileTooLargeError from exc
                raise
        result = text_file.read_text_range(
            resolved, shown, start_line, end_line,
            line_numbers=_flag(tc_input.get("line_numbers")), data=data,
        )
    except text_file.FileTooLargeError:
        limit_mb = text_file.MAX_FILE_BYTES // (1024 * 1024)
        return ToolOutcome(
            content=f"Error: {shown} is larger than {limit_mb} MB. Read the part you need in the scratchpad.",
            ok=False, reason="file_too_large",
        )
    except text_file.NotTextError:
        return ToolOutcome(
            content=f"Error: {shown} is not a UTF-8 text file. Read it in the scratchpad.",
            ok=False, reason="not_text",
        )
    except text_file.InvalidRangeError as exc:
        return ToolOutcome(content=f"Error: {exc}.", ok=False, reason="invalid_range")
    except OSError as exc:
        return ToolOutcome(content=f"Error: cannot read {shown}: {exc}", ok=False, reason="read_failed")

    _log.debug(
        "read_text_file %s lines %d-%d of %d",
        resolved, result.first, result.last, result.total_lines,
    )
    return ToolOutcome(content=result.render(), ok=True)


# ---------------------------------------------------------------------------
# select_path — interactive file/folder disambiguation
# ---------------------------------------------------------------------------

# Hard caps keep the picker fast and the prompt readable: never offer more
# than _SELECTION_MAX_CANDIDATES options, and stop walking a glob after
# _SELECTION_SCAN_LIMIT entries so a `**` pattern on a huge tree can't stall.
_SELECTION_MAX_CANDIDATES = 50
_SELECTION_SCAN_LIMIT = 5000


def _selection_root(session: "ChatSession") -> "Path":
    """The default directory when searching the session's assigned checkouts."""
    return file_access.read_roots(session=session).base.resolve()


def _is_within(root: "Path", candidate: "Path") -> bool:
    """True when *candidate* is inside *root* — the path-traversal guard."""
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _collect_selection_candidates(tc_input: dict, root: Path, kind: str, *, other_roots: tuple[Path, ...] = ()) -> list[Path]:
    """Resolve candidate paths: confined to *root*, deduped, kind-filtered, capped.

    Prefers the model's explicit ``candidates`` list; otherwise globs
    ``pattern`` (under an optional ``base_dir``). The private ``.anton``
    workspace is never exposed.
    """
    seen: set[Path] = set()
    found: list[Path] = []
    allowed_roots = (root, *(p.resolve() for p in other_roots))

    def consider(path: Path) -> bool:
        """Add *path* if it qualifies. Returns False once the cap is hit."""
        if len(found) >= _SELECTION_MAX_CANDIDATES:
            return False
        resolved = path.resolve()
        owner = next((r for r in allowed_roots if _is_within(r, resolved)), None)
        if resolved in seen or owner is None or not resolved.exists():
            return True
        if ".anton" in resolved.relative_to(owner).parts:
            return True
        if (kind == "file" and not resolved.is_file()) or (kind == "folder" and not resolved.is_dir()):
            return True
        seen.add(resolved)
        found.append(resolved)
        return True

    explicit = tc_input.get("candidates")
    if isinstance(explicit, list) and explicit:
        for raw in explicit:
            if not isinstance(raw, str) or not raw.strip():
                continue
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            if not consider(candidate):
                break
    else:
        pattern = (tc_input.get("pattern") or "").strip()
        if pattern:
            base_dir = (tc_input.get("base_dir") or "").strip()
            search_root = root
            if base_dir:
                rel = Path(base_dir).expanduser()
                search_root = (rel if rel.is_absolute() else root / rel).resolve()
            if any(_is_within(r, search_root) for r in allowed_roots):
                for scanned, match in enumerate(search_root.glob(pattern)):
                    if scanned >= _SELECTION_SCAN_LIMIT or not consider(match):
                        break

    found.sort(key=lambda p: str(p).lower())
    return found


def _selection_option(path: "Path", root: "Path"):
    """One picker entry for *path*, labelled relative to the project root."""
    from anton.core.interaction.elicit import AskOption

    try:
        label = str(path.relative_to(root))
    except ValueError:
        label = str(path)
    return AskOption(
        value=str(path),
        label=label,
        kind="folder" if path.is_dir() else "file",
    )


def _chosen_path(answer) -> "str | None":
    """The single path an ``AskAnswer`` carries, or None if there is none."""
    if answer.status != "answered":
        return None
    if answer.values:
        return answer.values[0]
    return (answer.text or "").strip() or None


def _path_answer_failure(answer) -> "str | None":
    """Map a non-``answered`` outcome onto ``select_path``'s own status, or None.

    Collapsing every failure into ``cancelled`` would tell the model "the user
    dismissed the picker" when the user was never asked — the per-turn question
    budget was spent, the question timed out, or no host could render it. The
    model's documented reaction to ``cancelled`` is to ask how to proceed, so a
    false ``cancelled`` costs a turn on a question nobody ever saw.
    """
    if answer.status == "answered":
        return None
    if answer.status == "cancelled":
        return _status(
            "cancelled",
            "The user dismissed the picker without choosing. Ask how they would like to proceed.",
        )
    if answer.status == "unavailable":
        return _status(
            "picker_unavailable",
            "An interactive picker is unavailable here; ask the user for the path in plain text.",
        )
    if answer.status == "limit":
        return _status(
            "error",
            "Too many questions this turn; choose a path yourself and state which you picked, "
            "or ask in plain text.",
        )
    return _status("error", f"The picker did not return a selection ({answer.status}).")


def _browse_start_dir(tc_input: dict, root: "Path") -> "Path":
    """Resolve the browse-mode starting directory (defaults to the project root)."""
    raw = (tc_input.get("start_dir") or "").strip()
    if not raw:
        return root
    start = Path(raw).expanduser()
    if not start.is_absolute():
        start = root / start
    start = start.resolve()
    return start if start.is_dir() else root


def _status(status: str, message: str = "", **extra) -> str:
    """Serialize a select_path tool result, omitting an empty message."""
    return json.dumps({"status": status, **({"message": message} if message else {}), **extra})


def _needs_confirmation(candidate: "Path", label: str) -> str:
    """The model-supplied candidate cannot be silently accepted and no
    confirmation card can render on this host: hand the decision back."""
    return _status(
        "needs_confirmation",
        f"You supplied '{label}' as the only candidate — that is your guess, not "
        "the user's choice, so it was not accepted. Ask the user to confirm it "
        "before using it, and do not present it as chosen or connected until "
        "they do. If they asked for a file or folder outside the project, no "
        "path inside the project is an answer: tell them plainly that this host "
        "cannot reach paths outside the project, and ask them to attach the "
        "relevant files to the conversation.",
        candidates=[str(candidate)],
    )


async def _confirm_single_candidate(
    session: "ChatSession", candidate: "Path", root: "Path", timeout_s: "int | None"
) -> str:
    """Confirm a model-supplied single candidate with the user (ENG-1852).

    A lone entry in ``candidates`` is the model's own guess echoed back, not a
    discovery: in a fresh project exactly one directory exists (``skills``), so
    silently resolving it reported folders nobody chose as connected — to the
    first-run prompt "give you access to a folder on my computer", no less.
    Confirmation is enforced here rather than in the prompt, because the model
    already narrates such guesses as decisions ("I'll use it as the folder").

    Renders a yes/no choice card (supported on every cowork host, which has no
    path picker). Where no card can render either, returns
    ``needs_confirmation`` so the model must ask in plain text.
    """
    from anton.core.interaction.elicit import AskOption, AskRequest, elicit

    try:
        label = str(candidate.relative_to(root))
    except ValueError:
        label = str(candidate)
    noun = "folder" if candidate.is_dir() else "file"
    request = AskRequest(
        prompt=f"Only one candidate was found — use this {noun}?",
        kind="choice",
        timeout_s=timeout_s,
        options=(
            AskOption(value="yes", label=f"Yes — use {label}", kind=noun, style="primary"),
            AskOption(value="no", label="No — that's not it"),
        ),
    )
    try:
        answer = await elicit(session, f"path:{uuid.uuid4().hex}", request)
    except Exception as exc:  # noqa: BLE001 — the card is host code
        _log.warning("select_path confirmation elicitor failed: %s", exc, exc_info=True)
        return _status("error", f"Selection failed: {exc}")
    if answer.status == "unavailable":
        return _needs_confirmation(candidate, label)
    if answer.status == "cancelled":
        return _status(
            "cancelled",
            "The user dismissed the confirmation without choosing. Ask how they "
            "would like to proceed.",
        )
    if answer.status == "limit":
        return _status(
            "error",
            "Too many questions this turn; do not use the candidate without the "
            "user's confirmation — ask in plain text.",
        )
    if answer.status != "answered":
        return _status("error", f"The confirmation did not return an answer ({answer.status}).")
    typed = (answer.text or "").strip()
    if "yes" in answer.values:
        # Deliberately NOT auto_resolved: the user confirmed this path.
        return _status(
            "resolved",
            f'The user added: "{typed}"' if typed else "",
            path=str(candidate),
        )
    if typed and "no" not in answer.values:
        # A free-typed reply is not a decline the user made — it may even be
        # the word "yes" — so assert nothing; hand it over verbatim. Parsing
        # typed affirmations here would be a worse failure than one re-ask.
        return _status(
            "cancelled",
            f'The user typed a reply instead of choosing an option: "{typed}". '
            f"'{label}' is not confirmed — do not use it or present it as "
            "connected; act on their reply. If it reads as agreement, call "
            "select_path again for an explicit confirmation. If they want a "
            "file or folder outside the project, tell them plainly that this "
            "host cannot reach it and ask them to attach the relevant files "
            "to the conversation.",
        )
    return _status(
        "cancelled",
        f"The user declined '{label}'. Do not use this path and do not present "
        "it as connected. Ask what they actually meant — and if it is a file or "
        "folder outside the project, tell them plainly that this host cannot "
        "reach paths outside the project, and ask them to attach the relevant "
        "files to the conversation."
        + (f' The user said: "{typed}"' if typed else ""),
    )


def _finalize_browse_choice(chosen: "str | None", kind: str, root: "Path") -> str:
    """Validate a browse-mode pick: any existing path of the requested kind."""
    if chosen is None:
        return _status("cancelled", "The user dismissed the picker without choosing. Ask how they would like to proceed.")
    path = Path(chosen).expanduser()
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        return _status("invalid", "The selected path no longer exists.")
    if kind == "file" and not path.is_file():
        return _status("invalid", "A folder was selected but a file was expected.")
    if kind == "folder" and not path.is_dir():
        return _status("invalid", "A file was selected but a folder was expected.")
    return _status("resolved", path=str(path.resolve()))


async def handle_select_path(session: "ChatSession", tc_input: dict) -> str:
    """Have the user choose a file/folder; return the chosen path as JSON.

    Two modes, chosen automatically from the inputs:

    * **browse** — no ``candidates``/``pattern`` given: the location is unknown,
      so the user navigates a picker to locate it. Use this instead of asking
      the user to type or paste a path. **Host-gated:** only reachable where an
      elicitor supports ``kind="path"``. Elsewhere — every cowork session today
      — it returns ``picker_unavailable`` pointing at attachment, and the model
      is not offered browse at all, because ``session.py`` registers
      ``SELECT_PATH_TOOL_PICK_ONLY`` there (ENG-1357).
    * **pick** — ``candidates`` or ``pattern`` given: disambiguate concrete
      matches within the project. A single *pattern* match auto-resolves and
      zero matches reports "no matches"; a single model-supplied candidate is
      confirmed with the user first (ENG-1852) — via the path picker where one
      renders, a yes/no choice card elsewhere, or ``needs_confirmation`` when
      neither can.

    The result is fed back as the tool result, so the agent continues without a
    separate user message.
    """
    from anton.core.interaction.elicit import AskRequest, elicit

    prompt = (tc_input.get("prompt") or "Select a file or folder.").strip()
    kind = (tc_input.get("kind") or "any").strip().lower()
    if kind not in ("file", "folder", "any"):
        kind = "any"

    root = _selection_root(session)
    elicitor = getattr(session, "elicitor", None)
    # Early-out only: elicit() re-checks kind support itself and answers
    # "unavailable" (mapped to picker_unavailable below) if this check were
    # ever removed or bypassed, so this is not the sole guard.
    can_pick = elicitor is not None and "path" in getattr(elicitor, "supported_kinds", ())
    timeout_s = getattr(elicitor, "timeout_s", None)
    has_candidates = isinstance(tc_input.get("candidates"), list) and bool(tc_input.get("candidates"))
    has_pattern = bool((tc_input.get("pattern") or "").strip())

    # ── browse — locate an unspecified path ──────────────────────────────
    if not has_candidates and not has_pattern:
        if not can_pick:
            # NOT "ask for the path in plain text" (ENG-1357). Browse means the
            # file's location is unknown, so it is very likely outside the
            # project — and every host that lands here forbids reading files
            # that are neither in the project nor attached, so a typed path is
            # unusable even when the user supplies it. Naming the one route
            # that works matters: with no legitimate exit offered, the model
            # fabricated the user's data instead of asking.
            return _status(
                "picker_unavailable",
                "This host cannot render a file browser. Ask the user to attach the "
                "file to the conversation — that is how they grant you access to a "
                "file outside the project. Do not ask them to type or paste a path, "
                "and do not proceed with invented or example data in its place.",
            )
        request = AskRequest(
            prompt=prompt,
            kind="path",
            timeout_s=timeout_s,
            path_kind=kind,
            path_mode="browse",
            root=str(_browse_start_dir(tc_input, root)),
        )
        try:
            answer = await elicit(session, f"path:{uuid.uuid4().hex}", request)
        except Exception as exc:  # noqa: BLE001 — the picker is host code
            _log.warning("select_path elicitor failed: %s", exc, exc_info=True)
            return _status("error", f"Selection failed: {exc}")
        failure = _path_answer_failure(answer)
        if failure is not None:
            return failure
        browse_root = Path(request.root) if request.root else root
        return _finalize_browse_choice(_chosen_path(answer), kind, browse_root)

    # ── pick — disambiguate concrete candidates within the project ───────
    candidates = _collect_selection_candidates(
        tc_input, root, kind, other_roots=file_access.assigned_worktrees(session=session),
    )
    if not candidates:
        # The browse suggestion is only honest where browse can actually run —
        # on a host without a path elicitor it leads straight to
        # picker_unavailable, and "ask in plain text" is unusable for a file
        # outside the project (ENG-1357).
        return _status(
            "no_matches",
            (
                "No match found. Refine the pattern, omit candidates/pattern to let "
                "the user browse, or ask in plain text."
            )
            if can_pick
            else (
                "No match found in the project. Refine the pattern, or — if the file "
                "is not in the project at all — ask the user to attach it to the "
                "conversation. This host has no file browser, and you cannot read a "
                "path the user types."
            ),
        )
    if len(candidates) == 1:
        if not has_candidates:
            # A lone *pattern* match is a genuine discovery — the glob searched
            # the project and found exactly one thing — so resolving it without
            # a prompt is safe. A lone *explicit* candidate is not (ENG-1852):
            # it is the model's own guess echoed back, so it must be confirmed
            # by the user — via the confirmation card below, or by picking it
            # in the path picker where one renders.
            return _status("resolved", auto_resolved=True, path=str(candidates[0]))
        if not can_pick:
            return await _confirm_single_candidate(session, candidates[0], root, timeout_s)
    if not can_pick:
        return _status(
            "picker_unavailable",
            "An interactive picker is unavailable here; ask the user which of these paths they meant.",
            candidates=[str(p) for p in candidates],
        )

    options = tuple(_selection_option(p, root) for p in candidates)
    request = AskRequest(
        prompt=prompt,
        kind="path",
        timeout_s=timeout_s,
        options=options,
        path_kind=kind,
    )
    try:
        answer = await elicit(session, f"path:{uuid.uuid4().hex}", request)
    except Exception as exc:  # noqa: BLE001
        _log.warning("select_path elicitor failed: %s", exc, exc_info=True)
        return _status("error", f"Selection failed: {exc}")
    failure = _path_answer_failure(answer)
    if failure is not None:
        return failure
    chosen = _chosen_path(answer)
    if chosen not in {option.value for option in options}:
        return _status("invalid", "The returned selection was not one of the offered options.")
    return _status("resolved", path=chosen)


# ---------------------------------------------------------------------------
# ask_user — a multiple-choice question answered inside the current turn
# ---------------------------------------------------------------------------


def build_ask_request(tc_input: dict, timeout_s: "int | None"):
    """Parse the tool input into an ``AskRequest``, or None if it is junk.

    Parsing only — the well-formedness rules (option count, uniqueness) live
    in ``validate_request`` so the orchestrator, which builds requests in
    Python and never comes through here, gets them too.
    """
    from anton.core.interaction.elicit import AskOption, AskRequest

    question = (tc_input.get("question") or "").strip()
    if not question:
        return None

    raw_options = tc_input.get("options")
    if not isinstance(raw_options, list) or not raw_options:
        return None
    options = []
    for raw in raw_options:
        if not isinstance(raw, dict):
            return None
        value = (raw.get("value") or "").strip()
        if not value:
            return None
        options.append(
            AskOption(
                value=value,
                label=(raw.get("label") or value).strip(),
                detail=(raw.get("detail") or "").strip(),
            )
        )

    select = (tc_input.get("select") or "one").strip().lower()
    if select not in ("one", "many"):
        return None

    allow_custom = tc_input.get("allow_custom")
    return AskRequest(
        prompt=question,
        kind="choice",
        timeout_s=timeout_s,
        options=tuple(options),
        select=select,
        allow_custom=True if allow_custom is None else bool(allow_custom),
    )


_ASK_USER_UNAVAILABLE = (
    "Interactive questions are unavailable here, or the question was malformed "
    "(it needs 2-20 options with unique values). Ask in plain text instead and "
    "end your turn."
)
_ASK_USER_LIMIT = (
    "Question limit reached for this turn. Do not act on an assumed answer: "
    "ask in plain text and end your turn."
)
# Read by the model in place of an answer. "Proceed on a stated assumption"
# turned an unanswered approval into the approval itself, so both say to stop.
# The card stays answerable after the turn, and the answer comes back as the
# user's next message.
_ASK_USER_UNANSWERED = {
    "timeout": (
        "The user has not answered yet. Do not act on an assumed answer. End "
        "your turn now and say the question is still waiting for them; their "
        "answer will arrive as their next message."
    ),
    "cancelled": (
        "The user skipped this question. Do not act on an assumed answer. End "
        "your turn and say what you need from them to continue."
    ),
}

# The `ToolOutcome.reason` of a question that timed out (from `ask_user` or
# `generate_artifact`), and of an `ask_user` one the user skipped. The text
# above only asks the model to stop, so `ChatSession._stream_and_handle_tools`
# stops the turn itself on either: no later call in the turn runs, and the turn
# ends on `unanswered_question_line`.
QUESTION_TIMED_OUT = "question_timed_out"
QUESTION_SKIPPED = "question_skipped"
UNANSWERED_QUESTION_REASONS = frozenset({QUESTION_TIMED_OUT, QUESTION_SKIPPED})
_UNANSWERED_QUESTION_REASON = {"timeout": QUESTION_TIMED_OUT, "cancelled": QUESTION_SKIPPED}


def unanswered_question_line(question: str, reason: str) -> str:
    """The line a turn ends on when *question* went unanswered.

    anton writes it, not the model, so it names the open question every time.
    """
    if reason == QUESTION_SKIPPED:
        return (
            f'You skipped my question: "{question}", so I\'ve stopped here without '
            "acting on it. Tell me how you'd like to go on."
        )
    return (
        f'I asked: "{question}" and haven\'t had an answer, so I\'ve stopped here '
        "without acting on it. Answer it above when you're ready, and I'll pick up "
        "from there."
    )


def _ask_user_telemetry_settings(session: "ChatSession"):
    """Best-effort settings object for `send_event`, mirroring the pattern
    already used at every other call site (see `anton/tools.py`)."""
    settings = getattr(session, "_settings", None)
    if settings is not None:
        return settings
    try:
        from anton.config.settings import AntonSettings

        return AntonSettings()
    except Exception:
        return None


def _send_ask_user_event(session: "ChatSession", action: str, props: dict) -> None:
    """Fire one telemetry event. Never raises — analytics must not break a turn."""
    try:
        settings = _ask_user_telemetry_settings(session)
        if not settings:
            return
        from anton.analytics import send_event

        send_event(settings, action, **props)
    except Exception:
        pass


async def handle_ask_user(session: "ChatSession", tc_input: dict) -> str | ToolOutcome:
    """Ask the user to choose, and return the answer as the tool result."""
    from anton.core.interaction.elicit import elicit

    elicitor = getattr(session, "elicitor", None)
    request = build_ask_request(
        tc_input, timeout_s=getattr(elicitor, "timeout_s", None)
    )
    if request is None:
        return _status("error", _ASK_USER_UNAVAILABLE)

    # send_event only accepts string extras (see every existing call site).
    props = {"select": request.select, "options": str(len(request.options))}
    _send_ask_user_event(session, "ask_user_asked", props)

    # The question id doubles as the correlation key the host echoes back
    # with the answer. The originating tool_use.id is not visible here
    # (dispatch_tool passes only name + input), so mint one.
    question_id = f"ask:{uuid.uuid4().hex}"
    answer = await elicit(session, question_id, request)
    _send_ask_user_event(session, f"ask_user_{answer.status}", props)

    if answer.status == "limit":
        return _status("error", _ASK_USER_LIMIT)
    if answer.status == "unavailable":
        return _status("error", _ASK_USER_UNAVAILABLE)
    if answer.status in _ASK_USER_UNANSWERED:
        # Tier 1: the question was asked and no answer came back, which is the
        # tool working. The reason is what ends the turn.
        return ToolOutcome(
            content=_status(answer.status, _ASK_USER_UNANSWERED[answer.status]),
            ok=True,
            reason=_UNANSWERED_QUESTION_REASON[answer.status],
            question=request.prompt,
        )

    if answer.status == "answered":
        extra: dict = {}
        if answer.values:
            extra["values"] = list(answer.values)
        if answer.text:
            extra["text"] = answer.text
        return _status("answered", **extra)

    # Explicit rather than a fall-through to "answered": `Elicitor` is a
    # structural Protocol implemented out of tree, so an unlisted status (a
    # host-side typo, a future status) is reachable without touching this
    # repo — and telling the LLM the user answered and chose nothing is the
    # worst failure shape a decision tool has. Same shape as
    # `_path_answer_failure`.
    return _status("error", f"The question did not return an answer ({answer.status}).")
