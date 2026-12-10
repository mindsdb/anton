"""`update_artifact_data`: swap a page's embedded data for fresh data of the same shape.

A scheduled refresh ("update the dashboard with this week's numbers") needs
new data and an unchanged page. `edit_artifact` cannot do it: its editor only
rewrites files and restores the embedded data block on save. Rebuilding with
`generate_artifact` rewrites the page. This tool does only the data:

* the agent queries the source in the scratchpad and saves the result as JSON;
* the tool checks that the JSON has every field the old data had, with the
  same types, and holds no credentials;
* it binds the JSON under the page's existing key, so the page's
  `window.ARTIFACT_DATA["data-…"]` reads keep working, and writes
  `observed-data.json` too;
* it checks the page in a browser where one is available, and puts both
  files back if the check fails.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from anton.core.tools.registry import ToolOutcome

if TYPE_CHECKING:
    from anton.core.artifact_editor.checkers import CheckResult
    from anton.core.artifact_editor.workspace import ArtifactWorkspace
    from anton.core.artifacts import ArtifactStore
    from anton.core.artifacts.models import Artifact
    from anton.core.session import ChatSession

MAX_DATA_BYTES = 4 * 1024 * 1024
HANDOFF = "observed-data.json"
# Problems named in a refusal; the rest are counted.
_MAX_GAPS_SHOWN = 12


def _script_json(html: str, script_id: str):
    match = re.search(
        r'<script\b(?=[^>]*\bid=["\']' + re.escape(script_id) + r'["\'])[^>]*>(.*?)</script\b[^>]*>',
        html, re.S | re.I)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except (ValueError, RecursionError):
        return None


def _kind(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "null"


def _merged(items: list, depth: int = 0):
    """Merge the old rows' fields into one reference, including nested objects and arrays."""
    if depth > 12:
        raise ValueError("The existing data is nested too deeply to compare safely.")
    objects = [item for item in items if isinstance(item, dict)]
    if objects:
        keys = dict.fromkeys(key for item in objects for key in item)
        return {key: _merged([item[key] for item in objects if key in item], depth + 1) for key in keys}
    arrays = [item for item in items if isinstance(item, list)]
    if arrays:
        return [value for item in arrays for value in item]
    return next((item for item in items if item is not None), None)


def shape_gaps(old, new, path: str = "data", depth: int = 0) -> list[str]:
    """Fields every new row must retain, with matching types and container structure.

    New fields, empty arrays and null scalar measures are allowed. A null
    cannot replace an object or array that the page may traverse.
    """
    if depth > 12:
        return [f"{path} is nested too deeply to compare safely"]
    if old is None:
        return []
    if new is None and not isinstance(old, (dict, list)):
        return []
    if _kind(old) != _kind(new):
        return [f"{path} was {_kind(old)}, is now {_kind(new)}"]
    if isinstance(old, dict):
        gaps = []
        for key, value in old.items():
            where = f"{path}.{key}"
            if key not in new:
                gaps.append(f"{where} is missing")
            else:
                gaps += shape_gaps(value, new[key], where, depth + 1)
        return gaps
    if isinstance(old, list) and old and new:
        try:
            reference = _merged(old, depth)
        except ValueError as exc:
            return [f"{path}: {exc}"]
        return [gap for i, item in enumerate(new)
                for gap in shape_gaps(reference, item, f"{path}[{i}]", depth + 1)]
    return []


def _rows(value) -> int:
    """Records in the data: the length of every array of objects, summed."""
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            return len(value)
        return sum(_rows(item) for item in value)
    if isinstance(value, dict):
        return sum(_rows(item) for item in value.values())
    return 0


def _read_data_file(session: "ChatSession", raw: str):
    """(value, None) for the agent's JSON file, or (None, error outcome)."""
    from anton.core.backends.sandbox import cell_sandbox_of
    from anton.core.tools import file_access
    from anton.core.tools.generate_artifact.observed_data import _invalid_constant
    from anton.core.tools.tool_handlers import _expand_home, _read_roots

    base, owned_roots = _read_roots(session)
    policy = cell_sandbox_of(getattr(session, "_scratchpads", None))
    try:
        path = _expand_home(raw, policy)
        if not path.is_absolute():
            path = base / path
        resolved = path.resolve()
    except (ValueError, RuntimeError, OSError) as exc:
        return None, ToolOutcome(f"Error: invalid path {raw!r}: {exc}", ok=False, reason="invalid_path")
    refusal = file_access.under_policy(
        file_access.read_refusal(resolved, workspace=base, owned_roots=owned_roots),
        resolved, policy, outside=file_access.REFUSED_OUTSIDE,
    )
    if refusal is not None:
        return None, ToolOutcome(
            f"Error: access denied: {raw} is {refusal}. Save the data inside the project or the artifact's folder.",
            ok=False, reason="access_denied")
    try:
        with open(resolved, "rb") as handle:
            data = handle.read(MAX_DATA_BYTES + 1)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None, ToolOutcome(f"Error: file not found: {raw}", ok=False, reason="path_not_found")
    except OSError as exc:
        return None, ToolOutcome(f"Error: cannot read {raw}: {exc}", ok=False, reason="read_failed")
    if len(data) > MAX_DATA_BYTES:
        return None, ToolOutcome(
            f"Error: {raw} is larger than {MAX_DATA_BYTES // (1024 * 1024)} MB. Aggregate the data first.",
            ok=False, reason="file_too_large")
    try:
        value = json.loads(data, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        return None, ToolOutcome(f"Error: {raw} is not valid JSON: {exc}", ok=False, reason="invalid_json")
    if not isinstance(value, (dict, list)):
        return None, ToolOutcome(f"Error: {raw} must hold a JSON object or array.", ok=False,
                                 reason="invalid_json")
    return value, None


@dataclass(frozen=True)
class _Refresh:
    """Validated replacement bytes and the originals needed to undo them."""

    workspace: ArtifactWorkspace
    slug: str
    name: str
    page: str
    old: dict | list
    new: dict | list
    changes: dict[str, tuple[bytes, int] | None]
    originals: dict[str, tuple[bytes, int] | None]


def _resolve_refresh_target(store: ArtifactStore, slug: str) -> Artifact | ToolOutcome:
    from anton.core.tools.edit_artifact import _resolve
    from anton.core.tools.tool_handlers import _display_name

    artifact, ambiguous, known = _resolve(store, slug)
    if artifact is None:
        listed = ", ".join(f"`{c.slug}` ({c.name})" for c in (ambiguous or known)[:20])
        if ambiguous:
            text = f"Error: `{slug}` matches several artifacts: {listed}. Call update_artifact_data with one slug."
        elif known:
            text = f"Error: no artifact is called `{slug}`. The artifacts here: {listed}."
        else:
            text = f"Error: no artifact found for `{slug}`, and this workspace has none."
        return ToolOutcome(text, ok=False, reason="artifact_not_found")
    slug = artifact.slug
    name = _display_name(artifact, slug)
    if artifact.type != "html-app":
        return ToolOutcome(
            f"Error: “{name}” is a {artifact.type}; update_artifact_data refreshes only the data embedded in a "
            "page (html-app). Change this artifact's data the way the artifact itself loads it.", ok=False,
            reason="invalid_type")

    return artifact


def _prepare_refresh(
    session: ChatSession, store: ArtifactStore, artifact: Artifact, new: dict | list,
) -> _Refresh | ToolOutcome:
    """Read and validate the existing page, then prepare both replacement files without writing."""
    from anton.core.artifact_editor.workspace import ArtifactWorkspace, WorkspaceError
    from anton.core.backends.sandbox import cell_sandbox_of
    from anton.core.tools.generate_artifact import observed_data, places
    from anton.core.tools.tool_handlers import _display_name

    slug, name = artifact.slug, _display_name(artifact, artifact.slug)
    folder = Path(store.folder_for(slug))
    sandbox = cell_sandbox_of(getattr(session, "_scratchpads", None))
    primary = artifact.primary if artifact.primary and (folder / artifact.primary).is_file() else None
    try:
        ws = ArtifactWorkspace(folder, kind="html-app", primary=primary, sandbox=sandbox)
    except ValueError as exc:
        return ToolOutcome(f"Error: `{slug}` cannot be refreshed this way: {exc}", ok=False, reason="invalid_type")
    page = ws.primary or "index.html"
    try:
        page_raw = ws._read_raw(page)
        handoff_raw = ws._read_raw(HANDOFF)
    except WorkspaceError as exc:
        return ToolOutcome(f"Error: cannot read `{slug}/{page}`: {exc}", ok=False, reason="read_failed")
    if page_raw is None:
        return ToolOutcome(f"Error: `{slug}` has no page `{page}`.", ok=False, reason="no_page")
    html = page_raw[0].decode("utf-8", errors="replace")
    bound = _script_json(html, observed_data.DATA_ID)
    if not isinstance(bound, dict) or not bound:
        return ToolOutcome(
            f"Error: “{name}” embeds no data: its page has no <script id=\"{observed_data.DATA_ID}\"> block, "
            "so its figures are written into the page itself. Rebuild it with generate_artifact to give it new "
            "data.", ok=False, reason="no_embedded_data")
    if len(bound) != 1:
        return ToolOutcome(
            f"Error: “{name}” embeds {len(bound)} datasets ({', '.join(sorted(bound))}); update_artifact_data "
            "replaces a page's only dataset. Rebuild it with generate_artifact.", ok=False,
            reason="several_datasets")
    (key, old), = bound.items()

    gaps = shape_gaps(old, new)
    if gaps:
        shown = gaps[:_MAX_GAPS_SHOWN]
        more = f"\n  and {len(gaps) - len(shown)} more" if len(gaps) > len(shown) else ""
        return ToolOutcome(
            "Error: the new data does not have the shape the page reads, so nothing was changed:\n  "
            + "\n  ".join(shown) + more
            + "\nGive the JSON every field the old data had, with the same types (new fields are fine). Call "
            "read_text_file on the artifact's observed-data.json to see the old shape. If the page must read "
            "different fields, that is a rebuild: use generate_artifact.", ok=False, reason="shape_changed")

    checks = re.search(r'\bid=["\']' + re.escape(observed_data.CHECKS_ID) + r'["\']', html) is not None
    try:
        new_html = observed_data.bind(
            html, {key: new}, places.index({key: new}) if places.needed(html) else None, checks=checks)
    except ValueError as exc:
        return ToolOutcome(f"Error: cannot bind the data into `{slug}/{page}`: {exc}", ok=False,
                           reason="bind_failed")
    wire = json.dumps(new, ensure_ascii=False, indent=2).encode("utf-8")
    # The hand-off is written even where there was none: previous_data()
    # trusts a bound entry that matches it, so a later rebuild keeps the data.
    changes = {
        page: (new_html.encode("utf-8"), page_raw[1]),
        HANDOFF: (wire, handoff_raw[1] if handoff_raw is not None else 0o644),
    }
    originals = {page: page_raw, HANDOFF: handoff_raw}

    return _Refresh(
        workspace=ws, slug=slug, name=name, page=page, old=old, new=new,
        changes=changes, originals=originals,
    )


async def _apply_and_check(
    session: ChatSession, store: ArtifactStore, refresh: _Refresh,
) -> CheckResult | ToolOutcome:
    """Keep the write, check and rollback lifecycle together, including cancellation recovery."""
    from anton.core.artifact_editor.checkers import select_checker
    from anton.core.artifact_editor.workspace import WorkspaceError
    from anton.core.artifacts.page_copies import turn_pages_of
    from anton.core.backends.sandbox import cell_sandbox_of
    from anton.core.tools.edit_artifact import _check_lines
    from anton.core.tools.tool_handlers import PageKey, render_screenshots_refused

    ws, slug, name, page = refresh.workspace, refresh.slug, refresh.name, refresh.page
    changes, originals = refresh.changes, refresh.originals
    sandbox = cell_sandbox_of(getattr(session, "_scratchpads", None))
    turn_pages = turn_pages_of(session)
    previous_html = turn_pages.previous(PageKey(slug=slug, page=page)) if turn_pages is not None else None

    async def restore():
        try:
            await asyncio.to_thread(ws._commit, originals)
        finally:
            with contextlib.suppress(Exception):
                store.rescan_files(slug)

    # Cancelling to_thread does not stop its worker. Wait for the write to
    # settle before restoring, so it cannot overwrite the restored files later.
    commit = asyncio.create_task(asyncio.to_thread(ws._commit, changes))
    try:
        await asyncio.shield(commit)
    except asyncio.CancelledError:
        try:
            await commit
        finally:
            await restore()
        raise
    except (WorkspaceError, OSError) as exc:
        return ToolOutcome(f"Error: cannot write `{slug}`: {exc}. Nothing was changed.", ok=False,
                           reason="write_failed")

    check_error = ""
    try:
        screenshots = not render_screenshots_refused(session)
        checker = select_checker(
            "html-app", slug=slug, cell_sandbox=sandbox, previous_html=previous_html, screenshot=screenshots,
            preview_checker=getattr(session, "_preview_checker", None),
        )
        check = await checker.check(ws, [page])
    except asyncio.CancelledError:
        await restore()
        raise
    except Exception as exc:  # noqa: BLE001 - a broken checker must not leave a half-checked page
        check = None
        check_error = str(exc) or type(exc).__name__

    label = f"{slug}/{page}"
    outcome = SimpleNamespace(check=check)  # what _check_lines reads
    if check is None or check.status == "failed":
        try:
            await restore()
        except (WorkspaceError, OSError) as exc:
            return ToolOutcome(
                f"Error: “{name}” could not be checked and its previous files could not be restored: {exc}. "
                "Do not report the refresh as successful; its files need recovery.", ok=False, reason="write_failed")
        lines = [f"Error: “{name}” could not pass its check with the new data, so its page and data are back as "
                 "they were before this call."]
        lines += _check_lines(outcome, label)
        if check_error:
            lines.append(f"{label} — the page could not be checked: {check_error}.")
        lines.append("Tell the user the refresh could not be applied and what the check found. Do not hand-edit "
                     "the page's data to get around the check.")
        return ToolOutcome("\n".join(lines), ok=False, reason="data_check_failed")

    return check


async def _record_refresh(
    session: ChatSession, store: ArtifactStore, refresh: _Refresh, check: CheckResult, before,
) -> None:
    """Record only a committed refresh, using the existing artifact and page tracking."""
    from anton.core.artifacts.page_copies import turn_pages_of
    from anton.core.tools.tool_handlers import (
        PageKey, _track_artifact, record_page_checks, snapshot_cell_artifacts, track_edits_since,
    )

    slug = refresh.slug
    page_key = PageKey(slug=slug, page=refresh.page)
    turn_pages = turn_pages_of(session)
    with contextlib.suppress(Exception):
        store.rescan_files(slug)
    after = await snapshot_cell_artifacts(session=session, store=store)
    _track_artifact(session, store, slug, summary="Refreshed its data")
    track_edits_since(session, store, before, after=after)
    status = check.status
    if status != "unverified":
        record_page_checks(session, checks={page_key: status})
        if turn_pages is not None and check.comparison is not None:
            with contextlib.suppress(Exception):
                turn_pages.record({page_key: check.comparison}, edited=[page_key])


def _refresh_outcome(refresh: _Refresh, check: CheckResult) -> ToolOutcome:
    from anton.core.tools.edit_artifact import _check_lines

    slug, name, old, new = refresh.slug, refresh.name, refresh.old, refresh.new
    label, outcome = f"{slug}/{refresh.page}", SimpleNamespace(check=check)
    before_rows, after_rows = _rows(old), _rows(new)
    lines = [f"Refreshed the data of “{name}” (`{slug}`): {before_rows} records before, {after_rows} now. "
             "The page itself is unchanged."]
    added = shape_gaps(new, old, "data")
    added = [gap.removesuffix(" is missing") for gap in added if gap.endswith(" is missing")]
    if added:
        lines.append("New fields the page does not read yet: " + ", ".join(added[:_MAX_GAPS_SHOWN])
                     + ". Call edit_artifact only if the user wants them shown.")
    lines += _check_lines(outcome, label)
    lines.append("Tell the user the data is refreshed and the period it now covers. Do not re-read or re-verify "
                 "the files.")
    return ToolOutcome("\n".join(lines), ok=True)


async def handle_update_artifact_data(session: ChatSession, tc_input: dict) -> ToolOutcome:
    """Resolve the target, prepare a refresh, apply it safely, then record its result."""
    from anton.core.tools.generate_artifact import observed_data
    from anton.core.tools.tool_handlers import capture_turn_pages, resolve_artifact_store, snapshot_cell_artifacts

    store = resolve_artifact_store(session)
    if store is None:
        return ToolOutcome("Artifact store unavailable (no workspace bound to this session).", ok=False,
                           reason="store_unavailable")
    slug = str(tc_input.get("slug") or "").strip()
    raw_path = str(tc_input.get("data_file") or "").strip()
    if not slug:
        return ToolOutcome("Error: `slug` (the artifact to refresh) is required.", ok=False, reason="missing_slug")
    if not raw_path:
        return ToolOutcome("Error: `data_file` (the JSON file holding the new data) is required.", ok=False,
                           reason="missing_data_file")
    artifact = _resolve_refresh_target(store, slug)
    if isinstance(artifact, ToolOutcome):
        return artifact
    new, problem = await asyncio.to_thread(_read_data_file, session, raw_path)
    if problem is not None:
        return problem
    if observed_data.credential_bearing(new):
        return ToolOutcome(
            "Error: the new data holds what looks like a credential (a password, token or key field, or a URL "
            "with a password). Remove it from the JSON and call update_artifact_data again; a page's data is "
            "visible to everyone who opens it.", ok=False, reason="data_has_credentials")
    refresh = _prepare_refresh(session, store, artifact, new)
    if isinstance(refresh, ToolOutcome):
        return refresh

    await capture_turn_pages(session, store)
    before = await snapshot_cell_artifacts(session=session, store=store)
    check = await _apply_and_check(session, store, refresh)
    if isinstance(check, ToolOutcome):
        return check
    await _record_refresh(session, store, refresh, check, before)
    return _refresh_outcome(refresh, check)


UPDATE_ARTIFACT_DATA_PROMPT = """REFRESHING AN ARTIFACT'S DATA:
Prefer `update_artifact_data(slug, data_file)` for routine data refreshes of an html-app with one \
embedded dataset when its page should stay unchanged. Query the source yourself in the scratchpad \
and save the result as JSON with the same fields as the artifact's current data (read its \
observed-data.json for the shape; new fields are fine). The tool swaps the data, preserves the page \
and applies the data-binding safeguards and page checks. The page editor cannot query sources \
and preserves embedded data. `generate_artifact` remains available on the existing slug for data \
refreshes as well as broader rebuilds, including when this narrower tool cannot handle the artifact; \
a rebuild may change the page. Fullstack apps read live data from their backend and use the existing \
backend-editing flow. Keep the escaping and credential safeguards when embedding source data."""


def _tool():
    from anton.core.tools.tool_defs import ToolDef

    return ToolDef(
        name="update_artifact_data",
        description=(
            "Replace an existing artifact's embedded data (window.ARTIFACT_DATA) with fresh data you saved "
            "as a JSON file, keeping the page unchanged. Prefer for routine refreshes of an html-app with one "
            "embedded dataset. Refuses data that lacks a field the old data had. "
            "Checks the page and rolls back on failure. For data refreshes only, not for changing how the "
            "page looks or works. generate_artifact remains available for broader updates and rebuilds."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Artifact slug or exact name."},
                "data_file": {
                    "type": "string",
                    "description": "Path of the JSON file holding the new data, saved from the scratchpad.",
                },
            },
            "required": ["slug", "data_file"],
        },
        handler=handle_update_artifact_data,
        prompt=UPDATE_ARTIFACT_DATA_PROMPT,
    )


UPDATE_ARTIFACT_DATA_TOOL = _tool()
