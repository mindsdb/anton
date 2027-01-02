"""`edit_artifact`: change an existing artifact with the artifact editor (ENG-4207).

The agent names the artifact and says what to change; :class:`ArtifactEditor`
makes the change in one patch-writing conversation (usually one model call),
checks the page in a browser when one is available, repairs it once if the
check fails, and puts every file back if it cannot make the change safely.

This handler joins that to the turn's existing page safety net instead of
building a parallel one:

* the turn's copy of each page (`capture_turn_pages`), so the render check
  compares the edited page with how the turn found it;
* the repair accounting (`REPAIR_CELLS`, `_out_of_repairs`, `_page_checks`
  via `record_page_checks`), so an edit of a page whose last check failed is a
  repair, and a page out of repairs is refused here as generate_artifact
  refuses it;
* attribution (`track_edits_since`) and the store's file list
  (`rescan_files`);
* a running live app is relaunched on its new files (`_relaunch_live_apps`),
  and its address is what the render check's URL mode loads;
* outside app slots, a running backend is restarted when its code changed
  (`AppBackend`), before a browser loads the page.

Progress streams while the edit runs: the editor reports by calling a
`Progress` object, a streaming handler reports by yielding, so a queue sits
between them and is drained alongside the work.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from anton.core.artifacts.bundle import multi_file_artifacts_enabled
from anton.core.artifacts.page_checker import page_checker_of
from anton.core.artifacts.preview_policy import preview_policy_of
from anton.core.tools.registry import ToolOutcome

if TYPE_CHECKING:
    from anton.core.artifact_editor.editor import Outcome
    from anton.core.session import ChatSession

_log = logging.getLogger(__name__)

EDITOR_ENV_VAR = "ANTON_ARTIFACT_EDITOR"
ROLE_ENV_VAR = "ANTON_ARTIFACT_EDITOR_ROLE"


def editor_enabled(settings) -> bool:
    """Whether `edit_artifact` is offered: `ANTON_ARTIFACT_EDITOR` (settings first, then the environment)."""
    import os

    value = getattr(settings, "artifact_editor", None)
    if value is None:
        value = os.environ.get(EDITOR_ENV_VAR, "on")
    return str(value).strip().lower() not in ("off", "0", "false", "no")


def editor_role(settings) -> str:
    import os

    value = getattr(settings, "artifact_editor_role", None) or os.environ.get(ROLE_ENV_VAR, "planning")
    return "coding" if str(value).strip().lower() == "coding" else "planning"


class _QueueProgress:
    """The editor's Progress, writing onto a queue the handler drains."""

    def __init__(self, queue: asyncio.Queue) -> None:
        self._queue = queue

    def status(self, text: str) -> None:
        pass  # transient activity lines: the tool's own spinner covers them

    def log(self, text: str) -> None:
        self._queue.put_nowait(text.strip())


async def _run_with_progress(work: asyncio.Task, queue: asyncio.Queue):
    """Yield progress lines as they arrive, until WORK finishes; then whatever is left."""
    from anton.core.tools.progress import ToolProgress

    reader: asyncio.Task | None = asyncio.ensure_future(queue.get())
    try:
        while True:
            done, _ = await asyncio.wait({reader, work}, return_when=asyncio.FIRST_COMPLETED)
            if reader in done:
                yield ToolProgress(reader.result())
                reader = asyncio.ensure_future(queue.get())
            if work in done:
                break
    finally:
        if reader is not None and not reader.done():
            reader.cancel()
    while not queue.empty():
        yield ToolProgress(queue.get_nowait())


def _check_lines(outcome: "Outcome", label: str, *, published: bool = False) -> list[str]:
    check = outcome.check
    if check is None:
        return []
    if check.status == "passed":
        lines = [f"{label} — loaded in a browser ({check.channel}): no problems found."]
    elif check.status == "unverified":
        # Internal: why nothing could load the page here. Not something to relay.
        why = f" ({check.note})" if check.note else ""
        if published:
            # The preview shows the published version, which this edit has not reached yet.
            lines = [f"{label} — the page could not be checked in a browser here{why}."]
        else:
            lines = [f"{label} — the page could not be checked in a browser from here{why}; the user's open "
                     "viewer reloads with the change and shows any errors itself."]
    else:
        lines = [f"{label} — the {check.channel} check failed:"]
        lines += [f"  {finding.line()}" for finding in check.findings[:8]]
    if check.status != "unverified" and check.note:
        lines += [f"{label} — {line}" for line in check.note.splitlines() if line.strip()]
    return lines


def _resolve(store, key: str):
    """(artifact, ambiguous matches, every artifact) for `key`: its slug or id, else what `named` finds.

    Accepting the name the user used saves the agent a list_artifacts round
    when it knows which artifact is meant but not its slug. Only an
    unambiguous match is taken; several come back as candidates.
    """
    artifact = store.open(key)
    if artifact is not None:
        return artifact, [], []
    found, _ = store.find([key])
    if found:
        return store.open(found[0].slug), [], []
    hits, everything = named(store, key)
    if len(hits) == 1:
        return store.open(hits[0].slug), [], everything
    return None, hits, everything


def named(store, key: str):
    """Prefer a full title match, then matching title or slug words, then a subset of title words.
    Return (matches, every artifact) using metadata only, without reconciling against disk.
    """
    def folded(text: str) -> str:
        return unicodedata.normalize("NFC", text.casefold())

    def words(text: str) -> list[str]:
        return re.findall(r"[^\W_]+", text)

    title = folded(key)
    if not title:
        return [], []
    wanted = words(title)
    try:
        folders = sorted(store.iter_folders(), key=lambda item: item[0])
    except OSError:
        return [], []
    titles, exact, loose, everything = [], [], [], []
    for folder_name, _folder in folders:
        meta = store.read_metadata(folder_name)
        if meta is None:
            continue
        everything.append(meta)
        name_title = folded(meta.name)
        if name_title == title:
            titles.append(meta)
            continue
        if not wanted:
            continue
        name = words(name_title)
        base = words(folded(folder_name.rsplit("-", 1)[0]))
        if wanted in (name, base):
            exact.append(meta)
        elif name and (set(name) <= set(wanted) or set(wanted) <= set(name)):
            # "the Customer Survey Results report" for "Customer Survey Results"
            loose.append(meta)
    return titles or exact or loose, everything


async def handle_edit_artifact(session: "ChatSession", tc_input: dict):
    """Change an existing artifact as `task` says. An async generator: progress, then the result."""
    from anton.core.artifact_editor.checkers import select_checker
    from anton.core.artifact_editor.editor import ArtifactEditor
    from anton.core.artifact_editor.workspace import ArtifactWorkspace
    from anton.core.artifacts import live_app_slots
    from anton.core.artifacts.backend_launcher import CONNECTIONS_NEED_APPROVAL, app_backends_reachable
    from anton.core.artifacts.backend_restart import AppBackend
    from anton.core.artifacts.page_copies import turn_pages_of
    from anton.core.backends.sandbox import cell_sandbox_of, read_policy_of
    from anton.core.tools.tool_handlers import (
        REPAIR_CELLS,
        PageKey,
        _display_name,
        _relaunch_live_apps,
        _track_artifact,
        capture_turn_pages,
        images_refused,
        read_only_refusal,
        record_page_checks,
        render_screenshots_refused,
        resolve_artifact_store,
        snapshot_cell_artifacts,
        track_edits_since,
    )

    store = resolve_artifact_store(session)
    if store is None:
        yield ToolOutcome("Artifact store unavailable (no workspace bound to this session).", ok=False,
                          reason="store_unavailable")
        return
    slug = str(tc_input.get("slug") or "").strip()
    task = str(tc_input.get("task") or "").strip()
    if not slug:
        yield ToolOutcome("Error: `slug` (the artifact to change) is required.", ok=False, reason="missing_slug")
        return
    if not task:
        yield ToolOutcome("Error: `task` (what to change, in plain words) is required.", ok=False,
                          reason="missing_task")
        return
    artifact, ambiguous, known = _resolve(store, slug)
    if artifact is None:
        if ambiguous:
            listed = ", ".join(f"`{c.slug}` ({c.name})" for c in ambiguous[:20])
            text = f"Error: `{slug}` matches several artifacts: {listed}. Call edit_artifact again with one slug."
        elif known:
            listed = ", ".join(f"`{c.slug}` ({c.name})" for c in known[:20])
            text = (f"Error: no artifact is called `{slug}`. The artifacts here: {listed}. Call edit_artifact "
                    "again with the right slug.")
        else:
            text = f"Error: no artifact found for `{slug}`, and this workspace has none."
        yield ToolOutcome(text, ok=False, reason="artifact_not_found")
        return
    slug = artifact.slug
    refusal = read_only_refusal(store, artifact, tool="edit_artifact")
    if refusal is not None:
        yield refusal
        return
    spent = getattr(session, "_out_of_repairs", None)
    out_of_repairs = sorted(key.page for key in spent if key.slug == slug) if isinstance(spent, set) else []
    if out_of_repairs:
        pages = ", ".join(f"`{slug}/{page}`" for page in out_of_repairs)
        yield ToolOutcome(
            f"Error: `{slug}` has a page with no repair cells left this turn ({pages}). Do not edit it again this "
            "turn: tell the user what its last browser check found.", ok=False, reason="out_of_repairs")
        return

    from anton.core.artifacts.styles.catalog import requested_style

    catalog_style, style_error = requested_style(tc_input)
    if style_error:
        yield ToolOutcome(style_error, ok=False, reason="invalid_type")
        return

    folder = store.folder_for(slug)
    sandbox = cell_sandbox_of(getattr(session, "_scratchpads", None))
    read_policy = read_policy_of(getattr(session, "_scratchpads", None))
    kind = artifact.type
    primary = artifact.primary if artifact.primary and (Path(folder) / artifact.primary).is_file() else None
    try:
        ws = ArtifactWorkspace(
            folder, kind=kind, primary=primary, sandbox=read_policy,
            multi_file=multi_file_artifacts_enabled(session),
        )
    except (OSError, ValueError) as exc:
        yield ToolOutcome(f"Error: `{slug}` cannot be edited this way: {exc}", ok=False, reason="invalid_type")
        return

    # The look of a site the user pointed at (ENG-5524): with multi-file
    # pages its fonts, logo and backgrounds go into `assets/` first, so the
    # task can name them; a single-file page gets the site's CSS only (a
    # file next to it would not load in the preview).
    style_ref = None
    style_created: list[str] = []
    raw_style = tc_input.get("style_reference")
    if isinstance(raw_style, str) and raw_style.strip():
        from anton.core.artifacts.style_reference import lookup as lookup_style, render_for_generation

        style_ref = lookup_style(session, raw_style)
        if style_ref is None:
            yield ToolOutcome(
                f"Error: no style reference `{raw_style.strip()[:80]}` in this conversation. Call "
                "`capture_site_style` with the site's address again, then pass the id it returns.",
                ok=False, reason="unknown_style_reference")
            return

    await capture_turn_pages(session, store)
    before = await snapshot_cell_artifacts(session=session, store=store)
    if style_ref is not None:
        # Staged after the snapshot, so the files count as this edit's own.
        staged_paths: dict[str, str] = {}
        if kind == "html-app" and ws.multi_file:
            from anton.core.tools.generate_artifact.attachments import stage_style_assets

            staging = stage_style_assets(style_ref, Path(folder), policy=read_policy, into_assets=True)
            staged_paths, style_created = staging.paths, staging.created
        task = task + "\n\n" + render_for_generation(style_ref, staged_paths, screenshot_attached=False)
    turn_pages = turn_pages_of(session)
    key = PageKey(slug=slug, page=ws.primary or "index.html")
    previous_html = turn_pages.previous(key) if turn_pages is not None else None
    fullstack = kind in ("fullstack-stateless-app", "fullstack-stateful-app")
    # The published preview answers for the pre-edit version, never for this edit.
    published_only = fullstack and not app_backends_reachable(session)

    live_address = None
    if fullstack and live_app_slots.live_apps_enabled() and sandbox is not None:
        async def live_address() -> str | None:
            # The app must serve the edited files before a browser loads it.
            await live_app_slots.relaunch_changed_apps(session, store, [slug])
            return await live_app_slots.running_app_address(session, folder=Path(folder))

    backend = None
    if fullstack and sandbox is None and not published_only:
        backend = await asyncio.to_thread(AppBackend, session, slug, Path(folder))

    screenshots = not render_screenshots_refused(session)
    checker = select_checker(
        kind, slug=slug, cell_sandbox=sandbox, previous_html=previous_html, screenshot=screenshots,
        read_policy=read_policy,
        preview_checker=None if published_only else getattr(session, "_preview_checker", None),
        live_app_address=live_address, preview_staged=store.is_staged(slug), backend=backend,
        page_checker=page_checker_of(session),
        preview_policy=preview_policy_of(session),
    )
    settings = getattr(session, "_settings", None)
    queue: asyncio.Queue = asyncio.Queue()
    # The page's catalog style and the org brand (ENG-5738): edits stay in
    # the style; `style`, or "make it <style>" in the task, restyles.
    from anton.core.artifacts.styles.render import render_for_edit
    from anton.core.tools.generate_artifact.design import brand_of

    design, restyled = render_for_edit(artifact.model_dump(), task, brand=brand_of(session), target=catalog_style)
    editor = ArtifactEditor(
        ws, getattr(session, "_llm"), checker, _QueueProgress(queue), role=editor_role(settings), slug=slug,
        name=artifact.name, images=screenshots and not images_refused(session),
        conversation_id=str(getattr(session, "_session_id", "") or ""), design=design,
        preview_policy=preview_policy_of(session),
    )
    checks_before = getattr(session, "_page_checks", None)
    was_failing = isinstance(checks_before, dict) and checks_before.get(key) == "failed"

    work = asyncio.ensure_future(editor.edit(task))
    kept = False
    start_error = None
    try:
        try:
            async for line in _run_with_progress(work, queue):
                yield line
        finally:
            if not work.done():
                # The turn was abandoned mid-edit: the editor restores its snapshot on cancellation.
                work.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await work
        outcome = work.result()
        kept = outcome.status == "applied"
    finally:
        if style_created and not kept:
            # Nothing of the edit stayed (rolled back, answered, cancelled,
            # crashed): neither do the files copied for it.
            from anton.core.tools.generate_artifact.attachments import remove_created

            remove_created(Path(folder), style_created, policy=read_policy)
        if backend is not None:
            # After a rollback or a cancelled edit too: the app then goes back to its old code.
            # Shielded, so a second cancel does not leave the app stopped.
            start_error = await asyncio.shield(backend.sync(retry=False))

    with contextlib.suppress(Exception):
        store.rescan_files(slug)
    after = await snapshot_cell_artifacts(session=session, store=store)
    label = f"{slug}/{key.page}"
    name = _display_name(artifact, slug)
    restarted_at = backend.restarted_at if backend is not None else None
    back_at = (f"The app was restarted on its current files at {restarted_at}. Give the user this address, "
               "never an earlier one.") if restarted_at else ""

    if outcome.status == "restored":
        failed_check = outcome.check is not None and outcome.check.status == "failed"
        if was_failing:
            used = getattr(session, "_repair_cells", {}).get(key, 0) if isinstance(
                getattr(session, "_repair_cells", None), dict) else 0
            record_page_checks(
                session, checks={key: "failed"}, repaired=frozenset({key}),
                out_of_repairs=frozenset({key}) if used + 1 >= REPAIR_CELLS else frozenset(),
            )
        lines = [f"Error: the edit of “{name}” (`{slug}`) could not be made safely, so every file is back as it "
                 f"was before this call. Why: {outcome.error}."]
        lines += _check_lines(outcome, label, published=published_only)
        if start_error is not None:
            lines.append(
                f"The app did not start again on those files, so it may be down. Tell the user. {start_error}")
        if back_at:
            lines.append(back_at)
        if failed_check:
            failed_at = ("The app could not be restarted on the changed code." if outcome.check.channel == "backend"
                         else "The change failed its browser check twice.")
            lines.append(
                f"{failed_at} Do not call edit_artifact for this page again this "
                "turn. Tell the user the change could not be made safely, what the check found, and that the "
                "artifact is unchanged.")
            reason = "edit_check_failed"
        else:
            lines.append(
                "Nothing was changed. You may call edit_artifact once more with a more specific task (name the "
                "exact element, label or function), or tell the user what could not be done.")
            reason = "edit_not_applied"
        yield ToolOutcome("\n".join(lines), ok=False, reason=reason)
        return

    if outcome.status == "answered":
        yield ToolOutcome(
            f"The artifact editor changed nothing in “{name}” (`{slug}`) and said:\n{outcome.reply}\n\n"
            "Relay that to the user. If the request needs data or work the artifact's files cannot provide, say "
            "so; do not make the change another way unless the user asks." + (f"\n{back_at}" if back_at else ""), ok=True)
        return

    if restyled:
        store.update(slug, style=restyled)
    _track_artifact(session, store, slug, summary=f"Edited: {task[:160]}")
    track_edits_since(session, store, before, after=after)
    live_lines = await _relaunch_live_apps(session, store, before, after=after)
    check = outcome.check
    status = check.status if check is not None else "unverified"
    # A page-level record only for a page; non-web artifacts have none. An
    # unverified check of a page that was not failing records nothing: on a
    # sandboxed deployment with a browser check a recorded non-pass becomes a
    # "may not display correctly" line under the reply, and the user's own
    # viewer shows the page anyway. A failing page's record is replaced, so a repair the check
    # could not see still counts as one.
    unremarkable = status == "unverified" and not was_failing
    if kind in ("html-app", "fullstack-stateless-app", "fullstack-stateful-app") and not unremarkable:
        record_page_checks(
            session, checks={key: status}, repaired=frozenset({key}) if was_failing else frozenset(),
        )
        if turn_pages is not None and check is not None and check.comparison is not None and status != "unverified":
            with contextlib.suppress(Exception):
                turn_pages.record({key: check.comparison}, edited=[key])

    changed = ", ".join(outcome.files) or "no file"
    calls = outcome.model_calls
    lines = [
        f"Edited “{name}” (`{slug}`): {changed}, in {calls} model call{'s' if calls != 1 else ''}"
        + (" (the editor rewrote the file whole)" if outcome.rewrote else "") + ".",
    ]
    if outcome.reply:
        lines.append(f"What changed: {outcome.reply}")
    lines += _check_lines(outcome, label, published=published_only)
    lines += live_lines
    if start_error is not None:
        still_up = await asyncio.to_thread(backend.running)
        app_state = "the app still runs its old code" if still_up else "the app is stopped"
        lines.append(
            f"The files are changed, but {app_state}: the new backend code did not start. {start_error}\n"
            "Fix it with edit_artifact, or tell the user the change does not work yet and why.")
        yield ToolOutcome("\n".join(lines), ok=False, reason="launch_failed")
        return
    if restarted_at:
        lines.append(f"The running app was restarted on the new backend code at {restarted_at}. "
                     "Give the user this address, never an earlier one.")
    if tc_input.get("refresh_repair") is True and kind == "html-app" and not published_only:
        lines.append(
            "Before reporting this data refresh successful, follow "
            "refresh-artifact-data's final verification. Re-read the saved script independently, "
            "compare headline figures, dates and rows with the refreshed dataset, and check for "
            "duplicates regardless of what the editor reported. If stale values remain, report "
            "an incomplete refresh or rebuild as the skill directs. If no final browser check "
            "was available, say the resulting page is unverified.")
    elif status == "passed":
        lines.append(
            "The change is applied and a browser loaded the page without finding a problem. Do NOT re-read, "
            "re-parse or re-verify the files: report ONLY the concrete visibly rendered changes to the user "
            "(never claim the artifact is unchanged after an edit applied, never claim unrendered controls, "
            "invisible behaviors, or layout features the page does not show, and leave browser checks "
            "and verification out of your reply unless reporting a problem). Act only on problems the user reports.")
    elif published_only:
        line = _PUBLISHED_EDIT_LINE
        if getattr(artifact, "datasources", None):
            line = f"{line} {CONNECTIONS_NEED_APPROVAL}"
        lines.append(line)
    else:
        lines.append(
            "The change is applied. It could not be checked in a browser from here; the user's open viewer "
            "reloads with it and shows any errors there. Tell the user what changed. Do not bring up checks, "
            "verification or browser availability (mention a check only when it found a problem), and never say "
            "the change was tested or verified. Do not open the files looking for problems.")
    yield ToolOutcome("\n".join(lines), ok=True)


# The editor only rewrites files: it cannot query a source, and it restores a
# page's embedded data unchanged on save. Every place that routes edits to it
# carries this exception, or a refresh is handed to it and fails.
DATA_REFRESH_RULE = (
    "Refreshing an artifact's data is not an edit: `edit_artifact` cannot query a source or change "
    "embedded data. Call `recall_skill(\"refresh-artifact-data\")` first and follow it in the scratchpad. "
    "Read a project source file already named in the request directly; do not ask the user to select it again. "
    "Every new refresh request must read or query the source again, even when an identical request succeeded earlier."
)

RENAME_HINT = "To rename an artifact, call `update_artifact(slug, name=...)`"

EDIT_ARTIFACT_PROMPT = f"""EDITING AN EXISTING ARTIFACT:
For page edits to a registered artifact (style, label, chart, filter, sort, bug fix, or \
failed browser check), call `edit_artifact(slug, task)` directly (`slug` may be its \
name — no `list_artifacts` needed first); do not patch in scratchpad. A whole-page \
redesign, new structure or "match <site>" is a rebuild: `generate_artifact` with the \
existing slug and the full request (with `style_reference` from `capture_site_style`); a \
change to part of a page in a site's look (one slide) is an edit with `style_reference`. For \
figure-verification updates, ALWAYS call \
`edit_artifact` to add a visible verification note on the page even if unchanged. \
Registered artifacts only — never for plain project files (edit those in scratchpad). \
{RENAME_HINT}; edit_artifact edits the page.
{DATA_REFRESH_RULE}"""

# An unverified full-stack edit where the user sees the app only through its
# published preview, which shows the old version until the next publish.
_PUBLISHED_EDIT_LINE = (
    "The change is applied. The app's preview shows its published version, which updates a few minutes after "
    "this turn ends. Tell the user what changed and when they will see it; never say the change was tested or "
    "verified. Do not open the files looking for problems."
)


def _tool():
    from anton.core.tools.tool_defs import ToolDef

    return ToolDef(
        name="edit_artifact",
        description=(
            "Change part of a registered artifact (restyle, relabel, filter/sort/chart, "
            "verification notes, bug/browser-check fixes); not a whole-page redesign. Reads, patches, "
            "browser-checks, and "
            "rolls back on failure. Registered artifacts only — never plain project files. "
            f"{RENAME_HINT}; this tool edits the page. Cannot fetch or change its data: use the "
            "`refresh-artifact-data` skill."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Artifact slug or name."},
                "task": {"type": "string", "description": "Concrete requested changes."},
                "refresh_repair": {
                    "type": "boolean",
                    "default": False,
                    "description": "True only when repairing stale HTML script figures after a data refresh. "
                                   "Returns instructions to independently verify the refreshed figures before reporting success.",
                },
                "style_reference": {
                    "type": "string",
                    "description": "Id from `capture_site_style` when the change should take a site's look.",
                },
                "style": {
                    "type": "string",
                    "description": "Catalog style slug to restyle the page into (picked on the style cards).",
                },
            },
            "required": ["slug", "task"],
        },
        handler=handle_edit_artifact,
        prompt=EDIT_ARTIFACT_PROMPT,
    )


EDIT_ARTIFACT_TOOL = _tool()


# ── routing: where the agent is told how to change an artifact ─────────

_GENERATE_EDIT_SENTENCE = (
    "For an EDIT, pass the existing slug instead of name so the existing artifact is updated."
)
_GENERATE_EDIT_WITH_EDITOR = (
    "To change part of an existing page, call edit_artifact instead; pass an existing slug here to rebuild "
    "(a whole-page redesign)."
)

# (old, new) pairs applied to the system prompt's ARTIFACTS section when
# `edit_artifact` is offered. Each `old` is a sentence of one of the
# section's variants; `tests/test_edit_artifact_tool.py` checks that every
# variant has its edit sentence replaced.
SECTION_ROUTES: tuple[tuple[str, str], ...] = (
    # Finding the artifact: edit_artifact takes its name, so no list_artifacts round first.
    (
        "Find the existing artifact with list_artifacts, using match when its slug or\nid is known.",
        "If named, call `edit_artifact` with that name as `slug`; else find with `list_artifacts`. "
        f"{RENAME_HINT}.",
    ),
    (
        "4. EDITING an existing artifact: call `list_artifacts` to find it; if you have its id, pass the id in "
        "`match`.",
        "4. EDITING an existing artifact: if named, call `edit_artifact` with that name as `slug`; "
        "else find with `list_artifacts` (pass id in `match` if known). "
        f"{RENAME_HINT}.",
    ),
    # static_artifact_prompt.ARTIFACTS (the single-call generator's section)
    (
        "For a small edit, read and patch only the relevant content in place;\n"
        "report_tools.update/insert can update an existing report. For a substantial\n"
        "rebuild, use generate_artifact with the existing slug and requested change.",
        "For edits/repairs short of a rebuild, call `edit_artifact(slug, task)` (do not "
        "patch in scratchpad). " + DATA_REFRESH_RULE + " For a rebuild, call `generate_artifact` "
        "with the existing slug.",
    ),
    # prompts.ARTIFACTS_PROMPT step 4 and its browser_check_failed exception
    (
        "Read the files you will change with `read_text_file`, then edit them in the scratchpad.",
        "Change it with `edit_artifact(slug, task)` (do not patch in scratchpad). " + DATA_REFRESH_RULE,
    ),
    (
        "you repair it in a scratchpad cell as its `instruction` says.",
        "you repair it with `edit_artifact` as its `instruction` says.",
    ),
)


def route_edits_to_editor(tool):
    """GENERATE_ARTIFACT's definition with its "for an EDIT" sentence pointing at edit_artifact."""
    from dataclasses import replace

    return replace(
        tool,
        description=tool.description.replace(_GENERATE_EDIT_SENTENCE, _GENERATE_EDIT_WITH_EDITOR),
        prompt=(tool.prompt or "").replace(_GENERATE_EDIT_SENTENCE, _GENERATE_EDIT_WITH_EDITOR) or tool.prompt,
    )


def route_section_to_editor(section: str) -> str:
    """The ARTIFACTS prompt section with its edit instructions pointing at edit_artifact."""
    for old, new in SECTION_ROUTES:
        section = section.replace(old, new)
    return section
