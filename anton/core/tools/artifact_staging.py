"""Artifact tools with a staging area: a commit after each tool."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from anton.core.tools.progress import ToolProgress
from anton.core.tools.registry import ToolOutcome

_log = logging.getLogger(__name__)


def _add_lines(text: str, lines: list[str]) -> str:
    # A JSON object result is read by the host as JSON (the image card), so
    # the lines go into a field of it rather than after it.
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        return json.dumps({**payload, "not_saved": [*payload.get("not_saved", []), *lines]})
    return f"{text}\n\n" + "\n".join(lines)


def with_lines(result: Any, lines: list[str]) -> Any:
    """`result` with `lines` added, each once; unchanged when there are none."""
    shown = result if isinstance(result, str) else getattr(result, "content", "")
    shown = shown if isinstance(shown, str) else json.dumps(shown)
    lines = [line for line in dict.fromkeys(lines) if line not in shown]
    if not lines:
        return result
    if isinstance(result, str):
        return _add_lines(result, lines)
    if isinstance(result, ToolOutcome):
        if isinstance(result.content, str):
            return dataclasses.replace(result, content=_add_lines(result.content, lines))
        if isinstance(result.content, list):
            return dataclasses.replace(result, content=[*result.content, {"type": "text", "text": "\n".join(lines)}])
    return result


async def _commit_lines(session) -> list[str]:
    from anton.core.artifacts.staging import commit_staged
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(session)
    return (await commit_staged(session, store)).lines if store is not None else []


def committing(handler):
    """`handler` followed by a commit of what it staged, once its last result is ready."""

    @functools.wraps(handler)
    async def run(session, tc_input, *args, **kwargs):
        produced = handler(session, tc_input, *args, **kwargs)
        if not inspect.isasyncgen(produced):
            result = await produced
            yield with_lines(result, await _commit_lines(session))
            return
        held = None
        has_held = False
        try:
            async for item in produced:
                if isinstance(item, ToolProgress):
                    yield item
                    continue
                if has_held:
                    yield held
                held, has_held = item, True
        finally:
            await produced.aclose()
        lines = await _commit_lines(session)
        if has_held:
            yield with_lines(held, lines)

    return run


def commit_gate(session, store, lines: list[str], statuses: dict[str, str] | None = None):
    """A step before each preview check: the preview loads the shared folder,
    so the edit must reach it first. Open only when it did (`saved` or
    `unchanged`); otherwise the check is unverified, not a pass of the old page."""
    from anton.core.artifacts.staging import commit_staged

    async def gate(slug: str) -> bool:
        report = await commit_staged(session, store)
        lines.extend(line for line in report.lines if line not in lines)
        if statuses is not None:
            statuses.update(report.statuses)
        return report.statuses.get(slug) in ("saved", "unchanged")

    return gate


async def handle_checkout_artifact(session, tc_input: dict) -> ToolOutcome:
    """Copy an existing artifact into this turn's staging area and say where to write."""
    from anton.core.artifacts.staging import CheckoutRefused
    from anton.core.tools.tool_handlers import (
        FOREIGN_ARTIFACT_REASON,
        foreign_artifact_refusal,
        foreign_artifacts_of,
        resolve_artifact_store,
    )

    store = resolve_artifact_store(session)
    if store is None or store.staging is None:
        return ToolOutcome(content="Artifact staging is not available in this session.", ok=False,
                           reason="store_unavailable")
    slug = str(tc_input.get("slug") or "").strip()
    if not slug:
        return ToolOutcome(content="Error: `slug` is required.", ok=False, reason="missing_slug")
    artifact = store.read_metadata(slug)
    if artifact is None:
        return ToolOutcome(content=f"Error: no artifact found for slug `{slug}`.", ok=False,
                           reason="artifact_not_found")
    if artifact.slug in foreign_artifacts_of(session):
        return ToolOutcome(content=foreign_artifact_refusal(artifact.name, tool="checkout_artifact"), ok=False,
                           reason=FOREIGN_ARTIFACT_REASON)
    try:
        result = await asyncio.to_thread(store.checkout, artifact.slug)
    except CheckoutRefused as exc:
        return ToolOutcome(content=f"Error: {exc}", ok=False, reason=exc.reason)
    opened = await asyncio.to_thread(store.open, artifact.slug) or artifact
    names = [f.path for f in opened.files]
    files = ", ".join(names[:50]) + (f" and {len(names) - 50} more" if len(names) > 50 else "") or "none yet"
    lines = [
        f"Checked out `{artifact.slug}` ({opened.name}). Write its files under: {result.folder}"
        + (f" (primary: {opened.primary})" if opened.primary else ""),
        f"Files: {files}",
    ]
    if result.skipped:
        lines.append(f"Not copied: {', '.join(result.skipped)} (links and special files are not saved).")
    return ToolOutcome(content="\n".join(lines), ok=True)


@functools.cache
def checkout_artifact_tool():
    from anton.core.tools.tool_defs import ToolDef

    return ToolDef(
        name="checkout_artifact",
        description=(
            "Make an existing artifact writable in this turn and get the folder to write it in. The project's "
            "artifact folders are read-only here: before you change an existing artifact's files in a "
            "scratchpad cell, call this and write only under the folder it returns. create_artifact, "
            "generate_artifact, generate_image, update_artifact and edit_artifact do it for you.\n\n"
            "Inputs:\n- `slug`: the artifact's slug."
        ),
        input_schema={
            "type": "object",
            "properties": {"slug": {"type": "string", "description": "The artifact's slug."}},
            "required": ["slug"],
        },
        handler=handle_checkout_artifact,
    )


def _slug_after(root: Path, text: str) -> str | None:
    match = re.search(re.escape(str(root).rstrip("/")) + r"/([^/\s'\"]+)", text)
    return match.group(1) if match else None


def _hint(store, slug: str, *, read_only: bool) -> str:
    if store.read_metadata(slug) is None:
        return (f"There is no artifact `{slug}`: register a new one with create_artifact and write to the "
                "folder it returns.")
    if read_only:
        return f"`{slug}` is read-only here: call checkout_artifact(\"{slug}\") and write to the folder it returns."
    return (f"`{slug}` is not checked out in this turn: call checkout_artifact(\"{slug}\") and write to the "
            "folder it returns.")


def _remove_unmarked(store) -> list[str]:
    """Remove staged folders no checkout or create made: a cell wrote them
    through a path from an earlier turn, and the server would never read them."""
    staging = store.staging
    lines: list[str] = []
    try:
        names = sorted(p.name for p in staging.root.iterdir() if not p.name.startswith("."))
    except OSError:
        return []
    for name in names:
        try:
            if staging.is_marked(name):
                continue
            target = staging.root / name
            if not target.is_dir() or target.is_symlink():
                continue  # only folders are artifacts; a stray file is left alone
            staging.discard(name)
            if os.path.lexists(target):
                continue
        except (OSError, ValueError):
            _log.warning("could not clear a stray staging entry", exc_info=True)
            continue
        lines.append(
            f"`{name}` in the staging folder was not checked out, so anton removed it. Call "
            f"checkout_artifact(\"{name}\") (or create_artifact for a new artifact) and write to the folder it "
            "returns.")
    return lines


def _drop_lost_copies(store) -> list[str]:
    """Drop marked slugs whose staged folder or metadata.json a cell removed.
    Saving what is left would send every other file as deleted, and an agent
    cannot delete an artifact."""
    from anton.core.artifacts.internal_files import METADATA_FILENAME

    staging = store.staging
    lines: list[str] = []
    for slug in staging.marked_slugs():
        folder = staging.root / slug
        if folder.is_dir() and not folder.is_symlink():
            if not (folder / METADATA_FILENAME).is_file():
                # Only the store's file went (`rm *.json`): put it back from
                # the base and keep the turn's work.
                staging.restore_metadata(slug)
            continue
        staging.discard(slug)
        lines.append(
            f"`{slug}` lost its checked-out folder in this cell, so nothing in it was saved. Call "
            f"checkout_artifact(\"{slug}\") to start again from the saved version.")
    return lines


async def lost_copy_lines(store) -> list[str]:
    """After a cell with no result (stopped, or its pad died): drop the staged
    copies it removed, so the next write into such a slug starts from the
    shared folder. Never raises."""
    if store is None or store.staging is None:
        return []
    try:
        return await asyncio.to_thread(_drop_lost_copies, store)
    except Exception:
        _log.warning("staging checks after a cell with no result failed", exc_info=True)
        return []


async def after_cell_lines(session, store, *, cell_error: str) -> list[str]:
    """What the model must read about staging after a cell, then the commit's own lines."""
    from anton.core.artifacts.staging import commit_staged

    if store is None or store.staging is None:
        return []
    lines: list[str] = []
    try:
        lines += await asyncio.to_thread(_drop_lost_copies, store)
        lines += await asyncio.to_thread(_remove_unmarked, store)
    except Exception:
        # The hints are a courtesy; the commit below must still run.
        _log.warning("staging checks after a cell failed", exc_info=True)
    if "Read-only file system" in cell_error:
        slug = _slug_after(store.root, cell_error)
        if slug:
            lines.append(_hint(store, slug, read_only=True))
    if "No such file or directory" in cell_error:
        slug = _slug_after(store.staging.root, cell_error)
        if slug:
            lines.append(_hint(store, slug, read_only=False))
    return lines + (await commit_staged(session, store)).lines
