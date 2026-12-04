"""Artifact tools with a staging area: a commit after each tool."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import json
from typing import Any

from anton.core.tools.progress import ToolProgress
from anton.core.tools.registry import ToolOutcome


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


def commit_gate(session, store, lines: list[str]):
    """A step before each preview check: the preview loads the shared folder,
    so the edit must reach it first. Open only when it did (`saved` or
    `unchanged`); otherwise the check is unverified, not a pass of the old page."""
    from anton.core.artifacts.staging import commit_staged

    async def gate(slug: str) -> bool:
        report = await commit_staged(session, store)
        lines.extend(line for line in report.lines if line not in lines)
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
