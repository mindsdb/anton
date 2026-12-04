"""Artifact tools with a staging area: a commit after each tool."""

from __future__ import annotations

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
