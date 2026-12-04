"""Mid-turn commits: staged artifact changes sent to the host over host tools.

The model never sees this tool: anton calls it after an artifact tool, inside
`edit_artifact` before each preview check, and after each cell. A change that
gets no answer is not retried here; the host's end-of-turn commit saves it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence

from anton.core.artifacts.staging import CommitReport
from anton.core.artifacts.staging_contract import (
    COMMIT_MAX_CALL_BYTES,
    COMMIT_MAX_DEPTH,
    COMMIT_MAX_SLUGS,
    COMMIT_TIMEOUT_S,
    COMMIT_TOOL_NAME,
)
from anton.core.tools.registry import ToolOutcome

_log = logging.getLogger(__name__)

_DROPS_COPY = frozenset({"not_owner", "no_owner", "deleted"})
_STATUSES = frozenset({"saved", "unchanged", "refused", "failed"})
# Keeps the snapshot: the content now equals the shared folder.
_ACCEPTED = frozenset({"saved", "unchanged"})


def refusal_line(name: str, result: dict) -> str | None:
    reason = result.get("reason")
    if reason == "not_owner":
        owner = result.get("owner") or "another member"
        return f"Not saved: '{name}' belongs to {owner}. Nothing in it was changed."
    if reason == "no_owner":
        return f"Not saved: '{name}' has no owner, so it can't be changed here."
    if reason == "deleted":
        return f"Not saved: '{name}' was deleted while this turn was running."
    if reason in ("invalid_staging", "invalid_target"):
        return f"Not saved: '{name}' could not be saved ({result.get('detail') or reason})."
    return None


def skipped_line(name: str, paths: Sequence[str], *, why: str = "links and special files are not saved") -> str | None:
    if not paths:
        return None
    return f"Not saved in '{name}': {', '.join(paths)} ({why})."


def _wire_size(entries: list[dict]) -> int:
    """Bytes of the stdout line that carries a call, written the way the pod
    writes it (`json.dumps` with its default `ensure_ascii`, one line)."""
    line = {"kind": "host_tool_call", "call_id": "htool:" + "0" * 32, "tool": COMMIT_TOOL_NAME,
            "input": {"artifacts": entries}}
    return len(json.dumps(line).encode("utf-8")) + 1


def _batches(entries: list[dict]) -> list[list[dict]]:
    """Calls of at most COMMIT_MAX_SLUGS slugs and COMMIT_MAX_CALL_BYTES each.
    An entry that does not fit the current call starts the next one; only a
    slug whose lists exceed a call on their own goes with `changed: null`, and
    the host then compares its whole folder."""
    batches: list[list[dict]] = []
    current: list[dict] = []
    for entry in entries:
        if len(current) < COMMIT_MAX_SLUGS and _wire_size([*current, entry]) <= COMMIT_MAX_CALL_BYTES:
            current.append(entry)
            continue
        if current:
            batches.append(current)
        current = [entry if _wire_size([entry]) <= COMMIT_MAX_CALL_BYTES
                   else {"slug": entry["slug"], "changed": None, "deleted": []}]
    if current:
        batches.append(current)
    return batches


class ArtifactCommitClient:
    def __init__(self, bridge, *, timeout_s: float = COMMIT_TIMEOUT_S) -> None:
        self._bridge = bridge
        self._timeout_s = timeout_s
        # (slug, path) too deep to send that the model was already told about.
        self._told_too_deep: set[tuple[str, str]] = set()

    async def _call(self, batch: list[dict]) -> dict[str, dict]:
        outcome = None
        try:
            async for item in self._bridge.call(COMMIT_TOOL_NAME, {"artifacts": batch}, self._timeout_s):
                if isinstance(item, ToolOutcome):
                    outcome = item
        except Exception:
            _log.warning("the commit_artifacts call failed", exc_info=True)
            return {}
        if outcome is None or not outcome.ok or not isinstance(outcome.content, str):
            return {}
        try:
            rows = json.loads(outcome.content).get("results")
        except (ValueError, AttributeError):
            return {}
        if not isinstance(rows, list):
            return {}
        return {row["slug"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("slug"), str)}

    async def commit(self, store, slugs: Sequence[str]) -> CommitReport:
        staging = store.staging
        if staging is None:
            return CommitReport()
        entries: list[dict] = []
        lists = {}
        statuses: dict[str, str] = {}
        lines: list[str] = []
        for slug in slugs:
            if not staging.is_marked(slug):
                continue
            # A walk of up to COMMIT_MAX_FILES files on EFS: off the event loop.
            try:
                change = await asyncio.to_thread(staging.changes, slug)
            except Exception:
                _log.warning("could not list a staged artifact's changes", exc_info=True)
                statuses[slug] = "failed"
                continue
            untold = [path for path in change.too_deep if (slug, path) not in self._told_too_deep]
            if untold:
                self._told_too_deep.update((slug, path) for path in untold)
                name = await asyncio.to_thread(self._name, store, slug)
                lines.append(skipped_line(
                    name, untold, why=f"folders nested deeper than {COMMIT_MAX_DEPTH} are not saved"))
            if change.known and not change.changed and not change.deleted:
                statuses[slug] = "unchanged"
                continue
            lists[slug] = change
            entries.append({"slug": slug, "changed": change.changed, "deleted": change.deleted})
        for batch in _batches(entries):
            results = await self._call(batch)
            for entry in batch:
                slug = entry["slug"]
                result = results.get(slug) or {"status": "failed"}
                status = result.get("status") if result.get("status") in _STATUSES else "failed"
                try:
                    lines += await asyncio.to_thread(
                        self._apply, store, slug, {**result, "status": status}, lists[slug])
                except Exception:
                    # One slug's error must not cost the other slugs their lines.
                    _log.warning("could not apply a commit result", exc_info=True)
                    status = "failed"
                statuses[slug] = status
        return CommitReport(lines, statuses)

    @staticmethod
    def _name(store, slug: str) -> str:
        try:
            artifact = store.read_metadata(slug)
        except (OSError, ValueError):
            artifact = None
        return artifact.name if artifact is not None and artifact.name else slug

    def _apply(self, store, slug: str, result: dict, change) -> list[str]:
        staging = store.staging
        status = result.get("status")
        name = self._name(store, slug)
        lines: list[str] = []
        if status in _ACCEPTED:
            staging.accept(slug, change.stamps)
            if staging.base_kind(slug) == "create":
                staging.mark_saved(slug)
        elif status == "refused":
            line = refusal_line(name, result)
            if line:
                lines.append(line)
            if result.get("reason") in _DROPS_COPY:
                staging.discard(slug)
            _log.warning("the host refused a staged artifact",
                         extra={"event": "artifact_commit_refused", "reason": result.get("reason")})
        skipped = result.get("skipped")
        line = skipped_line(name, [p for p in skipped if isinstance(p, str)] if isinstance(skipped, list) else [])
        if line:
            lines.append(line)
        return lines
