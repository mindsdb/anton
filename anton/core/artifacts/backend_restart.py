"""Keep an app's running backend on the code in its folder while that code is edited.

A backend reads its Python once, at start. Its page is served from disk, so
after an edit of both, the new page would call the old code. Only for a
backend this process may start: an app in a slot is relaunched by
`live_app_slots.relaunch_changed_apps`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from anton.core.artifacts import backend_record

_log = logging.getLogger(__name__)

# At least this long, or what the app's own launch allowed. Cowork's preview gives an app 45 seconds.
_MIN_START_TIMEOUT_S = 60


class AppBackend:
    """The backend of the app in `folder`, followed through one edit of its files."""

    def __init__(self, session, slug: str, folder: Path) -> None:
        self._session = session
        self._slug = slug
        self._folder = folder
        # The last backend seen running; None while the app was never up.
        self._seen = backend_record.find_recorded_process(folder)
        # The process up before the edit counts as running the code from before it,
        # so an edit that leaves the backend alone never restarts it.
        self._pid_before = self._seen.process.pid if self._seen else None
        self._code_before = backend_record.code_digest(folder, self._seen.script) if self._seen else ""
        # The code that did not start, and why.
        self._failed: tuple[str, str] | None = None
        # Where the app answers since its last restart here; None while there was none.
        self.restarted_at: str | None = None

    def running(self) -> bool:
        return backend_record.find_recorded_process(self._folder) is not None

    async def sync(self, *, retry: bool = True) -> str | None:
        """Restart the app if it was up and does not run the folder's code; the error if it doesn't start.

        Without `retry`, code that already failed to start gives its error again."""
        try:
            return await self._sync(retry=retry)
        except Exception as exc:
            _log.warning("restarting the backend of %s failed", self._slug, exc_info=True)
            return f"{type(exc).__name__}: {exc}"

    async def _sync(self, *, retry: bool) -> str | None:
        # Looked up each time: the preview may have started the app during the edit.
        found = await asyncio.to_thread(backend_record.find_recorded_process, self._folder)
        self._seen = found or self._seen
        if self._seen is None:
            return None
        code = await asyncio.to_thread(backend_record.code_digest, self._folder, self._seen.script)
        if found is not None:
            runs = self._code_before if found.process.pid == self._pid_before else found.code
            if runs == code:
                return None
        if not retry and self._failed is not None and self._failed[0] == code:
            return self._failed[1]
        error = await self._start()
        self._failed = None if error is None else (code, error)
        return error

    async def _start(self) -> str | None:
        from anton.core.tools.tool_handlers import handle_launch_backend

        self.restarted_at = None  # also when the launch raises
        outcome = await handle_launch_backend(self._session, {
            "slug": self._slug,
            "path": self._seen.script,
            "extra_args": list(self._seen.extra_args),
            "health_timeout": max(_MIN_START_TIMEOUT_S, self._seen.health_timeout),
        })
        result = json.loads(outcome.content)
        self.restarted_at = result["external_url"] if outcome.ok else None
        return None if outcome.ok else str(result["message"])
