"""Keep an app's running backend on the code in its folder while that code is edited.

A backend reads its Python once, at start. Its page is served from disk, so
after an edit of both, the new page would call the old code. Only for a
backend this process may start: an app in a slot is relaunched by
`live_app_slots.relaunch_changed_apps`.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from anton.core.artifacts import backend_record
from anton.core.artifacts.live_app_slots import LAUNCH_FILES, MAX_LAUNCH_FILE_BYTES
from anton.utils.nofollow import read_bytes_nofollow


def _code_digest(folder: Path) -> str:
    """A hash of the files a backend reads at start; a missing or unreadable one counts as absent."""
    digest = hashlib.sha256()
    for name in LAUNCH_FILES:
        try:
            data = read_bytes_nofollow(folder, folder / name, limit=MAX_LAUNCH_FILE_BYTES)
        except OSError:
            continue
        digest.update(f"{name}:{len(data)}:".encode() + data)
    return digest.hexdigest()


class RunningBackend:
    """A folder's running backend, and the code it was last started on."""

    def __init__(self, session, slug: str, folder: Path, recorded: backend_record.RecordedBackend) -> None:
        self._session = session
        self._slug = slug
        self._folder = folder
        self._recorded = recorded
        self._code = _code_digest(folder)
        self.restarted = False

    @classmethod
    async def find(cls, session, slug: str, folder: Path) -> "RunningBackend | None":
        """The folder's backend, or None when it is not running."""
        def look_up() -> "RunningBackend | None":
            recorded = backend_record.find_recorded_process(folder)
            return None if recorded is None else cls(session, slug, folder, recorded)

        return await asyncio.to_thread(look_up)

    async def sync(self) -> str | None:
        """Restart the backend if its code changed since it was started; the error when it doesn't start."""
        from anton.core.tools.tool_handlers import handle_launch_backend

        code = await asyncio.to_thread(_code_digest, self._folder)
        if code == self._code:
            return None
        self._code = code
        outcome = await handle_launch_backend(self._session, {
            "slug": self._slug,
            "path": self._recorded.script,
            "extra_args": list(self._recorded.extra_args),
        })
        self.restarted = outcome.ok
        return None if outcome.ok else str(outcome.content)
