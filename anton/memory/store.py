from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import json
import os
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}


def _process_lock_for(path: Path) -> threading.Lock:
    key = path.resolve()
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class SessionStore:
    """File-system session manager for ~/.anton/sessions/."""

    def __init__(self, base_dir: Path) -> None:
        self._sessions_dir = base_dir / "sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._sessions_dir / "index.json"
        self._index_lock_path = self._sessions_dir / ".index.lock"

    @contextmanager
    def _index_lock(self):
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        with _process_lock_for(self._index_lock_path):
            with self._index_lock_path.open("a+b") as lf:
                if sys.platform != "win32":
                    import fcntl

                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if sys.platform != "win32":
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _read_index(self) -> list[dict]:
        if self._index_path.exists():
            return json.loads(self._index_path.read_text())
        return []

    def _write_index(self, index: list[dict]) -> None:
        _atomic_write_text(self._index_path, json.dumps(index, indent=2))

    def _update_index(self, mutator: Callable[[list[dict]], None]) -> None:
        """Atomically read-modify-write index.json under exclusive process+file locks."""
        with self._index_lock():
            index = self._read_index()
            mutator(index)
            self._write_index(index)

    async def start_session(self, task: str) -> str:
        session_id = uuid.uuid4().hex[:12]
        session_dir = self._sessions_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "id": session_id,
            "task": task,
            "status": "running",
            "started_at": time.time(),
            "completed_at": None,
        }
        _atomic_write_text(session_dir / "meta.json", json.dumps(meta, indent=2))

        # Append task entry to transcript
        await self.append(session_id, {"type": "task", "content": task})

        # Update index atomically
        self._update_index(lambda index: index.append({
            "id": session_id,
            "task": task,
            "status": "running",
            "started_at": meta["started_at"],
            "completed_at": None,
            "summary_preview": None,
        }))

        return session_id

    async def append(self, session_id: str, entry: dict) -> None:
        session_dir = self._sessions_dir / session_id
        transcript_path = session_dir / "transcript.jsonl"

        if "ts" not in entry:
            entry["ts"] = time.time()

        line = json.dumps(entry) + "\n"
        with open(transcript_path, "a", encoding="utf-8") as f:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    f.write(line)
                    f.flush()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            else:
                f.write(line)
                f.flush()

    async def complete_session(self, session_id: str, summary: str) -> None:
        session_dir = self._sessions_dir / session_id
        now = time.time()

        # Update meta.json
        meta_path = session_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["status"] = "completed"
        meta["completed_at"] = now
        _atomic_write_text(meta_path, json.dumps(meta, indent=2))

        # Write summary.md
        _atomic_write_text(session_dir / "summary.md", summary)

        # Append completion entry to transcript
        await self.append(session_id, {"type": "complete", "summary": summary})

        # Update index atomically
        def _mark_complete(index: list[dict]) -> None:
            for entry in index:
                if entry["id"] == session_id:
                    entry["status"] = "completed"
                    entry["completed_at"] = now
                    entry["summary_preview"] = summary[:200]
                    break

        self._update_index(_mark_complete)

    async def fail_session(self, session_id: str, error: str) -> None:
        session_dir = self._sessions_dir / session_id
        now = time.time()

        # Update meta.json
        meta_path = session_dir / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["status"] = "failed"
        meta["completed_at"] = now
        _atomic_write_text(meta_path, json.dumps(meta, indent=2))

        # Append failure entry to transcript
        await self.append(session_id, {"type": "failed", "error": error})

        # Update index atomically
        def _mark_failed(index: list[dict]) -> None:
            for entry in index:
                if entry["id"] == session_id:
                    entry["status"] = "failed"
                    entry["completed_at"] = now
                    break

        self._update_index(_mark_failed)

    def list_sessions(self, limit: int = 20) -> list[dict]:
        index = self._read_index()
        # Return most recent first
        return sorted(index, key=lambda e: e.get("started_at", 0), reverse=True)[:limit]

    def get_session(self, session_id: str) -> dict | None:
        session_dir = self._sessions_dir / session_id
        meta_path = session_dir / "meta.json"
        if not meta_path.exists():
            return None

        meta = json.loads(meta_path.read_text())
        summary_path = session_dir / "summary.md"
        if summary_path.exists():
            meta["summary"] = summary_path.read_text()
        return meta

    def get_transcript(self, session_id: str) -> list[dict]:
        session_dir = self._sessions_dir / session_id
        transcript_path = session_dir / "transcript.jsonl"
        if not transcript_path.exists():
            return []

        entries = []
        for line in transcript_path.read_text().splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def get_recent_summaries(self, limit: int = 3) -> list[str]:
        index = self._read_index()
        completed = [
            e for e in index if e.get("status") == "completed"
        ]
        completed.sort(key=lambda e: e.get("completed_at", 0), reverse=True)

        summaries = []
        for entry in completed[:limit]:
            session_dir = self._sessions_dir / entry["id"]
            summary_path = session_dir / "summary.md"
            if summary_path.exists():
                summaries.append(summary_path.read_text())
        return summaries
