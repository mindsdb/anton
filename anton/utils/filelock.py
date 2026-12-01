"""Cross-process, cross-thread exclusive file lock on a sidecar lock file."""

from __future__ import annotations

import errno
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_WIN_LOCK_TIMEOUT_S = 30.0
# msvcrt.locking reports a held lock as EACCES (or EDEADLOCK after its own retries).
_WIN_CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EDEADLK})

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


@contextmanager
def exclusive_lock(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on *lock_path* (created if missing).

    Combines an in-process thread lock with an OS lock on the sidecar file
    (``fcntl.flock`` on POSIX, ``msvcrt.locking`` on Windows) so concurrent
    threads and concurrent processes are both serialized.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _process_lock_for(lock_path), lock_path.open("a+b") as lf:
        if sys.platform == "win32":
            import msvcrt

            deadline = time.monotonic() + _WIN_LOCK_TIMEOUT_S
            while True:
                lf.seek(0)
                try:
                    msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    # Only contention is worth retrying; anything else (e.g. a
                    # volume without byte-range locks) must surface, not spin.
                    if exc.errno not in _WIN_CONTENTION_ERRNOS:
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out waiting for lock {lock_path}"
                        ) from exc
                    time.sleep(0.01)
            try:
                yield
            finally:
                lf.seek(0)
                try:
                    msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
