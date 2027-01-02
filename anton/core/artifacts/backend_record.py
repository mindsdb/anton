"""The record of the backend process an artifact folder last launched.

`launch_artifact_backend` keeps the processes it starts in a dict its caller
owns, and cowork-server builds a new session, with a new dict, for every
turn. A relaunch in a later turn, or from the preview, therefore cannot see
the previous process through that dict. This record, kept in the artifact
folder, lets any later launch find the previous process and stop it.

A recorded pid is trusted only when the process still has the recorded start
time and runs from this folder: the pid may have been reused, and a copied
folder carries a record that names the original's backend.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import psutil

from anton.core.artifacts.internal_files import BACKEND_RECORD_FILENAME
from anton.core.artifacts.live_app_slots import LAUNCH_FILES
from anton.utils.nofollow import read_bytes_nofollow, replace_text_nofollow
from anton.utils.private_dir import left_unread

_log = logging.getLogger(__name__)

_RECORD_LIMIT = 64 * 1024
_CODE_FILE_LIMIT = 8 * 1024 * 1024
# A reused pid would also need this folder as its cwd, or the recorded script
# and port in its cmdline, to be mistaken for ours.
_START_TIME_TOLERANCE = 1.0


class RecordedBackend(NamedTuple):
    process: psutil.Process
    port: int
    script: str
    extra_args: tuple[str, ...]
    # `code_digest` of what it was started on; "" in an older record.
    code: str
    # The seconds its launch allowed it to start; 0 in an older record.
    health_timeout: float


def record_path(folder: Path) -> Path:
    return folder / BACKEND_RECORD_FILENAME


def code_digest(folder: Path, script: str | Path) -> str:
    """A hash of the app's launch files, not of data it may read from `static/`; an unreadable one counts as absent."""
    digest = hashlib.sha256()
    paths = {folder.resolve() / name for name in LAUNCH_FILES} | {Path(script).resolve()}
    for path in sorted(paths):
        try:
            data = read_bytes_nofollow(folder.resolve(), path, limit=_CODE_FILE_LIMIT)
        except (OSError, ValueError):
            continue
        digest.update(f"{path.name}:{len(data)}:".encode() + data)
    return digest.hexdigest()


def write_record(
    folder: Path, *, pid: int, port: int, script: Path, extra_args: Sequence[str] = (), code: str = "",
    health_timeout: float = 0,
) -> None:
    """Record ``pid`` as the folder's backend. Raises OSError or psutil.Error."""
    try:
        start_time = _start_time(psutil.Process(pid))
    except psutil.NoSuchProcess:
        # The backend died at once; the health check reports why.
        _log.debug("backend pid %s exited before it was recorded", pid)
        return
    record = {
        "pid": pid, "start_time": start_time, "port": port, "script": str(script), "extra_args": list(extra_args),
        "code": code, "health_timeout": health_timeout,
    }
    text = json.dumps(record)
    if len(text) > _RECORD_LIMIT:
        # A record too long to read back would hide the process from the launch that must stop it.
        text = json.dumps({**record, "extra_args": []})
    replace_text_nofollow(folder, record_path(folder), text)


def remove_record(folder: Path) -> None:
    try:
        record_path(folder).unlink(missing_ok=True)
    except OSError as exc:
        _log.warning("could not remove the backend record of %s: %s", folder.name, exc)


def find_recorded_process(folder: Path) -> RecordedBackend | None:
    """The live process the folder's record names, if it is this folder's backend.

    A workspace at the home folder keeps its artifacts in ``~/.anton``. A
    record there that the check of ``~/.anton`` passed over (`left_unread`),
    such as root's record that its group or others can write, names no
    backend, as every reader of such an entry treats it as absent.
    """
    slug = folder.name
    if left_unread(record_path(folder)):
        _log.debug("backend record of %s was passed over by the check of ~/.anton", slug)
        return None
    try:
        raw = read_bytes_nofollow(folder, record_path(folder), limit=_RECORD_LIMIT)
    except FileNotFoundError:
        return None
    except OSError as exc:
        _log.debug("unreadable backend record for %s: %s", slug, exc)
        return None
    record = _parse(raw)
    if record is None:
        _log.debug("malformed backend record for %s", slug)
        return None
    pid, start_time, port, script, extra_args, code, health_timeout = record
    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        if abs(_start_time(process) - start_time) >= _START_TIME_TOLERANCE:
            _log.info("backend record of %s names pid %s, now another process", slug, pid)
            return None
        if not _runs_from(process, folder, script=script, port=port):
            _log.info("backend record of %s names pid %s, which runs outside this folder", slug, pid)
            return None
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return None
    except psutil.AccessDenied:
        _log.warning("cannot inspect pid %s recorded for backend %s: access denied", pid, slug)
        return None
    except (psutil.Error, OSError) as exc:
        _log.warning("cannot inspect pid %s recorded for backend %s: %s", pid, slug, exc)
        return None
    return RecordedBackend(process, port, script, extra_args, code, health_timeout)


def _start_time(process: psutil.Process) -> float:
    """When ``process`` started, stable for the life of the process.

    psutil's create_time() on Linux adds the boot time it re-reads from
    /proc/stat each call, a whole-second value that moves when the wall clock
    is stepped, so a recorded value could stop matching its own process. On
    Linux this is the start in seconds since boot instead.
    """
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{process.pid}/stat", "rb") as stat:
                fields = stat.read().rpartition(b")")[2].split()
        except (FileNotFoundError, ProcessLookupError):
            raise psutil.NoSuchProcess(process.pid) from None
        # Field 22 of proc_pid_stat(5); the split starts at field 3.
        with contextlib.suppress(ValueError, IndexError):
            return int(fields[19]) / os.sysconf("SC_CLK_TCK")
    return process.create_time()


def _parse(raw: bytes) -> tuple[int, float, int, str, tuple[str, ...], str, float] | None:
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    pid, start_time, port, script = (data.get(k) for k in ("pid", "start_time", "port", "script"))
    if type(pid) is not int or pid <= 0 or type(port) is not int or not isinstance(script, str):
        return None
    if isinstance(start_time, bool) or not isinstance(start_time, (int, float)):
        return None
    if not math.isfinite(start_time):
        return None
    # These are absent from a record written before a restart needed them.
    extra_args, code = data.get("extra_args", []), data.get("code", "")
    if not isinstance(extra_args, list) or not all(isinstance(arg, str) for arg in extra_args):
        return None
    health_timeout = data.get("health_timeout", 0)
    if not isinstance(code, str) or isinstance(health_timeout, bool) or not isinstance(health_timeout, (int, float)):
        return None
    return pid, float(start_time), port, script, tuple(extra_args), code, float(health_timeout)


def _runs_from(process: psutil.Process, folder: Path, *, script: str, port: int) -> bool:
    """The launcher starts backends with cwd set to the folder; a backend that
    changed directory is still recognised by its script and port arguments."""
    with contextlib.suppress(OSError, psutil.AccessDenied):
        if os.path.samefile(process.cwd(), folder):
            return True
    try:
        Path(script).resolve().relative_to(folder.resolve())
    except (OSError, ValueError, RuntimeError):
        return False
    args = process.cmdline()
    return script in args and any(
        flag == "--port" and value == str(port) for flag, value in zip(args, args[1:])
    )


_POLL_INTERVAL = 0.1
_KILL_GRACE = 1.0


def stop_process_tree(process: psutil.Process, *, timeout: float = 3.0) -> bool:
    """Terminate ``process`` and its descendants, kill what outlives ``timeout``.

    True when every one of them is gone; a zombie counts as gone. Never raises.

    A child of this process is never waited on with psutil: on POSIX that is a
    waitpid, which takes the exit status from asyncio's child watcher, and
    asyncio then reports 255 for a backend it launched. Its status is polled
    instead and asyncio reaps it.
    """
    try:
        targets = [*process.children(recursive=True), process]
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return True
    except psutil.AccessDenied:
        return False
    own = {p.pid for p in targets if _is_own_posix_child(p)}
    _signal_all(targets, "terminate")
    alive = _wait_gone(targets, own, timeout)
    if alive:
        _signal_all(alive, "kill")
        alive = _wait_gone(alive, own, _KILL_GRACE)
    return not alive


def wait_exited(*, processes: list[psutil.Process], timeout: float) -> bool:
    """Whether every one of ``processes`` exits within ``timeout`` seconds; a
    zombie counts as exited.

    Each one's status is polled and none is waited on, so a child of this
    process keeps its exit status for asyncio (see ``stop_process_tree``).
    """
    return not _wait_gone(processes, {p.pid for p in processes}, timeout)


def _is_own_posix_child(process: psutil.Process) -> bool:
    if os.name != "posix":
        return False
    try:
        return process.ppid() == os.getpid()
    except psutil.Error:
        return False


def _signal_all(processes: list[psutil.Process], method: str) -> None:
    for process in processes:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            getattr(process, method)()


def _gone(process: psutil.Process) -> bool:
    try:
        return process.status() == psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return True
    except psutil.AccessDenied:
        return False


def _wait_gone(processes: list[psutil.Process], own: set[int], timeout: float) -> list[psutil.Process]:
    deadline = time.monotonic() + timeout
    polled = [p for p in processes if p.pid in own]
    while True:
        polled = [p for p in polled if not _gone(p)]
        if not polled or time.monotonic() >= deadline:
            break
        time.sleep(_POLL_INTERVAL)
    others = [p for p in processes if p.pid not in own]
    if others:
        _, others = psutil.wait_procs(others, timeout=max(0.0, deadline - time.monotonic()))
    return [*polled, *others]
