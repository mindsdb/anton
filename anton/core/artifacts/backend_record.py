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
import json
import logging
import os
import time
from pathlib import Path
from typing import NamedTuple

import psutil

from anton.core.artifacts.internal_files import BACKEND_RECORD_FILENAME
from anton.utils.nofollow import read_bytes_nofollow, replace_text_nofollow

_log = logging.getLogger(__name__)

_RECORD_LIMIT = 4096
# psutil derives the start time from the boot time on Linux, which moves when
# the wall clock is stepped. A reused pid would also need this folder as its
# cwd, or the recorded script and port in its cmdline, to be mistaken for ours.
_CREATE_TIME_TOLERANCE = 1.0


class RecordedBackend(NamedTuple):
    process: psutil.Process
    port: int


def record_path(folder: Path) -> Path:
    return folder / BACKEND_RECORD_FILENAME


def write_record(folder: Path, *, pid: int, port: int, script: Path) -> None:
    """Record ``pid`` as the folder's backend. Raises OSError or psutil.Error."""
    try:
        create_time = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        # The backend died at once; the health check reports why.
        _log.debug("backend pid %s exited before it was recorded", pid)
        return
    text = json.dumps({"pid": pid, "create_time": create_time, "port": port, "script": str(script)})
    replace_text_nofollow(folder, record_path(folder), text)


def remove_record(folder: Path) -> None:
    try:
        record_path(folder).unlink(missing_ok=True)
    except OSError as exc:
        _log.warning("could not remove the backend record of %s: %s", folder.name, exc)


def find_recorded_process(folder: Path) -> RecordedBackend | None:
    """The live process the folder's record names, if it is this folder's backend."""
    slug = folder.name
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
    pid, create_time, port, script = record
    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        if abs(process.create_time() - create_time) >= _CREATE_TIME_TOLERANCE:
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
    return RecordedBackend(process, port)


def _parse(raw: bytes) -> tuple[int, float, int, str] | None:
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    pid, create_time, port, script = (data.get(k) for k in ("pid", "create_time", "port", "script"))
    if type(pid) is not int or pid <= 0 or type(port) is not int or not isinstance(script, str):
        return None
    if isinstance(create_time, bool) or not isinstance(create_time, (int, float)):
        return None
    return pid, float(create_time), port, script


def _runs_from(process: psutil.Process, folder: Path, *, script: str, port: int) -> bool:
    """The launcher starts backends with cwd set to the folder; a backend that
    changed directory is still recognised by its script and port arguments."""
    with contextlib.suppress(OSError, psutil.AccessDenied):
        if os.path.samefile(process.cwd(), folder):
            return True
    try:
        Path(script).resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return False
    args = process.cmdline()
    return script in args and any(
        flag == "--port" and value == str(port) for flag, value in zip(args, args[1:])
    )
