"""Launch a fullstack artifact's backend script as a standalone subprocess.

Extracted from `anton/core/tools/tool_handlers.handle_launch_backend` so it
can be invoked outside of a ChatSession — notably from cowork, which
auto-relaunches backends when the user opens a preview after the Anton
session that created them has ended.

The helper owns: requirements.txt install into the scratchpad venv, free
port discovery, subprocess spawn with PR_SET_PDEATHSIG on Linux, HTTP/TCP
readiness probe, and stopping the folder's previous backend (tracked by the
caller or named in the folder's backend record, see backend_record.py). It does NOT own: artifact metadata writes (caller
updates `metadata.json.port` if appropriate), `--port`-flag protocol on
the backend script (assumed; callers wanting a different protocol should
build their own launcher).
"""
from __future__ import annotations

import asyncio
import atexit
import contextlib
import functools
import logging
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import psutil

from anton.core.artifacts import backend_record
from anton.core.artifacts.file_io import artifact_io_paths
from anton.core.artifacts.store import BACKEND_LOG_FILENAME
from anton.core.backends.appcontainer import AppContainerSandbox, KillOnCloseJob
from anton.core.backends.seatbelt import seatbelt_of
from anton.core.backends.sandbox import (
    BACKENDS_OFF_MESSAGE,
    agent_env,
    cell_sandbox_of,
    inherits_server_env,
    overlay_for_agent_code,
    parent_value_passes,
    read_policy_of,
)
from anton.utils.datasources import scrub_output
from anton.utils.private_dir import PRIVATE_DIR_MODE, anton_home, require_private_dir
from anton.utils.nofollow import open_append_nofollow, read_bytes_nofollow, relative_parts


_log = logging.getLogger(__name__)

_WINDOWS = sys.platform == "win32"

#: How long a stopping backend has between SIGTERM and SIGKILL, to flush its
#: state: the grace ``backend_record.stop_process_tree`` and a session's own
#: reap give it too.
_TERM_GRACE = 3.0

#: The least time a worktree process group gets between SIGTERM and SIGKILL,
#: for its members the drain doesn't know: what a backend started after its
#: own launcher exited.
_GROUP_TERM_FLOOR = 0.25

# Browsers refuse to open some ports up to 10080, so an app saved on one of those gets a new port.
_LOWEST_KEPT_PORT = 10081
# Ports an app is starting on again, so a second app saved with the same port doesn't start there too.
_PORTS_HELD: set[int] = set()
_EXITED_EARLY = "Error: backend exited early"

# Told to the agent about a full-stack app that declares saved connections,
# where the app reaches the user only once published: the publisher sends a
# connection's credentials only after a person approves them for that app.
CONNECTIONS_NEED_APPROVAL = (
    "This app uses saved connections. Their credentials are sent only with the user's approval, so the app "
    "appears in the preview after the user publishes it from the artifact card and approves its connections, "
    "unless they approved them for this app before. Tell the user that."
)


def app_backends_reachable(session) -> bool:
    """Whether the user's browser can open a backend this session starts
    (`ChatSessionConfig.app_backends_reachable`). A session object without
    the attribute (a test double) counts as reachable."""
    return getattr(session, "_app_backends_reachable", True) is not False


# What this launcher answers on a sandboxed deployment with live apps on.
SLOT_ONLY_MESSAGE = (
    "Error: on this deployment a live app runs only in an app slot, started by "
    "the launch_backend or generate_artifact tool, never in this process."
)


def build_datasource_env(vault, datasources, *, slug: str = "") -> dict[str, str]:
    """The complete `DS_*` set a backend is entitled to: its declared sources only.

    Shared by both launch paths on purpose. `handle_launch_backend`
    is what the agent calls; `generate_artifact` launches the backend itself at
    the end of its pipeline and never goes through that handler. Building this
    in only one of them means an artifact's credential exposure depends on WHO
    started it — the generator's own launch would hand the subprocess every
    `DS_*` in the process, which is exactly the inheritance this rule removes.

    Returns `{}` when nothing is declared or resolvable. That is still a
    meaningful answer: passed as `ds_env` it strips the inherited `DS_*`, which
    is the point for a backend that declared no datasource.
    """
    ds_env: dict[str, str] = {}
    for ref in datasources or []:
        if vault is None:
            _log.warning("Artifact %s declares datasources but there is no vault", slug)
            break
        # Per-ref so one unreadable connection cannot deny the others, and
        # env_for is the resolver a pad's own DS_* are built from.
        try:
            env = vault.env_for(ref.engine, ref.name)
        except Exception:
            _log.warning(
                "Could not resolve %s/%s for backend %s", ref.engine, ref.name, slug,
                exc_info=True,
            )
            continue
        if env is None:
            # Declared in metadata but gone from the vault: the backend would
            # fail on its first query with nothing saying why.
            _log.warning(
                "Artifact %s declares %s/%s, which is not in the vault",
                slug, ref.engine, ref.name,
            )
            continue
        from anton.core.datasources.data_vault import withheld_fields

        # Advisory only: a vault without records, or one that can't read this
        # one, still launches with what env_for gave.
        read_record = getattr(vault, "read_record", None)
        try:
            withheld = withheld_fields(read_record(ref.engine, ref.name)) if read_record else []
        except Exception:
            withheld = []
        if withheld:
            # The backend can't use these; name them so its 401 has a cause.
            _log.warning(
                "Artifact %s declares %s/%s, whose %s an app doesn't get (an MCP connection's token)",
                slug, ref.engine, ref.name, ", ".join(withheld),
            )
        # Enforced here too, not only in each vault's env_for, so a vault
        # that misses one still can't pass `_`-prefixed bookkeeping through.
        field_prefix = f"{ref.env_prefix}__"
        for key, value in env.items():
            field = key[len(field_prefix):] if key.startswith(field_prefix) else key
            if field.startswith("_"):
                continue
            ds_env[key] = value
    return ds_env


#: This process's own folder for `anton_state`, made when the per-user name is
#: held by something only another account could have put there.
_fallback_pythonpath_root: Path | None = None


def _anton_state_pythonpath_dir() -> str:
    """A private directory exposing ONLY the `anton_state` package, for PYTHONPATH.

    Pointing PYTHONPATH at the package's real parent would leak the whole anton
    repo (or its venv's site-packages) onto the backend's sys.path and shadow
    the scratchpad venv's own deps (fastapi/pydantic) — a local != published
    hazard. Instead we expose anton_state alone via a symlink (copy fallback).
    In the cloud the package is vendored into the bundle instead (see publisher).

    The folder sits in the temp folder, which every account shares on Linux.
    Python imports any module it finds on PYTHONPATH, and `sitecustomize` at
    every start, so only the current user may be able to create, fill or
    replace this folder. See `_anton_state_pythonpath_root` for how it is
    chosen.
    """
    import anton_state

    pkg = Path(anton_state.__file__).resolve().parent
    root = _anton_state_pythonpath_root()
    link = root / "anton_state"
    # Already linked to this package: leave it, so a backend another process
    # of this user is starting never finds the entry missing.
    if link.is_symlink() and Path(os.readlink(link)) == pkg:
        return str(root)
    # Reset the entry, then (re)link, which keeps it fresh and simple.
    if link.is_symlink() or link.exists():
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    try:
        link.symlink_to(pkg, target_is_directory=True)
    except OSError:
        shutil.copytree(pkg, link)
    return str(root)


def _anton_state_pythonpath_root() -> Path:
    """The folder `_anton_state_pythonpath_dir` fills, one only this user can change.

    On macOS and Linux it is ``<parent>/anton_state_pp-<uid>``, used only when
    it is a real folder this user owns that no group or other account can
    write, and pinned to 0700. Anything else at that name (a link, a file,
    another account's folder, or a folder anyone can write, which may already
    hold planted modules) is never used, and this process makes its own folder
    with mkdtemp instead, which it removes when it exits. The per-user folder
    is kept, because backends another process of this user started from it go
    on importing from it.

    Windows uses ``~/.anton`` or a fresh private folder in the profile
    when the legacy home is unavailable, independently of temporary directory overrides. POSIX
    verifies that every ancestor of the parent protects its entries, including
    the sticky bit on a shared system tmp (`_trusted_temp_parent`).
    """
    if sys.platform == "win32":
        try:
            home = anton_home()
        except OSError:
            return _windows_fallback_import_root()
        root = home / "anton_state_pp"
        require_private_dir(path=root, windows_acl=True)
        return root
    temp = _trusted_temp_parent()
    root = temp / f"anton_state_pp-{os.getuid()}"
    try:
        os.mkdir(root, PRIVATE_DIR_MODE)
    except FileExistsError:
        pass
    refusal = _unsafe_folder_reason(path=root)
    if refusal is None:
        # A umask can leave a new folder narrower than 0700, and an older
        # folder of this user's can be wider.
        require_private_dir(path=root)
        return root
    return _own_pythonpath_root(parent=temp, refusal=refusal)


def _windows_fallback_import_root() -> Path:
    """Keep one private import folder in the profile for this run, outside the refused legacy home."""
    global _fallback_pythonpath_root
    profile = Path.home()
    root = _fallback_pythonpath_root
    if root is None or root.parent != profile:
        root = Path(tempfile.mkdtemp(prefix=".anton-state-", dir=profile))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
    require_private_dir(path=root, windows_acl=True)
    _fallback_pythonpath_root = root
    return root


def _trusted_temp_parent() -> Path:
    """Choose a canonical parent where another user cannot rename our import directory.

    On Linux the user's runtime folder (``$XDG_RUNTIME_DIR``, such as
    ``/run/user/1000``) comes first when it is a real folder this user owns at
    0700: no other account can reach it, and systemd keeps it for the login
    session instead of ageing it out as some distributions age ``/tmp``. Then
    the temp folder, ``/tmp`` and the home folder. Each candidate is built
    inside the loop, so a process with no home still gets a temp folder.
    """
    candidates = (
        _runtime_dir,
        lambda: Path(tempfile.gettempdir()),
        lambda: Path("/tmp"),
        Path.home,
    )
    for candidate in candidates:
        try:
            chosen = candidate()
            if chosen is None:
                continue
            directory = chosen.resolve(strict=True)
            for ancestor in (*reversed(directory.parents), directory):
                st = ancestor.lstat()
                if not stat.S_ISDIR(st.st_mode) or st.st_uid not in (0, os.getuid()):
                    break
                if st.st_mode & 0o022 and not st.st_mode & stat.S_ISVTX:
                    break
            else:
                if os.access(directory, os.W_OK | os.X_OK):
                    return directory
        except (OSError, RuntimeError, KeyError):
            continue
    raise PermissionError("Could not find a trusted parent for the backend import directory")


def _runtime_dir() -> Path | None:
    """``$XDG_RUNTIME_DIR`` on Linux when it is a real folder this user owns at 0700, else None."""
    value = os.environ.get("XDG_RUNTIME_DIR")
    if not sys.platform.startswith("linux") or not value or not os.path.isabs(value):
        return None
    st = os.lstat(value)
    if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == PRIVATE_DIR_MODE:
        return Path(value)
    return None


def _own_pythonpath_root(*, parent: Path, refusal: str) -> Path:
    """This process's mkdtemp folder for `anton_state`, made on first use."""
    global _fallback_pythonpath_root
    cached = _fallback_pythonpath_root
    if cached is not None and cached.parent == parent and _unsafe_folder_reason(path=cached) is None:
        return cached
    _log.warning(
        "Refused the shared anton_state import folder; using a fresh one",
        extra={"event": "anton_state_folder_refused", "reason": refusal},
    )
    cached = Path(tempfile.mkdtemp(dir=parent, prefix=f"anton_state_pp-{os.getuid()}-"))
    # Only this process uses it, and one more is left behind each time
    # another account holds the per-user name, so it goes when the process does.
    atexit.register(shutil.rmtree, cached, ignore_errors=True)
    _fallback_pythonpath_root = cached
    return cached


def _unsafe_folder_reason(*, path: Path) -> str | None:
    """Why ``path`` could hold another account's modules, or None when only this user can change it."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return "missing"
    if stat.S_ISLNK(st.st_mode):
        return "symlink"
    if not stat.S_ISDIR(st.st_mode):
        return "not_a_folder"
    if st.st_uid != os.getuid():
        return "other_owner"
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return "writable_by_others"
    return None


def _resolve_backend_project_overlay(
    parent_env: dict[str, str],
    launch_settings: dict[str, str],
    workspace_overlay: dict[str, str] | None,
) -> dict[str, str]:
    windows = sys.platform == "win32"
    overlay = overlay_for_agent_code(launch_settings, windows=windows)
    project_settings = overlay_for_agent_code(workspace_overlay or {}, windows=windows)
    for key, value in project_settings.items():
        if (
            key not in overlay
            and key in parent_env
            and not key.startswith("DS_")
            and not parent_value_passes(key, host_basics=True)
        ):
            overlay[key] = value
    return overlay


def build_backend_env(
    extra_env: dict[str, str] | None,
    ds_env: dict[str, str] | None = None,
    *,
    inherit_server_env: bool = False,
    workspace_overlay: dict[str, str] | None = None,
) -> dict[str, str]:
    """Subprocess env: the server's environment + extra_env, with anton_state on PYTHONPATH.

    The backend is agent code, so the result is the allowlist a cell gets
    (``sandbox.agent_env``), with ``extra_env`` judged as a workspace .env,
    and none of the server's own ``DS_*``. Only a host that keeps the
    server's environment for its agent code (the CLI,
    ``inherit_server_env=True``) passes all of it on.

    ``workspace_overlay`` is the whole project .env. On a filtered host, a key
    the server also holds that the allowlist would drop gets the .env's value
    (as a cell does), instead of reaching the backend with no value at all.

    Public: `generate_artifact.verifiers.verify_backend` imports the artifact
    backend in the same venv (introspection subprocess) and must see the same
    `anton_state` injection, or a correct stateful backend fails its import.

    A non-None `ds_env` replaces the inherited DS_* entirely, so the backend
    sees only the datasources it declared.

    Bytecode writes are off: the backend runs with the artifact folder as cwd
    and on sys.path, so its local imports would leave `__pycache__` in the
    artifact.
    """
    env = {**os.environ}
    overlay = dict(extra_env or {})
    if not inherit_server_env:
        env = {key: value for key, value in env.items() if not key.startswith("DS_")}
        overlay = _resolve_backend_project_overlay(env, overlay, workspace_overlay)
    # Before the strip, so a caller's DS_* survive only when ds_env is None;
    # a project .env cannot add one to a backend that declared its own.
    env.update(overlay)
    if ds_env is not None:
        for key in [k for k in env if k.startswith("DS_")]:
            del env[key]
        env.update(ds_env)
    if not inherit_server_env:
        env = agent_env(env, overlay_keys=overlay, host_basics=True)
    isolated = _anton_state_pythonpath_dir()
    existing = env.get("PYTHONPATH", "")
    # Never pass the former predictable shared import directory to a child.
    obsolete = {
        os.path.normcase(os.path.abspath(Path(root) / "anton_state_pp"))
        for root in (tempfile.gettempdir(), "/tmp", "/private/tmp")
    }
    entries = [
        entry for entry in existing.split(os.pathsep)
        if existing and os.path.normcase(os.path.abspath(entry)) not in obsolete
    ]
    env["PYTHONPATH"] = os.pathsep.join([isolated, *entries])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# The most a host-side read of one artifact file takes under a read policy.
_ARTIFACT_FILE_LIMIT = 16 * 1024 * 1024


def read_artifact_text(
    folder: Path, name: str, pool: object, *, errors: str = "strict", tail_bytes: int | None = None
) -> str | None:
    """``folder/name`` as text, None when it is not a file.

    Agent code can write the artifact folder, so it can plant ``name`` as a
    link to a file it may not read itself. Under a read policy (Landlock or
    the desktop's Seatbelt sandbox) the host reads it only when the policy
    allows the file's real path, and through a nofollow open that refuses a
    link at the file or above it. A refusal raises OSError. With no policy
    the read is a plain one. With tail_bytes, read only the end of the file.
    """
    path = folder / name
    policy = read_policy_of(pool)
    if policy is None:
        if tail_bytes is not None and path.is_file():
            with path.open("rb") as handle:
                handle.seek(max(0, os.fstat(handle.fileno()).st_size - tail_bytes))
                return handle.read(tail_bytes).decode("utf-8", errors=errors)
        return path.read_text(encoding="utf-8", errors=errors) if path.is_file() else None
    if not name or Path(name).name != name or name == "..":
        raise OSError("expected an artifact filename")
    root, folder = artifact_io_paths(folder, policy)
    real = folder / name
    if not os.path.lexists(real):
        return None
    if not policy.allows_read(real):
        raise OSError(f"{name} is not readable under the sandbox")
    try:
        # Rooted at the filesystem anchor, so a link swapped in for any folder
        # above the file is refused too, not just one at the file.
        data = read_bytes_nofollow(
            root, real, limit=_ARTIFACT_FILE_LIMIT if tail_bytes is None else tail_bytes, tail=tail_bytes is not None
        )
    except ValueError as exc:
        raise OSError(str(exc)) from exc
    return data.decode("utf-8", errors=errors)


def _open_backend_log(folder: Path, *, trusted_root: Path | None):
    """The artifact's backend log, opened for append in this process.

    Agent code can write the artifact folder, so the open follows no link at
    the log itself and accepts only a regular file with no other hard link.
    Under the desktop's Seatbelt sandbox, ``trusted_root`` is the project the
    host granted, and the open follows no link anywhere below it, so the log
    must sit inside that project. Without a sandbox the host follows a linked
    artifact folder as it always has.
    """
    if trusted_root is not None:
        # Spelled as the realpath'd project spells it; a folder that resolves
        # outside it is refused as an OSError, which the callers report.
        root, log = trusted_root, Path(os.path.realpath(folder)) / BACKEND_LOG_FILENAME
        try:
            relative_parts(root, log)
        except ValueError as exc:
            raise OSError(f"the artifact folder {folder} is not inside the project") from exc
    else:
        root = Path(os.path.realpath(folder))
        log = root / BACKEND_LOG_FILENAME
    fd = open_append_nofollow(root, log)
    return os.fdopen(fd, "ab", buffering=0)


def _trusted_root(pool: object) -> Path | None:
    """The project the desktop's Seatbelt sandbox grants, or None without one."""
    seatbelt = seatbelt_of(pool)
    return None if seatbelt is None else seatbelt.project_dir


def parse_requirements(text: str) -> list[str]:
    """The installable lines of a requirements.txt.

    Comments, blanks and pip options (`-r`, `--index-url`) are dropped, and so
    is `anton_state`: the internal STATE SDK reaches the backend at runtime via
    PYTHONPATH (see `_anton_state_pythonpath_dir`) and is published to no
    registry, so a model that listed it would otherwise fail the install with
    "anton-state was not found in the package registry". Shared with the
    generator's `verify_backend`, so the verifier installs exactly what the
    launch will.
    """
    packages: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        pkg_name = re.split(r"[<>=!~ \[]", line, maxsplit=1)[0].strip()
        if pkg_name.replace("-", "_").lower() == "anton_state":
            continue
        packages.append(line)
    return packages


class ScratchpadPoolLike(Protocol):
    """Minimal surface the launcher needs from a scratchpad pool.

    Both `anton.core.backends.ScratchpadManager` and cowork's module-level
    pool wrapper satisfy this — the launcher stays decoupled from either
    concrete implementation.

    A pool may also carry `cell_sandbox`, the session's sandbox policy. It is
    optional, so callers read it with `sandbox.cell_sandbox_of()`: a pool
    without the attribute runs agent code unlocked.
    """

    async def venv_python(self, name: str) -> str | None: ...

    async def get_or_create(self, name: str) -> Any: ...
    # The returned object must expose:
    #     async install_packages(packages: list[str]) -> str


# One lock per artifact folder and event loop. On the desktop the agent's turn
# and the preview's auto-launch share one loop, and without the lock both could
# stop nothing (no record yet) and start a backend each, or run two installs
# into the same venv. asyncio.Lock binds to the loop that first waits on it,
# hence one table per loop.
_FOLDER_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)


#: How much of the backend log's end is read for its tail.
LOG_TAIL_WINDOW = 256 * 1024


def _scrubbed_log_tail(log_fd: int, since: int = 0) -> str:
    """Return the last 2000 characters of the backend log from offset `since`, scrubbed first.

    Read from the descriptor the launcher validated, never by name. Scrubbed
    before the cut, so a cut between a key and its token cannot strip the key;
    the window read is far wider than the tail kept. Blocking: run it in a
    thread.
    """
    size = os.fstat(log_fd).st_size
    start = max(0, since, size - LOG_TAIL_WINDOW)
    if hasattr(os, "pread"):
        data = os.pread(log_fd, max(0, size - start), start)
    else:
        # Windows has no pread. This descriptor shares its offset with the
        # backend's stdout, so it is moved only here, once the backend has
        # exited: both callers read the tail after the process ended.
        os.lseek(log_fd, start, os.SEEK_SET)
        chunks, remaining = [], size - start
        while remaining > 0:
            chunk = os.read(log_fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    return scrub_output(data.decode("utf-8", errors="replace"))[-2000:]


async def _spawn_backend(*cmd, env: dict[str, str], seatbelt=None, public_port=None, backend_port=None,
                         **kwargs) -> asyncio.subprocess.Process:
    if seatbelt is not None:
        seatbelt.prepare()
        if isinstance(seatbelt, AppContainerSandbox):
            cmd = seatbelt.wrap_server(cmd, public_port=public_port, inner_port=backend_port)
        else:
            cmd = seatbelt.wrap(cmd)
        env = seatbelt.child_env(env)
    return await asyncio.create_subprocess_exec(*cmd, env=env, **kwargs)


@dataclass(frozen=True)
class TrackedBackend:
    """One backend in a caller's ``tracked_backends`` table, keyed by slug.

    The table holds it as ``as_entry()``'s dict, the shape hosts read:
    cowork-server reads its own table's entries as its ``LaunchedBackend``.
    """

    proc: asyncio.subprocess.Process | None
    port: int | None
    pid: int | None = None
    log_path: str = ""

    @classmethod
    def from_entry(cls, *, entry: object) -> TrackedBackend:
        # The table is the caller's, so an entry may not be one this module wrote.
        if not isinstance(entry, dict):
            return cls(proc=None, port=None)
        return cls(proc=entry.get("proc"), port=entry.get("port"), pid=entry.get("pid"),
                   log_path=entry.get("log_path") or "")

    def as_entry(self) -> dict:
        return {"proc": self.proc, "port": self.port, "pid": self.pid, "log_path": self.log_path}


class BackendOwner:
    """Starts a chat's app backends, and stops them when its host asks.

    This plain owner starts each one with ``_spawn_backend`` and stops none
    itself: the holder of the ``tracked_backends`` table reaps them (the
    session's ``close``, or a host's own shutdown).
    """

    async def spawn(self, *cmd: str, **kwargs: Any) -> asyncio.subprocess.Process:
        return await _spawn_backend(*cmd, **kwargs)

    async def close(self) -> None:
        """Stop every backend this owner started."""


#: The owner of the backends a caller starts without one of its own.
PLAIN_BACKEND_OWNER = BackendOwner()


def backend_owner_of(*, session: object) -> BackendOwner:
    """The owner of the backends ``session`` starts (``ChatSession._backend_owner``).
    A session object without one (a test double, whose attribute may be a
    mock) gets the plain owner."""
    owner = getattr(session, "_backend_owner", None)
    return owner if isinstance(owner, BackendOwner) else PLAIN_BACKEND_OWNER


class WorktreeBackendOwner(BackendOwner):
    """The backends of a chat whose worktree can pass to another agent.

    It keeps each process it spawns apart from the slug table: another session
    can replace a slug, and a cancelled launch may never finish its readiness
    check or reach that table. ``close`` stops them all, with what they
    started, before the host hands the worktree on. On POSIX they share one
    process group. On Windows with no sandbox they share a kill-on-close job,
    which holds a grandchild whose parent already exited; under the
    AppContainer sandbox the launcher's own job holds each one's tree.
    """

    def __init__(self) -> None:
        self._starting: set[asyncio.Task] = set()
        self._owned: dict[asyncio.subprocess.Process, set[psutil.Process]] = {}
        self._closing = False
        self._group = None
        self._job: KillOnCloseJob | None = None
        self._drain_task: asyncio.Task | None = None
        self._group_signaled = False
        self._group_lock = asyncio.Lock()

    async def _group_id(self) -> int:
        # A live leader reserves its PGID even when a backend's launcher exits.
        # The pipe closes on host exit. No backend inherits its write end.
        async with self._group_lock:
            if self._group is None:
                # If the host exits without teardown, EOF also stops the group.
                guardian = "import os, signal, sys; sys.stdin.buffer.read(); os.killpg(0, signal.SIGKILL)"
                self._group = await asyncio.to_thread(
                    subprocess.Popen, [sys.executable, "-I", "-S", "-c", guardian],
                    process_group=0, env={}, cwd="/", stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            # Keep our direct child unreaped (including on an early exit).
            # That reserves its numeric PID until our last signal to its group.
            return self._group.pid

    def _stop_group(self, members: list[psutil.Process]) -> None:
        group = self._group
        if group is None:
            return
        if not self._group_signaled:
            try:
                floor = time.monotonic() + _GROUP_TERM_FLOOR
                os.killpg(group.pid, signal.SIGTERM)
                # A backend's SIGTERM handler may flush its state; the members
                # known by now get the grace a tracked backend gets, and the
                # group's other members at least the floor.
                backend_record.wait_exited(processes=members, timeout=_TERM_GRACE)
                time.sleep(max(0.0, floor - time.monotonic()))
                os.killpg(group.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                # Darwin returns EPERM when every member has exited but a
                # zombie still pins the group. Reap our guardian and require
                # the kernel to confirm the entire group is gone below.
                if sys.platform != "darwin":
                    raise
            self._group_signaled = True
            group.stdin.close()
        group.wait(timeout=3)
        # Only probe after reaping the leader. Retries never signal a reused
        # process group. The kernel checks membership without inspecting other
        # users' processes or scanning the desktop's whole process table.
        deadline = time.monotonic() + 3
        while True:
            try:
                os.killpg(group.pid, 0)
            except ProcessLookupError:
                self._group = None
                return
            except PermissionError:
                # A still-unreaped orphan on Darwin also produces EPERM for
                # signal zero. Keep the lease until ESRCH or proven PID reuse.
                if sys.platform != "darwin":
                    raise
            # The kernel can reuse the leader's PID only after the original
            # group has disappeared. A busy host may already have reused it.
            if psutil.pid_exists(group.pid):
                self._group = None
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("A worktree backend is still running.")
            time.sleep(0.05)

    def _stop_job(self) -> None:
        job = self._job
        if job is None:
            return
        if not job.stop(timeout=_TERM_GRACE):
            raise RuntimeError("A worktree backend is still running.")
        job.close()
        self._job = None

    async def spawn(self, *args, **kwargs) -> asyncio.subprocess.Process:
        if self._closing:
            raise RuntimeError("The worktree turn is closing.")

        async def start():
            if not _WINDOWS:
                kwargs["process_group"] = await self._group_id()
            proc = await _spawn_backend(*args, **kwargs)
            self._owned[proc] = set()
            if _WINDOWS and kwargs.get("seatbelt") is None:
                # Python starts its interpreter before any backend code runs,
                # so the backend joins the job before it can start a child.
                try:
                    if self._job is None:
                        self._job = KillOnCloseJob()
                    self._job.add(pid=proc.pid)
                except OSError:
                    proc.kill()
                    raise
            return proc

        task = asyncio.create_task(start())
        self._starting.add(task)
        # The caller still owns the open log descriptors needed for this spawn.
        # Finish acquiring the process handle before even a repeated Stop returns.
        cancelled = None
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as error:
                    cancelled = error
            proc = task.result()
        except Exception as error:
            # A Stop that came while the spawn failed still stops the caller.
            if cancelled is not None:
                raise cancelled from error
            raise
        finally:
            self._starting.discard(task)
        if cancelled is not None:
            raise cancelled
        return proc

    async def close(self) -> None:
        self._closing = True
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self._drain())
        await asyncio.shield(self._drain_task)

    async def _drain(self) -> None:
        if self._starting:
            await asyncio.wait(tuple(self._starting))
        for proc, remaining in tuple(self._owned.items()):
            if proc.returncode is None:
                try:
                    process = psutil.Process(proc.pid)
                    # Keep descendant identities across an incomplete close, even
                    # when the root has already exited by the time of the retry.
                    remaining.add(process)
                    remaining.update(await asyncio.to_thread(process.children, recursive=True))
                except psutil.NoSuchProcess:
                    pass
        members = [process for remaining in self._owned.values() for process in remaining]
        await asyncio.to_thread(self._stop_group, members)
        await asyncio.to_thread(self._stop_job)
        for proc, remaining in tuple(self._owned.items()):
            for process in tuple(remaining):
                if process.is_running() and not await asyncio.to_thread(backend_record.stop_process_tree, process):
                    raise RuntimeError("A worktree backend is still running.")
                remaining.discard(process)
            await proc.wait()
            self._owned.pop(proc)


def _folder_lock(folder: Path) -> asyncio.Lock:
    # A lock that was waited on keeps a reference to its loop, so the weak key
    # alone never drops a closed loop's table.
    for loop in [loop for loop in _FOLDER_LOCKS if loop.is_closed()]:
        _FOLDER_LOCKS.pop(loop, None)
    locks = _FOLDER_LOCKS.setdefault(asyncio.get_running_loop(), {})
    return locks.setdefault(str(folder.resolve()), asyncio.Lock())


async def _stop_previous(slug: str, folder: Path, tracked_backends: dict[str, dict]) -> None:
    """Stop the folder's previous backend: the one this caller tracks, and the
    one the folder's record names, which another session may have started."""
    # The dict is the caller's, so its entry may not hold a real process.
    prev = TrackedBackend.from_entry(entry=tracked_backends.pop(slug, None))
    prev_proc = prev.proc
    targets: list[tuple[psutil.Process, int | None]] = []
    # asyncio has not reaped a process whose returncode is still None, so its
    # pid cannot belong to anything else yet.
    if prev_proc is not None and getattr(prev_proc, "returncode", 0) is None:
        try:
            targets.append((psutil.Process(prev_proc.pid), prev.port))
        except psutil.NoSuchProcess:
            pass
        except (psutil.Error, TypeError, ValueError) as exc:
            _log.warning("cannot stop the tracked backend of %s: %s", slug, exc)
    try:
        recorded = await asyncio.to_thread(backend_record.find_recorded_process, folder)
    except Exception as exc:
        _log.warning("cannot look up the recorded backend of %s: %s", slug, exc)
        recorded = None
    if recorded is not None and all(recorded.process.pid != p.pid for p, _ in targets):
        targets.append((recorded.process, recorded.port))
    all_stopped = True
    for process, port in targets:
        try:
            stopped = await asyncio.to_thread(backend_record.stop_process_tree, process)
        except Exception as exc:
            _log.warning("cannot stop the previous backend of %s (pid %s, port %s): %s", slug, process.pid, port, exc)
            all_stopped = False
            continue
        if not stopped:
            _log.warning(
                "previous backend of %s is still running (pid %s, port %s)", slug, process.pid, port
            )
            all_stopped = False
    if isinstance(prev_proc, asyncio.subprocess.Process):
        with contextlib.suppress(TimeoutError, ProcessLookupError):
            await asyncio.wait_for(prev_proc.wait(), timeout=1)
    # Kept when a backend is still running, so the next launch tries again.
    if all_stopped:
        backend_record.remove_record(folder)


async def _discard_failed(slug: str, folder: Path, proc: asyncio.subprocess.Process, port: int) -> None:
    """Stop a backend that never got ready, with its children."""
    stopped = True
    if proc.returncode is None:
        try:
            target = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            target = None
        except psutil.Error as exc:
            _log.warning("cannot stop the failed backend of %s: %s", slug, exc)
            target, stopped = None, False
        if target is not None:
            stopped = await asyncio.to_thread(backend_record.stop_process_tree, target, timeout=2.0)
    with contextlib.suppress(TimeoutError, ProcessLookupError):
        await asyncio.wait_for(proc.wait(), timeout=1)
    if stopped:
        backend_record.remove_record(folder)
    else:
        # Kept so the next launch tries again.
        _log.warning("failed backend of %s is still running (pid %s, port %s)", slug, proc.pid, port)


class BackendPreviewDirectory(tempfile.TemporaryDirectory):
    """Private storage allocated by the host for a validated artifact copy.

    Keep this object alive while its preview is mounted. Only this launch's
    child receives read access. The host writes its log and process record.
    """

    def __init__(self) -> None:
        super().__init__(prefix="anton-backend-preview-")
        self.root = Path(self.name).resolve()

    def check_folder(self, folder: Path) -> None:
        if folder == self.root or not folder.is_relative_to(self.root) or folder.resolve(strict=True) != folder:
            raise ValueError("The preview artifact must be inside its allocated directory")


async def launch_artifact_backend(
    *,
    slug: str,
    artifact_folder: Path,
    scratchpad_pool: ScratchpadPoolLike,
    tracked_backends: dict[str, dict],
    path: str = "backend.py",
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    workspace_overlay: dict[str, str] | None = None,
    ds_env: dict[str, str] | None = None,
    health_path: str = "/",
    health_timeout: float = 10.0,
    reuse_running: bool = False,
    backend_owner: BackendOwner = PLAIN_BACKEND_OWNER,
    preview_directory: BackendPreviewDirectory | None = None,
    preferred_port: int | None = None,
) -> dict | str:
    """Launch the artifact's backend script in its scratchpad venv.

    Returns a dict `{slug, port, pid, url, log_path, proc, reused}` on success
    (caller is responsible for persisting `port` to artifact metadata if
    needed). Returns an error string on failure — the prefix tells the
    caller whether the failure is in script resolution, dependency
    install, or runtime readiness.

    `reuse_running` is for a caller that only needs the folder's backend up,
    such as a preview, rather than a fresh start after a code change: when
    the folder's recorded backend is still its own and answers on its port,
    that backend is returned (`reused` True, `proc` None) and nothing is
    stopped, installed or spawned. Without it, a preview that waited on the
    folder lock behind the agent's launch would stop the backend the agent
    has just started.

    The new backend keeps the port of the one it replaces, or `preferred_port`
    when none is running, if that port is free: the app's links keep working.

    `tracked_backends` is a dict the caller owns; the launcher stores the
    spawned `asyncio.subprocess.Process` under `slug` and reaps any
    previously-tracked process for the same slug before spawning. The
    folder's backend record is checked as well, so a backend started by
    another caller or session is stopped too. The caller is responsible for
    cleaning the dict on shutdown. Each entry is a `TrackedBackend.as_entry()`.

    `backend_owner` starts the process. A chat's own owner
    (`backend_owner_of(session=session)`) can stop what it started before its host
    hands a worktree on; the plain one leaves stopping to the dict's holder.

    `extra_env` is merged over the inherited `os.environ` for the spawned
    process only (e.g. datasource `DS_*` secrets) — it never mutates the
    parent's environment, keeping secrets scoped to the backend subprocess.

    `workspace_overlay` is the project .env as a whole, for the keys a filtered
    host's allowlist drops from the server's own environment (`build_backend_env`).

    `ds_env`, when given, is the backend's complete `DS_*` set: the inherited
    ones are dropped first, so a connection the artifact did not declare (or
    one a concurrent turn injected) cannot reach it. Callers that still route
    `DS_*` through `extra_env` keep the old merge-only behaviour.

    A pool with a sandbox policy gets `BACKENDS_OFF_MESSAGE` back before the
    pool is touched: a backend is a long-lived server running agent code,
    which the sandbox does not start. With live apps on it gets
    `SLOT_ONLY_MESSAGE` instead: the app runs in an app slot
    (`live_app_slots.launch_live_app`), never in this process.
    """
    if cell_sandbox_of(scratchpad_pool) is not None:
        from anton.core.artifacts.live_app_slots import live_apps_enabled

        return SLOT_ONLY_MESSAGE if live_apps_enabled() else BACKENDS_OFF_MESSAGE
    extra_args = list(extra_args or [])
    folder = artifact_folder
    if preview_directory is not None:
        preview_directory.check_folder(folder)
        desktop = seatbelt_of(scratchpad_pool)
        if desktop and any(preview_directory.root.is_relative_to(grant)
                           for grant in (desktop.project_dir, desktop.private_dir)):
            raise ValueError("Preview storage must be outside agent-writable folders")

    script = (folder / path).resolve()
    try:
        script.relative_to(folder.resolve())
    except ValueError:
        return f"Error: `path` must stay within the artifact folder ({folder})."
    if not script.is_file():
        return f"Error: backend script not found at {script}."

    if not isinstance(extra_args, list) or not all(isinstance(x, str) for x in extra_args):
        return "Error: `extra_args` must be a list of strings."
    if not health_path.startswith("/"):
        health_path = "/" + health_path

    venv_python = await scratchpad_pool.venv_python(slug)
    if not venv_python:
        return (
            "Error: scratchpad venv Python is not available. "
            "This usually means the runtime is remote, or no scratchpad cell "
            "has run yet to provision the venv."
        )

    # venv_python made the pad, so this only looks it up.
    pad = await scratchpad_pool.get_or_create(slug)
    async with _folder_lock(folder):
        if reuse_running:
            running = await _running_recorded_backend(slug, folder)
            if running is not None:
                return running
        install_error = await _install_requirements(
            slug, folder, scratchpad_pool, preview_directory=preview_directory
        )
        if install_error is not None:
            return install_error
        relaunch = functools.partial(
            _relaunch_locked,
            slug=slug,
            folder=folder,
            script=script,
            venv_python=venv_python,
            extra_args=extra_args,
            extra_env=extra_env,
            ds_env=ds_env,
            health_path=health_path,
            health_timeout=health_timeout,
            tracked_backends=tracked_backends,
            backend_owner=backend_owner,
            scratchpad_pool=scratchpad_pool,
            preview_directory=preview_directory,
            inherit_server_env=inherits_server_env(pad),
            workspace_overlay=workspace_overlay,
        )
        running_port = await _recorded_port(slug, folder)
        await _stop_previous(slug, folder, tracked_backends)
        async with _kept_port(preferred_port if running_port is None else running_port) as port:
            if port is not None:
                result = await relaunch(port=port)
                # A server without SO_REUSEADDR can't bind a port that was just visited.
                if not (isinstance(result, str) and result.startswith(_EXITED_EARLY)
                        and "already in use" in result.lower()):
                    return result
        return await relaunch(port=_free_port())


async def _running_recorded_backend(slug: str, folder: Path) -> dict | None:
    """The folder's recorded backend as a launch result, if it is the folder's
    own and accepts connections on its recorded port."""
    try:
        recorded = await asyncio.to_thread(backend_record.find_recorded_process, folder)
    except Exception as exc:
        _log.warning("could not look up the running backend of %s: %s", slug, exc)
        return None
    if recorded is None or not await asyncio.to_thread(_port_accepts, recorded.port):
        return None
    return {
        "slug": slug,
        "port": recorded.port,
        "pid": recorded.process.pid,
        "url": f"http://127.0.0.1:{recorded.port}",
        "log_path": str(folder / BACKEND_LOG_FILENAME),
        "proc": None,
        "reused": True,
    }


def _free_port() -> int:
    # Bind-and-close to discover a free port. There is a TOCTOU window
    # before the backend picks it up — acceptable in single-user dev.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _recorded_port(slug: str, folder: Path) -> int | None:
    try:
        recorded = await asyncio.to_thread(backend_record.find_recorded_process, folder)
    except Exception as exc:
        _log.warning("could not look up the port of %s: %s", slug, exc)
        return None
    return None if recorded is None else recorded.port


@contextlib.asynccontextmanager
async def _kept_port(port: int | None) -> AsyncIterator[int | None]:
    """`port` if a backend can start on it, else None. Held, so no other launch here keeps it meanwhile."""
    usable = port is not None and port >= _LOWEST_KEPT_PORT and await asyncio.to_thread(_port_is_free, port)
    if not usable or port in _PORTS_HELD:
        yield None
        return
    _PORTS_HELD.add(port)
    try:
        yield port
    finally:
        _PORTS_HELD.discard(port)


def _port_is_free(port: int) -> bool:
    if _port_accepts(port):
        return False  # also a server on all interfaces, which the bind below would not notice
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name == "posix":
            # As most servers bind: connections the old backend just closed don't count.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except (OSError, OverflowError):
            return False
        return True


def _port_accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except (OSError, OverflowError):
        return False


async def _install_requirements(
    slug: str, folder: Path, scratchpad_pool: ScratchpadPoolLike,
    *, preview_directory: BackendPreviewDirectory | None = None,
) -> str | None:
    """Install the folder's requirements.txt into the venv; the error to return, if any."""
    try:
        if preview_directory is None:
            req_text = read_artifact_text(folder, "requirements.txt", scratchpad_pool)
        else:
            try:
                req_text = read_bytes_nofollow(
                    preview_directory.root, folder / "requirements.txt", limit=_ARTIFACT_FILE_LIMIT
                ).decode("utf-8")
            except FileNotFoundError:
                return None
    except OSError as exc:
        return f"Error: could not read `requirements.txt`: {exc}"
    if req_text is None:
        return None
    packages = parse_requirements(req_text)
    if not packages:
        return None
    from datetime import datetime, timezone

    pad = await scratchpad_pool.get_or_create(slug)
    install_result = await pad.install_packages(packages)
    banner = (
        f"\n=== requirements.txt install "
        f"({datetime.now(timezone.utc).isoformat(timespec='seconds')}) ===\n"
    )
    try:
        log_root = preview_directory.root if preview_directory else _trusted_root(scratchpad_pool)
        with _open_backend_log(folder, trusted_root=log_root) as install_log:
            install_log.write(banner.encode("utf-8"))
            install_log.write(install_result.encode("utf-8"))
            install_log.write(b"\n")
    except OSError as exc:
        return f"Error: could not open the backend log: {exc}"
    if install_result.startswith(("Install failed", "Install timed out", "Install refused")):
        return "Error: dependency install failed for `requirements.txt`.\n" + install_result
    return None


async def _relaunch_locked(
    *,
    slug: str,
    folder: Path,
    script: Path,
    venv_python: str,
    extra_args: list[str],
    extra_env: dict[str, str] | None,
    ds_env: dict[str, str] | None,
    health_path: str,
    health_timeout: float,
    tracked_backends: dict[str, dict],
    backend_owner: BackendOwner,
    scratchpad_pool: ScratchpadPoolLike,
    inherit_server_env: bool,
    workspace_overlay: dict[str, str] | None,
    port: int,
    preview_directory: BackendPreviewDirectory | None = None,
) -> dict | str:
    """Spawn, record and health-check the new backend; the previous one is stopped.

    Runs under the folder lock through the health check: a second launch of the
    same folder waits, then stops this backend and starts its own, so exactly
    one runs at the end even though two were started.
    """
    seatbelt = seatbelt_of(scratchpad_pool)
    # The host can't connect into an AppContainer, so there the backend listens
    # on a port of its own and the launcher relays `port` to it.
    relayed = isinstance(seatbelt, AppContainerSandbox)
    backend_port = _free_port() if relayed else port

    # Read before the start: a file changed while it starts then counts as not running yet.
    code = await asyncio.to_thread(backend_record.code_digest, folder, script)
    cmd = [venv_python, str(script), "--port", str(backend_port), *extra_args]
    env = build_backend_env(
        extra_env,
        ds_env,
        inherit_server_env=inherit_server_env,
        workspace_overlay=workspace_overlay,
    )
    # On a desktop the backend runs under the session's sandbox, which
    # `_spawn_backend` prepares and wraps it in.
    if seatbelt is not None and preview_directory is not None:
        seatbelt = replace(seatbelt, read_only_dirs=(*seatbelt.read_only_dirs, preview_directory.root))
    log_path = folder / BACKEND_LOG_FILENAME
    try:
        log_root = preview_directory.root if preview_directory else _trusted_root(scratchpad_pool)
        log_fd = _open_backend_log(folder, trusted_root=log_root)
    except OSError as exc:
        return f"Error: could not open the backend log: {exc}"
    # The failure tail is read from this validated file, not reopened by name.
    tail_fd = os.dup(log_fd.fileno())
    log_start = os.fstat(tail_fd).st_size  # an earlier run's error is not this one's
    try:

        # PR_SET_PDEATHSIG so the backend dies with the parent on Linux. macOS
        # has no equivalent; we rely on caller-side reap there.
        preexec_fn = None
        if sys.platform.startswith("linux"):
            def _set_pdeathsig() -> None:
                try:
                    import ctypes

                    libc = ctypes.CDLL("libc.so.6", use_errno=True)
                    PR_SET_PDEATHSIG = 1
                    libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
                except Exception:
                    pass

            preexec_fn = _set_pdeathsig

        try:
            proc = await backend_owner.spawn(
                *cmd,
                seatbelt=seatbelt, public_port=port, backend_port=backend_port,
                cwd=str(folder),
                stdout=log_fd,
                stderr=log_fd,
                stdin=asyncio.subprocess.DEVNULL,
                preexec_fn=preexec_fn,
                env=env,
            )
        except OSError as exc:
            log_fd.close()
            return f"Error: failed to spawn backend: {exc}"
        finally:
            try:
                log_fd.close()
            except OSError:
                pass

        try:
            await asyncio.to_thread(
                backend_record.write_record, folder, pid=proc.pid, port=port, script=script,
                extra_args=extra_args, code=code, health_timeout=health_timeout,
            )
        except (OSError, psutil.Error) as exc:
            _log.warning("could not record backend of %s (pid %s): %s", slug, proc.pid, exc)

        # Readiness — try HTTP first, fall back to TCP-connect. HTTP 4xx
        # still counts as "process is alive and answering" → ready.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + health_timeout
        ready = False
        last_err: str | None = None
        while loop.time() < deadline:
            if proc.returncode is not None:
                # Worktree teardown retains ownership of the backend's process group.
                backend_record.remove_record(folder)
                tail = ""
                try:
                    tail = await asyncio.to_thread(_scrubbed_log_tail, tail_fd, log_start)
                except OSError:
                    pass
                return (
                    f"{_EXITED_EARLY} (rc={proc.returncode}) before "
                    f"binding to :{port}.\nLog tail:\n{tail}"
                )
            url = f"http://127.0.0.1:{port}{health_path}"
            try:
                await asyncio.wait_for(
                    loop.run_in_executor(
                        None, lambda: urllib.request.urlopen(url, timeout=1).close()
                    ),
                    timeout=1.5,
                )
                ready = True
                break
            except urllib.error.HTTPError:
                ready = True
                break
            except Exception as exc:
                last_err = str(exc)
                try:
                    await loop.run_in_executor(
                        None,
                        lambda: socket.create_connection(
                            ("127.0.0.1", port), timeout=0.5
                        ).close(),
                    )
                    ready = True
                    break
                except OSError:
                    await asyncio.sleep(0.2)

        if not ready:
            await _discard_failed(slug, folder, proc, port)
            tail = ""
            try:
                tail = await asyncio.to_thread(_scrubbed_log_tail, tail_fd, log_start)
            except OSError:
                pass
            return (
                f"Error: backend did not become ready on :{port} within "
                f"{health_timeout}s (last error: {last_err}).\nLog tail:\n{tail}"
            )

        tracked_backends[slug] = TrackedBackend(
            proc=proc, port=port, pid=proc.pid, log_path=str(log_path),
        ).as_entry()

        return {
            "slug": slug,
            "port": port,
            "pid": proc.pid,
            "url": f"http://127.0.0.1:{port}",
            "log_path": str(log_path),
            "proc": proc,
            "reused": False,
        }
    finally:
        os.close(tail_fd)
