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
import logging
import os
import re
import shutil
import signal
import socket
import stat
import sys
import tempfile
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from typing import Any, Protocol

import psutil

from anton.core.artifacts import backend_record
from anton.core.artifacts.store import BACKEND_LOG_FILENAME
from anton.core.backends.sandbox import BACKENDS_OFF_MESSAGE, cell_sandbox_of
from anton.utils.datasources import scrub_output
from anton.utils.private_dir import PRIVATE_DIR_MODE, anton_home, require_private_dir


_log = logging.getLogger(__name__)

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


def build_backend_env(
    extra_env: dict[str, str] | None,
    ds_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Subprocess env: inherited environ + extra_env, with anton_state on PYTHONPATH.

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
    # Before the strip, so a caller's DS_* survive only when ds_env is None;
    # a project .env cannot add one to a backend that declared its own.
    env.update(extra_env or {})
    if ds_env is not None:
        for key in [k for k in env if k.startswith("DS_")]:
            del env[key]
        env.update(ds_env)
    isolated = _anton_state_pythonpath_dir()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = isolated + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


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


def _scrubbed_log_tail(log_path: Path) -> str:
    """Return the last 2000 characters of the backend log, scrubbed first.

    Scrubbed before the cut, so a cut between a key and its token cannot strip
    the key. Blocking, and the log grows across relaunches: run it in a thread.
    """
    return scrub_output(log_path.read_text(errors="replace"))[-2000:]


# One lock per artifact folder and event loop. On the desktop the agent's turn
# and the preview's auto-launch share one loop, and without the lock both could
# stop nothing (no record yet) and start a backend each, or run two installs
# into the same venv. asyncio.Lock binds to the loop that first waits on it,
# hence one table per loop.
_FOLDER_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)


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
    prev = tracked_backends.pop(slug, None)
    prev = prev if isinstance(prev, dict) else {}
    prev_proc = prev.get("proc")
    targets: list[tuple[psutil.Process, int | None]] = []
    # asyncio has not reaped a process whose returncode is still None, so its
    # pid cannot belong to anything else yet.
    if prev_proc is not None and getattr(prev_proc, "returncode", 0) is None:
        try:
            targets.append((psutil.Process(prev_proc.pid), prev.get("port")))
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


async def launch_artifact_backend(
    *,
    slug: str,
    artifact_folder: Path,
    scratchpad_pool: ScratchpadPoolLike,
    tracked_backends: dict[str, dict],
    path: str = "backend.py",
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    ds_env: dict[str, str] | None = None,
    health_path: str = "/",
    health_timeout: float = 10.0,
    reuse_running: bool = False,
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

    `tracked_backends` is a dict the caller owns; the launcher stores the
    spawned `asyncio.subprocess.Process` under `slug` and reaps any
    previously-tracked process for the same slug before spawning. The
    folder's backend record is checked as well, so a backend started by
    another caller or session is stopped too. The caller is responsible for
    cleaning the dict on shutdown.

    `extra_env` is merged over the inherited `os.environ` for the spawned
    process only (e.g. datasource `DS_*` secrets) — it never mutates the
    parent's environment, keeping secrets scoped to the backend subprocess.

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

    async with _folder_lock(folder):
        if reuse_running:
            running = await _running_recorded_backend(slug, folder)
            if running is not None:
                return running
        install_error = await _install_requirements(slug, folder, scratchpad_pool)
        if install_error is not None:
            return install_error
        return await _relaunch_locked(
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
        )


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


def _port_accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


async def _install_requirements(
    slug: str, folder: Path, scratchpad_pool: ScratchpadPoolLike
) -> str | None:
    """Install the folder's requirements.txt into the venv; the error to return, if any."""
    req_path = folder / "requirements.txt"
    if not req_path.is_file():
        return None
    packages = parse_requirements(req_path.read_text(encoding="utf-8"))
    if not packages:
        return None
    from datetime import datetime, timezone

    pad = await scratchpad_pool.get_or_create(slug)
    install_result = await pad.install_packages(packages)
    banner = (
        f"\n=== requirements.txt install "
        f"({datetime.now(timezone.utc).isoformat(timespec='seconds')}) ===\n"
    )
    with open(folder / BACKEND_LOG_FILENAME, "ab", buffering=0) as install_log:
        install_log.write(banner.encode("utf-8"))
        install_log.write(install_result.encode("utf-8"))
        install_log.write(b"\n")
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
) -> dict | str:
    """Stop the previous backend, spawn, record and health-check the new one.

    Runs under the folder lock through the health check: a second launch of the
    same folder waits, then stops this backend and starts its own, so exactly
    one runs at the end even though two were started.
    """
    await _stop_previous(slug, folder, tracked_backends)

    # Bind-and-close to discover a free port. There is a TOCTOU window
    # before the backend picks it up — acceptable in single-user dev.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cmd = [venv_python, str(script), "--port", str(port), *extra_args]
    log_path = folder / BACKEND_LOG_FILENAME
    log_fd = open(log_path, "ab", buffering=0)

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
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(folder),
            stdout=log_fd,
            stderr=log_fd,
            stdin=asyncio.subprocess.DEVNULL,
            preexec_fn=preexec_fn,
            env=build_backend_env(extra_env, ds_env),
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
            backend_record.write_record, folder, pid=proc.pid, port=port, script=script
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
            # Children it started are no longer its children, so nothing here
            # can find or stop them.
            backend_record.remove_record(folder)
            tail = ""
            try:
                tail = await asyncio.to_thread(_scrubbed_log_tail, log_path)
            except OSError:
                pass
            return (
                f"Error: backend exited early (rc={proc.returncode}) before "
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
            tail = await asyncio.to_thread(_scrubbed_log_tail, log_path)
        except OSError:
            pass
        return (
            f"Error: backend did not become ready on :{port} within "
            f"{health_timeout}s (last error: {last_err}).\nLog tail:\n{tail}"
        )

    tracked_backends[slug] = {
        "proc": proc,
        "port": port,
        "pid": proc.pid,
        "log_path": str(log_path),
    }

    return {
        "slug": slug,
        "port": port,
        "pid": proc.pid,
        "url": f"http://127.0.0.1:{port}",
        "log_path": str(log_path),
        "proc": proc,
        "reused": False,
    }
