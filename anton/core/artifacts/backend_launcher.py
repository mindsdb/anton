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
import uuid
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import psutil

from anton.core.artifacts import backend_record
from anton.core.artifacts.file_io import artifact_io_paths
from anton.core.artifacts.store import BACKEND_LOG_FILENAME
from anton.core.backends.appcontainer import AppContainerSandbox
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
from anton.utils.nofollow import open_append_nofollow, read_bytes_nofollow, relative_parts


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


def _private_state_root() -> Path:
    """Per-user, owner-only directory for the PYTHONPATH shim.

    The system temp dir can be shared; a fixed shared name would let another
    local user plant an `anton_state` that a backend then imports. On POSIX we
    use a uid-named dir and refuse one we don't own or others can write to.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:  # Windows: temp dir is already per-user
        root = Path(tempfile.gettempdir()) / "anton_state_pp"
        root.mkdir(parents=True, exist_ok=True)
        return root
    root = Path(tempfile.gettempdir()) / f"anton_state_pp_{getuid()}"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(root)
    if (
        not stat.S_ISDIR(st.st_mode)
        or st.st_uid != getuid()
        or st.st_mode & 0o022
    ):
        raise OSError(f"refusing unsafe anton_state directory: {root}")
    return root


def _anton_state_pythonpath_dir() -> str:
    """A private directory exposing ONLY the `anton_state` package, for PYTHONPATH.

    Pointing PYTHONPATH at the package's real parent would leak the whole anton
    repo (or its venv's site-packages) onto the backend's sys.path and shadow
    the scratchpad venv's own deps (fastapi/pydantic) — a local != published
    hazard. Instead we expose anton_state alone via a symlink (copy fallback).
    In the cloud the package is vendored into the bundle instead (see publisher).
    """
    import anton_state

    pkg = Path(anton_state.__file__).resolve().parent
    root = _private_state_root()
    link = root / "anton_state"
    # Atomic symlink swap so concurrent backend launches never see a missing link.
    if link.is_symlink():
        try:
            if link.resolve() == pkg:
                return str(root)
        except OSError:
            pass
    tmp_link = root / f".anton_state.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        tmp_link.symlink_to(pkg, target_is_directory=True)
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link, ignore_errors=True)
        os.replace(tmp_link, link)
    except OSError:
        try:
            tmp_link.unlink(missing_ok=True)
        except OSError:
            pass
        sig = _tree_signature(pkg)
        if not link.exists() or _read_copy_signature(link) != sig:
            # No symlink support (e.g. non-elevated Windows): keep a copy, and
            # refresh it whenever the installed package changed so an upgrade
            # never leaves backends importing a stale `anton_state`.
            tmp_dir = root / f".anton_state_copy.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            old_dir = root / f".anton_state_old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            try:
                shutil.copytree(pkg, tmp_dir)
                (tmp_dir / _COPY_SIGNATURE_FILE).write_text(sig)
                if link.exists():
                    os.replace(link, old_dir)
                os.replace(tmp_dir, link)
                shutil.rmtree(old_dir, ignore_errors=True)
            except OSError:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                if old_dir.exists() and not link.exists():
                    try:
                        os.replace(old_dir, link)
                    except OSError:
                        pass
                if not link.exists():
                    raise
    return str(root)


_COPY_SIGNATURE_FILE = ".anton_state_signature"


def _tree_signature(pkg: Path) -> str:
    """Cheap fingerprint (path, size, mtime) of the package's files."""
    import hashlib

    h = hashlib.sha256(str(pkg).encode())
    for f in sorted(pkg.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            st = f.stat()
            h.update(f"{f.relative_to(pkg)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _read_copy_signature(link: Path) -> str | None:
    try:
        return (link / _COPY_SIGNATURE_FILE).read_text()
    except OSError:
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
    env["PYTHONPATH"] = isolated + (os.pathsep + existing if existing else "")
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


def _scrubbed_log_tail(log_fd: int) -> str:
    """Return the last 2000 characters of the backend log, scrubbed first.

    Read from the descriptor the launcher validated, never by name. Scrubbed
    before the cut, so a cut between a key and its token cannot strip the key;
    the window read is far wider than the tail kept. Blocking: run it in a
    thread.
    """
    size = os.fstat(log_fd).st_size
    start = max(0, size - LOG_TAIL_WINDOW)
    if hasattr(os, "pread"):
        data = os.pread(log_fd, size - start, start)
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
    preview_directory: BackendPreviewDirectory | None = None,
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
            scratchpad_pool=scratchpad_pool,
            preview_directory=preview_directory,
            inherit_server_env=inherits_server_env(pad),
            workspace_overlay=workspace_overlay,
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


def _free_port() -> int:
    # Bind-and-close to discover a free port. There is a TOCTOU window
    # before the backend picks it up — acceptable in single-user dev.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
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
    scratchpad_pool: ScratchpadPoolLike,
    inherit_server_env: bool,
    workspace_overlay: dict[str, str] | None,
    preview_directory: BackendPreviewDirectory | None = None,
) -> dict | str:
    """Stop the previous backend, spawn, record and health-check the new one.

    Runs under the folder lock through the health check: a second launch of the
    same folder waits, then stops this backend and starts its own, so exactly
    one runs at the end even though two were started.
    """
    await _stop_previous(slug, folder, tracked_backends)

    port = _free_port()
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
    if seatbelt is not None:
        # On a desktop the backend runs under the session's sandbox.
        if preview_directory is not None:
            seatbelt = replace(seatbelt, read_only_dirs=(*seatbelt.read_only_dirs, preview_directory.root))
        seatbelt.prepare()
        if relayed:
            cmd = seatbelt.wrap_server(cmd, public_port=port, inner_port=backend_port)
        else:
            cmd = seatbelt.wrap(cmd)
        env = seatbelt.child_env(env)
    log_path = folder / BACKEND_LOG_FILENAME
    try:
        log_root = preview_directory.root if preview_directory else _trusted_root(scratchpad_pool)
        log_fd = _open_backend_log(folder, trusted_root=log_root)
    except OSError as exc:
        return f"Error: could not open the backend log: {exc}"
    # The failure tail is read from this validated file, not reopened by name.
    tail_fd = os.dup(log_fd.fileno())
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
            proc = await asyncio.create_subprocess_exec(
                *cmd,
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
        # Bypass any ambient HTTP_PROXY for the 127.0.0.1 probe.
        direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            while loop.time() < deadline:
                if proc.returncode is not None:
                    # Children it started are no longer its children, so nothing here
                    # can find or stop them.
                    backend_record.remove_record(folder)
                    tail = ""
                    try:
                        tail = await asyncio.to_thread(_scrubbed_log_tail, tail_fd)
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
                            None, lambda: direct_opener.open(url, timeout=1).close()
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
        except BaseException:
            # Cancelled mid-poll: stop the child (and its children) before
            # leaving, and finish that even if a second cancel arrives.
            with contextlib.suppress(Exception):
                await asyncio.shield(_discard_failed(slug, folder, proc, port))
            raise

        if not ready:
            await _discard_failed(slug, folder, proc, port)
            tail = ""
            try:
                tail = await asyncio.to_thread(_scrubbed_log_tail, tail_fd)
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
    finally:
        os.close(tail_fd)
