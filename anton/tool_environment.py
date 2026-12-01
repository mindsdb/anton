"""anton's own uv tool environment, which an install under a umask of 002 left writable by the group.

`uv tool install` makes the environment, ``<uv tools>/anton-agent``, and the
``anton`` command that leads into it, under the umask of the process that ran
it. Under 002, the default for a user on many Linux systems, its folders are
0775 and its files 0664, so another account in the user's group could change
anton's code or add a ``.pth`` file, which then runs as the user at the next
start. The same holds for uv's package cache, whose files uv links into the
environment on Linux, and for uv's shared interpreters folder, where the
user's own ``uv python install`` keeps the interpreters their projects run
on. The installer and the updater now run uv under a umask of 077
(`anton.updater.install_release`), from no cache that another account can
reach (`private_cache_args`), and with an interpreter of anton's own, in a
folder only the user can enter (`private_python_env`).
`secure_own_tool_environment` closes an environment an older install left
open, and installs it again once, onto that interpreter.
"""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, Field, ValidationError

from anton.utils.private_dir import (
    PrivateFolderRefused,
    _path_mount,
    close_to_other_accounts,
    has_own_marker,
    leave_marker,
    make_private_dir,
    remove_tree_on_parent_mount,
)

#: The package uv names anton's tool environment after.
TOOL_NAME = "anton-agent"
#: The command anton's tool environment puts on the PATH.
COMMAND_NAME = "anton"
#: The marker the check leaves in the tool environment once it found the
#: environment closed to other accounts and running on anton's own
#: interpreter, or built it again. A new environment holds none, so the next
#: start checks it.
TOOL_ENVIRONMENT_MARKER = ".anton-tool-environment-checked"
#: Made in the environment once the check found it open, and kept until a
#: rebuild replaces the environment, so the start after a rebuild that failed
#: tries again, although the environment no longer reads as open by then.
REBUILD_PENDING = ".anton-tool-environment-rebuild"
#: How long the one rebuild may take, its network reads and `uv tool install`
#: together, and how long another start waits for it.
REBUILD_SECONDS = 300
#: anton's own uv cache, in uv's data folder (`private_cache_args`).
PRIVATE_CACHE = ".anton-cache"
#: The folder anton's own interpreters sit in, in uv's data folder (`private_python_env`).
PRIVATE_PYTHON = ".anton-python"
# A checkout or a permission change cannot establish the provenance of previously refused bytes.
# The shell installer replaces the whole interpreter directory when it sees this name.
REFUSED_PYTHON = ".anton-reinstall-required"

#: What the release lookup and the install raise when they can't finish.
_FAILURES = (OSError, ValueError, TimeoutError, subprocess.SubprocessError)


class ToolEnvironmentRefused(Exception):
    """The current interpreter cannot be trusted. Stop before using the installation."""


class _Entrypoint(BaseModel):
    """One command uv's receipt says the tool put on the PATH."""

    name: str
    install_path: Path = Field(alias="install-path")


class _ReceiptTool(BaseModel):
    entrypoints: list[_Entrypoint] = Field(default_factory=list)


class _Receipt(BaseModel):
    """What anton reads of the ``uv-receipt.toml`` uv leaves in a tool environment."""

    tool: _ReceiptTool


class ToolEnvironment(NamedTuple):
    """anton's uv tool environment, and the command that leads into it when uv's receipt names one."""

    folder: Path
    command: Path | None


def own_tool_environment() -> ToolEnvironment | None:
    """The uv tool environment this process runs from, when it is anton's own; None otherwise.

    That is ``sys.prefix`` when it is named `TOOL_NAME` and holds uv's
    receipt. A checkout's ``.venv``, a pip install and cowork-server's
    environment, which holds anton as a library, are not.
    """
    folder = Path(sys.prefix)
    receipt = folder / "uv-receipt.toml"
    if folder.name != TOOL_NAME or not receipt.is_file():
        return None
    try:
        parsed = _Receipt.model_validate(tomllib.loads(receipt.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError):
        return ToolEnvironment(folder=folder, command=None)
    command = next((entry.install_path for entry in parsed.tool.entrypoints if entry.name == COMMAND_NAME), None)
    return ToolEnvironment(folder=folder, command=command)


def uv_data_folder() -> Path:
    """The folder uv keeps its tools and interpreters in on macOS and Linux: ``$XDG_DATA_HOME/uv``, or ``~/.local/share/uv``."""
    data = os.environ.get("XDG_DATA_HOME")
    return (Path(data) if data and os.path.isabs(data) else Path.home() / ".local" / "share") / "uv"


def private_python_env() -> dict[str, str]:
    """The uv settings for anton's own installs, which keep the interpreter its tool environment runs on in `PRIVATE_PYTHON`.

    That folder sits in `uv_data_folder`, beside anton's own cache and its
    tool environment, so the folders above all three are the same ones. It
    is made 0700 here, and before that the folders above it, below the home
    folder, lose their group and other write bits, so no other account can
    move it aside or put another folder at its name (`close_to_other_accounts`).
    ``UV_PYTHON_INSTALL_DIR`` names it and ``UV_PYTHON_PREFERENCE=only-managed``
    keeps uv from every interpreter outside it: uv's shared ``python`` folder,
    where the user's own ``uv python install`` keeps interpreters under the
    user's umask, and the system's. uv downloads one into it when it holds
    none. ``UV_PYTHON_INSTALL_BIN=0`` leaves ``~/.local/bin`` as it is.

    Raises PrivateFolderRefused when another account could have changed
    what the folder holds, the folder included, or a link or a file holds
    its name; the message says to run the installer again, which makes the
    folder again. One root owns, as ``sudo`` can leave it, gets
    `make_private_dir`'s refusal. On Windows the settings are empty: uv's
    interpreters sit in the profile, whose permissions keep other accounts
    out.
    """
    if sys.platform == "win32":
        return {}
    home = Path.home()
    folder = uv_data_folder() / PRIVATE_PYTHON
    changed = PrivateFolderRefused(
        errno.EACCES,
        f"Another account on this computer could have changed {folder}, where anton keeps the Python it runs on, "
        f"so anton won't use it. {_RUN_THE_INSTALLER}",
        str(folder),
    )
    refusal = folder / REFUSED_PYTHON
    if os.path.lexists(refusal):
        raise changed
    if close_to_other_accounts(path=folder, home=home, preserve_unsafe_files=True):
        try:
            root = os.lstat(folder)
            if stat.S_ISDIR(root.st_mode) and root.st_uid == os.getuid() and not close_to_other_accounts(
                path=folder.parent, home=home, below=False
            ):
                _mark_pending(refusal)
        except OSError:
            # A read-only folder cannot hold the marker. The check also leaves
            # the original evidence on refused files for the next start.
            pass
        raise changed
    try:
        private = make_private_dir(path=folder)
    except FileExistsError:
        private = False
    if not private:
        raise PrivateFolderRefused(
            errno.EACCES,
            f"{folder}, where anton keeps the Python it runs on, is a link or a file, so anton won't use it. "
            f"{_RUN_THE_INSTALLER}",
            str(folder),
        )
    # make_private_dir makes a missing folder above it under the user's umask.
    if close_to_other_accounts(path=folder, home=home, below=False):
        raise changed
    return {"UV_PYTHON_INSTALL_DIR": str(folder), "UV_PYTHON_PREFERENCE": "only-managed", "UV_PYTHON_INSTALL_BIN": "0"}


#: The installer retains the refused tree privately and installs into a fresh folder.
_RUN_THE_INSTALLER = "Run the installer again, which makes that folder again"


def _runs_on_private_python() -> bool:
    """Whether this process runs on an interpreter in `PRIVATE_PYTHON`, by the name it reaches it through and by its real folder.

    A tool environment's ``pyvenv.cfg`` names an interpreter's ``bin``, by
    its folder or by the minor-version link uv keeps beside it, so
    ``sys.base_prefix`` is that name. Both it and the folder it resolves to
    must sit in `PRIVATE_PYTHON`, which no other account can enter: a link
    elsewhere that leads there, or one there that leads elsewhere, would let
    whoever can change that other folder change the interpreter.
    """
    private = os.path.realpath(uv_data_folder() / PRIVATE_PYTHON)
    base = Path(sys.base_prefix)
    return os.path.realpath(base.parent) == private and os.path.dirname(os.path.realpath(base)) == private


def waits_for_private_python() -> bool:
    """Whether anton's own tool environment, which this process runs from, still runs on another interpreter.

    The first-start rebuild moves it onto anton's own
    (`secure_own_tool_environment`), with the time it takes uv to download
    one and make the environment again. An update meanwhile would do the
    same within the updater's few seconds, and uv stopped half-way leaves no
    environment that starts, so the updater waits for that rebuild.
    """
    return sys.platform != "win32" and own_tool_environment() is not None and not _runs_on_private_python()


def private_cache_args() -> list[str]:
    """The cache arguments for anton's own uv installs: ``--cache-dir`` with a folder only the user can reach, or ``--no-cache``.

    On Linux uv links each file it installs to its copy in its cache, and it
    hashes neither again, even with ``--refresh``. The cache the user's own
    uv projects share keeps the modes their umask gave it, so another
    account may have changed a file there. anton's own cache,
    `PRIVATE_CACHE` in `uv_data_folder`, is 0700. Before each use the
    folders above it lose their group and other write bits, so no other
    account can move it aside while uv runs, and a cache another account
    could have changed (`close_to_other_accounts`) is removed and made
    again, empty. Where it can't be kept private, as when uv's data folder
    is missing or a link holds the name, uv installs with ``--no-cache``,
    from a temporary folder of its own. On Windows the list is empty: uv's
    cache sits in the profile, whose permissions keep other accounts out.
    """
    if sys.platform == "win32":
        return []
    cache = uv_data_folder() / PRIVATE_CACHE
    try:
        if not cache.parent.is_dir():
            return ["--no-cache"]
        if close_to_other_accounts(path=cache, home=Path.home()) and os.path.lexists(cache):
            remove_tree_on_parent_mount(cache)
        if make_private_dir(path=cache):
            return ["--cache-dir", str(cache)]
    except OSError:
        pass
    return ["--no-cache"]


def secure_own_tool_environment(*, say: Callable[[str], None], allow_network: bool | Callable[[], bool] = True) -> bool:
    """On macOS and Linux, close anton's own tool environment to other accounts, and install it again once when it was open or ran on another interpreter.

    It runs once per environment, behind `TOOL_ENVIRONMENT_MARKER`, and only
    in an environment the user owns. The group and other write bits come off
    everything in the environment, its command, and the folders above them
    below the home folder (`close_to_other_accounts`), and then the
    environment's folder becomes 0700 (`make_private_dir`). Whether it was
    open is judged on the modes it had before: an entry another account
    owns, a file other accounts could reach and write, or a file with a
    second name that the group or others could write. An environment that
    runs on anton's own interpreter (`_runs_on_private_python`) has that
    interpreter's folder judged and closed the same way (`private_python_env`).

    When a rebuild is needed, its network step runs only if ``allow_network``
    permits it. A callable reads the update preference after local checks.
    The replacement uses a verified release and private Python. It is staged
    beside the installed tool and exchanged with it atomically. An interrupted
    install leaves a complete environment at the launcher's path. On an ordinary
    network failure an intact installation can keep working and retry later.

    A refused private interpreter stays refused until repaired. A failed rebuild
    on an unsafe shared interpreter removes the installation and stops startup.

    Return True when another process or this one replaced the environment and
    the caller should restart. Report recoverable failures through ``say``.
    """
    if sys.platform == "win32":
        # The tool environment sits in the profile, whose list keeps other accounts out.
        return False
    environment = own_tool_environment()
    if environment is None:
        return False
    try:
        if os.lstat(environment.folder).st_uid != os.getuid():
            # Another account's environment, such as one an administrator shares, is not this user's to change.
            return False
        if _already_checked(environment.folder, say=say):
            return False
        return _check_once(environment=environment, say=say, allow_network=allow_network)
    except _FAILURES as exc:
        say(f"Could not check whether other accounts could change anton's files ({_reason(exc)}). anton checks again at the next start")
        return False


def _already_checked(folder: Path, *, say: Callable[[str], None]) -> bool:
    if not has_own_marker(folder=folder, marker=TOOL_ENVIRONMENT_MARKER):
        return False
    # An update can refuse the private Python after this tool was checked.
    # Its persistent refusal takes priority over the old completion marker.
    configured = uv_data_folder() / PRIVATE_PYTHON
    current = Path(sys.base_prefix).parent
    for python in {configured, current}:
        if python.name == PRIVATE_PYTHON and os.path.lexists(python / REFUSED_PYTHON):
            say(f"Cannot use anton's previously refused Python at {python}. {_RUN_THE_INSTALLER}")
            raise ToolEnvironmentRefused
    return True


def _check_once(*, environment: ToolEnvironment, say: Callable[[str], None], allow_network: bool | Callable[[], bool]) -> bool:
    """`secure_own_tool_environment`'s check and rebuild, under the lock on the environment."""
    home = Path.home()
    folder = environment.folder
    with _locked(folder) as seen:
        if not os.path.samestat(seen, os.lstat(folder)):
            # Another start built a new environment while this one waited.
            return True
        if _already_checked(folder, say=say):
            return False
        # Judged before make_private_dir changes the environment's own mode:
        # a folder that kept other accounts out kept them from what it holds.
        try:
            was_open = close_to_other_accounts(path=folder, home=home, preserve_unsafe_files=True)
            if was_open:
                # Record the required rebuild before erasing the evidence, even
                # if a later check is interrupted by a mount or storage error.
                _mark_pending(folder / REBUILD_PENDING)
                close_to_other_accounts(path=folder, home=home)
            if environment.command is not None and _owns_launcher(environment):
                close_to_other_accounts(path=environment.command.parent, home=home, below=False)
        except OSError as exc:
            say(f"Cannot verify anton's tool environment: {_reason(exc)}. Startup stopped")
            raise ToolEnvironmentRefused from exc
        # 0700, as uv makes it under umask 077: a __pycache__ folder Python
        # makes in it later under the user's umask is then out of other
        # accounts' reach, even while a rebuild that failed is pending.
        make_private_dir(path=folder)
        on_private_python = _runs_on_private_python()
        if on_private_python:
            try:
                private_python_env()
            except OSError as exc:
                say(f"Cannot use anton's Python: {_reason(exc)}")
                raise ToolEnvironmentRefused from exc
        pending = os.path.lexists(folder / REBUILD_PENDING)
        if not pending and on_private_python:
            leave_marker(folder=folder, marker=TOOL_ENVIRONMENT_MARKER)
            return False

        permitted = allow_network() if callable(allow_network) else allow_network
        if not permitted:
            reason = "automatic updates are disabled"
        elif not _owns_launcher(environment):
            reason = "the recorded launcher no longer belongs to this installation"
        else:
            say("Reinstalling anton once on a private Python while the installed command remains available")
            reason = _rebuild(environment, cache=private_cache_args())
        if reason is not None:
            if not on_private_python and _interpreter_others_could_change():
                _refuse_tool_environment(environment, reason=reason, say=say)
            until_then = "Other accounts can no longer change its files" if pending else "It keeps running on the Python it used until now"
            say(
                f"Could not reinstall anton ({reason}). {until_then}, and anton tries again at the next start. "
                f"To reinstall it yourself, run `uv tool uninstall {TOOL_NAME}`, then the installer"
            )
            return False
    return True


def _interpreter_others_could_change() -> bool:
    """Whether another account could have changed the interpreter this process runs on, judged without changing a mode.

    Its real folder (``sys.base_prefix``) counts as open when it, an entry
    below it, or a folder above it is an account's other than the user's or
    root's, or has a group or other write bit, a link's own mode aside.
    `close_to_other_accounts` lets a folder's own write bits pass, as it
    closes each folder before it lists it; this changes nothing, so an open
    folder counts too. Below the home folder, as uv keeps its shared
    interpreters there, the folders above count from the home down;
    elsewhere they count from the filesystem's root, and a folder root owns
    there is a system install, taken as an administrator's, so nothing below
    it is read. One that can't be read counts as open.
    """
    uid = os.getuid()

    def open_to_others(st: os.stat_result) -> bool:
        return st.st_uid not in (uid, 0) or (not stat.S_ISLNK(st.st_mode) and bool(st.st_mode & 0o022))

    def raise_error(exc: OSError) -> None:
        raise exc

    try:
        folder = Path(os.path.realpath(sys.base_prefix))
        home = Path(os.path.realpath(Path.home()))
        in_home = folder != home and folder.is_relative_to(home)
        top = home if in_home else Path(folder.anchor)
        at = top
        for part in folder.relative_to(top).parts:
            at = at / part
            if open_to_others(os.lstat(at)):
                return True
        seen = os.lstat(folder)
        if not in_home and seen.st_uid == 0:
            return False
        mount = _path_mount(folder)
        for current, folders, files in os.walk(folder, onerror=raise_error):
            for name in [*folders, *files]:
                entry = os.path.join(current, name)
                child = os.lstat(entry)
                if open_to_others(child) or child.st_dev != seen.st_dev or _path_mount(entry) != mount:
                    return True
        return False
    except OSError:
        return True


def _refuse_tool_environment(environment: ToolEnvironment, *, reason: str, say: Callable[[str], None]) -> None:
    """Remove anton's tool environment and its command, following no link, say so, and raise ToolEnvironmentRefused.

    What it says comes first: this process runs from those files, so it
    imports nothing once they are gone.
    """
    said = (
        f"Could not reinstall anton ({reason}), and another account on this computer could have changed "
        "the Python it ran on, so anton removed its own install and stops here. Once you're online, run the installer again"
    )
    say(said)
    try:
        if _owns_launcher(environment):
            os.unlink(environment.command)
        remove_tree_on_parent_mount(environment.folder)
    except OSError as exc:
        say(
            f"Could not remove it ({_reason(exc)}). Remove it with `uv tool uninstall {TOOL_NAME}`, "
            "then run the installer once you're online"
        )
    raise ToolEnvironmentRefused


@contextmanager
def _locked(folder: Path) -> Iterator[os.stat_result]:
    """Hold an exclusive flock on ``folder``, and yield its stat from before the wait.

    Another start that holds it is waited for, up to `REBUILD_SECONDS`;
    then TimeoutError is raised.
    """
    import fcntl

    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        seen = os.fstat(fd)
        deadline = time.monotonic() + REBUILD_SECONDS
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise TimeoutError("another start is still reinstalling anton") from None
                time.sleep(0.2)
        yield seen
    finally:
        os.close(fd)


def _mark_pending(pending: Path) -> None:
    """Make `REBUILD_PENDING`, an exclusive create that follows no link; a name already taken counts as made."""
    try:
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except FileExistsError:
        return
    os.close(fd)


def _owns_launcher(environment: ToolEnvironment) -> bool:
    """The receipt's path must still be uv's link to this installation."""
    command = environment.command
    if command is None or not command.is_absolute() or command.name != COMMAND_NAME or not command.is_symlink():
        return False
    try:
        owned_path = environment.folder.resolve(strict=True) / "bin" / COMMAND_NAME
        return command.resolve(strict=True) == owned_path and command.samefile(owned_path)
    except (OSError, RuntimeError):
        return False


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if sys.platform == "darwin":
            # fsync alone may leave prior writes in the drive's volatile cache.
            import fcntl

            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        else:
            os.fsync(fd)
    finally:
        os.close(fd)


def _sync_staged_tree(root: Path) -> None:
    """Flush the verified files and directory entries before they become the installed tool."""
    def fail(error: OSError) -> None:
        raise error

    for _, _, files, directory in os.fwalk(root, topdown=False, onerror=fail):
        for name in files:
            seen = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISREG(seen.st_mode):
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        os.fsync(directory)


def _exchange_folders(first: Path, second: Path) -> None:
    """Swap two directories in one filesystem operation, preserving the active name even on interruption."""
    libc = ctypes.CDLL(None, use_errno=True)
    left, right = os.fsencode(first), os.fsencode(second)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(left, right, 2)  # RENAME_SWAP
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, left, -100, right, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError(errno.ENOTSUP, "This filesystem cannot switch tool environments atomically")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(second))


def _finish_staged_receipt(*, stage: Path, environment: ToolEnvironment) -> Path:
    """Keep uv's release metadata and record the installed launcher's final path."""
    folder = stage / "tools" / TOOL_NAME
    receipt = folder / "uv-receipt.toml"
    raw = receipt.read_text(encoding="utf-8")
    record = _Receipt.model_validate(tomllib.loads(raw))
    staged_command = stage / "bin" / COMMAND_NAME
    if len(record.tool.entrypoints) != 1:
        raise ValueError("The staged release has an unexpected launcher receipt")
    entry = record.tool.entrypoints[0]
    if entry.name != COMMAND_NAME or entry.install_path != staged_command:
        raise ValueError("The staged release has an unexpected launcher receipt")
    if not _owns_launcher(ToolEnvironment(folder, staged_command)) or not _owns_launcher(environment):
        raise ValueError("The anton launcher changed during installation")
    # A fresh uv receipt has exactly one install-path per validated entrypoint.
    # Preserve all other TOML syntax, including uv's full dependency selection.
    path_field = r"""(\binstall-path\s*=\s*)(?:"(?:\\.|[^"\\])*"|'[^']*')"""
    updated, count = re.subn(path_field, lambda match: match[1] + json.dumps(str(environment.command), ensure_ascii=False), raw)
    intended = tomllib.loads(raw)
    intended["tool"]["entrypoints"][0]["install-path"] = str(environment.command)
    if count != 1 or tomllib.loads(updated) != intended:
        raise ValueError("Could not update the staged launcher's receipt")
    receipt.write_text(updated, encoding="utf-8")
    return folder


def _rebuild(environment: ToolEnvironment, *, cache: list[str]) -> str | None:
    """Build a complete relocatable uv tool beside the current one, then exchange their directories."""
    import anton
    from anton.updater import _fetch_latest_release_tag, install_release, resolve_release

    if shutil.which("uv") is None:
        return "uv is not on the PATH"
    deadline = time.monotonic() + REBUILD_SECONDS
    tag = f"v{anton.__version__}"
    latest = _fetch_latest_release_tag()
    try:
        if latest and Version(latest) > Version(anton.__version__):
            tag = latest
    except InvalidVersion:
        pass
    try:
        release = resolve_release(tag, deadline=deadline)
        python_env = private_python_env()
        stage = Path(tempfile.mkdtemp(dir=environment.folder.parent, prefix=".anton-rebuild-"))
        activating = False
        try:
            done = install_release(
                release, deadline=deadline, cache=cache, python_env=python_env,
                python=f"{sys.version_info.major}.{sys.version_info.minor}", refresh=True, stage=stage,
            )
            if done.returncode:
                return f"uv tool install exited with {done.returncode}"
            if Version(done.stdout.decode().strip()) != Version(tag):
                return "the staged package version does not match the selected release"
            replacement = _finish_staged_receipt(stage=stage, environment=environment)
            leave_marker(folder=replacement, marker=TOOL_ENVIRONMENT_MARKER)
            _sync_staged_tree(stage)
            _sync_directory(environment.folder.parent)
            activating = True
            _exchange_folders(replacement, environment.folder)
            return None
        finally:
            try:
                if activating:
                    # Keep both copies until both halves of the rename have reached disk.
                    _sync_directory(stage / "tools")
                    _sync_directory(environment.folder.parent)
                remove_tree_on_parent_mount(stage)
            except OSError:
                logging.getLogger(__name__).warning("Could not finish cleanup of the tool directory %s", stage, exc_info=True)
    except _FAILURES as exc:
        return _reason(exc)


def _reason(exc: BaseException) -> str:
    return (exc.strerror if isinstance(exc, OSError) else None) or str(exc) or type(exc).__name__
