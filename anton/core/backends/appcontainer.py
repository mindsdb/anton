"""The Windows AppContainer confinement for agent code on a desktop.

The Windows counterpart of ``seatbelt.SeatbeltSandbox``, and a drop-in for it:
a host passes one as ``ChatSessionConfig.seatbelt_sandbox``, and every spawn
site that wraps agent code in Seatbelt on a Mac wraps it here instead. ``wrap``
returns a command that starts this module as a small launcher, which starts the
real program in an AppContainer inside a job object and relays its exit code.

What a process in the container reaches, measured on windows-latest (ENG-4908):

- read, write and execute in ``project_dir`` and ``private_dir``, and read and
  execute in ``read_only_dirs``, ``attachment_dirs`` and the server's own
  Python. Each is granted to the container's SID once per server
  (``prepare``/``wrap``). The grant is an inheritable ACE on the folder. A
  worktree profile keeps its ACEs and caches across a chat's turns, and
  revokes them when the chat ends or its worktree is gone or made again
  (``keep_worktree_profile``). Each project has a container of its
  own, and a private folder of its own below the account's, so the grants one
  project's code holds never reach another project's or another account's;
- what Windows grants every AppContainer: the system folders, Program Files,
  the registry's machine keys. Nothing in the person's profile: not Cowork's
  data homes or Electron's user data, not Documents, and not the Credential
  Manager, where Cowork keeps OAuth refresh tokens. That list is why this is an
  AppContainer and not a low-integrity token: low integrity blocks only the
  folders it is labelled against, and reads the Credential Manager;
- no other process: it can't open the server to read its environment;
- the internet and the private network. Not loopback, in either direction.
  Windows exempts a container from loopback isolation only with an admin's
  ``CheckNetIsolation``, and even exempted, a host can't connect into one.
  So an app backend is started with ``wrap_server``, and its port is carried
  over named pipes (``appcontainer_relay``).

So ``denied_roots`` deny nothing here, because nothing is allowed that is not
granted, and ``allows_read``, which judges a server-side read for a cell,
allows only the grants.

The job object kills the whole tree when the launcher ends, so ending a cell
ends what the cell started. Killing the launcher is enough.

Standard library only, like the Seatbelt module.
"""

from __future__ import annotations

import os
import hashlib
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from anton.core.backends import appcontainer_profiles
from anton.core.backends.appcontainer_relay import INNER_RELAY, INNER_RELAY_NAME
from anton.core.backends.seatbelt import SeatbeltSandbox, SeatbeltUnavailable, _inside

#: The prefix of each Cowork account's container name. A profile is keyed by
#: name, so every server of one account derives the same SID and the grants one
#: server made stay valid for the next, and no other account's code holds them.
CONTAINER_NAME = "MindsHub.Cowork.AgentCode"

#: internetClient and privateNetworkClientServer: PyPI and the person's own
#: databases on their network. Not internetClientServer: nothing should accept
#: connections from the internet.
CAPABILITIES = ("S-1-15-3-1", "S-1-15-3-3")

FULL, READ = "F", "RX"

#: anton's package folder, which holds the cell's boot script.
ANTON_PACKAGE = Path(__file__).resolve().parents[2]
_granted: set[tuple[str, str, str]] = set()
_grant_lock = threading.Lock()
_lifecycle_lock = threading.Lock()
_swept_accounts: set[Path] = set()
_sids: dict[str, str] = {}


def _folder_identity(*, folders: Sequence[Path]) -> tuple[tuple[int, int], ...] | None:
    """Which folders on disk ``folders`` name now (device and file ID), or None
    when one is gone or not a folder.

    A folder removed and made again at the same path is another folder: it has
    none of the old one's ACEs, so a grant remembered for the path no longer holds.
    """
    identity = []
    for folder in folders:
        try:
            st = os.stat(folder)
        except OSError:
            return None
        if not stat.S_ISDIR(st.st_mode):
            return None
        identity.append((st.st_dev, st.st_ino))
    return tuple(identity)


class _KeptProfile(NamedTuple):
    lease: appcontainer_profiles.ProfileLease
    worktree_dirs: tuple[Path, ...]
    # ``_folder_identity`` of ``worktree_dirs`` when the profile was kept.
    identity: tuple[tuple[int, int], ...]

    def still_there(self) -> bool:
        """Whether every worktree is still the folder the profile's grants are on."""
        return _folder_identity(folders=self.worktree_dirs) == self.identity


#: Worktree profiles this server keeps between a chat's turns, by container
#: name. A host may build a session for each turn; the next turn on the same
#: folders takes the profile back, with its caches and grants, rather than
#: retiring it and granting a new one.
_kept_profiles: dict[str, _KeptProfile] = {}


#: Loaded by every Python in the container (``child_env`` puts its folder on
#: PYTHONPATH). Since 3.12.4, ``os.mkdir(path, 0o700)`` on Windows, which
#: ``tempfile.mkdtemp`` uses, gives the folder its own ACL for SYSTEM,
#: Administrators and the owner, and nothing else. A container's process also
#: needs a grant to the container, so it could make a temp folder but not use
#: it: pip's sdist builds and any ``TemporaryDirectory`` failed. In the
#: container the folder inherits instead. Every temp folder sits in the
#: private folder, which only the person and the container can reach.
#:
#: It also stands in for ``nt._getfinalpathname`` when Windows refuses it.
#: Naming a file by its drive letter asks the mount manager, which no
#: AppContainer may ask, so ``os.path.realpath`` (tarfile runs it on every
#: archive member, pip on every sdist) failed with "access is denied" on any
#: path. The device form of the name is allowed, and the launcher passes the
#: map from devices to drive letters in VOLUMES_ENV.
SITECUSTOMIZE = """\
import os as _os
import sys as _sys

# The version denotes completed initialization, including migration from the
# hook a venv's .pth loaded before this file.
_run = _sys.platform == "win32" and "ANTON_APPCONTAINER_VOLUMES" in _os.environ and getattr(_os, "_anton_container", None) != 2
if _run:
    import builtins as _builtins
    import io as _io
    import nt as _nt
    import ntpath as _ntpath
    import subprocess as _subprocess

    _older = hasattr(_os, "_anton_container")
    _final = getattr(_sys.modules.get("_anton_appcontainer_hook"), "_final", None) if _older else None
    _final = _final or _nt._getfinalpathname

    def _initialize(_final, older):
        # Keep each attempt's closures separate. If an import fails, restore the
        # previous hooks so a retry cannot wrap a half-installed compatibility shim.
        previous = (_os.mkdir, _os.open, _builtins.open, _io.open,
                    _subprocess.Popen._get_handles, _nt._getfinalpathname, _ntpath._getfinalpathname)
        try:
            if not older:
                _mkdir = _os.mkdir

                def _inheriting_mkdir(path, mode=0o777, *, dir_fd=None):
                    return _mkdir(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)

                _os.mkdir = _inheriting_mkdir

                # An AppContainer token cannot open the null device at all, so os.devnull and
                # subprocess.DEVNULL fail. Stand in for it with pipes: a read end whose writer
                # is already closed reads as end-of-file, and a drained pipe discards writes.
                _os_open = _os.open
                try:
                    _os.close(_os_open(_os.devnull, _os.O_RDWR))
                except PermissionError:
                    _sep = _os.sep
                    _nulls = ("nul", "nul:", _sep * 2 + "." + _sep + "nul")
                    _sink = []

                    def _is_null(path):
                        if isinstance(path, int):
                            return False
                        try:
                            path = _os.fsdecode(_os.fspath(path))
                        except TypeError:
                            return False
                        return path.lower().replace("/", _sep) in _nulls

                    def _null_read():
                        r, w = _os.pipe()
                        _os.close(w)
                        return r

                    def _null_write():
                        if not _sink:
                            import threading

                            r, w = _os.pipe()

                            def _drain():
                                while _os.read(r, 65536):
                                    pass

                            threading.Thread(target=_drain, name="anton-null-sink", daemon=True).start()
                            _sink.append(w)
                        return _os.dup(_sink[0])

                    def _null_fd(reading):
                        return _null_read() if reading else _null_write()

                    def _open_fd(path, flags, *args, **kwargs):
                        if _is_null(path):
                            return _null_fd(flags & 3 == _os.O_RDONLY)
                        return _os_open(path, flags, *args, **kwargs)

                    _os.open = _open_fd
                    _open = _builtins.open

                    def _open_file(file, mode="r", *args, **kwargs):
                        if _is_null(file):
                            fd = _null_fd("r" in mode and "+" not in mode)
                            return _open(fd, mode.replace("a", "w").replace("x", "w"), *args, **kwargs)
                        return _open(file, mode, *args, **kwargs)

                    _builtins.open = _io.open = _open_file

                    _get_handles = _subprocess.Popen._get_handles

                    def _handles(self, stdin, stdout, stderr):
                        devnull = _subprocess.DEVNULL
                        fds = []
                        if stdin == devnull:
                            stdin = _null_read()
                            fds.append(stdin)
                        if stdout == devnull:
                            stdout = _null_write()
                            fds.append(stdout)
                        if stderr == devnull:
                            stderr = _null_write()
                            fds.append(stderr)
                        try:
                            return _get_handles(self, stdin, stdout, stderr)
                        finally:
                            for fd in fds:
                                _os.close(fd)

                    _subprocess.Popen._get_handles = _handles

            # An older hook's stand-in imports ctypes on first use. On Python 3.13
            # ctypes imports sysconfig, which calls realpath, which calls that stand-in
            # with ctypes half loaded, and every process in the container died. Put the
            # real function back, then load ctypes before replacing it again.
            _nt._getfinalpathname = _ntpath._getfinalpathname = _final
            import ctypes as _ctypes

            _volumes = [pair.split("=", 1) for pair in _os.environ.get("ANTON_APPCONTAINER_VOLUMES", "").split(";") if "=" in pair]

            def _device_name(path):
                ctypes = _ctypes
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CreateFileW.restype = ctypes.c_void_p
                handle = k32.CreateFileW(str(path), 0, 7, None, 3, 0x02000000, None)
                if handle in (None, ctypes.c_void_p(-1).value):
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    buf = ctypes.create_unicode_buffer(32768)
                    if not k32.GetFinalPathNameByHandleW(ctypes.c_void_p(handle), buf, 32768, 2):  # VOLUME_NAME_NT
                        raise ctypes.WinError(ctypes.get_last_error())
                    return buf.value
                finally:
                    k32.CloseHandle(ctypes.c_void_p(handle))

            def _getfinalpathname(path):
                try:
                    return _final(path)
                except PermissionError as error:
                    try:
                        name = _device_name(path)
                    except OSError:
                        raise error from None
                    for drive, device in _volumes:
                        if name.lower().startswith(device.lower() + "\\\\"):
                            return "\\\\\\\\?\\\\" + drive + name[len(device):]
                    raise

            _nt._getfinalpathname = _ntpath._getfinalpathname = _getfinalpathname

            # pip builds a package in a process whose PYTHONPATH it sets itself, so
            # this hook misses it there; a .pth in the venv reaches it. Written here,
            # in the container, so a link planted in the venv leads only where agent
            # code could write anyway. A venv the container can't write is left alone.
            if _sys.prefix != _sys.base_prefix:
                _site = _os.path.join(_sys.prefix, "Lib", "site-packages")

                def _put(path, text):
                    try:
                        with open(path, encoding="utf-8") as fh:
                            if fh.read() == text:
                                return
                    except OSError:
                        pass
                    part = "%s.%d" % (path, _os.getpid())
                    with open(part, "w", encoding="utf-8") as fh:
                        fh.write(text)
                    _os.replace(part, path)

                try:
                    with open(__file__, encoding="utf-8") as _fh:
                        _put(_os.path.join(_site, "_anton_appcontainer_hook.py"), _fh.read())
                    _put(_os.path.join(_site, "_anton_appcontainer_hook.pth"), "import _anton_appcontainer_hook\\n")
                except OSError:
                    pass
        except BaseException:
            (_os.mkdir, _os.open, _builtins.open, _io.open,
             _subprocess.Popen._get_handles, _nt._getfinalpathname, _ntpath._getfinalpathname) = previous
            raise
        _os._anton_container = 2

    _initialize(_final, _older)
    del _initialize
"""

#: The environment variable that carries "C:=\\Device\\HarddiskVolume3;..." into the container.
VOLUMES_ENV = "ANTON_APPCONTAINER_VOLUMES"

#: In the account's private folder, beside the projects' own: the container
#: reads it and can't write it, so the server's writes there can't be redirected.
STARTUP_DIR = "python-startup"

#: Each project's private folder, below the account's.
PROJECTS_DIR = "projects"
# Worktree profiles in this namespace always participate in lease tracking.
# An older sidecar can still be using its untracked SID in PROJECTS_DIR.
WORKTREE_PROFILES_DIR = "worktree-projects"

#: The hook's name in a venv, where the hook puts a copy of itself.
VENV_HOOK = "_anton_appcontainer_hook"


def _container_name(private: Path) -> str:
    key = os.path.normcase(os.path.abspath(private))
    return f"{CONTAINER_NAME}.{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}"


def _forget_grants(name: str) -> None:
    with _grant_lock:
        _granted.difference_update([key for key in _granted if key[2] == name])
        _sids.pop(name, None)


def _project_key(*, project_dir: Path, worktree_dirs: tuple[Path, ...]) -> str:
    # ACLs stay on a SID. Sessions with different worktrees need different SIDs,
    # including the ordinary chat whose only grant is the original checkout.
    paths = [os.path.normcase(str(project_dir))]
    paths.extend(sorted({os.path.normcase(str(path)) for path in worktree_dirs}))
    return hashlib.sha256("\0".join(paths).encode("utf-8")).hexdigest()[:16]


class AppContainerSandbox(SeatbeltSandbox):
    """The folders one session's agent code may reach on a Windows desktop."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # Grants stay on a container's SID for good, so one shared by two
        # projects would let each reach the other's folders and attachments.
        # The container and its writable private folder are the project's own.
        key = _project_key(project_dir=self.project_dir, worktree_dirs=self.worktree_dirs)
        namespace = WORKTREE_PROFILES_DIR if self.worktree_dirs else PROJECTS_DIR
        account = self.private_dir
        # Hosts may copy a normalized policy, including one from an earlier
        # release. Its sandbox-writable private directory cannot own our ledger.
        if (account.parent.name in (PROJECTS_DIR, WORKTREE_PROFILES_DIR)
                and len(account.name) == 16 and all(ch in "0123456789abcdef" for ch in account.name)):
            account = account.parents[1]
        object.__setattr__(self, "private_dir", account / namespace / key)
        object.__setattr__(self, "_writable", (self.project_dir, self.private_dir, *self.worktree_dirs))

        if self.worktree_dirs and self.private_dir.resolve() != self.private_dir:
            raise ValueError("the AppContainer private directory must be canonical")
        object.__setattr__(self, "_lease", None)
        managed = (self.ledger_dir, self.account_dir / WORKTREE_PROFILES_DIR)
        if any(_inside(area, grant) or _inside(grant, area)
               for area in managed for grant in (self.project_dir, *self.worktree_dirs)):
            raise ValueError("the checkout overlaps the host's AppContainer profile storage")

    @property
    def ledger_dir(self) -> Path:
        return self.account_dir / "worktree-profiles"

    def _remember_grants(self, paths: Sequence[Path]) -> None:
        with _lifecycle_lock:
            if self.worktree_dirs and self._lease is None:
                kept = _kept_profiles.pop(self.container_name, None)
                if kept is not None and kept.still_there():
                    # Its open lease kept every other server from retiring it,
                    # so this server's grants still hold.
                    object.__setattr__(self, "_lease", kept.lease)
                elif kept is not None:
                    # A worktree was removed and made again at its path (an
                    # agent's branch folder comes back where it was). The new
                    # folder has none of the profile's ACEs, so the profile
                    # retires and this session grants afresh on a new lease.
                    kept.lease.release(cleanup=self._retire_profile)
            if self.ledger_dir not in _swept_accounts or (self.worktree_dirs and self._lease is None):
                appcontainer_profiles.sweep(directory=self.ledger_dir, cleanup=self._retire_profile)
                _swept_accounts.add(self.ledger_dir)
            if not self.worktree_dirs:
                return
            if self._lease is None:
                lease = appcontainer_profiles.ProfileLease(
                    directory=self.ledger_dir, name=self.container_name, private_dir=self.private_dir,
                )
                object.__setattr__(self, "_lease", lease)
                # Another sidecar may have retired this SID since our last turn.
                _forget_grants(self.container_name)
            self._lease.record(paths)

    def keep_worktree_profile(self) -> None:
        """End this session's use of its worktree profile, and keep the profile
        for the next session on the same folders: a host may build a session
        for each turn of a chat.

        A second lease on the same folders ends here, since the kept one holds
        the profile. A kept profile whose worktree is gone (its agent ended
        and the host removed the folder) or is another folder at the same
        path is retired here. A server that exits closes its leases, and the
        next server's sweep retires what they held.
        """
        with _lifecycle_lock:
            lease = self._lease
            object.__setattr__(self, "_lease", None)
            if lease is not None:
                identity = _folder_identity(folders=self.worktree_dirs)
                if self.container_name in _kept_profiles or identity is None:
                    lease.release(cleanup=self._retire_profile)
                else:
                    _kept_profiles[self.container_name] = _KeptProfile(lease, self.worktree_dirs, identity)
            for name, kept in list(_kept_profiles.items()):
                if kept.lease.directory == self.ledger_dir and not kept.still_there():
                    del _kept_profiles[name]
                    kept.lease.release(cleanup=self._retire_profile)

    def release_worktree_profile(self) -> None:
        """Retire this session's worktree profile now, at the end of its chat,
        unless another session still holds it."""
        with _lifecycle_lock:
            leases = [self._lease]
            kept = _kept_profiles.pop(self.container_name, None)
            if kept is not None:
                leases.append(kept.lease)
            try:
                for lease in leases:
                    if lease is not None:
                        lease.release(cleanup=self._retire_profile)
            finally:
                object.__setattr__(self, "_lease", None)

    def _retire_profile(self, name: str, private: Path, paths: Sequence[Path]) -> None:
        if (private.parent != self.account_dir / WORKTREE_PROFILES_DIR or len(private.name) != 16
                or any(ch not in "0123456789abcdef" for ch in private.name)
                or name != _container_name(private) or private.resolve() != private):
            raise SeatbeltUnavailable("invalid private directory for a retired AppContainer")
        sid = container_sid(name)
        for path in paths:
            if not path.anchor or not Path(path.anchor).is_dir():
                raise SeatbeltUnavailable("an AppContainer grant is on an unavailable drive")
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            result = subprocess.run(
                ["icacls", str(path), "/remove:g", f"*{sid}", "/L", "/Q"], capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                raise SeatbeltUnavailable(f"could not retire a worktree grant on {path}")
        if private.exists():
            shutil.rmtree(private)
        _, _, _, _, userenv = _api()
        hr = userenv.DeleteAppContainerProfile(name)
        if hr != 0 and hr & 0xffffffff not in (0x80070002, 0x80070490):
            raise SeatbeltUnavailable(f"could not retire AppContainer {name} (0x{hr & 0xffffffff:08x})")
        _forget_grants(name)

    def profile(self) -> str:
        raise NotImplementedError("an AppContainer has no profile text; its grants are ACLs")

    @property
    def account_dir(self) -> Path:
        """The private folder the host passed, which holds every project's."""
        return self.private_dir.parents[1]

    @property
    def startup_dir(self) -> Path:
        return self.account_dir / STARTUP_DIR

    @property
    def container_name(self) -> str:
        """This project's container, in this account: one per project private folder."""
        return _container_name(self.private_dir)

    def allows_read(self, path: Path | str) -> bool:
        """Only what the container itself can read: a host tool reading for a
        cell must not reach a file the cell can't, such as the person's pictures."""
        real = Path(os.path.realpath(path))
        return any(_inside(real, Path(os.path.realpath(grant))) for grant in self._read_grants())

    def child_env(self, env: Mapping[str, str]) -> dict[str, str]:
        child = super().child_env(env)
        # Windows points an AppContainer's TEMP at its own AC\Temp, which
        # nothing outside the container cleans up. Python reads TMPDIR first;
        # the others are for everything else.
        child["TEMP"] = child["TMP"] = child["TMPDIR"]
        startup = str(self.startup_dir)
        child["PYTHONPATH"] = os.pathsep.join(p for p in (startup, child.get("PYTHONPATH", "")) if p)
        return child

    def prepare(self) -> None:
        if sys.platform == "win32":
            self._remember_grants([*self._writable, self.startup_dir, *self.read_only_dirs, *self.attachment_dirs])
        super().prepare()
        startup = self.startup_dir
        startup.mkdir(exist_ok=True)
        (startup / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
        (startup / INNER_RELAY_NAME).write_text(INNER_RELAY, encoding="utf-8")
        if sys.platform != "win32":
            raise SeatbeltUnavailable("AppContainer confinement needs Windows, so agent code was not started")
        grants = [(path, FULL) for path in self._writable]
        grants.append((startup, READ))
        grants += [(path, READ) for path in (*self.read_only_dirs, *self.attachment_dirs)]
        for path, rights in grants:
            _grant(path, rights, self.container_name, **({"lease": self._lease} if self._lease else {}))

    def wrap(self, argv: Sequence[str]) -> list[str]:
        """``argv`` started in the container, through this module's launcher.

        Raises SeatbeltUnavailable rather than return an unconfined command.
        """
        target = [str(arg) for arg in argv]
        if not target or not os.path.isabs(target[0]):
            raise ValueError("the sandboxed program must be an absolute path")
        if sys.platform != "win32":
            raise SeatbeltUnavailable("AppContainer confinement needs Windows, so agent code was not started")
        folders = _program_dirs(Path(target[0]), self._writable)
        self._remember_grants([*folders, ANTON_PACKAGE.parent])
        for folder in folders:
            _grant(folder, READ, self.container_name, **({"lease": self._lease} if self._lease else {}))
        # Importing anton lists the folder that holds the package. In a source
        # install that is the checkout, so the container may list it, this
        # folder only, and read nothing in it beyond the package.
        _grant_one(ANTON_PACKAGE.parent, f"({READ})", self.container_name)
        # -I: the launcher runs outside the container, so nothing in the agent's
        # environment or working folder may change what Python it imports.
        return [sys.executable, "-I", "-m", __name__, "--container", self.container_name, "--", *target]

    def wrap_server(self, argv: Sequence[str], *, public_port: int, inner_port: int) -> list[str]:
        """``wrap`` for a server listening on ``inner_port`` in the container,
        reachable from the host at ``public_port`` once it accepts connections.

        ``argv[0]`` must be a Python: it also runs the relay's inner end.
        """
        wrapped = self.wrap(argv)
        relay = str(self.startup_dir / INNER_RELAY_NAME)
        return [*wrapped[:4], "--serve", str(public_port), str(inner_port), relay, *wrapped[4:]]


def _program_dirs(program: Path, writable: Sequence[Path]) -> list[Path]:
    """The folders ``program`` needs to read to start.

    The server's own Python, venv and base install, which also hold the cell's
    boot script: the server decides those, so the grant does too. A venv agent
    code can write (any under ``writable``) is reachable already, and its
    ``pyvenv.cfg`` and its links are never read to decide a grant: a cell could
    point them at Cowork's files. Another venv, the server's own, is trusted.
    """
    # anton's own package too: the cell's boot script lives in it and imports
    # it, and an editable or source install keeps it outside the venv.
    dirs = [Path(sys.base_prefix), Path(sys.prefix), Path(sys.executable).parent, ANTON_PACKAGE]
    venv = program.parent.parent
    real = Path(os.path.realpath(program))
    if any(_inside(real, Path(os.path.realpath(root))) or _inside(Path(os.path.abspath(program)), Path(root))
           for root in writable):
        return dirs
    cfg = venv / "pyvenv.cfg"
    if not cfg.is_file():
        return [*dirs, program.parent]
    dirs.append(venv)
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home" and value.strip():
            # The base python.exe's folder, which holds its standard library too.
            dirs.append(Path(value.strip()))
    return dirs


def _grant(path: Path, rights: str, name: str, *, lease=None) -> None:
    """Give the container ``rights`` on ``path`` and on the folder a link there leads to.

    A grant on a link or junction stays on the link, and uv names each managed
    Python by a junction to the real install, so both are granted.
    """
    real = Path(os.path.realpath(path))
    folders = [Path(path)] if os.path.normcase(str(real)) == os.path.normcase(str(path)) else [Path(path), real]
    if lease is not None:
        lease.record(folders)
    for folder in folders:
        _grant_one(folder, f"(OI)(CI){rights}", name)


def _grant_one(path: Path, ace: str, name: str) -> None:
    """Add the ACE ``ace`` for the container to ``path``, once per server.

    An inheritable ACE (``(OI)(CI)``) is handed down by Windows to what is in
    the folder now and what is made there later.
    """
    key = (os.path.normcase(str(path)), ace, name)
    with _grant_lock:
        if key in _granted:
            return
        sid = container_sid(name)
        result = subprocess.run(
            ["icacls", str(path), "/grant", f"*{sid}:{ace}", "/L", "/Q"],
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            raise SeatbeltUnavailable(
                f"could not let agent code reach {path}: {(result.stdout + result.stderr).strip()}"
            )
        _granted.add(key)


# ----------------------------------------------------------------- Windows API

def _api():
    import ctypes
    import ctypes.wintypes as wt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    userenv = ctypes.WinDLL("userenv", use_last_error=True)
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.OpenProcess.restype = wt.HANDLE
    k32.GetStdHandle.restype = wt.HANDLE
    k32.GetCurrentProcess.restype = wt.HANDLE
    userenv.CreateAppContainerProfile.restype = ctypes.c_long
    userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    return ctypes, wt, k32, adv, userenv


def _sid_pointer(name: str):
    ctypes, _, _, _, userenv = _api()
    sid = ctypes.c_void_p()
    hr = userenv.CreateAppContainerProfile(name, name, "Code the Cowork agent runs", None, 0, ctypes.byref(sid))
    if hr == -2147024713:  # HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)
        hr = userenv.DeriveAppContainerSidFromAppContainerName(name, ctypes.byref(sid))
    if hr != 0:
        raise SeatbeltUnavailable(f"could not make the agent code's AppContainer (0x{hr & 0xFFFFFFFF:08x})")
    return sid


def container_sid(name: str) -> str:
    """The SID of the container ``name`` as a string, creating its profile the first time."""
    if name not in _sids:
        ctypes, wt, kernel, adv, _ = _api()
        text = wt.LPWSTR()
        sid = _sid_pointer(name)
        try:
            if not adv.ConvertSidToStringSidW(sid, ctypes.byref(text)):
                raise SeatbeltUnavailable("could not read the agent code's AppContainer SID")
            _sids[name] = text.value
        finally:
            if text:
                kernel.LocalFree(ctypes.cast(text, ctypes.c_void_p))
            adv.FreeSid(sid)
    return _sids[name]


def _kill_on_close_job() -> int:
    """A new job object that ends every process in it when its last handle closes."""
    ctypes, wt, k32, _, _ = _api()

    class BasicLimit(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [("Basic", BasicLimit), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error(), "CreateJobObjectW")
    limit = ExtendedLimit()
    limit.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(wt.HANDLE(job), 9, ctypes.byref(limit), ctypes.sizeof(limit)):
        error = ctypes.get_last_error()
        k32.CloseHandle(wt.HANDLE(job))
        raise ctypes.WinError(error, "SetInformationJobObject")
    return job


class KillOnCloseJob:
    """A kill-on-close job for processes the host starts outside a container,
    so ending it ends what they started too, a grandchild whose parent already
    exited included. ``_launch`` holds each container's tree the same way."""

    def __init__(self) -> None:
        self.handle = _kill_on_close_job()

    def add(self, *, pid: int) -> None:
        """Put the running process ``pid`` in the job; what it starts from then on joins too."""
        ctypes, wt, k32, _, _ = _api()
        process = k32.OpenProcess(0x0101, False, pid)  # PROCESS_TERMINATE | PROCESS_SET_QUOTA
        if not process:
            raise ctypes.WinError(ctypes.get_last_error(), "OpenProcess")
        try:
            if not k32.AssignProcessToJobObject(wt.HANDLE(self.handle), wt.HANDLE(process)):
                raise ctypes.WinError(ctypes.get_last_error(), "AssignProcessToJobObject")
        finally:
            k32.CloseHandle(wt.HANDLE(process))

    def stop(self, *, timeout: float) -> bool:
        """End every process in the job; whether none is left within ``timeout`` seconds."""
        ctypes, wt, k32, _, _ = _api()

        class Accounting(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                        ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                        ("TotalPageFaultCount", wt.DWORD), ("TotalProcesses", wt.DWORD),
                        ("ActiveProcesses", wt.DWORD), ("TotalTerminatedProcesses", wt.DWORD)]

        k32.TerminateJobObject(wt.HANDLE(self.handle), 1)
        info = Accounting()
        deadline = time.monotonic() + timeout
        while True:
            # JobObjectBasicAccountingInformation
            if not k32.QueryInformationJobObject(wt.HANDLE(self.handle), 1, ctypes.byref(info),
                                                 ctypes.sizeof(info), None):
                raise ctypes.WinError(ctypes.get_last_error(), "QueryInformationJobObject")
            if info.ActiveProcesses == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def close(self) -> None:
        _, wt, k32, _, _ = _api()
        k32.CloseHandle(wt.HANDLE(self.handle))


def _launch(argv: list[str], name: str, serve: tuple[int, int, str] | None = None) -> int:
    """Run ``argv`` in the container ``name`` inside a kill-on-close job; its exit code.

    With ``serve`` (public port, inner port, inner relay script), also start the
    relay's inner end in the same job and carry the public port to the inner one.
    """
    ctypes, wt, k32, adv, _ = _api()

    def check(ok: object, what: str) -> None:
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error(), what)

    class SidAndAttributes(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wt.DWORD)]

    class SecurityCapabilities(ctypes.Structure):
        _fields_ = [("AppContainerSid", ctypes.c_void_p), ("Capabilities", ctypes.POINTER(SidAndAttributes)),
                    ("CapabilityCount", wt.DWORD), ("Reserved", wt.DWORD)]

    class StartupInfo(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR), ("lpTitle", wt.LPWSTR),
                    ("dwX", wt.DWORD), ("dwY", wt.DWORD), ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD),
                    ("dwXCountChars", wt.DWORD), ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD),
                    ("dwFlags", wt.DWORD), ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD),
                    ("lpReserved2", ctypes.c_void_p), ("hStdInput", wt.HANDLE), ("hStdOutput", wt.HANDLE),
                    ("hStdError", wt.HANDLE)]

    class StartupInfoEx(ctypes.Structure):
        _fields_ = [("StartupInfo", StartupInfo), ("lpAttributeList", ctypes.c_void_p)]

    class ProcessInformation(ctypes.Structure):
        _fields_ = [("hProcess", wt.HANDLE), ("hThread", wt.HANDLE), ("dwProcessId", wt.DWORD),
                    ("dwThreadId", wt.DWORD)]

    # The job first: once the program runs, nothing it starts may get out of it.
    job = _kill_on_close_job()

    caps = (SidAndAttributes * len(CAPABILITIES))()
    for i, text in enumerate(CAPABILITIES):
        cap = ctypes.c_void_p()
        check(adv.ConvertStringSidToSidW(text, ctypes.byref(cap)), "ConvertStringSidToSidW")
        caps[i] = SidAndAttributes(cap, 0x4)  # SE_GROUP_ENABLED
    security = SecurityCapabilities(_sid_pointer(name), caps, len(CAPABILITIES), 0)

    # Only the three standard handles cross into the container, never another
    # handle the launcher happens to hold.
    std = []
    for which in (-10, -11, -12):
        handle = k32.GetStdHandle(wt.DWORD(which & 0xFFFFFFFF))
        if handle and handle != wt.HANDLE(-1).value:
            k32.SetHandleInformation(wt.HANDLE(handle), 1, 1)  # HANDLE_FLAG_INHERIT
        std.append(handle)
    unique = [h for i, h in enumerate(std) if h and h not in std[:i]]
    handles = (wt.HANDLE * max(len(unique), 1))(*unique)

    size = ctypes.c_size_t()
    k32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attributes = ctypes.create_string_buffer(size.value)
    check(k32.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)),
          "InitializeProcThreadAttributeList")
    check(k32.UpdateProcThreadAttribute(attributes, 0, 0x20009, ctypes.byref(security),  # SECURITY_CAPABILITIES
                                        ctypes.sizeof(security), None, None), "UpdateProcThreadAttribute")
    if unique:
        check(k32.UpdateProcThreadAttribute(attributes, 0, 0x20002, handles,  # HANDLE_LIST
                                            ctypes.sizeof(wt.HANDLE) * len(unique), None, None),
              "UpdateProcThreadAttribute")

    info = StartupInfoEx()
    info.StartupInfo.cb = ctypes.sizeof(info)
    info.StartupInfo.dwFlags = 0x100  # STARTF_USESTDHANDLES
    info.StartupInfo.hStdInput, info.StartupInfo.hStdOutput, info.StartupInfo.hStdError = std
    info.lpAttributeList = ctypes.cast(attributes, ctypes.c_void_p)
    # An AppContainer won't inherit its creator's environment (ERROR_ENVVAR_NOT_FOUND),
    # so the launcher's own, which is the agent's, is handed over as a block,
    # sorted case-insensitively as Windows requires.
    environ = dict(os.environ)
    environ[VOLUMES_ENV] = _volume_map(k32)
    pairs = sorted(environ.items(), key=lambda kv: kv[0].upper())
    text = "".join(f"{key}={value}\0" for key, value in pairs) + "\0"
    environment = ctypes.create_unicode_buffer(text, len(text))
    flags = 0x4 | 0x400 | 0x80000  # CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT
    started: list[ProcessInformation] = []

    def start(program: list[str]) -> ProcessInformation:
        process = ProcessInformation()
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(program))
        check(k32.CreateProcessW(None, command, None, None, bool(unique), flags, environment, None,
                                 ctypes.byref(info), ctypes.byref(process)), "CreateProcessW")
        started.append(process)
        if not k32.AssignProcessToJobObject(wt.HANDLE(job), process.hProcess):
            error = ctypes.get_last_error()
            k32.TerminateProcess(process.hProcess, 1)
            raise ctypes.WinError(error, "AssignProcessToJobObject")
        k32.ResumeThread(process.hThread)
        return process

    try:
        if serve is not None:
            from anton.core.backends.appcontainer_relay import Relay

            public_port, inner_port, script = serve
            # The pipes exist before the inner end starts, so it can open them.
            relay = Relay(container_sid(name), public_port, inner_port)
            start(relay.inner_argv(argv[0], script))
            relay.start()
        process = start(argv)
        k32.WaitForSingleObject(process.hProcess, 0xFFFFFFFF)
        code = wt.DWORD()
        k32.GetExitCodeProcess(process.hProcess, ctypes.byref(code))
        return code.value
    finally:
        for process in started:
            k32.CloseHandle(process.hThread)
            k32.CloseHandle(process.hProcess)
        k32.DeleteProcThreadAttributeList(attributes)
        # The job's handle closes when the launcher exits, killing whatever the
        # program left running, the relay's inner end included.


def _volume_map(k32) -> str:
    """Each drive letter and the device it names, read outside the container."""
    import ctypes

    pairs = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        buf = ctypes.create_unicode_buffer(1024)
        if k32.QueryDosDeviceW(f"{letter}:", buf, 1024):
            pairs.append(f"{letter}:={buf.value}")
    return ";".join(pairs)


USAGE = ("usage: python -I -m anton.core.backends.appcontainer --container NAME "
         "[--serve PUBLIC_PORT INNER_PORT RELAY_SCRIPT] -- PROGRAM [ARGS...]")


def _parse(args: Sequence[str]) -> tuple[dict, list[str]] | None:
    """The launcher's options and the program's argv, or None when malformed."""
    options: dict = {}
    args = list(args)
    while args and args[0] != "--":
        if args[0] == "--container" and len(args) >= 2:
            options["container"] = args[1]
            args = args[2:]
        elif args[0] == "--serve" and len(args) >= 4 and args[1].isdigit() and args[2].isdigit():
            options["serve"] = (int(args[1]), int(args[2]), args[3])
            args = args[4:]
        else:
            return None
    if len(args) < 2 or "container" not in options:
        return None
    return options, args[1:]


def main(args: Sequence[str]) -> int:
    parsed = _parse(args)
    if parsed is None:
        print(USAGE, file=sys.stderr)
        return 2
    options, program = parsed
    try:
        return _launch(program, options["container"], options.get("serve"))
    except (OSError, SeatbeltUnavailable) as exc:
        print(f"appcontainer: agent code was not started: {exc}", file=sys.stderr)
        return 126


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
