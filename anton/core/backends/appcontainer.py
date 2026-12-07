"""The Windows AppContainer confinement for agent code on a desktop.

The Windows counterpart of ``seatbelt.SeatbeltSandbox``, and a drop-in for it:
a host passes one as ``ChatSessionConfig.seatbelt_sandbox``, and every spawn
site that wraps agent code in Seatbelt on a Mac wraps it here instead. ``wrap``
returns a command that starts this module as a small launcher, which starts the
real program in an AppContainer inside a job object and relays its exit code.

What a process in the container reaches, measured on windows-latest (ENG-4908):

- read, write and execute in ``project_dir`` and ``private_dir``, and read and
  execute in ``read_only_dirs``, ``attachment_dirs`` and the program's own
  Python. Each is granted to the container's SID once per server
  (``prepare``/``wrap``). The grant is an inheritable ACE on the folder, and
  it stays there after the server exits;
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
granted. They stay for ``allows_read``, which judges a server-side read for a
cell the way the Mac's profile does.

The job object kills the whole tree when the launcher ends, so ending a cell
ends what the cell started. Killing the launcher is enough.

Standard library only, like the Seatbelt module.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

from anton.core.backends.appcontainer_relay import INNER_RELAY, INNER_RELAY_NAME
from anton.core.backends.seatbelt import SeatbeltSandbox, SeatbeltUnavailable

#: One container for all agent code of this Windows account. A profile is keyed
#: by name, so every server of the account derives the same SID and the grants
#: one server made stay valid for the next.
CONTAINER_NAME = "MindsHub.Cowork.AgentCode"

#: internetClient and privateNetworkClientServer: PyPI and the person's own
#: databases on their network. Not internetClientServer: nothing should accept
#: connections from the internet.
CAPABILITIES = ("S-1-15-3-1", "S-1-15-3-3")

FULL, READ = "F", "RX"

_granted: set[tuple[str, str]] = set()
_grant_lock = threading.Lock()
_sid: str | None = None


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

if _sys.platform == "win32" and "ANTON_APPCONTAINER_VOLUMES" in _os.environ and not hasattr(_os, "_anton_container"):
    _os._anton_container = True
    _mkdir = _os.mkdir

    def _inheriting_mkdir(path, mode=0o777, *, dir_fd=None):
        return _mkdir(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)

    _os.mkdir = _inheriting_mkdir

    import nt as _nt
    import ntpath as _ntpath

    _final = _nt._getfinalpathname
    _volumes = [pair.split("=", 1) for pair in _os.environ.get("ANTON_APPCONTAINER_VOLUMES", "").split(";") if "=" in pair]

    def _device_name(path):
        import ctypes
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
"""

#: The environment variable that carries "C:=\\Device\\HarddiskVolume3;..." into the container.
VOLUMES_ENV = "ANTON_APPCONTAINER_VOLUMES"

STARTUP_DIR = "python-startup"

#: The same hook, installed into the program's venv. pip builds a package in a
#: process whose PYTHONPATH it sets itself, so the hook on PYTHONPATH doesn't
#: reach it; a venv's .pth files run in every process that uses the venv. The
#: hook does nothing outside the container: only the launcher sets VOLUMES_ENV.
VENV_HOOK = "_anton_appcontainer_hook"


class AppContainerSandbox(SeatbeltSandbox):
    """The folders one session's agent code may reach on a Windows desktop."""

    def profile(self) -> str:
        raise NotImplementedError("an AppContainer has no profile text; its grants are ACLs")

    def child_env(self, env: Mapping[str, str]) -> dict[str, str]:
        child = super().child_env(env)
        # Windows points an AppContainer's TEMP at its own AC\Temp, which
        # nothing outside the container cleans up. Python reads TMPDIR first;
        # the others are for everything else.
        child["TEMP"] = child["TMP"] = child["TMPDIR"]
        startup = str(self.private_dir / STARTUP_DIR)
        child["PYTHONPATH"] = os.pathsep.join(p for p in (startup, child.get("PYTHONPATH", "")) if p)
        return child

    def prepare(self) -> None:
        super().prepare()
        startup = self.private_dir / STARTUP_DIR
        startup.mkdir(exist_ok=True)
        (startup / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
        (startup / INNER_RELAY_NAME).write_text(INNER_RELAY, encoding="utf-8")
        if sys.platform != "win32":
            raise SeatbeltUnavailable("AppContainer confinement needs Windows, so agent code was not started")
        grants = [(self.project_dir, FULL), (self.private_dir, FULL)]
        grants += [(path, READ) for path in (*self.read_only_dirs, *self.attachment_dirs)]
        for path, rights in grants:
            _grant(path, rights)

    def wrap(self, argv: Sequence[str]) -> list[str]:
        """``argv`` started in the container, through this module's launcher.

        Raises SeatbeltUnavailable rather than return an unconfined command.
        """
        target = [str(arg) for arg in argv]
        if not target or not os.path.isabs(target[0]):
            raise ValueError("the sandboxed program must be an absolute path")
        if sys.platform != "win32":
            raise SeatbeltUnavailable("AppContainer confinement needs Windows, so agent code was not started")
        for folder in _program_dirs(Path(target[0])):
            _grant(folder, READ)
        _install_venv_hook(Path(target[0]))
        # -I: the launcher runs outside the container, so nothing in the agent's
        # environment or working folder may change what Python it imports.
        return [sys.executable, "-I", "-m", __name__, "--", *target]

    def wrap_server(self, argv: Sequence[str], *, public_port: int, inner_port: int) -> list[str]:
        """``wrap`` for a server listening on ``inner_port`` in the container,
        reachable from the host at ``public_port`` once it accepts connections.

        ``argv[0]`` must be a Python: it also runs the relay's inner end.
        """
        wrapped = self.wrap(argv)
        relay = str(self.private_dir / STARTUP_DIR / INNER_RELAY_NAME)
        return [*wrapped[:4], "--serve", str(public_port), str(inner_port), relay, *wrapped[4:]]


def _program_dirs(program: Path) -> list[Path]:
    """The folders ``program`` needs to read to start: a venv's own and its base Python's."""
    venv = program.parent.parent
    cfg = venv / "pyvenv.cfg"
    if not cfg.is_file():
        return [program.parent]
    dirs = [venv]
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home" and value.strip():
            # The base python.exe's folder, which holds its standard library too.
            dirs.append(Path(value.strip()))
    return dirs


def _install_venv_hook(program: Path) -> None:
    """Put the startup hook in ``program``'s venv, when it is one."""
    venv = program.parent.parent
    site = venv / "Lib" / "site-packages"
    if not (venv / "pyvenv.cfg").is_file() or not site.is_dir():
        return
    module = site / f"{VENV_HOOK}.py"
    if not module.is_file() or module.read_text(encoding="utf-8") != SITECUSTOMIZE:
        module.write_text(SITECUSTOMIZE, encoding="utf-8")
        (site / f"{VENV_HOOK}.pth").write_text(f"import {VENV_HOOK}\n", encoding="utf-8")


def _grant(path: Path, rights: str) -> None:
    """Give the container ``rights`` on ``path`` and on the folder a link there leads to.

    A grant on a link or junction stays on the link, and uv names each managed
    Python by a junction to the real install, so both are granted.
    """
    real = Path(os.path.realpath(path))
    folders = [Path(path)] if os.path.normcase(str(real)) == os.path.normcase(str(path)) else [Path(path), real]
    for folder in folders:
        _grant_one(folder, f"(OI)(CI){rights}")


def _grant_one(path: Path, ace: str) -> None:
    """Add the ACE ``ace`` for the container to ``path``, once per server.

    An inheritable ACE (``(OI)(CI)``) is handed down by Windows to what is in
    the folder now and what is made there later.
    """
    key = (os.path.normcase(str(path)), ace)
    with _grant_lock:
        if key in _granted:
            return
        sid = container_sid()
        result = subprocess.run(
            ["icacls", str(path), "/grant", f"*{sid}:{ace}", "/Q"],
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
    k32.GetStdHandle.restype = wt.HANDLE
    k32.GetCurrentProcess.restype = wt.HANDLE
    userenv.CreateAppContainerProfile.restype = ctypes.c_long
    userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    return ctypes, wt, k32, adv, userenv


def _sid_pointer(name: str = CONTAINER_NAME):
    ctypes, _, _, _, userenv = _api()
    sid = ctypes.c_void_p()
    hr = userenv.CreateAppContainerProfile(name, name, "Code the Cowork agent runs", None, 0, ctypes.byref(sid))
    if hr == -2147024713:  # HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)
        hr = userenv.DeriveAppContainerSidFromAppContainerName(name, ctypes.byref(sid))
    if hr != 0:
        raise SeatbeltUnavailable(f"could not make the agent code's AppContainer (0x{hr & 0xFFFFFFFF:08x})")
    return sid


def container_sid() -> str:
    """The container's SID as a string, creating its profile the first time."""
    global _sid
    if _sid is None:
        ctypes, wt, _, adv, _ = _api()
        text = wt.LPWSTR()
        if not adv.ConvertSidToStringSidW(_sid_pointer(), ctypes.byref(text)):
            raise SeatbeltUnavailable("could not read the agent code's AppContainer SID")
        _sid = text.value
    return _sid


def _launch(argv: list[str], serve: tuple[int, int, str] | None = None) -> int:
    """Run ``argv`` in the container inside a kill-on-close job; its exit code.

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

    class BasicLimit(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [("Basic", BasicLimit), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    # The job first: once the program runs, nothing it starts may get out of it.
    job = k32.CreateJobObjectW(None, None)
    check(job, "CreateJobObjectW")
    limit = ExtendedLimit()
    limit.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    check(k32.SetInformationJobObject(wt.HANDLE(job), 9, ctypes.byref(limit), ctypes.sizeof(limit)),
          "SetInformationJobObject")

    caps = (SidAndAttributes * len(CAPABILITIES))()
    for i, text in enumerate(CAPABILITIES):
        cap = ctypes.c_void_p()
        check(adv.ConvertStringSidToSidW(text, ctypes.byref(cap)), "ConvertStringSidToSidW")
        caps[i] = SidAndAttributes(cap, 0x4)  # SE_GROUP_ENABLED
    security = SecurityCapabilities(_sid_pointer(), caps, len(CAPABILITIES), 0)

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
            relay = Relay(container_sid(), public_port, inner_port)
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


def main(args: Sequence[str]) -> int:
    args = list(args)
    serve = None
    if args[:1] == ["--serve"] and len(args) >= 4 and args[1].isdigit() and args[2].isdigit():
        serve = (int(args[1]), int(args[2]), args[3])
        args = args[4:]
    if not args or args[0] != "--" or len(args) < 2:
        print("usage: python -I -m anton.core.backends.appcontainer "
              "[--serve PUBLIC_PORT INNER_PORT RELAY_SCRIPT] -- PROGRAM [ARGS...]", file=sys.stderr)
        return 2
    try:
        return _launch(args[1:], serve)
    except (OSError, SeatbeltUnavailable) as exc:
        print(f"appcontainer: agent code was not started: {exc}", file=sys.stderr)
        return 126


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
