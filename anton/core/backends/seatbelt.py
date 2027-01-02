"""The macOS Seatbelt confinement for agent code on a desktop.

A desktop host builds one frozen ``SeatbeltSandbox`` per session and passes it
as ``ChatSessionConfig.seatbelt_sandbox``. Every spawn of agent code (the cell,
the venv health check, package installs, an app backend and the artifact
verifier's checks) then starts through ``/usr/bin/sandbox-exec`` with the
profile ``profile()`` renders, and every server-side helper that reads a file
for a cell asks ``allows_read`` first.

It is not ``CellSandbox``. That policy confines a person's code on a shared
Linux server, and anton turns off app backends, the browser and Office checks
and live-app slots under it. A desktop keeps those, so they stay keyed on
``CellSandbox`` alone.

What the profile allows, measured on macOS 15 (ENG-4907):

- read and execute anywhere on disk except the content of ``denied_roots``
  (Cowork's data homes, Electron's user data, the login keychains): no file
  there can be read, mapped or listed. Whether a path exists, and its
  metadata, stay readable, so a tool that walks up from a project inside a
  denied root looking for ``uv.toml`` or ``.git`` gets "not found" instead of
  an error. A cell can learn the size of a file whose name it knows, never
  its content;
- read, write and execute in the project and private folders, plus any
  worktrees the host assigned to this session;
- read only in ``attachment_dirs`` (the turn's attachments) and
  ``read_only_dirs`` (skills, and the folders the server's own runtime and
  uv live in). Only ``attachment_dirs`` let a host tool take in a file its
  own rules call outside (``admits_attachment``);
- the network, and only the Mach services libc, TLS and DNS need.

It denies by default. An allow-by-default profile let a cell ``open`` an app
bundle it wrote, and LaunchServices ran it outside the sandbox. Reading another
process's arguments and environment through ``sysctl(KERN_PROCARGS2)`` takes
two rules to stop: ``process-info*`` for every process but itself, and
``kern.procargs*``. With either alone, or with ``process-info*`` denied only
for ``others``, a process in the same session as the server still reads it.

Standard library only, so a host can build and check one without importing the
rest of anton.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"

#: The Mach services a sandboxed cell may look up: libc's user and group
#: lookups, preferences and logging (Codex's base list), and TLS trust and DNS
#: (Codex's network list). Not LaunchServices, not Apple Events.
MACH_SERVICES: tuple[str, ...] = (
    "com.apple.system.opendirectoryd.libinfo",
    "com.apple.system.opendirectoryd.membership",
    "com.apple.system.DirectoryService.libinfo_v1",
    "com.apple.cfprefsd.daemon",
    "com.apple.cfprefsd.agent",
    "com.apple.bsd.dirhelper",
    "com.apple.logd",
    "com.apple.logd.events",
    "com.apple.diagnosticd",
    "com.apple.system.logger",
    "com.apple.system.notification_center",
    "com.apple.analyticsd",
    "com.apple.secinitd",
    "com.apple.runningboard",
    "com.apple.espd",
    "com.apple.PowerManagement.control",
    "com.apple.SecurityServer",
    "com.apple.trustd",
    "com.apple.trustd.agent",
    "com.apple.ocspd",
    "com.apple.networkd",
    "com.apple.SystemConfiguration.DNSConfiguration",
    "com.apple.SystemConfiguration.configd",
    "com.apple.dnssd.service",
)

#: Cache variables pointed at the person's private folder. A shared
#: ``~/.cache/uv`` is also the cache Cowork's own uv installs and updates read,
#: so a cell that could write it could plant code there.
CACHE_ENV = {
    "UV_CACHE_DIR": "uv-cache",
    "PIP_CACHE_DIR": "pip-cache",
    "XDG_CACHE_HOME": "cache",
    "MPLCONFIGDIR": "matplotlib",
}


class SeatbeltUnavailable(RuntimeError):
    """``sandbox-exec`` is missing or this is not macOS, so agent code can't start confined."""


def _real(path: Path | str) -> Path:
    path = Path(path)
    if not path.is_absolute():
        raise ValueError(f"{path} is not an absolute path")
    return Path(os.path.realpath(path))


def _identity(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _inside(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` or below it, as the volume sees names.

    A macOS volume is usually case-insensitive, so ``~/.COWORK`` names the
    folder ``~/.cowork`` does while comparing unequal as strings. A root that
    exists is matched by its device and inode against each folder above
    ``path``. One that doesn't exist yet is matched by name, case-folded on
    macOS, where folding can only widen a denial.
    """
    root_id = _identity(root)
    if root_id is not None:
        return any(_identity(ancestor) == root_id for ancestor in (path, *path.parents))
    if sys.platform == "darwin":
        folded = str(root).casefold()
        return any(str(ancestor).casefold() == folded for ancestor in (path, *path.parents))
    return path == root or root in path.parents


def _literal(path: Path) -> str:
    """``path`` as an SBPL string literal."""
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


@dataclass(frozen=True)
class SeatbeltSandbox:
    """The folders one session's agent code may reach on a Mac desktop.

    Paths are resolved once here, because Seatbelt matches the real path a
    process opens (``/tmp`` is ``/private/tmp``).
    """

    project_dir: Path
    private_dir: Path
    denied_roots: tuple[Path, ...]
    read_only_dirs: tuple[Path, ...] = ()
    attachment_dirs: tuple[Path, ...] = ()
    # The host supplies only the worktrees prepared for this session. Their Git storage
    # must sit inside project_dir, which cowork-server's branch_worktrees._check_git_storage
    # enforces, so it needs no grant of its own.
    worktree_dirs: tuple[Path, ...] = ()
    _writable: tuple[Path, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_dir", _real(self.project_dir))
        object.__setattr__(self, "private_dir", _real(self.private_dir))
        object.__setattr__(self, "denied_roots", tuple(_real(p) for p in self.denied_roots))
        object.__setattr__(self, "read_only_dirs", tuple(_real(p) for p in self.read_only_dirs))
        object.__setattr__(self, "attachment_dirs", tuple(_real(p) for p in self.attachment_dirs))
        for path in self.worktree_dirs:
            if _real(path) != path or not path.is_dir():
                raise ValueError(f"worktree grant must be an existing canonical directory: {path}")
        object.__setattr__(self, "_writable", (self.project_dir, self.private_dir, *self.worktree_dirs))
        if not self.denied_roots:
            raise ValueError("a Seatbelt sandbox needs at least one denied root")
        # A grant that holds a denied root would allow it back: the profile's
        # later allow wins over its deny.
        for grant in (*self._writable, *self.read_only_dirs, *self.attachment_dirs):
            for root in self.denied_roots:
                if _inside(root, grant):
                    raise ValueError(f"the grant {grant} holds the denied root {root}")

    def allows_read(self, path: Path | str) -> bool:
        """Whether agent code under this sandbox may read ``path``'s content.

        A server-side helper that reads a file for a cell asks this first, so
        it never reads what the cell itself could not.
        """
        real = Path(os.path.realpath(path))
        if any(_inside(real, grant) for grant in self._read_grants()):
            return True
        return not any(_inside(real, root) for root in self.denied_roots)

    def _read_grants(self) -> tuple[Path, ...]:
        return (*self._writable, *self.read_only_dirs, *self.attachment_dirs)

    def admits_attachment(self, path: Path | str) -> bool:
        """Whether ``path`` lies in one of the turn's attachment folders.

        The only grant on which a host tool may take in a file its own rules
        call outside. The other grants let processes run (the server's
        runtime, uv, caches) and are no reason to import a file from them.
        """
        real = Path(os.path.realpath(path))
        return any(_inside(real, grant) for grant in self.attachment_dirs)

    def child_env(self, env: Mapping[str, str]) -> dict[str, str]:
        """``env`` with the person's own temp folder and package caches."""
        child = dict(env)
        tmp = self.private_dir / "tmp"
        child["TMPDIR"] = str(tmp)
        for name, folder in CACHE_ENV.items():
            child[name] = str(self.private_dir / folder)
        return child

    def prepare(self) -> None:
        """Make the private folders the child environment names."""
        try:
            for folder in ("tmp", *CACHE_ENV.values()):
                (self.private_dir / folder).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SeatbeltUnavailable(f"could not make the sandbox's private folders: {exc}") from exc

    def profile(self) -> str:
        """The SBPL profile for this sandbox."""
        services = " ".join(f'(global-name "{name}")' for name in MACH_SERVICES)
        denied = " ".join(f"(subpath {_literal(p)})" for p in self.denied_roots)
        writable = " ".join(f"(subpath {_literal(p)})" for p in self._writable)
        lines = [
            "(version 1)",
            "(deny default)",
            "(allow process-exec)",
            "(allow process-fork)",
            "(allow signal (target same-sandbox))",
            # Only its own: another process's info, a sibling in the same
            # session included, can carry its arguments and environment.
            "(deny process-info*)",
            "(allow process-info* (target self))",
            "(allow sysctl-read)",
            '(deny sysctl-read (sysctl-name-prefix "kern.procargs"))',
            '(allow sysctl-write (sysctl-name "kern.grade_cputype"))',
            '(allow iokit-open (iokit-registry-entry-class "RootDomainUserClient"))',
            f'(allow mach-lookup {services} (local-name "com.apple.cfprefsd.agent"))',
            "(allow ipc-posix-sem)",
            "(allow ipc-posix-shm)",
            "(allow pseudo-tty)",
            "(allow file-ioctl)",
            "(allow user-preference-read)",
            '(allow system-mac-syscall (mac-policy-name "vnguard"))',
            '(allow system-mac-syscall (require-all (mac-policy-name "Sandbox") (mac-syscall-number 67)))',
            "(allow system-fsctl)",
            "(allow network-outbound)",
            "(allow network-inbound)",
            "(allow network-bind)",
            "(allow system-socket)",
            '(allow file-read* file-test-existence file-map-executable (subpath "/"))',
            f"(deny file-read-data file-read-xattr file-map-executable {denied})",
        ]
        if self.read_only_dirs or self.attachment_dirs:
            read_only = " ".join(f"(subpath {_literal(p)})" for p in (*self.read_only_dirs, *self.attachment_dirs))
            lines.append(f"(allow file-read* file-read-data file-read-xattr file-test-existence file-map-executable {read_only})")
        lines += [
            # Named operation by operation: a deny of file-read-data above outranks
            # an allow of file-read* alone, inside a grant too.
            f"(allow file-read* file-read-data file-read-xattr file-test-existence file-map-executable file-write* {writable})",
            '(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty")'
            ' (literal "/dev/dtracehelper") (regex #"^/dev/fd/"))',
        ]
        return "\n".join(lines)

    def wrap(self, argv: Sequence[str]) -> list[str]:
        """``argv`` started under this sandbox.

        Raises SeatbeltUnavailable rather than return an unconfined command.
        """
        target = [str(arg) for arg in argv]
        if not target or not os.path.isabs(target[0]):
            raise ValueError("the sandboxed program must be an absolute path")
        if sys.platform != "darwin" or not os.access(SANDBOX_EXEC, os.X_OK):
            raise SeatbeltUnavailable(f"{SANDBOX_EXEC} is not available, so agent code was not started")
        return [SANDBOX_EXEC, "-p", self.profile(), *target]


def seatbelt_of(pool: object) -> SeatbeltSandbox | None:
    """The Seatbelt sandbox a scratchpad pool or pad carries, or None.

    Anything other than a ``SeatbeltSandbox`` or None raises TypeError, so a
    policy that arrives as something else is never read as no policy.
    """
    sandbox = getattr(pool, "seatbelt_sandbox", None)
    if sandbox is None or isinstance(sandbox, SeatbeltSandbox):
        return sandbox
    raise TypeError(f"seatbelt_sandbox is {type(sandbox).__name__}, not a SeatbeltSandbox")

