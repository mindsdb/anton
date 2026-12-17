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
- read, write and execute in ``project_dir`` and ``private_dir`` (the
  person's temp folder and package caches);
- read only in ``attachment_dirs`` (the turn's attachments) and
  ``read_only_dirs`` (skills, and the folders the server's own runtime and
  uv live in). Only ``attachment_dirs`` let a host tool take in a file its
  own rules call outside (``admits_attachment``);
- read, write and execute in ``project_grants`` (another project's folder
  the person added to the chat), except inside any folder below one named
  ``.anton``, ``conversations`` or ``skills`` in any letter case (a
  project's memory, chats and skills), where nothing at all is allowed. The
  grant's own entry can't be written, so it can't be moved, removed, cloned
  or locked, and a withheld folder directly in it can't be moved out. A
  folder deeper in the grant can, with any withheld folder below it, so the
  host grants no folder that holds another project's folder;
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

import ast
import os
import re
import sys
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from anton.core.utils.quoting import code_span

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


_QUOTED = r"'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\""
#: A permission error that names its file: Python's OSError text (macOS
#: ``Errno 1``, POSIX ``Errno 13``, Windows ``WinError 5``) with the path as a
#: quoted literal, and a rename's or move's target after ``->``; or a
#: command-line tool's ``<path>: Operation not permitted``.
_PERMISSION_ERROR = re.compile(
    rf"\[(?:Errno (?:1|13)|WinError 5)\] [^:\n]*: (?P<literal>{_QUOTED})(?: -> (?P<target>{_QUOTED}))?"
    r"|(?:^|: )(?P<bare>/[^:\n]+): (?:Operation not permitted|Permission denied)$",
    re.MULTILINE,
)
#: What the agent reads for a file in another Cowork project. Code in this
#: chat can neither open nor save there, so the note covers both. Moving the
#: chat keeps its history; a new chat doesn't.
OTHER_PROJECT_NOTE = (
    "Cowork sandbox: {path} is in another Cowork project, and code in this chat can't open or "
    "save files there. To use it, move this chat to that project first (\"Move to project\u2026\"), "
    "which keeps this chat's history, or else start a new chat in that project. "
    "No system privacy setting changes this."
)
#: What the agent reads for Cowork's own data (its data folders, app profiles,
#: login keychains) that is not in a project. Never advice to attach it: a
#: file there can hold the person's provider keys.
PRIVATE_NOTE = (
    "Cowork sandbox: {path} is private Cowork data, so code in this chat can't open or change it. "
    "Don't ask the person to attach it. No system privacy setting changes this."
)
#: What the agent reads on a platform whose policy grants only a list of
#: folders (Windows), for a file outside them. The error doesn't say whether
#: the cell was reading or saving, so the note covers both.
UNGRANTED_NOTE = (
    "Cowork sandbox: code in this chat can open and save files only in this chat's project, {project}, "
    "and open the files attached to this chat, so it can't use {path}. "
    "To read the file, attach it to this chat. To save a file, save it in the project instead. "
    "No system privacy setting changes this."
)
#: The folder names a project grant never opens: a project's memory and
#: settings, its chats' attachments, and the skills its own chats load.
WITHHELD_NAMES: tuple[str, ...] = (".anton", "conversations", "skills")
#: What the agent reads when this chat's project is a folder the person
#: adopted, outside Cowork's data: other projects can't be told apart from
#: Cowork's private data there, so the note covers both and never suggests
#: attaching.
PROJECT_OR_PRIVATE_NOTE = (
    "Cowork sandbox: {path} is either in another Cowork project or Cowork's private data, and code in this "
    "chat can't open or save it. If it's in another Cowork project, move this chat to that project first "
    "(\"Move to project\u2026\"), which keeps this chat's history, or else start a new chat in that project. "
    "Otherwise it's private: don't ask the person to attach it. No system privacy setting changes this."
)
#: On a Mac a chat can also take another project's folder as a working folder.
_MAC_WORKING_FOLDER = (
    "Or add that project's folder to this chat as a working folder; its `.anton`, "
    "`conversations` and `skills` folders stay private to that project. "
)
#: The other-project notes on a Mac.
MAC_OTHER_PROJECT_NOTE = OTHER_PROJECT_NOTE.replace(
    "No system privacy setting changes this.", _MAC_WORKING_FOLDER + "No system privacy setting changes this."
)
MAC_PROJECT_OR_PRIVATE_NOTE = PROJECT_OR_PRIVATE_NOTE.replace(
    "Otherwise it's private", _MAC_WORKING_FOLDER + "Otherwise it's private"
)
#: What the agent reads for a file its code may read but not write: the
#: error doesn't say which was tried, so the read case is ruled out first.
WRITE_REFUSED_NOTE = (
    "Cowork sandbox: Cowork doesn't block reading {path}, so a failed read there comes from "
    "the operating system. Code in this chat can save files only in this chat's project, "
    "{project}: save the file there instead."
)


def _refused_paths(texts: Iterable[str]) -> list[str]:
    """The paths named by permission errors in ``texts``, in order, as written.

    The text can be anything a cell printed, so the note quotes a path with
    ``_quoted``, never as written.
    """
    paths: list[str] = []
    for text in texts:
        for match in _PERMISSION_ERROR.finditer(text or ""):
            if match.group("bare"):
                found = [match.group("bare")]
            else:
                found = []
                for literal in (match.group("literal"), match.group("target")):
                    if not literal:
                        continue
                    try:
                        found.append(ast.literal_eval(literal))
                    except (SyntaxError, ValueError):
                        continue
            paths += [path for path in found if isinstance(path, str) and path]
    return paths


#: Characters a note writes as an escape instead of as themselves: controls
#: and lone surrogates (which no JSON request body can carry), line and
#: paragraph separators, and Unicode's Bidi_Control set, which can make text
#: display in another order than it is ("Trojan Source").
_ESCAPED_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})
_BIDI_CONTROLS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def _escaped(char: str) -> str:
    """``char`` as a note writes it: itself, or ``\\xXX`` / ``\\uXXXX`` when it would hide or reorder text."""
    if unicodedata.category(char) not in _ESCAPED_CATEGORIES and char not in _BIDI_CONTROLS:
        return char
    code = ord(char)
    return f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}"


def _quoted(path: str | Path) -> str:
    """``path`` as a note names it: as the platform writes it (Windows
    backslashes single, every space and emoji joiner kept), with only the
    characters ``_escaped`` names written as escapes, in a code span nothing
    inside can end."""
    return code_span("".join(_escaped(char) for char in str(path)))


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
    """Whether ``path`` is ``root`` or below it, as the volume sees names."""
    return _below(path, root) is not None


def _below(path: Path, root: Path) -> tuple[str, ...] | None:
    """The names of ``path``'s parts below ``root``, or None when it is not inside.

    A macOS volume is usually case-insensitive, so ``~/.COWORK`` names the
    folder ``~/.cowork`` does while comparing unequal as strings. A root that
    exists is matched by its device and inode against each folder above
    ``path``. One that doesn't exist yet is matched by name, case-folded on
    macOS, where folding can only widen a denial.
    """
    root_id = _identity(root)
    if root_id is not None:
        same = (lambda ancestor: _identity(ancestor) == root_id)
    elif sys.platform == "darwin":
        folded = str(root).casefold()
        same = (lambda ancestor: str(ancestor).casefold() == folded)
    else:
        same = (lambda ancestor: ancestor == root)
    for ancestor in (path, *path.parents):
        if same(ancestor):
            return path.relative_to(ancestor).parts
    return None


_WITHHELD_FOLDED = frozenset(name.casefold() for name in WITHHELD_NAMES)


def _withheld_regex(grant: Path) -> str:
    """An SBPL ``regex`` for every path below ``grant`` with a withheld name as one of its parts.

    The grant is written as its real path with ``re.escape``; each letter of a
    name is spelled in both cases, because SBPL regexes take no flags.
    """
    names = "|".join(
        "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else re.escape(c) for c in name)
        for name in WITHHELD_NAMES
    )
    return f"^{re.escape(str(grant))}/(.*/)?({names})(/|$)"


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
    #: Other projects' folders, each holding no further project: see the
    #: module docstring for why the host checks that.
    project_grants: tuple[Path, ...] = ()
    _writable: tuple[Path, ...] = field(init=False, repr=False, compare=False)
    #: The notes for a file in another project; a Mac chat can also add that folder.
    other_project_note: ClassVar[str] = MAC_OTHER_PROJECT_NOTE
    project_or_private_note: ClassVar[str] = MAC_PROJECT_OR_PRIVATE_NOTE

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_dir", _real(self.project_dir))
        object.__setattr__(self, "private_dir", _real(self.private_dir))
        object.__setattr__(self, "denied_roots", tuple(_real(p) for p in self.denied_roots))
        object.__setattr__(self, "read_only_dirs", tuple(_real(p) for p in self.read_only_dirs))
        object.__setattr__(self, "attachment_dirs", tuple(_real(p) for p in self.attachment_dirs))
        object.__setattr__(self, "project_grants", tuple(_real(p) for p in self.project_grants))
        object.__setattr__(self, "_writable", (self.project_dir, self.private_dir))
        if not self.denied_roots:
            raise ValueError("a Seatbelt sandbox needs at least one denied root")
        # A grant that holds a denied root would allow it back: the profile's
        # later allow wins over its deny.
        for grant in (*self._writable, *self.read_only_dirs, *self.attachment_dirs, *self.project_grants):
            for root in self.denied_roots:
                if _inside(root, grant):
                    raise ValueError(f"the grant {grant} holds the denied root {root}")
        # Its withheld names and its locked entry would then close this
        # chat's own folders.
        for grant in self.project_grants:
            for own in self._writable:
                if _inside(own, grant):
                    raise ValueError(f"the project grant {grant} holds {own}")

    def allows_read(self, path: Path | str) -> bool:
        """Whether agent code under this sandbox may read ``path``'s content.

        A server-side helper that reads a file for a cell asks this first, so
        it never reads what the cell itself could not.
        """
        real = Path(os.path.realpath(path))
        if self._withheld(real):
            return False
        if any(_inside(real, grant) for grant in self._read_grants()):
            return True
        return not any(_inside(real, root) for root in self.denied_roots)

    def _withheld(self, real: Path) -> bool:
        """Whether ``real`` is in a project grant at or below a withheld name."""
        for grant in self.project_grants:
            parts = _below(real, grant)
            if parts and any(part.casefold() in _WITHHELD_FOLDED for part in parts):
                return True
        return False

    def _writes(self, real: Path) -> bool:
        """Whether agent code may write ``real``, a resolved path."""
        if any(_inside(real, grant) for grant in self._writable):
            return True
        return not self._withheld(real) and any(_inside(real, grant) for grant in self.project_grants)

    def refusal_note(self, *texts: str) -> str | None:
        """What to tell the agent about a file this sandbox refused, or None.

        ``texts`` are a cell's error, stderr and printed output. The first
        absolute path a permission error names that this sandbox refuses
        gets one of five notes. A file in another Cowork project gets
        ``OTHER_PROJECT_NOTE``. Cowork's other private data gets
        ``PRIVATE_NOTE``, which never suggests attaching it. When this
        project lies outside Cowork's data, the two can't be told apart, so
        both get ``PROJECT_OR_PRIVATE_NOTE``. A file the policy
        grants nowhere, on a platform that lists its grants, gets
        ``UNGRANTED_NOTE``. A file code may read but not write gets
        ``WRITE_REFUSED_NOTE``. A path inside the writable folders is skipped:
        whatever refused it, it wasn't this sandbox. A relative path is
        skipped too, because the cell may have changed folders, and so is one
        the system can't look up (a NUL in printed text): this only explains
        a refusal, so it never raises.
        """
        for written in _refused_paths(texts):
            if not os.path.isabs(written):
                continue
            try:
                readable = self.allows_read(written)
                real = Path(os.path.realpath(written))
                if self._writes(real):
                    continue
                if readable:
                    return WRITE_REFUSED_NOTE.format(path=_quoted(written), project=_quoted(self.project_dir))
                if any(_inside(real, grant) for grant in self.project_grants):
                    # A folder a project grant withholds: its memory, chats or skills.
                    return PRIVATE_NOTE.format(path=_quoted(written))
                if any(_inside(real, root) for root in self.denied_roots):
                    if not self._places_projects():
                        return self.project_or_private_note.format(path=_quoted(written))
                    if self._in_another_project(real):
                        return self.other_project_note.format(path=_quoted(written))
                    return PRIVATE_NOTE.format(path=_quoted(written))
            except (OSError, ValueError):
                continue
            return UNGRANTED_NOTE.format(path=_quoted(written), project=_quoted(self.project_dir))
        return None

    def _places_projects(self) -> bool:
        """Whether this project lies in a denied root, so other projects sit beside it."""
        return any(_inside(self.project_dir, root) for root in self.denied_roots)

    def _in_another_project(self, real: Path) -> bool:
        """Whether ``real`` is in a folder beside this project's, in Cowork's data home.

        Cowork keeps its projects side by side, so when this project lies
        inside a denied root (``_places_projects``), a folder next to it holds
        another project. A dot-named folder there (``.trash``) holds none.
        """
        projects = self.project_dir.parent
        projects_id = _identity(projects)
        for ancestor in (real, *real.parents):
            parent = ancestor.parent
            beside = _identity(parent) == projects_id if projects_id is not None else parent == projects
            if beside:
                return (
                    ancestor.is_dir()
                    and not ancestor.name.startswith(".")
                    and _identity(ancestor) != _identity(self.project_dir)
                )
        return False

    def _read_grants(self) -> tuple[Path, ...]:
        return (*self._writable, *self.read_only_dirs, *self.attachment_dirs, *self.project_grants)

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
        # Last, so no earlier allow outranks the withheld names or the grant's
        # own entry: every operation is named, as in the writable allow above.
        # Every grant's allow comes before any grant's deny, so a grant inside
        # another can't reopen what the other withholds.
        operations = "file-read* file-read-data file-read-xattr file-test-existence file-map-executable file-write*"
        lines += [f"(allow {operations} (subpath {_literal(grant)}))" for grant in self.project_grants]
        for grant in self.project_grants:
            lines += [
                f"(deny {operations} (regex {_literal(_withheld_regex(grant))}))",
                f"(deny file-write* file-clone (literal {_literal(grant)}))",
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

