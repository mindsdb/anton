from __future__ import annotations

import errno
import io
import logging
import os
import shlex
import stat
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

from dotenv import dotenv_values
from pydantic import Field, PrivateAttr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, DotEnvSettingsSource, PydanticBaseSettingsSource
from pydantic_settings.sources.utils import parse_env_vars

from anton.core.llm.endpoints import mindshub_url_over_https
from anton.core.settings import CoreSettings
from anton.utils.account_directory import Exposure, exposure
from anton.utils.private_dir import (
    CheckUnfinished,
    OnOthersFuseMount,
    OwnEntryCheck,
    PrivateFolderRefused,
    ReadFile,
    anton_dir_refused,
    is_anton_dir,
    left_unread,
    refuse_anton_dir,
)

_log = logging.getLogger(__name__)


def refuse_anton_dir_env(anton_dir: Path) -> None:
    """Keep `anton_dir/.env` out of every settings read from now on.

    The CLI calls it for a `.anton` it refused, such as one another account
    owns, before it builds `AntonSettings`: a `.env` there could set
    `PYTHONPATH` or a provider's base URL for the user's process. It is
    called for ``~/.cowork`` too, whose `.env` the chain also reads, and for
    a working folder in a folder Cowork keeps its data in (`_cowork_homes`),
    whose `.env` the chain reads by its relative name, when that file is not
    the user's (`leave_out_env_files_not_own`). The folder is recorded by its parent's
    real path plus its own name (`refuse_anton_dir`), so a home reached
    through ``/home -> /export/home`` or an 8.3 short name matches. A
    ``.anton`` that is itself a link is checked, and refused, on its own.
    When the working folder is the refused folder, or sits in it, the
    chain's relative ``.env`` stays out too (`_working_folder_env_left_out`).
    """
    # A refused project can contain opt-outs even when we could not stat its file.
    _ENV_FILES_LEFT_OUT.add(os.path.abspath(anton_dir / ".env"))
    refuse_anton_dir(anton_dir)
    _refresh_env_files()


def _refresh_env_files() -> None:
    """Revisit original candidates without clearing the guard for older settings objects."""
    eligible = _build_env_files()
    _ENV_FILES_LEFT_OUT.update(os.path.abspath(name) for name in _ENV_FILES if name not in eligible)
    if home_settings_unread():
        _ENV_FILES_LEFT_OUT.add(os.path.abspath(Path.home() / ".anton" / ".env"))
    _ENV_FILES[:] = eligible


class LeftOutEnvFile(NamedTuple):
    """A `.env` that `leave_out_env_files_not_own` left out of the chain, and why."""

    path: Path
    cause: OSError


def leave_out_env_files_not_own(*, refresh: bool = False) -> list[LeftOutEnvFile]:
    """Leave each `.env` in the chain that is not the user's own file out of it, and say why for each.

    The chain reads ``~/.cowork/.env``, which Cowork keeps and anton never
    makes private, and an older build may have left ``~/.cowork`` where
    another account could write. A `.env` another account owns, or a link to
    one, could set a provider's base URL or key for the user's process, so it
    is left out and its folder refused (`refuse_anton_dir_env`). So is one on
    a FUSE mount another account made, whose folder is refused only in a
    ``.anton``. The user's own file whose mode bits prove another account
    can write it, outside a ``.anton`` or reached in one through a link or
    with a second name (`_refuse_env_others_can_write`), and one whose check
    couldn't finish (`OwnEntryCheck`), are left out too, as said below,
    without refusing their folder. A file with a second name is left as it is:
    its folder is not anton's to change. Each `.anton/.env` in the chain is
    checked the same way. Its folder gets the full check from the caller
    first when the caller uses it: `anton.cli.main` checks ``~/.anton``, the
    working folder's ``.anton`` and a ``.anton`` the working folder is or
    sits in, and `anton.core.runtime._check_settings_folders` checks
    ``~/.anton`` and the workspace's. The working folder's own ``.env``, the
    relative name, is checked the same way where a folder anton or Cowork
    made holds it (`_checks_working_folder_env`). In any other folder it is a
    project's own file, as before. Callers run this before they build
    `AntonSettings`.

    A ``~/.anton/.env`` the check passes over (`left_unread`), such as
    root's file that the user can't read or that its group or others can
    write, as running anton with sudo can leave it, or a link of root's that
    leads nowhere anton takes, leaves the chain, under its own name and as
    the working folder's ``.env``, with no other entry added, and
    `anton.cli` names it with the other entries root left there. The folder
    is not refused.

    The check reads each file it passes once, through an open that reaches
    the file it judged (`OwnEntryCheck.read_file`), and the settings take
    what that read found (`_EnvChainSource`). A file another account renames
    over the name afterwards is never read by its name: from then on, each
    file this check covers is checked and read again only once it is no
    longer the file the check read (`_checked_env_file`). A file that
    changed between the check's look and its open is checked and read
    again, a few times at most (`_read_checked_env_file`).

    A check that couldn't finish (`CheckUnfinished`), such as on EIO, says
    nothing about who owns the file: the file is named in what this returns,
    but its folder isn't refused and nothing is recorded, so the next
    settings read checks it again. A host such as Cowork's runs this at
    every session (`anton.core.runtime._check_settings_folders`), so a
    refusal there would last until the host restarts. The user's own file
    whose mode bits prove another account can write it, and a file outside
    a ``.anton`` on another account's FUSE mount, are left out until they
    change, as after the ``chmod`` the first message gives, and their folder
    isn't refused either (`_left_out_until_changed`). Every other refusal
    refuses the file's folder for the rest of the process
    (`refuse_anton_dir_env`). Each file this leaves out for its owner, its
    mount or its mode bits turns analytics and the update check off for the
    rest of the process (`settings_may_be_unread`).
    """
    global _CHECKED_ENV_FILES, _ENV_CHAIN_CHECKED
    left_out: list[LeftOutEnvFile] = []
    checked: dict[str, _CheckedEnvFile] = {}
    if refresh:
        _refresh_env_files()
    chain = list(_ENV_FILES)
    for name in chain:
        env_file = Path(name)
        if not env_file.is_absolute():
            if not _checks_working_folder_env(cwd=Path.cwd(), chain=chain):
                continue
            env_file = Path.cwd() / name
        key = os.path.abspath(env_file)
        try:
            checked[key] = _read_checked_env_file(env_file)
        except CheckUnfinished as exc:
            # Says nothing about who owns the file: no record, so the next
            # settings read checks it again (`_checked_env_file`).
            left_out.append(LeftOutEnvFile(path=env_file, cause=exc))
        except OSError as exc:
            if _left_out_until_changed(exc, env_file=env_file):
                checked[key] = _left_out_record(exc, env_file=env_file)
            else:
                refuse_anton_dir_env(env_file.parent)
            _ENV_FILES_LEFT_OUT.add(key)
            left_out.append(LeftOutEnvFile(path=env_file, cause=exc))
    # Replaced whole, never emptied first, so a settings read in another
    # thread never finds a checked file without its record.
    _CHECKED_ENV_FILES = checked
    _ENV_CHAIN_CHECKED = True
    unread = {name for name in _ENV_FILES if left_unread(Path.cwd() / name)}
    _ENV_FILES_LEFT_OUT.update(os.path.abspath(name) for name in unread)
    _ENV_FILES[:] = [name for name in _ENV_FILES if name not in unread]
    return left_out


class _CheckedEnvFile(NamedTuple):
    """One ``.env`` of the chain as its check read it (`_read_checked_env_file`)."""

    #: What it held, or None when nothing was at the name, the check passed it over, or the check left it out.
    data: bytes | None
    #: The file read (`_file_identity`), or None when there was none.
    seen: tuple[int, ...] | None
    #: Why the check left the file out (`_checked_env_file`), or None when it took the file or found nothing.
    refusal: OSError | None = None


#: Each ``.env`` the chain's check read, by its absolute path (`_checked_env_file`).
_CHECKED_ENV_FILES: dict[str, _CheckedEnvFile] = {}

#: Each ``.env`` the settings' check covers, by its absolute path, that the
#: start's check of the chain refused (`leave_out_env_files_not_own`), or
#: that a later check left out because it refused the file or couldn't
#: finish (`_checked_env_file`), in this process (`settings_may_be_unread`).
#: That is a ``.env`` of the chain, or a workspace's ``.anton/.env`` that
#: `checked_env_text` reads, such as a project's that ``--folder`` names.
_ENV_FILES_LEFT_OUT: set[str] = set()


class _OthersCanWrite(PrivateFolderRefused):
    """PrivateFolderRefused for the user's own ``.env`` whose mode bits prove another account can write it (`_refuse_env_others_can_write`).

    It refuses the file, not its folder: the file's bits say nothing about
    who can write the folder. The settings leave it out until it changes, as
    the ``chmod`` the message gives changes it, and then check it again
    (`_left_out_record`, `_checked_env_file`). On a mount that is read-only
    here (``read_only_here``), where ``chmod`` fails, the message says to
    close the bits where the filesystem is written instead
    (`_how_to_close_the_bits`).
    """

    def __init__(self, env_file: Path, *, seen: tuple[int, ...], read_only_here: bool = False) -> None:
        super().__init__(
            errno.EACCES,
            f"{env_file} is yours, but another account can write it, so anton won't load it. "
            + _how_to_close_the_bits(
                env_file, seen=seen, read_only_here=read_only_here, then=", and anton loads it at its next read"
            ),
            str(env_file),
        )
        #: The file the check read (`_file_identity`).
        self.seen = seen
        #: Whether the check read it through a mount that is read-only here.
        self.read_only_here = read_only_here


def _how_to_close_the_bits(env_file: Path, *, seen: tuple[int, ...], read_only_here: bool, then: str) -> str:
    """What the user does about ``env_file``, their own file that another account can write (`_OthersCanWrite`), followed by ``then``.

    They check what it holds and remove its group and other write bits. On
    a mount that is read-only here, ``chmod`` fails with EROFS, though the
    bits count there because another machine, a program or another mount
    can still write the filesystem (`anton.utils.private_dir.write_bits_count_at`),
    so the bits must be closed where it is written, such as on the server
    that shares it or in the image file it is read from.
    """
    if read_only_here:
        return (
            "It sits on a filesystem mounted read-only here, which another machine, program or mount can still "
            "write, so chmod can't change it from here. Check what it holds, then remove its group and other "
            "write bits where that filesystem is written, such as on the server that shares it or in the image "
            f"file it is read from{then}"
        )
    try:
        entry = env_file.lstat()
    except OSError:
        entry = None
    if (
        entry is None or not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1
        or _file_identity(entry) != seen or not str(env_file).isprintable() or not env_file.is_absolute()
    ):
        return f"Verify the original file and restrict write access to its owner{then}"
    return f"Check what it holds, then run chmod go-w {shlex.quote(str(env_file))}{then}"


def _left_out_until_changed(exc: OSError, *, env_file: Path) -> bool:
    """Whether the refusal ``exc`` of ``env_file`` leaves only that file out, until it changes, and refuses no folder.

    That is the user's own file whose mode bits prove another account can
    write it (`_OthersCanWrite`), which sits outside a ``.anton``, or is
    reached through the user's link from one, has a second name there, or
    sits in one the start couldn't make private (`_a_private_anton_file`),
    and a file outside a
    ``.anton``, such as ``~/.cowork/.env``, on a FUSE mount another account
    made (`anton.utils.private_dir.OnOthersFuseMount`). The file's bits, or
    the mount, say nothing about who can write the folder that holds its
    name. The ``chmod`` the first message gives, or the mount's
    removal, changes what sits at the name, and the next settings read
    checks it again, in a long-lived host too (`_left_out_record`). A FUSE
    mount at a ``.anton``'s ``.env`` refuses its folder: anton saves keys
    there (`anton.workspace.Workspace.set_secret`), and a refused
    ``~/.anton`` keeps what setup saves for the run alone
    (`anton.chat._global_vault`). Every other refusal, such as of another
    account's file, refuses its folder.
    """
    if isinstance(exc, _OthersCanWrite):
        return True
    return isinstance(exc, OnOthersFuseMount) and not is_anton_dir(env_file.parent)


def env_refusal(env_file: Path) -> OSError | None:
    """Why the settings' check leaves ``env_file`` out now, or None when it takes what the file holds, finds nothing there, or this process never checked the chain.

    ``env_file`` is a ``.env`` of the chain or a workspace's ``.anton/.env``.
    The check's last record counts only while the file is still the one it
    read (`_checked_env_file`). Another account that can write the user's
    file in place changes it at every write, so a record from before the
    last write says nothing about the file now, and the file is checked
    again first. `anton.chat._global_vault` asks this for ``~/.anton/.env``,
    and keeps what setup saves for the run alone while it holds.
    """
    if not _ENV_CHAIN_CHECKED:
        return None
    return _checked_env_file(env_file).refusal


def env_text_to_rewrite(env_file: Path) -> str:
    """What ``env_file``, a ``.anton/.env`` a writer rewrites, holds now, as the settings' check reads it; "" when nothing is there.

    `anton.workspace.Workspace.set_secret`, `anton.workspace.Workspace.remove_secret`
    and `anton.workspace.append_env_flag` save what the file holds, with
    their change, into a private file that replaces a link at the name. The
    settings then take that file as a private ``.anton`` file, never by its
    bits (`_a_private_anton_file`). So once this process checked the chain,
    they take what a check read, judged now (`_checked_env_file`): another
    account that can write the user's file in place, as through the user's
    link from ``~/.anton/.env`` to a file others can write, changes it at
    every write, so a check from before the last write doesn't count. A file
    the check leaves out raises PrivateFolderRefused (`_saving_refused`), and
    nothing is saved. A file at the name that the check found nothing at, as
    when one appears while it looks, raises `CheckUnfinished`, so the writer
    never saves an empty file over what it couldn't read. A process that
    never checked the chain, such as a managed host, reads the file by its
    name, as before.
    """
    if not _ENV_CHAIN_CHECKED:
        return env_file.read_text(encoding="utf-8") if env_file.is_file() else ""
    record = _checked_env_file(env_file)
    if record.refusal is not None:
        raise _saving_refused(env_file, cause=record.refusal)
    if record.data is not None:
        return record.data.decode("utf-8")
    if env_file.is_file():
        raise CheckUnfinished(errno.EAGAIN, f"{env_file} changed while anton read it. Try again", str(env_file))
    return ""


def _saving_refused(env_file: Path, *, cause: OSError) -> PrivateFolderRefused:
    """Why a writer won't save into ``env_file``, which the settings' check left out for ``cause`` (`env_text_to_rewrite`).

    For the user's file that another account can write (`_OthersCanWrite`),
    the message says to check what it holds and close it first
    (`_how_to_close_the_bits`): the lines that account wrote would load
    from the private file the save makes. A check that couldn't finish
    stays a `CheckUnfinished`, whose message says to try again. Any other
    refusal gives its own reason.
    """
    if isinstance(cause, _OthersCanWrite):
        return PrivateFolderRefused(
            errno.EACCES,
            f"{env_file} is yours, but another account can write it, so anton won't save into it. "
            + _how_to_close_the_bits(env_file, seen=cause.seen, read_only_here=cause.read_only_here, then=" and try again"),
            str(env_file),
        )
    refused = CheckUnfinished if isinstance(cause, CheckUnfinished) else PrivateFolderRefused
    return refused(cause.errno, f"anton won't save into {env_file}: {cause.strerror}", str(env_file))


def env_chain_checked() -> bool:
    """Whether this process checked the chain (`leave_out_env_files_not_own`), as the CLI's start and a host with a private workspace do."""
    return _ENV_CHAIN_CHECKED


def checked_env_text(env_file: Path) -> str | None:
    """What ``env_file``, a workspace's ``.anton/.env``, holds, as the settings' check reads it (`_checked_env_file`); None when nothing is there or the check leaves it out.

    `anton.workspace.Workspace.load_env` reads the file this way once the
    process checked the chain (`env_chain_checked`), so
    `anton.workspace.Workspace.apply_env_to_process` puts nothing in
    ``os.environ``, which outranks every ``.env``, from a file the settings
    leave out, such as the user's link from ``~/.anton/.env`` to a file
    another account can write (`_refuse_env_others_can_write`). A project
    that ``--folder`` names, whose ``.env`` the chain doesn't hold, gets the
    same check. A check that couldn't finish leaves the file out of this
    read only, with the settings' warning.
    """
    data = _checked_env_file(env_file).data
    return None if data is None else data.decode("utf-8")


def _left_out_record(exc: OSError, *, env_file: Path) -> _CheckedEnvFile:
    """The record of ``env_file``, which the settings leave out until it changes (`_left_out_until_changed`) for the refusal ``exc``: no data, the file judged, and ``exc``.

    For the user's own file whose bits prove another account can write it
    (`_OthersCanWrite`), that is the file the check read, so a ``chmod``
    made after the read, even before this record, changes it. For a file on
    another account's FUSE mount, which the check refuses before any read,
    it is the file at the name now.
    """
    seen = exc.seen if isinstance(exc, _OthersCanWrite) else _identity_now(env_file)
    return _CheckedEnvFile(data=None, seen=seen, refusal=exc)


def _identity_now(path: Path) -> tuple[int, ...] | None:
    """The file at ``path`` now (`_file_identity`), for a ``.env`` left out until it changes (`_left_out_record`).

    None when it can't be read, so a file there is checked again at every
    read (`_still_the_file_read`).
    """
    try:
        return _file_identity(os.stat(path))
    except OSError:
        return None


#: Whether this process checked the chain (`leave_out_env_files_not_own`), as
#: the CLI's start and a host with a private workspace do. From then on every
#: file that check covers is read only through it (`_EnvChainSource`). A
#: managed host that leaves its workspace unprivate never checks the chain,
#: and its settings read each file by its name, as before.
_ENV_CHAIN_CHECKED = False


def _file_identity(st: os.stat_result) -> tuple[int, ...]:
    """What tells a file, as it was when read, from any other: its device, inode, owner, mode, size, and modification and change times.

    Another account's file never matches the user's, by its owner, even at
    an inode the user's file freed. Every write to a file changes its
    change time, which no account can set. The mode counts too, so a
    ``chmod`` is a change even within one tick of the clock a filesystem
    keeps change times by, as the user's ``chmod go-w`` must be for a file
    left out for its bits (`_OthersCanWrite`).
    """
    return (st.st_dev, st.st_ino, st.st_uid, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


#: How many times `_read_checked_env_file` checks and reads a file that keeps changing while it reads it.
_ENV_READ_TRIES = 3


def _read_checked_env_file(env_file: Path) -> _CheckedEnvFile:
    """Check ``env_file`` and read it through one open that reaches the file the check judged (`OwnEntryCheck.read_file`).

    The check is `leave_out_env_files_not_own`'s, with the folder that holds
    the file as the one checked, and the write-bit rule
    (`_refuse_env_others_can_write`) judges what that open reached before
    its folder is closed. A file that changed between the check's
    look and its open (EAGAIN), as when another of the user's processes
    saves it by a rename at that moment, is checked and read again, up to
    `_ENV_READ_TRIES` times in all: each try reads only a file it judged.
    Raises OSError, a PrivateFolderRefused that says why among them, when
    the check refuses the file, and `CheckUnfinished` when it couldn't
    finish, such as on EIO or a file that changed at every try.
    """
    tries = 1
    while True:
        check = OwnEntryCheck(folder=env_file.parent, shown_from=env_file.parent.parent, cut_names=False)
        try:
            read = check.read_file(
                env_file,
                judge=lambda found, bits_count: _refuse_env_others_can_write(
                    env_file=env_file, read=found, bits_count=bits_count
                ),
            )
            break
        except CheckUnfinished as exc:
            if exc.errno != errno.EAGAIN or tries >= _ENV_READ_TRIES:
                raise
            tries += 1
    if read is None:
        return _CheckedEnvFile(data=None, seen=None)
    return _CheckedEnvFile(data=read.data, seen=_file_identity(read.st))


def _refuse_env_others_can_write(*, env_file: Path, read: ReadFile, bits_count: Callable[[], bool]) -> None:
    """Refuse ``env_file``, which the check passed as the user's and read, when its mode bits prove another account can write it, on macOS and Linux.

    `OwnEntryCheck.read_file` runs this on ``read``, what its one open
    reached, before it closes the folder that holds that file, and
    ``bits_count`` runs the write-bit test in that folder
    (`anton.utils.private_dir.write_bits_count_at`). So every judgment here
    is of the file read and the way its open took, and none asks the name
    again: another account that swaps a folder on a link's way once the
    open is done, so that the name then leads into a ``.anton`` or onto a
    filesystem that keeps no modes, or that makes the folder holding the
    file one entry with a ``.anton`` beside it, changes nothing.

    The file's other-write bit, or its group-write bit when its group has a
    member other than the user and the administrators, or members that
    can't be read, is the proof
    (`anton.utils.account_directory.exposure`): an older build could leave
    ``~/.cowork/.env`` writable by others, and another account could then
    write a provider's base URL or key into it in place. anton changes no
    mode outside its own folders, so the file is left out until it changes
    (`_OthersCanWrite`), and the message says to check what it holds and
    close it. A file of a ``.anton`` that the open reached at its own name,
    in a folder the open found private, is not judged by its bits
    (`_a_private_anton_file`); a file a link there leads to is, and so is
    one in a ``.anton`` the start couldn't make private. Nor is a file on a filesystem whose bits say nothing
    (``bits_count``), which is used as it is, with a warning: the test runs
    in the folder that holds the file the open reached, so the user's link
    from ``~/.cowork`` to a file on WSL's ``/mnt/c`` is used, and one from a
    ``.anton`` to a file others can write elsewhere is left out.
    """
    if sys.platform == "win32" or _a_private_anton_file(env_file=env_file, read=read):
        return
    if exposure(read.st, compare_owner=False) is Exposure.NONE:
        return
    if not bits_count():
        return
    raise _OthersCanWrite(env_file, seen=_file_identity(read.st), read_only_here=read.on_read_only_mount)


def _a_private_anton_file(*, env_file: Path, read: ReadFile) -> bool:
    """Whether ``read``, what the check's open reached at ``env_file``, is a file of the ``.anton`` that holds that name, in a folder only the user can reach.

    It is when the open reached the file at the name itself, with no link
    (`anton.utils.private_dir.ReadFile.through_link`), the file has that
    one name, and the folder the open held is the user's with no group or
    other bits (`anton.utils.private_dir.ReadFile.folder_st`). The start
    makes a ``.anton`` private before the check, but where it couldn't, as
    on a read-only mount (`anton.cli._used_as_it_is`), the folder keeps its
    old mode, and another account may write the file through another mount,
    so the file is judged by its bits there. A link there, wherever it
    leads, such as ``~/.anton/.env -> /shared/anton.env``, reaches a file
    through folders another account may be able to change, and a file with
    a second name may be written through that name, so
    `_refuse_env_others_can_write` judges either by its bits. Every fact
    comes from the open, never from the name asked again after the read.

    The ``.anton`` is told by the name of the folder the open went through,
    never by a look at the disk after the read. `anton.utils.private_dir.is_anton_dir`
    also takes a folder whose entry is the ``.anton`` beside it, off Linux,
    which it looks up: another account that can write the folder holding
    both names, such as an open ``~/.cowork`` that holds ``shared-files``,
    could make them one entry for that moment. That look exists for a
    Windows 8.3 short name, and Windows judges no bits.
    """
    folder = read.folder_st
    return (
        env_file.parent.name == ".anton"
        and not read.through_link
        and read.st.st_nlink == 1
        and folder is not None
        and folder.st_uid == os.getuid()
        and not folder.st_mode & (stat.S_IRWXG | stat.S_IRWXO)
    )


def _still_the_file_read(*, path: Path, seen: tuple[int, ...] | None) -> bool:
    """Whether the file at ``path`` is the one a check read, ``seen`` (`_file_identity`), or, with ``seen`` None, whether nothing is there still.

    Any other error looking, such as EIO, says no, so the file is checked again.
    """
    try:
        return _file_identity(os.stat(path)) == seen
    except (FileNotFoundError, NotADirectoryError):
        return seen is None
    except OSError:
        return False


def _checked_env_file(path: Path) -> _CheckedEnvFile:
    """The ``.env`` at ``path``, which the chain's check covers, as a check read it.

    The record of the last check holds while ``path`` is still the file it
    read (`_still_the_file_read`). Otherwise, as after anton saves a key
    there (`anton.workspace.Workspace.set_secret`), after another account
    renamed its own file over it, or for a file the check never saw, the file
    is checked and read again first (`_read_checked_env_file`). A file that
    check refuses gives nothing and is left out from then on
    (`refuse_anton_dir_env`), with a warning. The user's own file whose mode
    bits prove another account can write it, and a file outside a ``.anton``
    on another account's FUSE mount, are left out, with the same warning,
    until they change, and their folder isn't refused
    (`_left_out_until_changed`). A check that couldn't
    finish (`CheckUnfinished`), such as on EIO, or for a file that changed
    at every try, as saves racing this read can make it, says nothing about
    who owns the file: it leaves the file out of this read only, with the
    same warning, and refuses no folder, so the next read checks it again.
    A refusal of ``~/.anton`` there would otherwise leave the rest of the
    process without its memory, vault and skills. Each of these turns
    analytics and the update check off for the rest of the process
    (`settings_may_be_unread`), whichever reader asked: settings built from
    a read that left the file out hold the defaults in place of what it
    holds. The record of each of them
    carries the refusal (`env_refusal`), so a writer saves nothing into a
    file the check left out (`env_text_to_rewrite`).
    """
    key = os.path.abspath(path)
    record = _CHECKED_ENV_FILES.get(key)
    if record is not None and _still_the_file_read(path=path, seen=record.seen):
        return record
    try:
        record = _read_checked_env_file(Path(key))
    except OSError as exc:
        _log.warning(
            "Left a settings file out of the settings",
            extra={"event": "settings_file_left_out", "reason": errno.errorcode.get(exc.errno or 0, "unknown")},
        )
        _ENV_FILES_LEFT_OUT.add(key)
        if isinstance(exc, CheckUnfinished):
            return _CheckedEnvFile(data=None, seen=None, refusal=exc)
        if _left_out_until_changed(exc, env_file=Path(key)):
            record = _left_out_record(exc, env_file=Path(key))
        else:
            refuse_anton_dir_env(Path(key).parent)
            record = _CheckedEnvFile(data=None, seen=None, refusal=exc)
    _CHECKED_ENV_FILES[key] = record
    return record


def home_settings_unread() -> bool:
    """Whether this run may have missed settings saved in ``~/.anton/.env``.

    It has when the start refused ``~/.anton`` (`refuse_anton_dir_env`), with
    or without a ``.env`` there, and when it passed over that ``.env``
    (`left_unread`), such as root's file that the user can't read or that
    its group or others can write. An opt-out saved there, such as
    ``ANTON_ANALYTICS_ENABLED=false`` or ``ANTON_DISABLE_AUTOUPDATES=true``,
    went unread with it, so `anton.analytics.send_event` sends nothing and
    `anton.updater.check_and_update` doesn't check while this holds.
    """
    home_anton = Path.home() / ".anton"
    return anton_dir_refused(home_anton) or left_unread(home_anton / ".env")


def settings_may_be_unread() -> bool:
    """Whether a setting this run uses may have gone unread, so an opt-out saved with it went unseen.

    That holds while `home_settings_unread` does, and once a ``.env`` the
    settings' check covers was left out in this process
    (`_ENV_FILES_LEFT_OUT`): a ``.env`` of the chain, or a workspace's
    ``.anton/.env`` that `checked_env_text` reads, such as a project's that
    ``--folder`` names. That is by the start's refusal of the file, or by a
    later check of it (`_checked_env_file`) that refused it or couldn't
    finish, whichever reader asked: a settings read, the workspace's read,
    `vault_key`, setup's `env_refusal` or a save's `env_text_to_rewrite`. It
    holds for the rest of the process, even once a later read takes the
    file: a settings object built from the read that left it out holds the
    defaults in its place, such as ``analytics_enabled=True``, and
    `anton.core.memory.cortex` keeps one such object for the whole process.
    A check made for another reader leaves no settings without the file,
    but it turns analytics off all the same, which fails safe.
    `anton.analytics.send_event` sends nothing and
    `anton.updater.check_and_update` doesn't check while this holds, so
    ``ANTON_ANALYTICS_ENABLED=false`` or ``ANTON_DISABLE_AUTOUPDATES=true``
    in any ``.env`` of the chain, such as ``~/.anton/.env`` or
    ``~/.cowork/.env``, never goes unseen. A check at the start that couldn't
    finish records nothing here: the settings read that follows checks the
    file again, and records it only when that read leaves it out too.
    """
    return home_settings_unread() or bool(_ENV_FILES_LEFT_OUT)


def _checks_working_folder_env(*, cwd: Path, chain: list[str]) -> bool:
    """Whether `leave_out_env_files_not_own` checks ``cwd/.env``, the chain's relative entry, on its own.

    It does when ``cwd`` is a ``.anton`` (`is_anton_dir`), whose ``.env`` it
    then is, and when ``cwd`` is a folder Cowork keeps its data in
    (`_cowork_homes`) or sits in one, such as ``~/.cowork/shared-files`` or
    ``~/.cowork-preview/shared-files``: Cowork makes those folders, and an
    older build could leave them where another account could write. Each of
    ``cwd`` and its parents is compared with each such folder as files, so a
    working folder reached past the user's link to it matches. It doesn't
    when an absolute entry of ``chain`` sits in ``cwd``, as
    ``~/.cowork/.env`` does from ``~/.cowork``: that entry is the same file,
    which the loop checks under its absolute name, and a refusal of it
    leaves the relative name out too (`_working_folder_env_left_out`).
    """
    if _absolute_entry_in(cwd=cwd, chain=chain):
        return False
    homes = _cowork_homes()
    return is_anton_dir(cwd) or any(_same_folder(folder, home) for folder in (cwd, *cwd.parents) for home in homes)


def _absolute_entry_in(*, cwd: Path, chain: list[str]) -> bool:
    """Whether an absolute entry of ``chain`` sits in ``cwd``, so the chain's relative ``.env`` is that same file, as from ``~/.cowork``."""
    return any(_same_folder(cwd, Path(name).parent) for name in chain if Path(name).is_absolute())


#: The folders in the user's home that Cowork's builds keep their data in:
#: ``.cowork`` for released builds, and ``.cowork-<kind>`` for the dev,
#: preview and staging ones. cowork's ``CHANNELS[*].homeDirName``
#: (src/main/channels.ts) holds the same names.
COWORK_HOME_NAMES = (".cowork", ".cowork-dev", ".cowork-preview", ".cowork-stable")


def _cowork_homes() -> list[Path]:
    """The folders Cowork keeps its data in: each of `COWORK_HOME_NAMES` in the home folder, and ``COWORK_HOME``.

    Cowork passes a dev, preview or staging build's home to its server as
    ``COWORK_HOME``, and an account's own root, which sits inside one, the
    same way. Only an absolute ``COWORK_HOME`` is taken.
    """
    homes = [Path.home() / name for name in COWORK_HOME_NAMES]
    configured = Path(os.environ.get("COWORK_HOME", "")).expanduser()
    if configured.is_absolute():
        homes.append(configured)
    return homes


def _build_env_files() -> list[str]:
    """Build .env loading chain: cwd/.env -> .anton/.env -> ~/.anton/.env
    -> ~/.cowork/.env. Later files win, so the consolidated ~/.cowork/.env
    takes precedence; ~/.anton/.env stays as a fallback for installs that
    haven't migrated yet.

    That ordering holds only AMONG THESE FILES. pydantic-settings ranks
    `os.environ` above every `env_file`, so anything promoted into the process
    environment outranks all four — including `Workspace.apply_env_to_process`,
    which copies a project's `.anton/.env` into `os.environ` at boot, and
    `Workspace.set_secret`, which sets the variable as a side effect of writing.
    Reading only the list below therefore predicts the wrong key whenever a
    promotion has happened (ENG-1424).

    The list is also built ONCE at import, from the files that existed then and
    against the then-current `Path.cwd()`. A file created later is not in the
    chain until something rebuilds it, and `--folder` does not re-evaluate it.
    The settings read it through `_EnvChainSource`, which takes each file the
    chain's check covers from what that check read.

    Each file is named by what its lstat shows (`_in_the_chain`), never by a
    look past a link at its name. The CLI imports this module after the
    start's gate and before its check of ``~/.anton`` and the working
    folder's ``.anton`` (`anton.cli._private_startup_settings`), which
    refuses another account's link there by its owner, without following
    it. Another account that can write one of those folders can put its
    link to its own FUSE mount elsewhere at ``.env``, a mount the gate
    doesn't cover (`anton.utils.private_dir.refuse_others_fuse_mounts_at_start`),
    and a look past that link would ask that account's program, which can
    hold the start by never answering. The chain's check
    (`leave_out_env_files_not_own`) judges a link before it follows one.

    A `.anton` the CLI refused (`refuse_anton_dir_env`), such as one another
    account owns, keeps its `.env` out of the chain, and so do a
    ``~/.cowork/.env`` that is not the user's (`leave_out_env_files_not_own`)
    and a ``~/.anton/.env`` the check passed over (`left_unread`), such as
    root's file that the user can't read or that its group or others can
    write, under its own name and, from the home folder, as the working
    folder's ``.anton/.env``. The working folder's own ``.env``, the
    relative name, stays out where it is such a folder's `.env`
    (`_working_folder_env_left_out`).
    """
    left_out_here = _working_folder_env_left_out(Path.cwd()) or left_unread(Path.cwd() / ".env")
    files: list[str] = [] if left_out_here else [".env"]
    local_env = Path.cwd() / ".anton" / ".env"
    if not anton_dir_refused(local_env.parent) and not left_unread(local_env) and _in_the_chain(local_env):
        files.append(str(local_env))
    user_env = Path("~/.anton/.env").expanduser()
    if not anton_dir_refused(user_env.parent) and not left_unread(user_env) and _in_the_chain(user_env):
        files.append(str(user_env))
    cowork_env = Path("~/.cowork/.env").expanduser()
    if not anton_dir_refused(cowork_env.parent) and _in_the_chain(cowork_env):
        files.append(str(cowork_env))
    return files


#: The errors from a ``.env``'s lstat that say nothing is there, as `Path.is_file` takes them.
_NOTHING_AT_THE_NAME = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP})


def _in_the_chain(env_file: Path) -> bool:
    """Whether the chain names ``env_file``: its lstat, which follows no link at the name, shows a regular file or a link.

    A link is named whatever it leads to, since the chain's check judges
    it, by its owner first, before anything follows it
    (`leave_out_env_files_not_own`), and a link the check takes that leads
    to no regular file, such as a folder or a named pipe, gives the
    settings nothing, and nothing opens it
    (`anton.utils.private_dir.OwnEntryCheck.read_file`). A name that is
    neither, such as a folder or a named pipe at ``.env`` itself, isn't
    named. Any other error, such as EACCES, is raised, as `Path.is_file`
    raises it.
    """
    try:
        mode = os.lstat(env_file).st_mode
    except OSError as exc:
        if exc.errno in _NOTHING_AT_THE_NAME:
            return False
        raise
    return stat.S_ISREG(mode) or stat.S_ISLNK(mode)


def _working_folder_env_left_out(cwd: Path) -> bool:
    """Whether the chain leaves out ``.env``, which pydantic reads in the working folder ``cwd``.

    In a folder the start refused (`refuse_anton_dir_env`), or in any folder
    inside one, that file is a file of the refused folder's, so it is left
    out. Such a folder is ``~/.anton`` or a project's ``.anton`` another
    account owns, a ``~/.cowork`` whose ``.env`` is not the user's, or a
    working folder in a folder Cowork keeps its data in (`_cowork_homes`)
    whose ``.env`` is not the user's. A
    refused ``~/.anton`` or ``~/.cowork`` is also compared as files, so a
    working folder reached past the user's link to it matches.
    """
    data_folders = (Path("~/.anton").expanduser(), Path("~/.cowork").expanduser())
    refused = [folder for folder in data_folders if anton_dir_refused(folder)]
    return any(
        anton_dir_refused(folder) or any(_same_folder(folder, other) for other in refused)
        for folder in (cwd, *cwd.parents)
    )


def _same_folder(first: Path, second: Path) -> bool:
    """Whether two paths name the same folder, however either reaches it; False when either is missing."""
    try:
        return os.path.samefile(first, second)
    except (OSError, RuntimeError):
        return False


_ENV_FILES = _build_env_files()


class _EnvChain(tuple):
    """`AntonSettings`' ``env_file``, which names no file.

    pydantic's own dotenv source then reads nothing, and
    `AntonSettings.settings_customise_sources` reads the chain
    (`_ENV_FILES`) through `_EnvChainSource` in its place. A caller that
    names its own files (``_env_file``), or none, gets pydantic's source as
    it is.
    """


_ENV_CHAIN = _EnvChain()


class _EnvChainSource(DotEnvSettingsSource):
    """The settings' ``.env`` chain (`_ENV_FILES`), read as pydantic reads it, except for the files the chain's check covers.

    Once this process checked the chain (`leave_out_env_files_not_own`),
    each file that check covers is taken from what a check read
    (`_checked_env_file`), never read by its name. The working folder's
    ``.env`` that is also an absolute entry of the chain, such as ``.env``
    from ``~/.cowork``, is that same file, so it is taken once, under the
    absolute name, which the chain reads later and which wins anyway. Any
    other file, such as a project's own ``.env``, and every file of a chain
    no check read, as a managed host's, is read by its name.
    """

    def _read_env_files(self) -> Mapping[str, str | None]:
        chain = list(_ENV_FILES)
        values: dict[str, str | None] = {}
        for name in chain:
            path = Path(name).expanduser()
            if _ENV_CHAIN_CHECKED and not path.is_absolute() and _absolute_entry_in(cwd=Path.cwd(), chain=chain):
                continue
            if _ENV_CHAIN_CHECKED and (path.is_absolute() or _checks_working_folder_env(cwd=Path.cwd(), chain=chain)):
                data = _checked_env_file(path).data
                if data is not None:
                    values.update(self._parsed(data))
            elif path.is_file() or path.is_fifo():
                values.update(self._read_env_file(path))
        return values

    def _parsed(self, data: bytes) -> Mapping[str, str | None]:
        """``data``, a ``.env`` a check read, parsed as `DotEnvSettingsSource` parses a file it opens itself."""
        with io.TextIOWrapper(io.BytesIO(data), encoding=self.env_file_encoding or "utf8") as text:
            found = dotenv_values(stream=text)
        return parse_env_vars(found, self.case_sensitive, self.env_ignore_empty, self.env_parse_none_str)


class AntonSettings(CoreSettings):
    model_config = {"env_prefix": "ANTON_", "env_file": _ENV_CHAIN, "env_file_encoding": "utf-8", "extra": "ignore"}

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read the ``.env`` chain through `_EnvChainSource`, unless the caller named its own files, or none (``_env_file``)."""
        if isinstance(dotenv_settings, DotEnvSettingsSource) and dotenv_settings.env_file is _ENV_CHAIN:
            dotenv_settings = _EnvChainSource(settings_cls, env_file=_ENV_FILES)
        return init_settings, env_settings, dotenv_settings, file_secret_settings

    planning_provider: str = "anthropic"
    planning_model: str = "claude-sonnet-4-6"
    coding_provider: str = "anthropic"
    coding_model: str = "claude-haiku-4-5-20251001"

    @field_validator(
        "planning_provider", "coding_provider", "router_provider", mode="before"
    )
    @classmethod
    def _map_minds_cloud_to_openai_compatible(cls, v: object) -> object:
        """MindsHub is an OpenAI-compatible endpoint, so the CLI serves it via
        the ``openai-compatible`` provider (creds/base derived from the minds_*
        fields in ``model_post_init``). The desktop app and the consolidated
        ``~/.cowork/.env`` use the first-class provider name ``minds-cloud``,
        which the CLI's ``LLMClient`` registry has no entry for — so a shared
        config crashed the CLI with ``Unknown planning provider: minds-cloud``.
        Normalise it here so both names resolve to the same working provider
        (ENG-655). Tolerant of case, surrounding whitespace, and the underscore
        spelling.

        Covers ``router_provider`` too: ``LLMClient.from_settings`` validates the
        router role identically, so without this a shared ``minds-cloud`` config
        would re-crash with ``Unknown router provider: minds-cloud``. Keep every
        provider field in this decorator's list.
        """
        if isinstance(v, str) and v.strip().lower().replace("_", "-") == "minds-cloud":
            return "openai-compatible"
        return v

    # Opaque reasoning-effort level (e.g. "low" | "medium" | "high" | "xhigh" |
    # "max"), forwarded to the provider in its native shape when set. None means
    # the provider's own default. The value is validated by the upstream
    # router/provider, not here.
    #
    # NOTE: effort only applies to reasoning-capable models. Anthropic returns a
    # 400 for `effort` on Haiku 4.5 / Sonnet 4.5 — including the default
    # `coding_model` above — so it needs an Opus-4.5+/Sonnet-4.6-class model; the
    # OpenAI `reasoning_effort` likewise needs a reasoning model (o-series / GPT-5
    # class). Set these only when the corresponding model supports it.
    planning_reasoning_effort: str | None = None
    coding_reasoning_effort: str | None = None

    # Router role (ENG-648) — the cheap model that runs history summarization
    # (and, later, per-turn respond-vs-delegate gating). Unset falls back to
    # the coding provider/model.
    router_provider: str | None = None
    router_model: str | None = None

    # Image role (ENG-4024) — the model the `generate_image` tool and the
    # scratchpad's `generate_image()` ask for (ANTON_IMAGE_MODEL). It has no
    # provider of its own: images go to the OpenAI images API on the endpoint
    # and key of a role already on MindsHub or OpenAI. Unset resolves per call:
    # on MindsHub, the alias its catalogue marks `default_for: ["image"]`; else
    # `anton.core.llm.images.DEFAULT_IMAGE_MODEL`.
    image_model: str | None = None
    # Video role (ENG-6075): the model the scratchpad's `generate_video()`
    # asks for (ANTON_VIDEO_MODEL), on the MindsHub videos API of the coding
    # endpoint. No default: unset, the helper is not offered.
    video_model: str | None = None
    # Generated audio (ENG-6108): the models the scratchpad's generate_music(),
    # generate_sfx() and speak() ask for, on the MindsHub audio API of the coding
    # endpoint, and the remembered voice (id and name). No defaults: unset, a helper
    # is not offered. A host may give them as ANTON_AUDIO_MUSIC_MODEL, _SFX_MODEL,
    # _VOICEOVER_MODEL and ANTON_VOICEOVER_VOICE, _VOICE_NAME instead
    # (anton.core.llm.audio.PROFILE_KEYS).
    music_model: str | None = None
    sound_effects_model: str | None = None
    voiceover_model: str | None = None
    voiceover_voice: str | None = None
    voiceover_voice_name: str | None = None

    max_tokens: int = 8192  # max output tokens per LLM call

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_api_version: str | None = None  # Azure api-version query param

    # Web tools — on by default. For LLM providers that ship native server-side
    # web search/fetch (Anthropic, OpenAI, mdb.ai passthrough), the tools execute
    # inside the provider on the user's existing key. For generic
    # openai-compatible endpoints, web_search needs an external provider key
    # (Exa or Brave); web_fetch always falls back to stdlib HTTP.
    web_search_enabled: bool = True
    web_fetch_enabled: bool = True
    # False: the agent answers from the connected data only — see
    # ChatSessionConfig.internet_research_enabled.
    internet_research_enabled: bool = True

    # Case 3 fallback — only consulted when the LLM provider lacks native web
    # search and the user is on a generic OpenAI-compatible endpoint.
    external_search_provider: str | None = None  # "exa" | "brave" | None
    exa_api_key: str | None = None
    # An Exa-compatible server to search instead of Exa (ENG-6076); its
    # `/search` endpoint takes Exa's request. Env ANTON_EXA_BASE_URL.
    # Unset reads as Exa's own (`web_tools.EXA_DEFAULT_BASE_URL`), through the validator.
    exa_base_url: str | None = Field(default=None, validate_default=True)
    brave_api_key: str | None = None

    skills_root: Path | None = None
    # Read-only skill roots the host ships alongside its own tools (ENG-764).
    # Take precedence over anton's built-ins; user skills still shadow them.
    skills_extra_roots: list[Path] | None = None
    # Folders whose skills marked `applies_to: artifacts` an artifact build
    # follows without a recall, named by the host per turn. anton's built-ins
    # are always followed. None: the host named none, so a session with
    # extra roots (a host's) follows only the built-ins, and one without (the
    # CLI) also follows `skills_root`. See `SkillStore.list_for_artifacts`.
    skills_artifact_roots: list[Path] | None = None
    # Staging area for skills the agent builds, drained by the host at end of
    # turn. Unset means the agent gets no skill-authoring tool:
    # - a host with no drafts area has nowhere to put a built skill
    # - a host that stages drafts its own way registers its own tool instead,
    #   and two tools of one name would silently shadow each other
    skill_drafts_root: Path | None = None

    memory_enabled: bool = True
    # TODO: Calling this memory_dir is a bit misleading, because there are other directories that live here
    memory_dir: str = ".anton"

    context_dir: str = ".anton/context"

    # Project-visible directory where user-facing artifacts (HTML
    # apps, docs, datasets, etc.) live. One subfolder per artifact,
    # each carrying a `metadata.json` and a `README.md` rendered
    # from it. Replaces the legacy `output_dir = ".anton/output"`
    # setting — anton-core no longer auto-migrates; users move
    # their old `.anton/output/` files manually if they want them
    # tracked under the new model.
    artifacts_dir: str = "artifacts"

    memory_mode: str = "autopilot"  # autopilot | copilot | off

    episodic_memory: bool = True  # episodic memory archive — on by default

    proactive_dashboards: bool = False  # when True, build HTML dashboards; when False, CLI output only

    # "Do first, ask later": act on reasonable defaults and surface assumptions
    # inline instead of stopping to ask. False = cautious ask-first discipline.
    act_first: bool = True

    # Proactive mode (ENG-5349): after real work, end with one short offer of
    # the obvious next step, and steer a new person toward making something.
    # Off here (standalone anton, benchmarks); cowork-server turns it on.
    proactive_mode: bool = False

    # False drops the DIRECT REPORTS path from the prompts and tool texts, so
    # every web artifact goes through `generate_artifact`.
    direct_reports: bool = True

    # True sends the lean system prompt and short tool descriptions: general
    # guidance cut to a short header, the artifact sections and every tool kept.
    lean_prompt: bool = False

    disable_autoupdates: bool = False

    terms_consent: bool = False
    first_run_done: bool = False

    # Set ANTON_ANALYTICS_ENABLED=false to stop the agent's usage events.
    analytics_enabled: bool = True
    analytics_url: str = "https://x6nik28qi6.execute-api.us-east-2.amazonaws.com/default/zoomInfoCollector"

    # PostHog direct sink. Events named in `analytics._POSTHOG_EVENTS` post here;
    # everything else goes through `analytics_url`. The routing rule and each
    # sink's behaviour are documented in one place — `anton/analytics.py` — and
    # deliberately not repeated here, so a change of collector cannot leave a
    # stale description of one behind in the settings file.
    #
    # `posthog_key` is a PostHog *project* token, not a credential in the usual
    # sense: it is write-only (it can send events and cannot read a single row)
    # and is already served publicly in the console's JavaScript bundle, so
    # carrying it here discloses nothing new.
    #
    # Baked rather than env-only on purpose. anton runs inside cowork-server on
    # machines we do not configure, so requiring a host to supply the key would
    # make the sink fail the exact way this change exists to prevent: silently,
    # with nothing reporting it. Set `ANTON_POSTHOG_KEY` to re-point it, or to
    # "" to disable the direct sink.
    posthog_host: str = "https://us.i.posthog.com"
    posthog_key: str = "phc_ypFMKbvAwRsLuDCToox2AkEg5wx6ReBfkyi3kX2zw6VK"

    # Names the deployment that sent an event (`prod`, `staging`, `dev`, ...).
    # Set by the host that knows it; empty wherever none does, such as the CLI,
    # so empty means "unknown", never "prod".
    deployment_env: str = ""

    # Minds datasource integration
    minds_api_key: str | None = None
    minds_url: str = "https://mdb.ai"
    minds_mind_name: str | None = None
    minds_datasource: str | None = None
    minds_datasource_engine: str | None = None
    minds_ssl_verify: bool = True

    # Publish service
    publish_url: str = "https://view.mindshub.ai"

    backend: str = "local"  # local | remote

    @field_validator("backend", mode="after")
    @classmethod
    def _validate_backend(cls, v: str, info: ValidationInfo) -> str:
        if v == "remote" and (not info.data.get("minds_url") or not info.data.get("minds_api_key")):
            raise ValueError("Minds URL and API key are required for remote backend")
        return v

    @field_validator("exa_base_url", mode="before")
    @classmethod
    def _exa_base_url_is_http(cls, v):
        """Exa's own URL for an unset, blank or non-http(s) value: a bad setting
        must not break startup, and searches then go where they went before."""
        from anton.core.tools.web_tools import exa_base_url

        return exa_base_url(v)

    @field_validator("minds_ssl_verify", mode="before")
    @classmethod
    def _parse_minds_ssl_verify(cls, v):
        if isinstance(v, str) and v.strip() == "":
            return True
        return v

    def model_post_init(self, __context) -> None:
        """Derive openai vars from minds credentials when appropriate, move MindsHub URLs to https, then the decisions model."""
        self._derive_openai_from_minds()
        # Both URLs move together, because _resolve_openai_compatible_flavor
        # (anton/core/llm/client.py) compares openai_base_url with minds_url,
        # scheme included.
        if self.minds_url:
            self.minds_url = mindshub_url_over_https(url=self.minds_url)
        if self.openai_base_url:
            self.openai_base_url = mindshub_url_over_https(url=self.openai_base_url)
        if self.decisions_model is None:
            from anton.core.llm.jev import default_decisions_model

            self.decisions_model = default_decisions_model(self)

    def _derive_openai_from_minds(self) -> None:
        if (
            self.minds_api_key
            and not self.openai_api_key
            and (self.planning_provider == "openai-compatible" or self.coding_provider == "openai-compatible")
        ):
            self.openai_api_key = self.minds_api_key
            if not self.openai_base_url:
                # Host-aware base URL: api.mindshub.ai serves the
                # OpenAI-compatible API at /v1, the legacy mdb.ai host at
                # /api/v1. The previous hardcoded /api/v1 was correct only
                # for mdb.ai and produced a wrong endpoint for mindshub
                # (ENG-436). Mirrors cowork-server's minds_chat_base_url.
                base = self.minds_url.rstrip("/")
                if base.endswith("/v1"):
                    self.openai_base_url = base
                elif "mdb.ai" in base:
                    self.openai_base_url = f"{base}/api/v1"
                else:
                    self.openai_base_url = f"{base}/v1"

    _workspace: Path = PrivateAttr(default=None)

    @property
    def effective_memory_mode(self) -> str:
        """The mode the cortex runs in: `memory_mode`, or "off" when
        `memory_enabled` is false, so a disabled memory writes nothing."""
        return self.memory_mode if self.memory_enabled else "off"

    @property
    def workspace_path(self) -> Path:
        """Return the resolved workspace root (parent of .anton/)."""
        if self._workspace is not None:
            return self._workspace
        return Path.cwd()

    def resolve_workspace(self, folder: str | None = None) -> None:
        """Resolve all relative paths against the workspace base directory.

        Args:
            folder: Optional explicit folder path. Defaults to cwd.
        """
        base = Path(folder).resolve() if folder else Path.cwd()
        self._workspace = base

        # Convert relative paths to absolute under base
        if not Path(self.memory_dir).is_absolute():
            memory_root = base / self.memory_dir
            self.memory_dir = str(memory_root)
        else:
            memory_root = Path(self.memory_dir)

        if not Path(self.context_dir).is_absolute():
            self.context_dir = str(base / self.context_dir)
        if not Path(self.artifacts_dir).is_absolute():
            self.artifacts_dir = str(memory_root / self.artifacts_dir)
