"""The start's gate: on Linux, another account's FUSE mount at, above or inside ``~/.anton`` or a project's ``.anton`` refuses the start.

fusermount lets an account mount its own filesystem on a folder or a file it
can write, and with ``user_allow_other`` the user's processes then read what
that account's program serves, with whatever owner and mode it reports. The
CLI's start reads the mount table once, before anything looks a name up in
those folders, the settings' read of their ``.env`` files included, and
refuses the start when such a mount sits there. It asks nothing of the
mount's program, so a program that never answers can't hold it while the
path stays as the gate looked at it.
"""

from __future__ import annotations

import errno
import io
import json
import os
import shlex
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths and the Linux mount table")

REPO = Path(__file__).resolve().parents[1]


def _fuse_line(mount_id: int, top: str, *, uid: int | str) -> str:
    """A mountinfo line for an sshfs FUSE mount at ``top`` that the account ``uid`` made, with mountinfo's escapes."""
    escaped = top.replace("\\", "\\134").replace(" ", "\\040").replace("\t", "\\011").replace("\n", "\\012")
    return f"{mount_id} 21 0:{mount_id} / {escaped} rw,nosuid,nodev shared:9 - fuse.sshfs them@host:/ rw,user_id={uid},group_id={uid}"


def _table(*lines: str) -> str:
    return "\n".join(["21 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw", *lines]) + "\n"


# The gate's refusals use the words of cowork's and cowork-server's start
# gates, with anton in place of Cowork, so the tests spell them out. The
# command a refusal gives names the top as one word for a POSIX shell.


def _refused_on_others_fuse(*, top: Path | str, folder: Path | str) -> str:
    return (
        f"anton won't start, because another account's FUSE mount at {top} sits at, above or inside {folder}, "
        f"which anton keeps private to you. Unmount it (sudo umount {shlex.quote(str(top))}), or ask an "
        "administrator to, then start anton again"
    )


_REFUSED_TABLE_UNREAD = (
    "anton won't start, because it could not read the mount table (/proc/self/mountinfo) to check that no other "
    "account's FUSE mount sits at, above or inside the folders anton keeps private to you. Start anton again"
)


def _refused_folder_unresolved(folder: Path | str) -> str:
    return (
        f"anton won't start, because it could not follow the path of {folder} to check that no other account's "
        "FUSE mount sits at, above or inside it. Start anton again"
    )


@pytest.fixture
def linux_table(monkeypatch):
    """Run the gate as on Linux, reading the mount table ``linux_table(text)`` sets; None makes it unreadable. Returns how many times the table was read."""
    from anton.utils import private_dir

    reads: list[str] = []
    state: dict[str, object] = {"text": _table()}
    monkeypatch.setattr(private_dir, "sys", SimpleNamespace(platform="linux"))

    def open_mount_table(path, **kwargs):
        assert path == "/proc/self/mountinfo"
        reads.append(path)
        text = state["text"]
        if isinstance(text, OSError):
            raise text
        # Read as a file of the kernel's is, with the newline handling the
        # code asks of `open`.
        return io.TextIOWrapper(io.BytesIO(str(text).encode("utf-8", "surrogateescape")), **kwargs)

    monkeypatch.setattr(private_dir, "open", open_mount_table, raising=False)

    def use(text: str | OSError) -> list[str]:
        state["text"] = text
        return reads

    return use


@pytest.fixture
def start_here(tmp_path, monkeypatch):
    """A home with ``~/.anton``, and a project with its ``.anton`` and a working folder inside that ``.anton``, all real; returns their real paths."""
    home = tmp_path / "home"
    (home / ".anton" / "memory").mkdir(parents=True)
    project = tmp_path / "project"
    (project / ".anton" / "sub").mkdir(parents=True)
    (project / ".anton" / "memory").mkdir()
    other = tmp_path / "other"
    (other / ".anton" / "memory").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    return SimpleNamespace(
        home=Path(os.path.realpath(home)),
        project=Path(os.path.realpath(project)),
        other=Path(os.path.realpath(other)),
    )


def _top_elsewhere(tmp_path: Path) -> str:
    """The real path of a folder outside every gated one, as another account's mount top.

    The kernel's table names only mounts on entries that are there, and the
    gate may list the folder that holds such a top beside a name on its
    way, so the top is made.
    """
    top = Path(os.path.realpath(tmp_path)) / "their-mount"
    top.mkdir(exist_ok=True)
    return str(top)


def _gate(args: list[str]) -> None:
    from anton.entry import start_folders
    from anton.utils.private_dir import refuse_others_fuse_mounts_at_start

    refuse_others_fuse_mounts_at_start(start_folders(args))


@pytest.mark.parametrize("where", ["at", "above", "inside"])
@pytest.mark.parametrize("folder", ["home", "project", "sits-in", "folder-option"])
def test_another_accounts_fuse_mount_at_above_or_inside_a_folder_the_start_uses_refuses_the_start(
    start_here, linux_table, monkeypatch, folder, where
):
    """Nothing checked the mount table before the start looked into ``~/.anton`` or a project's ``.anton``.

    The settings looked for each ``.env`` there as their module was
    imported, before any check ran, so a lookup reached another account's
    program. The gate now refuses the start first, naming the mount's top,
    for ``~/.anton``, the working folder's ``.anton``, a ``.anton`` the
    working folder sits in, and the ``.anton`` of ``--folder``'s project.
    """
    from anton.utils.private_dir import StartRefused

    args: list[str] = []
    if folder == "home":
        anton_dir, shown = start_here.home / ".anton", "~/.anton"
    elif folder == "project":
        anton_dir = start_here.project / ".anton"
        shown = str(anton_dir)
    elif folder == "sits-in":
        monkeypatch.chdir(start_here.project / ".anton" / "sub")
        anton_dir = start_here.project / ".anton"
        # The working folder's own .anton, inside this one, is checked first,
        # and a mount at or above this .anton is above that one too.
        shown = str(anton_dir if where == "inside" else anton_dir / "sub" / ".anton")
    else:
        args = ["--folder", str(start_here.other), "chat"]
        anton_dir = start_here.other / ".anton"
        shown = str(anton_dir)
    top = {"at": anton_dir, "above": anton_dir.parent, "inside": anton_dir / "memory"}[where]
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate(args)

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=shown)
    assert refused.value.filename == str(top)


@pytest.mark.parametrize("owner", ["the-user", "root", "an-administrator"])
@pytest.mark.parametrize("where", ["at", "above", "inside"])
def test_a_fuse_mount_of_the_users_roots_or_an_administrators_lets_the_start_go_on(
    start_here, linux_table, account_directory, owner, where
):
    """Only another account's FUSE mount refuses the start: the user's own, root's (every uid 0) and an administrator's don't."""
    administrator = os.getuid() + 7
    account_directory(members={}, administrator_uids={administrator})
    uid = {"the-user": os.getuid(), "root": 0, "an-administrator": administrator}[owner]
    anton_dir = start_here.home / ".anton"
    top = {"at": anton_dir, "above": anton_dir.parent, "inside": anton_dir / "memory"}[where]
    linux_table(_table(_fuse_line(40, str(top), uid=uid)))

    _gate(["--folder", str(start_here.other)])


@pytest.mark.parametrize("fs_type", ["fuse.sshfs", "fuseblk"])
def test_a_fuse_mount_whose_table_line_names_no_user_id_refuses_the_start(start_here, linux_table, fs_type):
    """The kernel writes a ``user_id`` for every FUSE mount, so a line that names none is one the table's reading lost.

    The gate took such a mount for no other account's and looked names up
    on it, while cowork's and cowork-server's gates refuse it. It now counts
    as another account's, so a gap in the reading never passes a mount.
    """
    from anton.utils.private_dir import StartRefused

    top = start_here.home / ".anton"
    linux_table(_table(f"40 21 0:40 / {top} rw,nosuid,nodev shared:9 - {fs_type} them@host:/ rw,group_id=0"))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


@pytest.mark.parametrize(
    "error",
    [PermissionError(errno.EACCES, "Permission denied"), FileNotFoundError(errno.ENOENT, "No such file or directory")],
    ids=["denied", "no-proc"],
)
def test_a_mount_table_the_gate_cant_read_refuses_the_start(start_here, linux_table, error):
    """A mount table that can't be read on Linux leaves the question open, so the start is refused (fail closed)."""
    from anton.utils.private_dir import StartRefused

    linux_table(error)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.errno == error.errno
    assert refused.value.strerror == _REFUSED_TABLE_UNREAD


@pytest.mark.parametrize("platform", ["darwin", "win32", "freebsd14"])
def test_off_linux_the_gate_does_nothing_and_reads_no_table(start_here, monkeypatch, platform):
    """The FUSE rule is Linux's: elsewhere the gate reads no table and refuses nothing."""
    from anton.utils import private_dir

    monkeypatch.setattr(private_dir, "sys", SimpleNamespace(platform=platform))

    def no_table(*args, **kwargs):
        raise AssertionError("the gate read a mount table off Linux")

    monkeypatch.setattr(private_dir, "open", no_table, raising=False)

    _gate(["--folder", str(start_here.other)])


def test_the_gate_reads_the_table_once_and_looks_nothing_up_without_another_accounts_fuse_mount(
    start_here, linux_table, monkeypatch
):
    """With no such mount in the table there is nothing to follow, so no name is looked up at all."""
    reads = linux_table(_table(_fuse_line(40, "/mnt/mine", uid=os.getuid()), _fuse_line(41, "/mnt/roots", uid=0)))

    def no_lookup(*args, **kwargs):
        raise AssertionError(f"the gate looked up {args[0]}")

    monkeypatch.setattr(os, "lstat", no_lookup)
    monkeypatch.setattr(os, "readlink", no_lookup)

    _gate(["--folder", str(start_here.other)])

    assert reads == ["/proc/self/mountinfo"]


@pytest.mark.parametrize("where", ["at", "above", "inside"])
def test_the_gate_looks_up_no_name_on_another_accounts_fuse_mount(start_here, linux_table, monkeypatch, where):
    """Each name on the way is looked up only once the table clears it and its folder, so no lookup reaches that account's program.

    A lookup at the mount's top, or below it, would ask the program for
    the entry, and a program that never answers would hold the start.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    top = {"at": anton_dir, "above": anton_dir.parent, "inside": anton_dir / "memory"}[where]
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    real_lstat, real_readlink = os.lstat, os.readlink
    looked_up: list[str] = []

    def guarded(real):
        def look(path, *args, **kwargs):
            looked_up.append(str(path))
            if str(path) == str(top) or str(path).startswith(f"{top}/"):
                raise AssertionError(f"the gate looked up {path} on another account's mount")
            return real(path, *args, **kwargs)

        return look

    monkeypatch.setattr(os, "lstat", guarded(real_lstat))
    monkeypatch.setattr(os, "readlink", guarded(real_readlink))

    with pytest.raises(StartRefused):
        _gate([])

    assert looked_up, "the gate followed the path to find the mount"
    assert not any(path.startswith(f"{anton_dir}/") for path in looked_up)


def test_a_link_on_the_way_to_another_accounts_fuse_mount_refuses_the_start(start_here, linux_table, tmp_path):
    """A ``~/.anton`` that is the user's link, as in a dotfiles setup, is followed, so a link that leads onto another account's mount refuses the start."""
    from anton.utils.private_dir import StartRefused

    mount = tmp_path / "theirs"
    (mount / "anton").mkdir(parents=True)
    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    anton_dir.symlink_to(mount / "anton")
    top = os.path.realpath(mount)
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


def test_a_home_reached_through_a_link_is_compared_by_its_real_path(start_here, linux_table, monkeypatch, tmp_path):
    """The table names a mount by its real path, so a home such as ``/home -> /export/home`` is followed before the comparison."""
    from anton.utils.private_dir import StartRefused

    linked = tmp_path / "linked-home"
    linked.symlink_to(start_here.home)
    monkeypatch.setenv("HOME", str(linked))
    top = start_here.home / ".anton"
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


def test_the_refusal_shows_a_top_another_account_named_in_one_line_and_quotes_it_in_its_command(
    start_here, linux_table, tmp_path
):
    """The top of a mount inside a gated folder is a name another account chose, and the refusal put it raw in the command it gives.

    An account that can write a project's ``.anton``, as umask 002 with a
    shared group leaves it, could name a folder there ``x$(touch pwned)``
    with a newline in it and mount its filesystem on it. The refusal then
    spanned two lines, and pasting the command it gave ran ``touch pwned``,
    and whatever followed the newline, in the user's shell. The refusal
    now shows each path in one line, each character that isn't printable
    as ``?``, such as a tab or the escape that starts a terminal's control
    sequence, and gives the top in the command as one shell word, as
    ``shlex.quote`` writes it, as cowork's and cowork-server's gates do.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.project / ".anton"
    top = f"{anton_dir}/x$(touch pwned)\n;y\t\x1b[2Jz\x07"
    shown = f"{anton_dir}/x$(touch pwned)?;y??[2Jz?"
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    message = refused.value.strerror
    assert message == _refused_on_others_fuse(top=shown, folder=anton_dir)
    assert message.isprintable()
    command = message.split("Unmount it (", 1)[1].split("), or ask", 1)[0]
    assert shlex.split(command) == ["sudo", "umount", shown]
    pasted = subprocess.run(
        ["sh", "-c", command.replace("sudo umount", "printf '%s\\n'", 1)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert pasted.stdout == f"{shown}\n"
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("refusal", ["on-the-mount", "unresolved"])
def test_the_refusal_shows_the_folder_in_one_line_too(tmp_path, linux_table, monkeypatch, refusal):
    """The folder a refusal names is the project ``--folder`` names, whose name may hold a newline or a terminal's escape, so it is shown in one line too."""
    from anton.utils.private_dir import StartRefused

    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    project = Path(os.path.realpath(tmp_path)) / "p\x1b[2J\nq"
    anton_dir = project / ".anton"
    shown_folder = f"{os.path.realpath(tmp_path)}/p?[2J?q/.anton"
    if refusal == "on-the-mount":
        # The folders a real mount's top sits in are there.
        (anton_dir / "memory").mkdir(parents=True)
        top = str(anton_dir / "memory")
        linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    else:
        linux_table(_table(_fuse_line(40, _top_elsewhere(tmp_path), uid=os.getuid() + 1)))
        real_lstat = os.lstat

        def lstat_failing(path, *args, **kwargs):
            if str(path) == str(project):
                raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", lstat_failing)

    with pytest.raises(StartRefused) as refused:
        _gate(["--folder", str(project)])

    message = refused.value.strerror
    if refusal == "on-the-mount":
        assert message == _refused_on_others_fuse(top=f"{shown_folder}/memory", folder=shown_folder)
    else:
        assert message == _refused_folder_unresolved(shown_folder)
    assert message.isprintable()


@pytest.mark.parametrize(
    "character",
    ["\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"],
    ids=["CR", "VT", "FF", "FS", "GS", "RS", "NEL", "LS", "PS"],
)
def test_a_mount_whose_top_holds_a_character_that_ends_a_line_for_python_still_refuses_the_start(
    start_here, linux_table, character
):
    """The kernel escapes only a space, a tab, a newline and a backslash in mountinfo's paths, so another account's mount top can hold a carriage return.

    The table was split with `str.splitlines`, which also ends a line at a
    carriage return, a form feed, a vertical tab, the file, group and
    record separators, and Unicode's next-line, line and paragraph
    separators. An account that could write a project's ``.anton`` could
    name a folder there with one of them and mount its filesystem on it,
    and the line for that mount lost its filesystem type, so the gate, and
    every check that reads the table after it, missed the mount, and the
    start's walk of the ``.anton`` then looked it up. The table is now
    split at newlines alone. It was also read in text mode, which reads a
    carriage return as a newline, so it is now read with each one kept;
    the fixture reads the table with the newline handling the code asks of
    ``open``.
    """
    from anton.utils.private_dir import StartRefused, _others_fuse_mounts, _parse_mount_table

    anton_dir = start_here.project / ".anton"
    top = f"{anton_dir}/x{character}y"
    table = _table(_fuse_line(40, top, uid=os.getuid() + 1))
    linux_table(table)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == top
    assert refused.value.strerror == _refused_on_others_fuse(top=f"{anton_dir}/x?y", folder=anton_dir)
    assert [mount.mount_point for mount in _parse_mount_table(table) if mount.fs_type == "fuse.sshfs"] == [top]
    assert _others_fuse_mounts() == frozenset({os.makedev(0, 40)})


def test_a_mount_top_with_a_space_is_read_from_its_escape(tmp_path, linux_table, monkeypatch):
    """mountinfo writes a space in a path as ``\\040``, which the gate reads back before it compares."""
    from anton.utils.private_dir import StartRefused

    home = tmp_path / "my home"
    (home / ".anton").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    top = Path(os.path.realpath(home)) / ".anton"
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == str(top)


def test_a_folder_that_isnt_there_is_still_compared_by_its_path(tmp_path, linux_table, monkeypatch):
    """A ``~/.anton`` not made yet is compared as its path reads, so a mount above it still refuses the start."""
    from anton.utils.private_dir import StartRefused

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    top = os.path.realpath(home)
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


@pytest.mark.parametrize("error", [errno.EIO, errno.ESTALE, errno.ELOOP], ids=["EIO", "ESTALE", "ELOOP"])
def test_a_name_on_the_way_the_gate_cant_look_up_refuses_the_start(
    start_here, linux_table, monkeypatch, tmp_path, error
):
    """A lookup that fails with an error the next lookup may not meet leaves the question open, so the start is refused.

    Such errors are EIO, ESTALE on a network share, and ELOOP, which a
    lookup that follows one link at a time, as `os.path.realpath` does,
    passes.
    """
    from anton.utils.private_dir import StartRefused

    linux_table(_table(_fuse_line(40, _top_elsewhere(tmp_path), uid=os.getuid() + 1)))
    real_lstat = os.lstat
    failing = str(start_here.home)

    def lstat_failing(path, *args, **kwargs):
        if str(path) == failing:
            raise OSError(error, os.strerror(error), str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat_failing)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.errno == error
    assert refused.value.filename == failing
    assert refused.value.strerror == _refused_folder_unresolved("~/.anton")


@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root searches every folder")
@pytest.mark.parametrize("top_at", ["elsewhere", "inside-the-rest"])
def test_a_folder_on_the_way_the_user_may_not_search_ends_the_gates_walk(tmp_path, linux_table, monkeypatch, top_at):
    """A folder on the way that the user may not search ends the walk, as it ends the kernel's own lookup, and the rest of the path is judged by its names.

    The gate refused the start on EACCES and said to try again, which never
    helps for such a folder, while cowork's and cowork-server's gates let
    the path pass. No lookup of the user's can pass that point, so the
    start now goes on, and a mount's top among the rest of the path's
    names, or inside the folder they name, still refuses it.
    """
    from anton.utils.private_dir import StartRefused

    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    locked = tmp_path / "locked"
    (locked / "proj").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    project = Path(os.path.realpath(locked)) / "proj"
    top = _top_elsewhere(tmp_path) if top_at == "elsewhere" else str(project / ".anton" / "memory")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    locked.chmod(0)
    try:
        if top_at == "elsewhere":
            _gate(["--folder", str(project)])
        else:
            with pytest.raises(StartRefused) as refused:
                _gate(["--folder", str(project)])
            assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=project / ".anton")
    finally:
        locked.chmod(0o700)


@pytest.mark.parametrize(
    "error",
    [errno.EACCES, errno.EPERM, errno.ENOTCONN],
    ids=["EACCES", "EPERM", "ENOTCONN"],
)
@pytest.mark.parametrize("top_at", ["elsewhere", "inside-the-rest"])
def test_a_name_on_the_way_no_lookup_of_the_users_can_pass_ends_the_gates_walk(
    start_here, linux_table, monkeypatch, tmp_path, error, top_at
):
    """An error that every lookup of the user's meets at that name ends the walk there, and the rest of the path is judged by its names.

    The gate refused the start on ENOTCONN, a FUSE mount whose program is
    gone, while cowork's gate ends its walk there. No lookup of the user's
    can pass that point either, so the start now goes on, as it does for
    EACCES and EPERM, a folder on the way the user may not search, and a
    mount's top among the rest of the path's names, or inside the folder
    they name, still refuses it.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    top = _top_elsewhere(tmp_path) if top_at == "elsewhere" else str(anton_dir / "memory")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    real_lstat = os.lstat
    ended = str(start_here.home)

    def lstat_ended(path, *args, **kwargs):
        if str(path) == ended:
            raise OSError(error, os.strerror(error), str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat_ended)

    if top_at == "elsewhere":
        _gate([])
    else:
        with pytest.raises(StartRefused) as refused:
            _gate([])
        assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


def _link_on_past_a_walks_end(base: Path, end: str) -> str:
    """The text of a link of another account's in ``base/shared`` whose way ends at ``end`` for the kernel and then climbs back past it with ``..`` to ``shared/evil``, its link onto its mount at ``base/theirs``.

    ``end`` is the error that ends the kernel's lookup there: ENOENT for a
    name that isn't there, ENOTDIR for a name below a file, and EACCES for
    a name in a folder the user may not search, which the caller locks.
    """
    shared = base / "shared"
    shared.mkdir(exist_ok=True)
    (base / "theirs").mkdir(exist_ok=True)
    (shared / "evil").symlink_to(base / "theirs")
    if end == "ENOENT":
        return f"{shared}/nope/../evil"
    if end == "ENOTDIR":
        (shared / "file").write_text("")
        return f"{shared}/file/x/../../evil"
    (base / "locked" / "x").mkdir(parents=True)
    return f"{base}/locked/x/../../shared/evil"


@pytest.mark.parametrize("end", ["ENOENT", "ENOTDIR", "EACCES"])
@pytest.mark.parametrize("folder", ["home", "folder-option"])
def test_a_dotdot_past_a_name_that_ends_the_gates_walk_refuses_the_start(
    tmp_path, linux_table, monkeypatch, end, folder
):
    """A ``..`` among the names left at a walk's end passed the gate, and the start's ``os.path.realpath`` then reached another account's FUSE mount past it.

    The kernel's lookup of ``shared/nope/../evil`` ends at ``nope`` with
    ENOENT, so the gate ended its walk there and compared the rest of the
    path as it read, which drops ``nope/..``. `os.path.realpath`, which the
    start runs after the gate on a ``~/.anton`` that is a link and on the
    folder ``--folder`` names, takes a name it can't look up for no link
    and walks on: it drops ``nope`` at the ``..`` and follows ``evil``, a
    link another account put in a folder every account can write, onto its
    mount, and a program there that never answered held the start. The
    kernel resolves no such path, so the gate now refuses it as one it
    can't follow, whatever ended the walk: a missing name, a name below a
    file, or a name in a folder the user may not search.
    """
    from anton.utils.private_dir import StartRefused

    if end == "EACCES" and os.geteuid() == 0:
        pytest.skip("root searches every folder")
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(base)
    (base / "shared").mkdir()
    (base / "shared" / "l1").symlink_to(_link_on_past_a_walks_end(base, end))
    if folder == "home":
        (home / ".anton").symlink_to(base / "shared" / "l1")
        args, shown = [], "~/.anton"
    else:
        (home / ".anton").mkdir()
        args, shown = ["--folder", str(base / "shared" / "l1")], str(base / "shared" / "l1" / ".anton")
    linux_table(_table(_fuse_line(40, str(base / "theirs"), uid=os.getuid() + 1)))
    if end == "EACCES":
        (base / "locked").chmod(0)
    try:
        with pytest.raises(StartRefused) as refused:
            _gate(args)
    finally:
        if end == "EACCES":
            (base / "locked").chmod(0o700)

    assert refused.value.errno == getattr(errno, end)
    assert refused.value.strerror == _refused_folder_unresolved(shown)


def test_a_dotdot_the_walk_meets_before_its_end_follows_the_kernels_lookup(tmp_path, linux_table, monkeypatch):
    """Only a ``..`` left past a walk's end refuses the start: one met on the way is one folder up, as the kernel reads it, and a missing name after it still ends the walk."""
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / "sub").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(base)
    (base / "theirs").mkdir()
    (home / ".anton").symlink_to(home / "sub" / ".." / "not-yet")
    linux_table(_table(_fuse_line(40, str(base / "theirs"), uid=os.getuid() + 1)))

    _gate([])


def test_a_dotdot_in_the_folder_options_own_path_before_its_walks_end_follows_the_kernels_lookup(
    tmp_path, linux_table, monkeypatch
):
    """The gate keeps the path ``--folder`` names as it reads, ``..`` included, and a ``..`` there that the walk meets before its end is one folder up, as the kernel reads it.

    So ``anton --folder ~/work/../newproj``, whose project isn't made yet,
    starts beside another account's mount elsewhere: the kernel resolves
    that path, and nothing walks past a name it can't look up.
    """
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / ".anton").mkdir(parents=True)
    (base / "work").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(base)
    (base / "theirs").mkdir()
    linux_table(_table(_fuse_line(40, str(base / "theirs"), uid=os.getuid() + 1)))

    _gate(["--folder", f"{base}/work/../newproj"])


def test_a_relative_link_on_the_way_is_followed_from_its_own_folder(start_here, linux_table, tmp_path):
    """A link's relative text is read from the folder that holds the link, each ``..`` in it one folder up, as the kernel reads it.

    So a dotfiles ``~/.anton -> ../theirs/anton`` that leads onto another
    account's mount refuses the start.
    """
    from anton.utils.private_dir import StartRefused

    mount = tmp_path / "theirs"
    (mount / "anton").mkdir(parents=True)
    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    anton_dir.symlink_to(Path("..") / "theirs" / "anton")
    top = os.path.realpath(mount)
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


@pytest.mark.parametrize("top_at", ["elsewhere", "inside-the-loop"])
def test_a_link_loop_on_the_way_refuses_the_start_after_as_many_links_as_linuxs_kernel_follows(
    start_here, linux_table, monkeypatch, tmp_path, top_at
):
    """A link loop on the way, such as ``~/.anton`` linked to itself, refuses the start after 40 links, where the kernel's own lookup gives ELOOP.

    The gate follows the path a link at a time, as `os.path.realpath` does,
    which the start runs on a ``~/.anton`` that is a link, so it must stop
    at a bound of its own: without one it would follow a loop forever. Past
    that bound it can't tell where the path leads, so the start is refused,
    whether or not a mount's top sits inside the path the loop stands at.
    """
    from anton.utils.private_dir import StartRefused

    # The home's real path, so the count holds no link above it, such as macOS's /var.
    monkeypatch.setenv("HOME", str(start_here.home))
    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    anton_dir.symlink_to(".anton")
    top = _top_elsewhere(tmp_path) if top_at == "elsewhere" else str(anton_dir / "memory")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    real_lstat = os.lstat
    lookups: list[str] = []

    def counted(path, *args, **kwargs):
        lookups.append(str(path))
        if len(lookups) > 1000:
            raise AssertionError("the gate followed the loop without end")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", counted)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.errno == errno.ELOOP
    assert refused.value.strerror == _refused_folder_unresolved("~/.anton")
    assert lookups.count(str(anton_dir)) == 41


@pytest.mark.parametrize(("links", "refused"), [(40, "on-the-mount"), (41, "unresolved")], ids=["40-links", "41-links"])
def test_the_gate_refuses_a_chain_of_links_onto_another_accounts_mount_however_long(
    start_here, linux_table, monkeypatch, tmp_path, links, refused
):
    """A chain of 41 links from ``~/.anton`` to another account's mount passed the gate, and the start then waited on that account's program.

    Linux follows at most 40 links in one path (``MAXSYMLINKS``), so the
    gate ended its walk at the 41st, as the kernel's lookup ends with ELOOP
    there. But the start resolves a ``~/.anton`` that is a link with
    `os.path.realpath` (`anton.utils.private_dir._pin_private_dir`), which
    follows one link at a time with no such limit, so it followed the 41st
    link onto the mount, and a program that never answered held the start.
    The gate follows 40 links, as the kernel does: a chain of 40 refuses the
    start, naming the mount's top, and a chain of 41 refuses it too, as a
    path the gate can't follow far enough to tell.
    """
    from anton.utils.private_dir import StartRefused

    # Real paths, so the count holds no link above them, such as macOS's /var.
    monkeypatch.setenv("HOME", str(start_here.home))
    base = Path(os.path.realpath(tmp_path))
    mount = base / "theirs"
    (mount / "anton").mkdir(parents=True)
    chain = base / "chain"
    chain.mkdir()
    for index in range(1, links - 1):
        (chain / f"l{index}").symlink_to(f"l{index + 1}")
    (chain / f"l{links - 1}").symlink_to(mount / "anton")
    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    anton_dir.symlink_to(chain / "l1")
    top = os.path.realpath(mount)
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refusal:
        _gate([])

    if refused == "on-the-mount":
        assert refusal.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")
    else:
        assert refusal.value.errno == errno.ELOOP
        assert refusal.value.strerror == _refused_folder_unresolved("~/.anton")


@pytest.mark.parametrize("variant", [".Anton", ".ANTON"])
def test_another_accounts_fuse_mount_at_a_case_variant_of_a_folders_name_refuses_the_start(
    start_here, linux_table, monkeypatch, variant
):
    """A mount at a name that differs from a gated folder's only in case passed the gate's comparison of names.

    On a filesystem that ignores case, as APFS does by default and vfat,
    exFAT or a casefolded ext4 folder do, a lookup of ``~/.anton`` finds
    ``~/.Anton``, so another account that can write the folder it sits in
    could mount its filesystem on ``.Anton``, and the gate's own lookup,
    and the start's after it, reached its program. The gate now lists the
    folder and takes the entry that is there, and looks nothing up on the
    mount.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    (start_here.home / variant).mkdir()
    top = str(start_here.home / variant)
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    real_lstat, real_readlink = os.lstat, os.readlink

    def guarded(real):
        def look(path, *args, **kwargs):
            folded = str(path).casefold()
            if folded == top.casefold() or folded.startswith(f"{top.casefold()}/"):
                raise AssertionError(f"the gate looked up {path} on another account's mount")
            return real(path, *args, **kwargs)

        return look

    monkeypatch.setattr(os, "lstat", guarded(real_lstat))
    monkeypatch.setattr(os, "readlink", guarded(real_readlink))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


def test_a_case_variant_in_another_form_of_unicode_refuses_the_start_too(tmp_path, linux_table, monkeypatch):
    """APFS also takes a name in Unicode's composed and decomposed forms as one, so the gate compares names in one form."""
    from anton.utils.private_dir import StartRefused

    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    shared = Path(os.path.realpath(tmp_path)) / "shared"
    shared.mkdir()
    composed, decomposed = "Caf\u00e9", "cafe\u0301"
    (shared / decomposed).mkdir()
    top = str(shared / decomposed / ".anton")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate(["--folder", str(shared / composed)])

    assert refused.value.filename == top


def test_a_folder_that_holds_the_name_itself_keeps_it_apart_from_a_case_variant(start_here, linux_table, monkeypatch):
    """A folder that holds both ``.anton`` and ``.Anton`` keeps case, so another account's mount on its own ``.Anton`` lets the user's ``.anton`` start."""
    top = str(start_here.home / ".Anton")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    real_listdir = os.listdir
    home = str(start_here.home)

    def listed(path="."):
        names = real_listdir(path)
        return sorted({*names, ".Anton"}) if str(path) == home else names

    monkeypatch.setattr(os, "listdir", listed)

    _gate([])


@pytest.mark.parametrize("on_disk", [".anton", ".Anton"])
def test_a_folder_that_lists_one_spelling_for_a_case_variant_another_account_mounted_on_refuses_the_start(
    start_here, linux_table, monkeypatch, on_disk
):
    """A folder that ignores case lists one spelling for one entry, while the mount table may name a mount on it by another.

    On vfat, a CIFS share or a casefolded ext4 folder, the listing gives
    the name the entry was made with, such as ``.anton``, and the mount
    table the spelling of the lookup that found it when another account
    mounted its filesystem there, such as ``.ANTON``. The gate kept the
    gated name whenever the listing held it, or held no variant, so it
    looked up ``~/.anton``, which such a folder takes to that mount, and the
    account's program could hold the start. Only a listing that holds both
    spellings keeps them apart now; any other refuses the start.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    if on_disk != ".anton":
        (anton_dir / "memory").rmdir()
        anton_dir.rmdir()
        (start_here.home / on_disk).mkdir()
    top = str(start_here.home / ".ANTON")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    real_lstat, real_readlink = os.lstat, os.readlink

    def guarded(real):
        def look(path, *args, **kwargs):
            folded = str(path).casefold()
            if folded == top.casefold() or folded.startswith(f"{top.casefold()}/"):
                raise AssertionError(
                    f"the gate looked up {path}, which this folder's lookups take to the mount at {top}"
                )
            return real(path, *args, **kwargs)

        return look

    monkeypatch.setattr(os, "lstat", guarded(real_lstat))
    monkeypatch.setattr(os, "readlink", guarded(real_readlink))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


def test_of_two_case_variants_the_one_that_is_another_accounts_mount_top_refuses_the_start_first(
    start_here, linux_table, monkeypatch
):
    """Where the table names two case variants of a gated name, one a mount's top and one a folder above another, the gate takes the top.

    On a filesystem that ignores case both spellings name one entry, the
    mount at ``.Anton``, so a lookup of ``.ANTON``, the other spelling,
    would reach that account's program as surely as one of ``.anton``.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    (start_here.home / ".Anton").mkdir()
    top = str(start_here.home / ".Anton")
    below = str(start_here.home / ".ANTON" / "sub")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1), _fuse_line(41, below, uid=os.getuid() + 1)))
    real_lstat, real_readlink = os.lstat, os.readlink

    def guarded(real):
        def look(path, *args, **kwargs):
            if str(path).casefold().startswith(top.casefold()):
                raise AssertionError(
                    f"the gate looked up {path}, which this folder's lookups take to the mount at {top}"
                )
            return real(path, *args, **kwargs)

        return look

    monkeypatch.setattr(os, "lstat", guarded(real_lstat))
    monkeypatch.setattr(os, "readlink", guarded(real_readlink))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == top


@pytest.mark.parametrize("where", ["at", "inside"])
@pytest.mark.parametrize(
    "spelling", [".anton.", ".anton ", "ANTON~1"], ids=["trailing-dot", "trailing-space", "short-name"]
)
def test_another_accounts_fuse_mount_at_a_spelling_the_folder_doesnt_list_refuses_the_start(
    start_here, linux_table, monkeypatch, spelling, where
):
    """vfat finds an entry by its name with the dots at its end dropped, and by its 8.3 short name, and lists it by neither.

    A share a Windows server serves also drops the spaces there. So such a
    folder lists ``.anton`` alone, while the mount table names another
    account's mount on that entry by the spelling its mount's lookup used,
    such as ``.anton.`` or ``ANTON~1``. The gate kept ``.anton`` there,
    since neither is a case variant of it, and its own lookup of
    ``~/.anton`` reached that account's program, as a real vfat run
    showed. A name that such a mount sits at or below and that the folder
    doesn't list may be another spelling of any entry there, so the start
    is now refused, naming that top, before any lookup.
    """
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    top = str(start_here.home / spelling) + ("/memory" if where == "inside" else "")
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    real_lstat, real_readlink = os.lstat, os.readlink

    def guarded(real):
        def look(path, *args, **kwargs):
            if str(path) == str(anton_dir) or str(path).startswith(f"{anton_dir}/"):
                raise AssertionError(
                    f"the gate looked up {path}, which such a folder's lookups take to the mount at {top}"
                )
            return real(path, *args, **kwargs)

        return look

    monkeypatch.setattr(os, "lstat", guarded(real_lstat))
    monkeypatch.setattr(os, "readlink", guarded(real_readlink))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


@pytest.mark.parametrize(
    ("anton_dir", "filesystem"),
    [("made", "ext4"), ("not-yet", "ext4"), ("made", "vfat")],
    ids=["made-on-ext4", "not-yet-on-ext4", "made-on-vfat"],
)
def test_another_accounts_fuse_mount_on_another_entry_the_folder_lists_lets_the_start_go_on(
    start_here, linux_table, anton_dir, filesystem
):
    """A name the folder lists, and that is no case variant of the name on the way, is another entry.

    So another account's mount on its own folder beside ``~/.anton``, such
    as ``~/shared``, lets the start go on where the folder lists
    ``.anton``, on any filesystem. Where ``~/.anton`` isn't made yet, that
    holds on a filesystem that finds an entry by no name but the one its
    folder lists and its case variants, such as ext4.
    """
    (start_here.home / "shared").mkdir()
    if anton_dir == "not-yet":
        (start_here.home / ".anton" / "memory").rmdir()
        (start_here.home / ".anton").rmdir()
    linux_table(
        _table(
            f"50 21 8:2 / {start_here.home} rw - {filesystem} /dev/sdb1 rw",
            _fuse_line(40, str(start_here.home / "shared"), uid=os.getuid() + 1),
        )
    )

    _gate([])


def _link_to_a_spelling_on_a_mounted_folder(
    tmp_path: Path, monkeypatch, linux_table, *, spelling: str, filesystems: tuple[str, ...]
) -> SimpleNamespace:
    """``~/.anton`` linked to ``shared/l1``, a link of another account's in a folder every account can write, whose text names ``vf/<spelling>``, while that account's FUSE mount sits on ``vf/theirmount``, the one entry ``vf`` lists.

    ``vf`` is the top of a mount of each of ``filesystems`` in the stand-in
    table, so the gate takes it for a folder on that filesystem. A guard
    fails the case on any lookup at or below ``vf/<spelling>``, which
    vfat takes to the mounted entry.
    """
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(base)
    (base / "shared").mkdir()
    (base / "vf" / "theirmount").mkdir(parents=True)
    top = str(base / "vf" / "theirmount")
    alias = str(base / "vf" / spelling)
    (base / "shared" / "l1").symlink_to(alias)
    (home / ".anton").symlink_to(base / "shared" / "l1")
    # A FUSE mount at vf is the user's own.
    options = f"rw,user_id={os.getuid()},group_id={os.getgid()}"
    linux_table(
        _table(
            *(
                f"{50 + index} 21 0:{50 + index} / {base / 'vf'} rw - {fs} src {options if fs.startswith('fuse') else 'rw'}"
                for index, fs in enumerate(filesystems)
            ),
            _fuse_line(40, top, uid=os.getuid() + 1),
        )
    )
    real_lstat, real_readlink = os.lstat, os.readlink

    def guarded(real):
        def look(path, *args, **kwargs):
            if str(path) == alias or str(path).startswith(alias + "/"):
                raise AssertionError(
                    f"the gate looked up {path}, which such a folder's lookups take to the mount at {top}"
                )
            return real(path, *args, **kwargs)

        return look

    monkeypatch.setattr(os, "lstat", guarded(real_lstat))
    monkeypatch.setattr(os, "readlink", guarded(real_readlink))
    return SimpleNamespace(base=base, top=top)


@pytest.mark.parametrize(
    "spelling",
    ["theirmount.", "theirmount..", "THEIRM~1", "THEIRMOU"],
    ids=["trailing-dot", "trailing-dots", "short-name", "short-name-without-a-tilde"],
)
@pytest.mark.parametrize("folder", ["home", "folder-option"])
def test_a_link_to_a_name_a_vfat_folder_doesnt_list_refuses_the_start_beside_another_accounts_mount_on_a_listed_entry(
    tmp_path, linux_table, monkeypatch, spelling, folder
):
    """vfat finds an entry by names it doesn't list, so the gate's own lookup of such a name reached another account's mount on the entry it lists.

    Another account that can write a folder on the way, such as
    ``/srv/shared``, mounted its filesystem on ``vf/theirmount`` and linked
    its ``l1`` to ``vf/theirmount.``, ``vf/THEIRM~1``, or ``vf/THEIRMOU``,
    the short name vfat gives ``theirmount`` when mounted with
    ``nonumtail``. vfat drops the dots at a name's end and finds an entry
    by its short name, so each is ``theirmount``. The gate kept such a name,
    since the folder lists ``theirmount`` as another entry and the name is
    no case variant of it, and its lookup of it waited on that account's
    program, as a real vfat run showed. On a filesystem that may find an
    entry by a name its folder doesn't list, such a name now counts as at
    each entry it lists that another account's mount sits at or below, so
    the start is refused, naming the top, before any lookup.
    """
    from anton.utils.private_dir import StartRefused

    way = _link_to_a_spelling_on_a_mounted_folder(
        tmp_path, monkeypatch, linux_table, spelling=spelling, filesystems=("vfat",)
    )
    if folder == "home":
        args, shown = [], "~/.anton"
    else:
        (way.base / "home" / ".anton").unlink()
        (way.base / "home" / ".anton").mkdir()
        args, shown = ["--folder", str(way.base / "shared" / "l1")], str(way.base / "shared" / "l1" / ".anton")

    with pytest.raises(StartRefused) as refused:
        _gate(args)

    assert refused.value.strerror == _refused_on_others_fuse(top=way.top, folder=shown)


@pytest.mark.parametrize(
    "filesystems",
    [
        ("exfat",),
        ("ntfs3",),
        ("cifs",),
        ("nfs4",),
        ("9p",),
        ("fuse.sshfs",),
        ("zfs",),
        ("tmpfs", "vfat"),
        ("vfat", "tmpfs"),
    ],
    ids=["exfat", "ntfs3", "cifs", "nfs4", "9p", "the-users-own-fuse", "zfs", "vfat-on-tmpfs", "tmpfs-on-vfat"],
)
def test_a_name_its_folder_doesnt_list_counts_as_at_a_listed_entry_on_any_filesystem_that_may_find_it_so(
    tmp_path, linux_table, monkeypatch, filesystems
):
    """Only a filesystem that finds an entry by no name but its listed one and that name's case variants keeps an unlisted name apart from the entries its folder lists.

    exFAT and a Windows share drop the dots at a name's end, NTFS and a
    Windows share find an entry by its 8.3 short name, and a network, 9p
    or FUSE filesystem takes whatever names its other end takes. A ZFS
    dataset may take a name in Unicode's compatibility forms. Where the
    table lists two mounts at the folder's mount point, the gate can't tell
    which is on top without a lookup there, so either one counts.
    """
    from anton.utils.private_dir import StartRefused

    way = _link_to_a_spelling_on_a_mounted_folder(
        tmp_path, monkeypatch, linux_table, spelling="theirmount.", filesystems=filesystems
    )

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=way.top, folder="~/.anton")


@pytest.mark.parametrize("filesystem", ["ext4", "xfs", "btrfs", "tmpfs", "overlay"])
def test_a_name_its_folder_doesnt_list_is_no_listed_entry_on_a_filesystem_that_finds_entries_by_those_alone(
    tmp_path, linux_table, monkeypatch, filesystem
):
    """Linux's own local filesystems, and overlayfs, find an entry by its listed name and, in a casefolded folder, its case variants alone, so a link to ``theirmount.`` there leads nowhere and the start goes on."""
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(base)
    (base / "shared").mkdir()
    (base / "vf" / "theirmount").mkdir(parents=True)
    (base / "shared" / "l1").symlink_to(base / "vf" / "theirmount.")
    (home / ".anton").symlink_to(base / "shared" / "l1")
    linux_table(
        _table(
            f"50 21 8:2 / {base / 'vf'} rw - {filesystem} /dev/sdb1 rw",
            _fuse_line(40, str(base / "vf" / "theirmount"), uid=os.getuid() + 1),
        )
    )

    _gate([])


def test_a_folder_the_table_puts_on_no_mount_counts_as_on_a_filesystem_that_may_find_an_entry_by_another_name():
    """A table whose reading lost the line of the mount a folder sits on, such as ``/``'s, tells nothing about that filesystem, so the gate takes the folder as on one that may find an entry by a name its folder doesn't list."""
    from anton.utils.private_dir import _finds_entries_by_listed_names, _parse_mount_table

    mounts = _parse_mount_table("50 21 8:2 / /srv/data rw - ext4 /dev/sdb1 rw\n")

    assert _finds_entries_by_listed_names("/srv/data/vf", mounts)
    assert not _finds_entries_by_listed_names("/srv/other", mounts)


def test_a_dot_anton_not_made_yet_beside_another_accounts_mount_in_a_vfat_folder_refuses_the_start(
    start_here, linux_table
):
    """On a filesystem that may find an entry by a name its folder doesn't list, a ``.anton`` the folder doesn't list may be another spelling of any entry there.

    So where another account's mount sits on such an entry, such as
    ``~/shared`` on a vfat home, the start is refused, naming that mount,
    until ``~/.anton`` is made: the gate can't tell, without a lookup that
    may reach that mount, whether the name finds it.
    """
    from anton.utils.private_dir import StartRefused

    (start_here.home / "shared").mkdir()
    (start_here.home / ".anton" / "memory").rmdir()
    (start_here.home / ".anton").rmdir()
    top = str(start_here.home / "shared")
    linux_table(
        _table(f"50 21 8:2 / {start_here.home} rw - vfat /dev/sdb1 rw", _fuse_line(40, top, uid=os.getuid() + 1))
    )

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder="~/.anton")


@pytest.mark.parametrize("other", [".Anton", "theirs"], ids=["case-variant", "another-name"])
def test_a_folder_the_gate_cant_list_beside_another_accounts_mount_on_the_way_refuses_the_start(
    start_here, linux_table, monkeypatch, other
):
    """Where another account's mount sits at another name in a folder on the way and the folder can't be listed, the gate can't tell which entry a lookup finds, so the start is refused.

    That other name may be a case variant of the name on the way, or a
    name the folder would list as another entry or not at all, such as an
    8.3 short name on vfat.
    """
    from anton.utils.private_dir import StartRefused

    top = str(start_here.home / other)
    linux_table(_table(_fuse_line(40, top, uid=os.getuid() + 1)))
    home = str(start_here.home)

    def unlisted(path="."):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))

    monkeypatch.setattr(os, "listdir", unlisted)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.errno == errno.EACCES
    assert refused.value.filename == home
    assert refused.value.strerror == _refused_folder_unresolved("~/.anton")


@pytest.mark.parametrize(
    ("args", "folder"),
    [
        ([], None),
        (["--folder", "/srv/p"], "/srv/p"),
        (["--folder=/srv/p", "chat"], "/srv/p"),
        (["-f", "/srv/p"], "/srv/p"),
        (["-f/srv/p"], "/srv/p"),
        (["-rf", "/srv/p"], "/srv/p"),
        (["--no-update", "-r", "--folder", "a", "--folder", "b"], "b"),
        (["connect", "--folder", "/srv/p"], None),
        (["--", "--folder", "/srv/p"], None),
        (["--folder"], None),
    ],
)
def test_the_gate_reads_the_folder_option_as_click_does(args, folder):
    """The gate runs before the CLI parses its options, so it reads ``--folder`` itself, as click reads the options before a subcommand."""
    from anton.entry import folder_option

    assert folder_option(args) == folder


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux's mount table")
def test_on_linux_the_gate_reads_the_real_mount_table(tmp_path, monkeypatch):
    """The gate reads this machine's own table, which holds no other account's FUSE mount here, and lets the start go on."""
    from anton.utils.private_dir import refuse_others_fuse_mounts_at_start

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from anton.entry import start_folders

    refuse_others_fuse_mounts_at_start(start_folders([]))


@pytest.mark.parametrize("where", ["at-the-project", "inside-named-with-a-carriage-return"])
def test_on_linux_another_accounts_real_fuse_mount_refuses_the_start_before_any_lookup_reaches_it(
    tmp_path, fuse_mount_of_another_account, where
):
    """The other cases show the gate a stand-in table; this one mounts a real FUSE filesystem as another account's, and starts the ``anton`` command.

    It covers what a stand-in can't: the table as the kernel writes it,
    read the way the gate reads it (`anton.utils.private_dir._mount_table_text`),
    and a program that never answers. Until a fix read the table with each
    carriage return kept, a stand-in read as a string kept the carriage
    return the real read in text mode ended the line at, so every stand-in
    case passed while a real mount at ``x\\ry`` inside a project's
    ``.anton`` stalled the start's walk. Here the mount answers nothing,
    so a lookup that reached it would hold the start until the case's
    timeout. With the mount at the project's ``.anton``, the settings' look
    for its ``.env`` would wait there, and with one at ``x\\ry`` inside
    it, the start's walk of that ``.anton`` would. The start refuses at
    once, naming the mount's top.
    """
    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    project = Path(os.path.realpath(tmp_path)) / "project"
    (project / ".anton").mkdir(parents=True)
    top = project / ".anton" if where == "at-the-project" else project / ".anton" / "x\ry"
    top.mkdir(exist_ok=True)
    fuse_mount_of_another_account(top)
    module, _, function = _console_entry().partition(":")
    start = f"import sys; sys.path.insert(0, {str(REPO)!r}); from {module} import {function}; {function}()"
    # The terms are taken and analytics are off, so a start the gate let go
    # on would run with no prompt and send nothing.
    env = {**os.environ, "HOME": str(home), "ANTON_TERMS_CONSENT": "true", "ANTON_ANALYTICS_ENABLED": "false"}

    done = subprocess.run(
        [sys.executable, "-E", "-s", "-P", "-c", start, "--no-update", "version"],
        cwd=project,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.returncode == 1, done.stdout + done.stderr
    shown_top = str(top).replace("\r", "?")
    assert done.stderr.splitlines()[-1] == f"{_refused_on_others_fuse(top=shown_top, folder=project / '.anton')}."


# The child the next tests start. Before it imports anything of anton's, it
# wraps each function of ``os`` its ``PATHS`` names, which are all of ``os``'s
# functions that look a path up except ``os.chroot`` and those that start a
# program (``os.exec*``, ``os.spawn*`` and ``os.posix_spawn*``), and ``open``,
# which ``io.open`` and pathlib use too. A call whose lookup would reach a
# folder ``setup["folders"]`` names, or the mount's top or anything below it,
# ends the process with exit code 3. The path a call reaches is the path the
# kernel resolves: past every link on the way and, for a call that follows a
# link at its last name, such as ``os.stat`` or ``open``, past that link too;
# a call relative to a folder descriptor (``dir_fd``) is resolved from that
# folder. ``setup["theirs"]`` names entries whose ``os.lstat``, ``os.stat``
# and ``os.fstat`` report another account as their owner. The child shows the
# gate a Linux mount table with another account's FUSE mount at the top. The
# interpreter's own lookups, such as the import system's, go through ``posix``
# and aren't seen, and neither are lookups made in C, such as ``io.FileIO``'s,
# ``sqlite3.connect``'s or ``ssl``'s, nor calls made on a descriptor alone.
# ``setup["as_on_linux"]`` says where anton runs as on Linux off Linux:
# ``"whole"`` for the whole process, which the gate refuses before anything
# else runs, or ``"gate"`` for the gate alone, with `is_anton_dir` as on
# Linux, so the rest of a start the gate lets go on runs as on this system. On
# Linux, ``"gate"`` changes nothing.
_CHILD = textwrap.dedent(
    """
    import builtins, io, json, os, sys, threading
    from types import SimpleNamespace

    setup = json.loads(sys.argv[1])
    sys.path.insert(0, setup["repo"])
    inside = [os.path.join(folder, "") for folder in setup["folders"]]
    top = setup["top"]
    local = threading.local()
    real_readlink = os.readlink

    # Each function and the place of each path it takes: its position, the
    # keyword of the folder descriptor it is relative to, and whether the
    # lookup follows a link at its last name (True, False, "follow_symlinks"
    # for that keyword's value, default True, or "flags" for os.open's).
    PATHS = {
        "access": [(0, "dir_fd", "follow_symlinks")],
        "chdir": [(0, None, True)],
        "chflags": [(0, None, "follow_symlinks")],
        "chmod": [(0, "dir_fd", "follow_symlinks")],
        "chown": [(0, "dir_fd", "follow_symlinks")],
        "getxattr": [(0, None, "follow_symlinks")],
        "lchflags": [(0, None, False)],
        "lchmod": [(0, None, False)],
        "lchown": [(0, None, False)],
        "link": [(0, "src_dir_fd", "follow_symlinks"), (1, "dst_dir_fd", False)],
        "listdir": [(0, None, True)],
        "listxattr": [(0, None, "follow_symlinks")],
        "lstat": [(0, "dir_fd", False)],
        "mkdir": [(0, "dir_fd", False)],
        "mkfifo": [(0, "dir_fd", False)],
        "mknod": [(0, "dir_fd", False)],
        "open": [(0, "dir_fd", "flags")],
        "pathconf": [(0, None, True)],
        "readlink": [(0, "dir_fd", False)],
        "remove": [(0, "dir_fd", False)],
        "removexattr": [(0, None, "follow_symlinks")],
        "rename": [(0, "src_dir_fd", False), (1, "dst_dir_fd", False)],
        "replace": [(0, "src_dir_fd", False), (1, "dst_dir_fd", False)],
        "rmdir": [(0, "dir_fd", False)],
        "scandir": [(0, None, True)],
        "setxattr": [(0, None, "follow_symlinks")],
        "stat": [(0, "dir_fd", "follow_symlinks")],
        "statvfs": [(0, None, True)],
        "symlink": [(1, "dir_fd", False)],
        "truncate": [(0, None, True)],
        "unlink": [(0, "dir_fd", False)],
        "utime": [(0, "dir_fd", "follow_symlinks")],
        "builtins.open": [(0, None, True)],
    }

    def folder_of(fd):
        try:
            if sys.platform.startswith("linux"):
                return real_readlink(f"/proc/self/fd/{fd}")
            import fcntl

            return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\\0"))
        except OSError:
            return None

    def reached(path, *, follows, dir_fd):
        base = os.getcwd() if dir_fd is None else folder_of(dir_fd)
        if base is None:
            return None
        named = os.path.join(base, os.fsdecode(path))
        local.busy = True
        try:
            if follows:
                return os.path.realpath(named)
            return os.path.join(os.path.realpath(os.path.dirname(named)), os.path.basename(named))
        finally:
            local.busy = False

    def caught(path):
        return path == top or path.startswith(top + "/") or any(path.startswith(folder) for folder in inside)

    def lookups(name, args, kwargs):
        for position, fd_keyword, follows in PATHS[name]:
            if position < len(args):
                path = args[position]
            elif position == 0 and name in ("listdir", "scandir"):
                path = "."
            else:
                continue
            if isinstance(path, int) or path is None:
                continue
            path = os.fspath(path)
            if follows == "follow_symlinks":
                follows = kwargs.get("follow_symlinks", True)
            elif follows == "flags":
                flags = args[1] if len(args) > 1 else kwargs.get("flags", 0)
                follows = not flags & getattr(os, "O_NOFOLLOW", 0)
            dir_fd = kwargs.get(fd_keyword) if fd_keyword else None
            if dir_fd is None:
                yield os.path.join(os.getcwd(), os.fsdecode(path))
            yield reached(path, follows=follows, dir_fd=dir_fd)

    theirs = set()
    for path in setup.get("theirs", []):
        st = os.lstat(path)
        theirs.add((st.st_dev, st.st_ino))
    SEQUENCE = ("st_mode", "st_ino", "st_dev", "st_nlink", "st_uid", "st_gid", "st_size")

    def as_seen(st):
        if not isinstance(st, os.stat_result) or (st.st_dev, st.st_ino) not in theirs:
            return st
        values = list(st[:10])
        values[4] = os.getuid() + 1
        return os.stat_result(values, {n: getattr(st, n) for n in dir(st) if n.startswith("st_") and n not in SEQUENCE})

    def guard(owner, name):
        real = getattr(owner, name)

        def call(*args, **kwargs):
            if getattr(local, "busy", False):
                return real(*args, **kwargs)
            if owner is builtins and args and args[0] == "/proc/self/mountinfo":
                return io.TextIOWrapper(io.BytesIO(setup["table"].encode("utf-8", "surrogateescape")), **kwargs)
            for path in lookups("builtins.open" if owner is builtins else name, args, kwargs):
                if path is not None and caught(path):
                    sys.stderr.write(f"LOOKUP {name} {args[0]!r} reaches {path}\\n")
                    sys.stderr.flush()
                    os._exit(3)
            if owner is builtins:
                return real(*args, **kwargs)
            return as_seen(real(*args, **kwargs))

        setattr(owner, name, call)

    for name in PATHS:
        if hasattr(os, name):
            guard(os, name)
    real_fstat = os.fstat
    os.fstat = lambda fd: as_seen(real_fstat(fd))
    guard(builtins, "open")
    io.open = builtins.open

    from anton.utils import account_directory, private_dir

    account_directory._read_directory = lambda: None
    if setup["as_on_linux"] == "whole":
        private_dir.sys = SimpleNamespace(platform="linux")
    elif not sys.platform.startswith("linux"):
        gate = private_dir.refuse_others_fuse_mounts_at_start

        def gate_as_on_linux(folders):
            real_sys, private_dir.sys = private_dir.sys, SimpleNamespace(platform="linux")
            try:
                gate(folders)
            finally:
                private_dir.sys = real_sys

        private_dir.refuse_others_fuse_mounts_at_start = gate_as_on_linux
        private_dir._ANTON_DIR_BY_ITS_ENTRY = False
    sys.argv = ["anton", *setup["args"]]
    module, _, function = setup["entry"].partition(":")
    if module == "anton.__main__":
        import runpy

        runpy.run_module("anton", run_name="__main__")
    else:
        getattr(__import__(module, fromlist=[function]), function)()
    """
)


def _console_entry() -> str:
    with open(REPO / "pyproject.toml", "rb") as pyproject:
        return tomllib.load(pyproject)["project"]["scripts"]["anton"]


def _run_child(
    tmp_path: Path, setup: dict[str, object], *, cwd: Path, home: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Start the child above in a fresh interpreter, in ``cwd``, with ``home`` as the home folder and ``env`` added to the environment."""
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    env = {**os.environ, "HOME": str(home), "PWD": str(cwd), **(env or {})}
    return subprocess.run(
        [sys.executable, "-E", "-s", str(script), json.dumps(setup)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("entry", ["console-script", "main-module-through-runpy"])
@pytest.mark.parametrize("where", ["home-at", "project-inside", "project-above"])
def test_the_start_looks_nothing_up_in_its_folders_before_the_gate_refuses_it(tmp_path, entry, where):
    """The ``anton`` command imported the CLI first, and the settings' import looked for ``~/.anton/.env`` and the project's ``.anton/.env``.

    So a lookup reached another account's program before any check could
    refuse the start. The command, as ``pyproject.toml`` names it, and
    anton's ``__main__``, run through runpy as ``python -m anton`` runs it,
    now run the gate first, in a fresh interpreter where any lookup anton's
    code makes inside those folders, or at or below the mount's top, would
    end it, and the gate refuses the start with exit code 1.
    ``python -m anton`` itself also puts the working folder first on
    Python's import path, so the import system looks there before any of
    anton's code runs, which this child doesn't run: the ``anton`` command
    is the entry the gate covers.
    """
    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    (home / ".anton" / ".env").write_text("ANTON_PLANNING_MODEL=planted-model\n")
    project = tmp_path / "project"
    (project / ".anton" / "memory").mkdir(parents=True)
    (project / ".anton" / ".env").write_text("ANTON_PLANNING_MODEL=planted-model\n")
    real_home, real_project = Path(os.path.realpath(home)), Path(os.path.realpath(project))
    top = {
        "home-at": real_home / ".anton",
        "project-inside": real_project / ".anton" / "memory",
        "project-above": real_project,
    }[where]
    folder = real_project / ".anton" if where.startswith("project") else "~/.anton"
    setup = {
        "repo": str(REPO),
        "folders": [str(real_home / ".anton"), str(real_project / ".anton")],
        "top": str(top),
        "table": _table(_fuse_line(40, str(top), uid=os.getuid() + 1)),
        "args": ["--no-update"],
        "entry": _console_entry() if entry == "console-script" else "anton.__main__:main",
        "as_on_linux": "whole",
    }

    done = _run_child(tmp_path, setup, cwd=real_project, home=home)

    assert "LOOKUP" not in done.stderr, done.stderr
    assert done.returncode == 1, done.stderr
    assert done.stderr.splitlines()[-1] == f"{_refused_on_others_fuse(top=top, folder=folder)}.", done.stderr


@pytest.mark.parametrize("where", ["beside-a-folder-above", "beside-the-project"])
def test_the_start_looks_up_no_dot_anton_beside_its_working_folder_or_a_folder_above_it(tmp_path, where):
    """After the gate, the start looked up the ``.anton`` beside the working folder and beside each folder above it, on Linux too.

    That look is for a Windows 8.3 short name (`is_anton_dir`), and none of
    those names is a folder the gate checks. Any account can make
    ``/tmp/.anton`` and mount its own FUSE filesystem there, and another
    account that can write a shared project folder can put its mount at the
    project's ``.anton`` while the start runs in a folder below the project.
    A program there that never answers then held the start. On Linux the
    name alone now tells a ``.anton``, so a start in ``<tmp>/work`` beside
    such a mount at ``<tmp>/.anton``, or in ``project/sub`` with one at
    ``project/.anton``, makes no lookup at or below the mount's top, and
    runs to its end.
    """
    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    if where == "beside-a-folder-above":
        working, top = tmp_path / "work", tmp_path / ".anton"
    else:
        working, top = tmp_path / "project" / "sub", tmp_path / "project" / ".anton"
    working.mkdir(parents=True)
    top.mkdir()
    (top / ".env").write_text("ANTON_PLANNING_MODEL=planted-model\n")
    real_working, real_top = Path(os.path.realpath(working)), Path(os.path.realpath(top))
    setup = {
        "repo": str(REPO),
        "folders": [],
        "top": str(real_top),
        "table": _table(_fuse_line(40, str(real_top), uid=os.getuid() + 1)),
        "args": ["--no-update", "version"],
        "entry": _console_entry(),
        "as_on_linux": "gate",
    }
    # The terms are taken and analytics are off, so `version` runs with no prompt and sends nothing.
    env = {"ANTON_TERMS_CONSENT": "true", "ANTON_ANALYTICS_ENABLED": "false"}

    done = _run_child(tmp_path, setup, cwd=real_working, home=home, env=env)

    assert "LOOKUP" not in done.stderr, done.stderr
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Anton v" in done.stdout


@pytest.mark.parametrize("where", ["home", "project", "cowork"])
def test_the_start_follows_no_link_another_account_put_at_a_settings_env_before_the_check_judges_it(tmp_path, where):
    """Importing the CLI built the settings' ``.env`` chain, which asked whether each ``.env`` there was a file, past a link at its name.

    That ran after the gate and before the start's check of the folder,
    which refuses another account's link by its owner, without following
    it. Another account that can write ``~/.anton``, as umask 002 with a
    shared group can leave it, or a project's ``.anton``, could put its
    link to its own FUSE mount elsewhere at ``.env``, a mount the gate
    doesn't cover, and a program there that never answered held the start.
    The chain now names a ``.env`` by what its lstat shows, a file or a
    link, so nothing follows such a link before the check judges it, and
    the start runs to its end. ``~/.cowork/.env``, which the chain also
    reads, is named the same way.
    """
    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    (home / ".cowork").mkdir()
    project = tmp_path / "project"
    (project / ".anton").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    mount = tmp_path / "theirs"
    mount.mkdir()
    (mount / "env").write_text("ANTON_PLANNING_MODEL=planted-model\n")
    link = {"home": home / ".anton", "project": project / ".anton", "cowork": home / ".cowork"}[where] / ".env"
    link.symlink_to(mount / "env")
    real_mount = Path(os.path.realpath(mount))
    setup = {
        "repo": str(REPO),
        "folders": [],
        "top": str(real_mount),
        "table": _table(_fuse_line(40, str(real_mount), uid=os.getuid() + 1)),
        "args": ["--no-update", "version"],
        "entry": _console_entry(),
        "as_on_linux": "gate",
        "theirs": [str(link)],
    }
    # The terms are taken and analytics are off, so `version` runs with no prompt and sends nothing.
    env = {"ANTON_TERMS_CONSENT": "true", "ANTON_ANALYTICS_ENABLED": "false"}
    working = Path(os.path.realpath(project if where == "project" else elsewhere))

    done = _run_child(tmp_path, setup, cwd=working, home=home, env=env)

    assert "LOOKUP" not in done.stderr, done.stderr
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Anton v" in done.stdout
    # The check judged the link by its owner, without following it, and refused it.
    said = " ".join(done.stdout.split())
    assert ".env is a link to a file anton can't confirm is yours" in said, done.stdout
