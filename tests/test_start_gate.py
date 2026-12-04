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
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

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


def _refused_by_the_listing(*, top: Path | str, folder: Path | str, missing: Path | str | None = None) -> str:
    """The listing refusal, which also says to make ``missing``, the path the walk was about to look up, where given."""
    words = (
        f"anton won't start, because another account's FUSE mount at {top} sits in a folder on the way to {folder}, "
        "which anton keeps private to you, and anton could not tell from that folder's listing that the way doesn't "
        f"lead onto it. Unmount it (sudo umount {shlex.quote(str(top))}), or ask an administrator to, then start "
        "anton again"
    )
    if missing is None:
        return words
    return (
        f"{words}. If {missing} isn't there yet, make it (mkdir {shlex.quote(str(missing))}) and start anton again "
        "instead"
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


def _refused_holder_unseen(*, holder: Path | str, top: Path | str, folder: Path | str) -> str:
    return (
        f"anton won't start, because it could not look at {holder}, which holds another account's FUSE mount at "
        f"{top}, to tell whether the way to {folder} passes through that folder. Start anton again"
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
    """The real path of a folder outside every gated one, and in a folder no gated path passes through, as another account's mount top.

    The kernel's table names only mounts on entries that are there, so the
    top is made. The gate goes on beside such a top only by a name its
    folder lists, and a test's working folder may be ``tmp_path``, whose
    ``.anton`` isn't made, so the top sits in a folder of its own.
    """
    top = Path(os.path.realpath(tmp_path)) / "elsewhere" / "their-mount"
    top.mkdir(parents=True, exist_ok=True)
    return str(top)


def _gate(args: list[str]) -> None:
    from anton.entry import start_folders
    from anton.utils.private_dir import refuse_others_fuse_mounts_at_start

    refuse_others_fuse_mounts_at_start(start_folders(args))


def _lookup_fails(monkeypatch, path: Path | str, error: int) -> None:
    """Fail every lookup of the name at ``path`` itself, an lstat or a readlink, with ``error``, as the kernel's lookup of that name fails."""
    for name in ("lstat", "readlink"):
        real = getattr(os, name)

        def look(looked, *args, _real=real, **kwargs):
            if os.fsdecode(os.fspath(looked)) == str(path):
                raise OSError(error, os.strerror(error), str(looked))
            return _real(looked, *args, **kwargs)

        monkeypatch.setattr(os, name, look)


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


@pytest.mark.parametrize("folder", ["project", "sits-in", "folder-option"])
def test_the_refusal_shows_a_projects_dot_anton_in_the_home_folder_from_home(
    tmp_path, linux_table, monkeypatch, folder
):
    """A project in the home folder, ``~/proj``, where another account's FUSE mount sits inside the ``.anton`` the start checks.

    The refusal showed that ``.anton`` by its full path, as
    ``/home/u/proj/.anton``, while it showed ``~/.anton`` from ``~``, and
    cowork's and cowork-server's gates show every folder in the home from
    ``~``. It now shows ``~/proj/.anton``, for the working folder's
    ``.anton``, a ``.anton`` the working folder sits in, and the ``.anton``
    of ``--folder``'s project. A folder outside the home keeps its full
    path, as the other cases here show.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / ".anton").mkdir(parents=True)
    for name in ("proj", "other"):
        (home / name / ".anton" / "memory").mkdir(parents=True)
    (home / "proj" / ".anton" / "sub").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home / "proj")
    args: list[str] = []
    if folder == "sits-in":
        monkeypatch.chdir(home / "proj" / ".anton" / "sub")
    if folder == "folder-option":
        args = ["--folder", str(home / "other"), "chat"]
    shown = "~/other/.anton" if folder == "folder-option" else "~/proj/.anton"
    top = home / shown.removeprefix("~/") / "memory"
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate(args)

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=shown)


@pytest.mark.parametrize(
    ("given", "shown"),
    [("{home}/../v", "{home}/../v/.anton"), ("{home}/a/../b", "~/b/.anton")],
    ids=["steps-out-of-the-home", "stays-in-the-home"],
)
def test_the_refusal_shows_a_folder_option_with_a_dotdot_step_as_cowork_shows_it(
    tmp_path, linux_table, monkeypatch, given, shown
):
    """``--folder`` may hold a ``..`` step, which the start keeps as it reads for the gate to follow.

    The refusal showed ``/home/u/../v/.anton`` as ``~/../v/.anton``, which
    reads as a folder in the home, and ``/home/u/a/../b/.anton`` as
    ``~/a/../b/.anton``. It now takes each step by name, as cowork's
    ``shownFromHome`` does: a folder the steps lead out of the home is shown
    in full, as it reads, and one they keep in the home is shown from ``~``.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "home" / "u"
    for folder in (
        home / ".anton",
        home / "a",
        home / "b" / ".anton" / "memory",
        base / "home" / "v" / ".anton" / "memory",
    ):
        folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    given, shown = given.format(home=home), shown.format(home=home)
    top = Path(os.path.normpath(given)) / ".anton" / "memory"
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate(["--folder", given, "chat"])

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=shown)


@pytest.mark.parametrize(
    ("path", "shown"),
    [
        ("{home}", "~"),
        ("{home}/./proj/.anton", "~/proj/.anton"),
        ("{home}/x/../../etc/.anton", "{home}/x/../../etc/.anton"),
        ("{home}/../{name}-other/.anton", "{home}/../{name}-other/.anton"),
        ("/elsewhere/.anton", "/elsewhere/.anton"),
    ],
    ids=[
        "the-home-itself",
        "a-dot-step",
        "steps-out-past-the-home",
        "a-sibling-whose-name-starts-with-the-homes",
        "outside",
    ],
)
def test_a_folder_is_shown_from_home_only_where_its_steps_keep_it_in_the_home(tmp_path, monkeypatch, path, shown):
    """The gate's refusal names a folder from ``~`` only where it is in the home folder once each step is taken by name, as cowork's ``shownFromHome`` names it."""
    from anton.entry import _shown_from_home

    home = Path(os.path.realpath(tmp_path)) / "u"
    monkeypatch.setenv("HOME", str(home))

    assert _shown_from_home(Path(path.format(home=home, name=home.name))) == shown.format(home=home, name=home.name)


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
        _lookup_fails(monkeypatch, project, errno.EIO)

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
    failing = str(start_here.home)
    _lookup_fails(monkeypatch, failing, error)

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
    _lookup_fails(monkeypatch, start_here.home, error)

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
    # The working folder's .anton is the home's, which the case makes, not one
    # beside the stand-in top in base.
    monkeypatch.chdir(home)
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
    monkeypatch.chdir(home)
    (home / ".anton").symlink_to(home / "sub" / ".." / "not-yet")
    linux_table(_table(_fuse_line(40, _top_elsewhere(base), uid=os.getuid() + 1)))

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
    linux_table(_table(_fuse_line(40, _top_elsewhere(base), uid=os.getuid() + 1)))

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
    lookups: list[str] = []
    for name in ("lstat", "readlink"):
        real = getattr(os, name)

        def counted(path, *args, _real=real, **kwargs):
            lookups.append(str(path))
            if len(lookups) > 1000:
                raise AssertionError("the gate followed the loop without end")
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, counted)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.errno == errno.ELOOP
    assert refused.value.strerror == _refused_folder_unresolved("~/.anton")
    # The walk reads the link 41 times, and looks at nothing else there.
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


def _in_one_line(path: Path | str) -> str:
    """``path`` as a refusal shows it, each character that isn't printable as ``?``."""
    return "".join(character if character.isprintable() else "?" for character in str(path))


def _gate_folder(folder: Path) -> None:
    """Run the start's gate on ``folder`` alone, shown as its path, as on ``~/.anton`` linked there."""
    from anton.utils.private_dir import refuse_others_fuse_mounts_at_start

    refuse_others_fuse_mounts_at_start([(folder, str(folder))])


def _same_entry_on_a_lenient_disk(path: str) -> str:
    """``path`` as a filesystem that ignores case and Unicode's form may compare it: NFC, then lower, upper and lower case, then NFC again, as the gate folds a name, so ``mıne`` with a dotless i is ``mine``."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", path).lower().upper().lower())


def _no_look_at_or_below(monkeypatch, *paths: Path | str) -> None:
    """Fail the case at any look by path, by text or by bytes, at or below one of ``paths``, in any case or Unicode form.

    An lstat, a stat, a readlink, a listing or an open there would reach the
    entry on a filesystem that finds it by such a spelling, and with it a
    mount another account made there.
    """
    guarded = [_same_entry_on_a_lenient_disk(str(path)) for path in paths]
    for name in ("lstat", "stat", "readlink", "listdir", "scandir", "open"):
        real = getattr(os, name)

        def look(path=".", *args, _real=real, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                looked = _same_entry_on_a_lenient_disk(os.fsdecode(os.fspath(path)))
                if any(looked == one or looked.startswith(f"{one}/") for one in guarded):
                    raise AssertionError(f"the gate looked up {path!r}, which may reach another account's mount")
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, look)


def _lookups_find(monkeypatch, spelling: Path, entry: Path) -> None:
    """Have every look by path at or below ``spelling`` find ``entry`` instead, as a filesystem finds an entry by another spelling of its name, such as a case variant or vfat's 8.3 short name.

    It covers an lstat, a stat, a readlink and a listing, by text or by
    bytes. Install it after `_no_look_at_or_below`, so that guard sees the
    entry each look finds.
    """

    def found(path):
        text = os.fsdecode(os.fspath(path))
        if text != str(spelling) and not text.startswith(f"{spelling}/"):
            return path
        moved = str(entry) + text[len(str(spelling)) :]
        return os.fsencode(moved) if isinstance(path, bytes) else moved

    for name in ("lstat", "stat", "readlink", "listdir"):
        real = getattr(os, name)

        def look(path=".", *args, _real=real, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                path = found(path)
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, look)


def _listing_of(monkeypatch, folder: Path, listed: list[str] | OSError) -> None:
    """Have a listing of ``folder``, by text or by bytes, show the names ``listed``, or raise it."""
    real_listdir = os.listdir

    def listdir(path="."):
        if os.fsdecode(os.fspath(path)) != str(folder):
            return real_listdir(path)
        if isinstance(listed, OSError):
            raise listed
        return [os.fsencode(name) for name in listed] if isinstance(path, bytes) else list(listed)

    monkeypatch.setattr(os, "listdir", listdir)


#: Spellings a filesystem may take as another name's entry, each as the name
#: its folder lists and the other spelling: vfat, exFAT, a CIFS share and a
#: casefolded ext4 or tmpfs folder ignore case, vfat and exFAT drop the dots
#: at a name's end, a share a Windows server serves drops the spaces there
#: too, vfat finds an entry by its 8.3 short name, some filesystems take a
#: name's composed and decomposed Unicode forms as one, and Linux's
#: casefolding ignores some code points, such as a zero-width joiner.
_SPELLINGS_OF_ONE_ENTRY = {
    "case": (".anton", ".ANTON"),
    "trailing-dot": (".anton", ".anton."),
    "trailing-space": (".anton", ".anton "),
    "short-name": (".anton", "ANTON~1"),
    "unicode-form": ("caf\u00e9", "cafe\u0301"),
    "ignorable-code-point": ("theirmount", "their\u200dmount"),
}

#: The spellings above that fold to one name (`_fold_to_one_name`).
_SPELLINGS_THAT_FOLD_TO_ONE = (_SPELLINGS_OF_ONE_ENTRY["case"], _SPELLINGS_OF_ONE_ENTRY["unicode-form"])


@pytest.mark.parametrize("spelled_at", ["the-mounts-top", "the-name-on-the-way"])
@pytest.mark.parametrize("spelling", _SPELLINGS_OF_ONE_ENTRY.values(), ids=_SPELLINGS_OF_ONE_ENTRY.keys())
def test_a_spelling_of_another_accounts_fuse_mount_its_folder_doesnt_list_byte_for_byte_refuses_the_start(
    tmp_path, linux_table, monkeypatch, spelling, spelled_at
):
    """A lookup of either of two spellings of one entry finds that entry, so another account's mount on it refuses the start, whichever spelling the table or the way gives.

    Another account that can write a shared folder could mount its
    filesystem on an entry there, which the table may name by another
    spelling than the one the folder lists, and a link's text, or a folder
    ``--folder`` names, may spell the way's name another way. The gate
    matched spellings one by one, so on a filesystem whose type it took
    for one that finds entries by their listed names alone, such as ext4,
    it looked up a name with a dot, a space or a zero-width joiner at its
    end, or an 8.3 short name, beside a mount on the entry the folder
    lists, and that lookup reached the account's program. In a folder that
    holds another account's mount, the gate now goes on only by a name the
    folder lists byte for byte, while it lists the mount's own name byte
    for byte too, so either spelling refuses the start, naming the mount,
    before any lookup at the entry.
    """
    from anton.utils.private_dir import StartRefused

    listed, other = spelling
    folder = Path(os.path.realpath(tmp_path)) / "shared"
    (folder / listed).mkdir(parents=True)
    top, on_the_way = (
        (folder / other, folder / listed) if spelled_at == "the-mounts-top" else (folder / listed, folder / other)
    )
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, folder / listed, folder / other)

    with pytest.raises(StartRefused) as refused:
        _gate_folder(on_the_way / "memory")

    assert refused.value.filename == str(top)
    # A name on the way that the listing doesn't show, and that doesn't fold
    # to the mount's own name, may not be made yet, so the refusal says to
    # make it.
    unlisted = spelled_at == "the-name-on-the-way" and spelling not in _SPELLINGS_THAT_FOLD_TO_ONE
    # A zero-width joiner isn't printable, so the refusal shows it as "?".
    assert refused.value.strerror == _refused_by_the_listing(
        top=_in_one_line(top),
        folder=_in_one_line(on_the_way / "memory"),
        missing=_in_one_line(on_the_way) if unlisted else None,
    )


def test_the_listing_refusal_names_the_top_whose_own_name_the_folder_doesnt_list_among_two_in_one_folder(
    tmp_path, linux_table, monkeypatch
):
    """A shared folder that lists ``aaa``, ``zzz`` and ``work``, where the table names one of another account's mounts at ``aaa`` and one at ``zzz.``, a spelling vfat takes for ``zzz``, and the gated folder sits in ``work``.

    The listing can't tell whether ``work`` is ``zzz.``'s entry, since it
    doesn't show that name, while it shows ``aaa``, which ``work`` isn't.
    So the start is refused, naming ``zzz.``, the mount that may sit on the
    way, rather than the first of the folder's mounts, which can't.
    """
    from anton.utils.private_dir import StartRefused

    folder = Path(os.path.realpath(tmp_path)) / "shared"
    for name in ("aaa", "zzz", "work"):
        (folder / name).mkdir(parents=True)
    listed_top, unlisted_top = folder / "aaa", folder / "zzz."
    gated = folder / "work" / ".anton"
    linux_table(
        _table(
            _fuse_line(40, str(listed_top), uid=os.getuid() + 1),
            _fuse_line(41, str(unlisted_top), uid=os.getuid() + 1),
        )
    )
    _no_look_at_or_below(monkeypatch, listed_top, unlisted_top, folder / "zzz")

    with pytest.raises(StartRefused) as refused:
        _gate_folder(gated)

    assert refused.value.filename == str(unlisted_top)
    assert refused.value.strerror == _refused_by_the_listing(top=unlisted_top, folder=gated)


#: Folders a filesystem finds by another spelling of their name, each as the
#: folder's own name and the other spelling: a case variant on a disk that
#: ignores case, a name with a dot at its end on vfat or exFAT, and an 8.3
#: short name on vfat.
_SPELLINGS_OF_A_FOLDER = {
    "case": ("SHARE", "share"),
    "trailing-dot": ("share", "share."),
    "short-name": ("SharedFolder", "SHARED~1"),
}


@pytest.mark.parametrize("where", ["at", "inside", "further-inside"])
@pytest.mark.parametrize("spelling", _SPELLINGS_OF_A_FOLDER.values(), ids=_SPELLINGS_OF_A_FOLDER.keys())
def test_another_spelling_of_the_folder_that_holds_another_accounts_fuse_mount_refuses_the_start(
    tmp_path, linux_table, monkeypatch, spelling, where
):
    """The gate compares the walk's path with the table's path to another account's mount a name at a time, and where the two spell one folder two ways, it knows that folder by its device and inode.

    The table names another account's mount at ``X/SHARE/x``, or at
    ``X/SHARE/sub/x``, and a gated folder's path reaches ``SHARE`` by
    another spelling the disk finds as that folder: ``X/share``,
    ``X/share.`` or vfat's ``X/SHARED~1`` for ``X/SharedFolder``. A gated
    folder at ``X/share/x``, or at ``X/share`` with the mount inside it,
    as an entry or further down, now refuses the start, naming the mount,
    with no lookup at or below it. The gate compared spellings before, and
    a trailing dot or an 8.3 short name was no spelling of the folder's
    name to it on a disk it took for one that finds entries by their
    listed names alone, so it looked ``x`` up, which reached that
    account's program, or passed a gated folder with that mount inside it.
    """
    from anton.utils.private_dir import StartRefused

    own, other = spelling
    base = Path(os.path.realpath(tmp_path))
    top = base / own / "sub" / "x" if where == "further-inside" else base / own / "x"
    top.mkdir(parents=True)
    gated = base / other / "x" / ".anton" if where == "at" else base / other
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, top)
    _lookups_find(monkeypatch, base / other, base / own)

    with pytest.raises(StartRefused) as refused:
        _gate_folder(gated)

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=gated)


#: Where another account's mount sits, by its path below the last folder an
#: early-ended walk stood in, joined to the walk's spelling of that folder:
#: above the rest of the path, at it, inside it or beside it.
_TOPS_BY_THE_REST = {
    "above-the-rest": ("home", "user"),
    "at-the-rest": ("home", "user", ".anton"),
    "inside-the-rest": ("home", "user", ".anton", "sub"),
    "beside-the-rest": ("home", "other", "sub"),
}


@pytest.mark.parametrize("below", _TOPS_BY_THE_REST.values(), ids=_TOPS_BY_THE_REST.keys())
def test_a_walk_that_ends_early_in_a_folder_spelled_another_way_counts_the_tops_that_folder_holds_below_it(
    tmp_path, linux_table, monkeypatch, below
):
    """The gated folder ``X/SHARE/locked/home/user/.anton``, where the user may not search ``locked``, and the table names another account's mount below ``X/share/locked``, which the disk finds by either spelling.

    The walk ends early at ``home``, as every lookup of the user's ends
    there, and judged the rest of the path by its names alone, so it took
    ``X/SHARE/locked/home`` for no folder that holds ``X/share/...`` and
    let the start go on, though the mount sits at, above or inside the
    gated folder. It now takes each top that ``X/SHARE/locked``, the last
    folder it stood in, holds, by the names of the top's path below that
    folder joined to the walk's own spelling. A mount at
    ``X/share/locked/home/user``, above the gated folder, at
    ``X/share/locked/home/user/.anton``, or inside it, then sits at, above
    or inside the gated folder, so the start is refused, naming the mount.
    A mount at ``X/share/locked/home/other/sub`` sits beside the gated
    folder, and the start goes on. Each mount sits two names or more below
    the folder the walk ended in, so the check of that folder's entries,
    which meets a mount at the next name, never sees it. cowork's and
    cowork-server's gates count such a top the same way.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    top = base.joinpath("share", "locked", *below)
    top.mkdir(parents=True)
    gated = base / "SHARE" / "locked" / "home" / "user" / ".anton"
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, top)
    _lookups_find(monkeypatch, base / "SHARE", base / "share")
    _lookup_fails(monkeypatch, base / "SHARE" / "locked" / "home", errno.EACCES)

    if "other" in below:
        _gate_folder(gated)
        return
    with pytest.raises(StartRefused) as refused:
        _gate_folder(gated)

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=gated)


def test_a_listing_that_fails_in_the_folder_that_holds_another_accounts_fuse_mount_refuses_the_start_naming_it(
    start_here, linux_table, monkeypatch
):
    """Where the folder that holds another account's mount can't be listed, the gate can't tell which entry a lookup of the name on the way finds, so the start is refused, naming the mount and saying to unmount it.

    Such a refusal said before that the gate could not follow the path, and
    to start anton again, which never helps.
    """
    from anton.utils.private_dir import StartRefused

    top = start_here.home / "shared"
    top.mkdir()
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _listing_of(monkeypatch, start_here.home, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_by_the_listing(top=top, folder="~/.anton")


def test_a_mount_on_the_next_name_is_named_before_one_a_failed_listing_leaves_open_in_a_folder_spelled_another_way(
    tmp_path, linux_table, monkeypatch
):
    """The gated folder ``X/B/.anton``, where the disk finds ``X/b`` by ``B`` and the user may search ``B`` but not list it, and the table names another account's mounts at ``X/b/.anton`` and ``X/b/mnt``.

    The walk stands in ``B``, which holds both, and its next name,
    ``.anton``, is the first mount's own name, so the start is refused by
    the mount on the way, in the words for a mount at, above or inside the
    gated folder, naming ``X/b/.anton``. The failed listing leaves open
    whether ``.anton`` finds ``mnt``'s entry too, but the gate takes a top
    the next name sits on before such a top (`StartGate.first_held`), so the
    refusal names the mount that sits on the way rather than one that may.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    on_it = base / "b" / ".anton"
    beside = base / "b" / "mnt"
    on_it.mkdir(parents=True)
    beside.mkdir()
    gated = base / "B" / ".anton"
    linux_table(
        _table(_fuse_line(40, str(on_it), uid=os.getuid() + 1), _fuse_line(41, str(beside), uid=os.getuid() + 1))
    )
    _no_look_at_or_below(monkeypatch, on_it, beside)
    _lookups_find(monkeypatch, base / "B", base / "b")
    _listing_of(monkeypatch, base / "B", PermissionError(errno.EACCES, os.strerror(errno.EACCES)))

    with pytest.raises(StartRefused) as refused:
        _gate_folder(gated)

    assert refused.value.filename == str(on_it)
    assert refused.value.strerror == _refused_on_others_fuse(top=on_it, folder=gated)


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists every folder")
def test_a_folder_the_user_may_search_but_not_list_lets_the_start_go_on_where_another_accounts_mount_sits_further_down(
    tmp_path, linux_table, monkeypatch
):
    """A ``/home`` of mode 0711, which the user may search but not list, with another account's sshfs mount in that account's own home folder.

    ``/home`` holds no other account's mount as an entry of its own, so the
    gate walks through it by name. The walk's way and that account's way
    part there, at ``me`` and ``someone-else``, and the gate can't list
    ``/home`` to tell the two names apart, so it looks at ``someone-else``
    once and compares it with ``me`` by device and inode, and the start
    goes on. The gate listed every folder on the way where such a mount sat
    below another name before, and refused this start at every launch.
    """
    homes = Path(os.path.realpath(tmp_path)) / "homes"
    home = homes / "me"
    (home / ".anton").mkdir(parents=True)
    top = homes / "someone-else" / "remote"
    top.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    homes.chmod(0o311)
    try:
        _gate(["--folder", str(home / "project")])
    finally:
        homes.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches every folder")
def test_another_accounts_fuse_mount_in_a_folder_the_user_may_not_search_lets_the_start_go_on(
    tmp_path, linux_table, monkeypatch
):
    """Another account's sshfs mount at ``mnt/remote`` in that account's own home folder, which the user may not search.

    ``homes`` lists ``me`` and ``someone-else`` byte for byte, so the
    user's way parts from that account's way there, and the gate looks at
    nothing of that account's: the start goes on.
    """
    homes = Path(os.path.realpath(tmp_path)) / "homes"
    home = homes / "me"
    (home / ".anton").mkdir(parents=True)
    other_home = homes / "someone-else"
    top = other_home / "mnt" / "remote"
    top.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    other_home.chmod(0)
    try:
        _gate([])
    finally:
        other_home.chmod(0o700)


def _bobs_mount_off_the_way(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    """A home holding ``~/.anton``, which is the working folder too, beside ``bob``, another account's folder, where the table names that account's FUSE mount at ``bob/a/b/mnt``; returns the real paths."""
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / ".anton").mkdir(parents=True)
    top = base / "bob" / "a" / "b" / "mnt"
    top.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    return SimpleNamespace(base=base, home=home, bob=base / "bob", top=top)


def test_the_gate_looks_at_nothing_on_another_accounts_way_to_its_fuse_mount_where_the_users_way_parts_from_it(
    tmp_path, linux_table, monkeypatch
):
    """The table names another account's mount at ``bob/a/b/mnt``, beside the user's home, and that account swaps ``bob/a`` for its link to a mount of its own once the gate has read the table.

    The gate found each folder that holds such a mount by an lstat of each
    folder on the table's path to it, before it walked any gated folder. So
    its lstat of ``bob/a/b`` followed that link, and a program there that
    never answered held every start on the machine, though ``~/.anton`` is
    nowhere near it. The gate now compares the table's path with the walk's
    a name at a time, and looks at a folder off the walk's way only where
    the two ways part in a folder whose listing can't tell the two names
    apart. ``home`` and ``bob`` are two names that folder lists byte for
    byte, so the gate looks at nothing at or below ``bob``, and the start
    goes on.
    """
    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    linux_table(_table(_fuse_line(40, str(way.top), uid=os.getuid() + 1)))
    (way.base / "theirs").mkdir()
    (way.bob / "a").rename(way.bob / "a-before")
    (way.bob / "a").symlink_to(way.base / "theirs")
    _no_look_at_or_below(monkeypatch, way.bob)

    _gate([])


def test_an_error_looking_at_another_accounts_folder_off_the_users_way_lets_the_start_go_on(
    tmp_path, linux_table, monkeypatch
):
    """An EIO at ``bob/a/b``, the folder that holds another account's mount far from any gated folder, refused every start with the words that blame the user's own folder ("could not follow the path of ~/.anton").

    The gate looks at nothing on that account's way where the user's way
    parts from it by a name the folder lists, so the start goes on.
    """
    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    linux_table(_table(_fuse_line(40, str(way.top), uid=os.getuid() + 1)))
    _lookup_fails(monkeypatch, way.top.parent, errno.EIO)

    _gate([])


@pytest.mark.parametrize(
    ("error", "refused"),
    [(errno.EIO, True), (errno.ESTALE, True), (errno.ENOENT, False), (errno.EACCES, False)],
    ids=["EIO", "ESTALE", "ENOENT", "EACCES"],
)
def test_a_failed_look_at_the_folder_where_another_accounts_way_parts_from_the_users_refuses_the_start_naming_that_folder(
    tmp_path, linux_table, monkeypatch, error, refused
):
    """Where the folder the user's way and another account's way part in can't be listed, the gate looks at the other account's folder there, ``bob``, and compares it with the user's ``home`` by device and inode.

    A look that fails as every lookup of the user's fails there, such as at
    a folder removed since the gate read the table (ENOENT), shows that no
    walk of the user's stands in it, and the start goes on. Any other error,
    such as EIO or ESTALE, leaves the question open. The gate refused that
    start with the words that blame the user's own folder; it now names the
    folder it could not look at, and the mount it holds.
    """
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    linux_table(_table(_fuse_line(40, str(way.top), uid=os.getuid() + 1)))
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookup_fails(monkeypatch, way.bob, error)

    if not refused:
        _gate([])
        return
    with pytest.raises(StartRefused) as refusal:
        _gate([])

    assert refusal.value.errno == error
    assert refusal.value.filename == str(way.bob)
    assert refusal.value.strerror == _refused_holder_unseen(holder=way.bob, top=way.top, folder="~/.anton")


@pytest.mark.parametrize("error", [None, errno.EIO], ids=["seen", "EIO"])
def test_the_gate_looks_at_a_folder_off_the_users_way_once_per_start(tmp_path, linux_table, monkeypatch, error):
    """Each gated folder's walk parts from another account's way in a folder that can't be listed, and the gate looks at that account's folder there once for the whole start, not once per walk, even where that look fails."""
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    (way.base / "project").mkdir()
    linux_table(_table(_fuse_line(40, str(way.top), uid=os.getuid() + 1)))
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    if error is not None:
        _lookup_fails(monkeypatch, way.bob, error)
    looks: list[str] = []
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        looks.append(os.fsdecode(os.fspath(path)))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)

    if error is None:
        _gate(["--folder", str(way.base / "project")])
    else:
        with pytest.raises(StartRefused):
            _gate(["--folder", str(way.base / "project")])

    assert looks.count(str(way.bob)) == 1
    assert not [look for look in looks if look.startswith(f"{way.bob}/")]


def test_the_gate_looks_at_the_users_own_folder_once_per_start_however_many_tops_it_compares_it_with(
    tmp_path, linux_table, monkeypatch
):
    """The folder where the user's way parts from another account's can't be listed, as a ``/home`` the user may search but not list, and that account keeps 50 FUSE mounts in its own folder there.

    The gate compares the user's home folder with that account's folder by
    device and inode for each of those mounts, in each of the start's three
    walks: ``~/.anton``, the working folder's ``.anton`` and the project's.
    It looked at the user's home folder again at each of those compares, 150
    times here, so a few thousand mounts slowed every start. It now looks at
    it once per start, as it looks at the other account's folder, and as
    cowork's and cowork-server's gates do.
    """
    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    tops = [way.bob / f"m{number}" for number in range(50)]
    for top in tops:
        top.mkdir()
    (way.home / "project").mkdir()
    linux_table(_table(*(_fuse_line(40 + number, str(top), uid=os.getuid() + 1) for number, top in enumerate(tops))))
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    looks: list[str] = []
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        looks.append(os.fsdecode(os.fspath(path)))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)

    _gate(["--folder", str(way.home / "project")])

    assert looks.count(str(way.home)) == 1
    assert looks.count(str(way.bob)) == 1


def test_the_gate_keeps_the_look_at_the_users_own_folder_by_that_folders_path(tmp_path, linux_table, monkeypatch):
    """Two walks of one start part from another account's way in a folder the user may search but not list, and the gate compares each walk's folder there with that account's folder, ``bob``.

    ``~/.anton``'s walk parts from it at the home folder, which isn't
    ``bob``. The walk of the project ``--folder`` names spells ``bob``
    another way, ``BOB``, which a disk that ignores case finds as ``bob``,
    and leads onto that account's mount at ``bob/a/mnt``. The gate keeps its
    look at each walk's own folder by that folder's path, so the second walk
    looks at ``BOB``, finds ``bob``, and the start is refused, naming the
    mount, with no lookup at or below it. A gate that kept that look by the
    other account's folder, as it keeps its look at that folder, would
    compare ``bob`` with the home folder again, take ``BOB`` for another
    folder, and look the mount's top up.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / ".anton").mkdir(parents=True)
    top = base / "bob" / "a" / "mnt"
    (top / "sub").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, top)
    _listing_of(monkeypatch, base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookups_find(monkeypatch, base / "BOB", base / "bob")
    gated = base / "BOB" / "a" / "mnt" / "sub"

    with pytest.raises(StartRefused) as refused:
        _gate(["--folder", str(gated)])

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=gated / ".anton")


def test_the_gate_keeps_the_look_at_the_users_own_folder_by_its_whole_path_not_its_last_name(
    tmp_path, linux_table, monkeypatch
):
    """Two walks of one start compare a folder of theirs named ``home`` with another account's folder that holds its FUSE mount, ``c/HOME``, whose name a disk that ignores case finds as ``c/home``.

    ``~/.anton``'s walk compares the user's home folder with ``c`` in a
    folder the user may search but not list, and finds two folders. The
    walk of the project ``--folder`` names, ``c/home/mnt/sub``, stands in
    ``c/home``, which is the folder the table spells ``c/HOME``, so the
    start is refused, naming the mount at ``c/HOME/mnt``, with no lookup at
    or below it. A gate that kept its look at the walk's own folder by that
    folder's last name would take the home folder's device and inode for
    ``c/home``'s, find two folders, and look the mount's top up.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / ".anton").mkdir(parents=True)
    (base / "c" / "home" / "mnt" / "sub").mkdir(parents=True)
    top = base / "c" / "HOME" / "mnt"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, top)
    _listing_of(monkeypatch, base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookups_find(monkeypatch, base / "c" / "HOME", base / "c" / "home")
    gated = base / "c" / "home" / "mnt" / "sub"

    with pytest.raises(StartRefused) as refused:
        _gate(["--folder", str(gated)])

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=gated / ".anton")


def _looks_at(monkeypatch, path: Path) -> list[str]:
    """Record each lstat and readlink of exactly ``path``, including one that then fails; install it after `_lookup_fails`."""
    looks: list[str] = []
    for name in ("lstat", "readlink"):
        real = getattr(os, name)

        def look(looked, *args, _real=real, **kwargs):
            if os.fsdecode(os.fspath(looked)) == str(path):
                looks.append(str(looked))
            return _real(looked, *args, **kwargs)

        monkeypatch.setattr(os, name, look)
    return looks


# Each walk asks whether a folder holds another account's mount at three
# places: the check of a folder's entries, the walk's early end and its end.
# Where the user may search the folder above but not list it, as a /home of
# mode 0711, that takes a look at the other account's folder there, and the
# gate makes that look only where its answer can change the verdict, so a
# look that fails, such as at a stale network home, refuses the start only
# there. The three tests below pin a failed look that lets the start go on
# and one that still refuses, at each place.


@pytest.mark.parametrize("top_at", ["beside-the-rest", "into-the-rest", "held-with-no-look"])
def test_a_failed_look_where_the_walk_ends_early_refuses_the_start_only_for_a_top_whose_path_leads_into_the_rest(
    tmp_path, linux_table, monkeypatch, top_at
):
    """The walk of a gated folder ends early in a folder beside ``bob``, another account's folder, where the user may search but not list the folder that holds both, and the look at ``bob`` fails with EIO.

    ``~/.anton`` isn't made yet, as at a first start, so its walk ends in
    the home folder. With that account's mount at ``bob/a/b/mnt``, the top's
    path below the home folder leads nowhere near ``~/.anton``, so whether
    the home folder is ``bob`` can't change the verdict. The gate asked
    about every top below the home folder before, looked at ``bob`` and
    refused the start with words that say to start anton again, which never
    helps, and every such start looked at that account's folder, where a
    mount its program serves could hold it. It now asks only about a top
    whose path below the last folder leads at, above or inside the rest of
    the path, as cowork-server's gate does, and the start goes on. With the
    mount at ``bob/.anton/sub``, which sits inside ``~/.anton`` if the home
    folder is ``bob``, the failed look still refuses the start, naming
    ``bob``.

    The walk of the project ``--folder`` names, ``home/locked/proj``, ends
    in ``home/locked``, which the user may not search, where the table names
    a mount of that account's at ``bob/locked/proj/.anton/sub`` and another
    at ``home/locked/proj/.anton/sub``. The second sits inside the project's
    ``.anton`` by the table's path alone, so it refuses the start, named,
    with the command that unmounts it, and the gate looks at nothing of
    ``bob``'s; it looked at ``bob`` first before, and refused with words
    that say only to start anton again.
    """
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    args: list[str] = []
    if top_at == "held-with-no-look":
        top = way.bob / "locked" / "proj" / ".anton" / "sub"
        inside = way.home / "locked" / "proj" / ".anton" / "sub"
        tops = [top, inside]
        project = way.home / "locked" / "proj"
        args = ["--folder", str(project)]
        _lookup_fails(monkeypatch, project, errno.EACCES)
    else:
        (way.home / ".anton").rmdir()
        top = way.top if top_at == "beside-the-rest" else way.bob / ".anton" / "sub"
        tops = [top]
    for one in tops:
        one.mkdir(parents=True, exist_ok=True)
    linux_table(_table(*(_fuse_line(40 + number, str(one), uid=os.getuid() + 1) for number, one in enumerate(tops))))
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookup_fails(monkeypatch, way.bob, errno.EIO)
    looks = _looks_at(monkeypatch, way.bob)

    if top_at == "beside-the-rest":
        _gate(args)
        assert not looks
        return
    with pytest.raises(StartRefused) as refused:
        _gate(args)

    if top_at == "held-with-no-look":
        assert refused.value.filename == str(inside)
        # The project sits in the home folder, so the refusal shows it from ~.
        assert refused.value.strerror == _refused_on_others_fuse(top=inside, folder="~/locked/proj/.anton")
        assert not looks
        return
    assert refused.value.filename == str(way.bob)
    assert refused.value.strerror == _refused_holder_unseen(holder=way.bob, top=top, folder="~/.anton")


@pytest.mark.parametrize("home_lists_the_mounts_name", [True, False], ids=["listed", "unlisted"])
def test_a_failed_look_in_a_folder_on_the_way_refuses_the_start_only_for_a_top_its_listing_would_refuse_by(
    tmp_path, linux_table, monkeypatch, home_lists_the_mounts_name
):
    """The table names another account's mount at ``bob/mnt``, where ``bob`` sits beside the user's home folder and the user may search but not list the folder that holds both, and the look at ``bob`` fails with EIO.

    Where the home folder lists both ``.anton`` and ``mnt`` byte for byte, a
    lookup of ``.anton`` there finds the entry ``.anton``, even if the home
    folder is ``bob``, so whether it is can't change the verdict. The gate
    asked about each top at an entry of a folder on the way before, looked
    at ``bob`` and refused the start. It now asks only about a top the
    folder's listing would refuse the way by, and the start goes on. Where
    the home folder doesn't list ``mnt``, a mount the table names there may
    sit on any entry of it, ``.anton`` included, if the home folder is
    ``bob``, so the failed look still refuses the start, naming ``bob``.
    """
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    top = way.bob / "mnt"
    top.mkdir()
    if home_lists_the_mounts_name:
        (way.home / "mnt").mkdir()
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookup_fails(monkeypatch, way.bob, errno.EIO)
    looks = _looks_at(monkeypatch, way.bob)

    if home_lists_the_mounts_name:
        _gate([])
        assert not looks
        return
    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == str(way.bob)
    assert refused.value.strerror == _refused_holder_unseen(holder=way.bob, top=top, folder="~/.anton")


@pytest.mark.parametrize(
    "case", ["listing-tells-them-apart", "held-with-no-look", "held-by-a-later-look", "only-the-look-tells"]
)
def test_a_failed_look_where_the_walk_ends_refuses_the_start_only_where_no_listing_or_other_top_decides(
    tmp_path, linux_table, monkeypatch, case
):
    """The walk of ``~/.anton`` ends in it, and the table names another account's mount below ``bob``, which sits beside the user's home folder where the user may search but not list the folder that holds both; the look at ``bob`` fails with EIO.

    With the mount at ``bob/x/mnt`` and a home folder that lists ``.anton``
    and ``x`` byte for byte, ``~/.anton`` is no ``bob/x`` whatever ``bob``
    is, so the gate looks at nothing of ``bob``'s, and the start goes on;
    it looked at ``bob`` before and refused the start. With another of that
    account's mounts inside ``~/.anton`` itself, which the table's path
    shows held with no look, that mount refuses the start, named, with the
    command that unmounts it; the gate looked at ``bob`` first before, and
    refused with words that say only to start anton again. Where the table
    spells that other mount's path ``hOME/.anton/sub``, which a disk that
    ignores case finds as ``~/.anton/sub``, only a look tells, and the look
    at ``hOME`` finds the home folder after the look at ``bob`` failed, so
    that mount refuses the start, named. With the mount at ``bob/x/mnt``
    and no ``x`` in the home folder, only the look at ``bob`` can tell, and
    the failed look refuses the start, naming ``bob``.
    """
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    top = way.bob / "x" / "mnt"
    top.mkdir(parents=True)
    tops = [top]
    if case == "listing-tells-them-apart":
        (way.home / "x").mkdir()
    inside = way.home / ".anton" / "sub"
    if case in ("held-with-no-look", "held-by-a-later-look"):
        inside.mkdir()
    if case == "held-with-no-look":
        tops.append(inside)
    if case == "held-by-a-later-look":
        inside = way.base / "hOME" / ".anton" / "sub"
        tops.append(inside)
    linux_table(_table(*(_fuse_line(40 + number, str(one), uid=os.getuid() + 1) for number, one in enumerate(tops))))
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookup_fails(monkeypatch, way.bob, errno.EIO)
    _lookups_find(monkeypatch, way.base / "hOME", way.home)
    looks = _looks_at(monkeypatch, way.bob)

    if case == "listing-tells-them-apart":
        _gate([])
        assert not looks
        return
    with pytest.raises(StartRefused) as refused:
        _gate([])

    if case in ("held-with-no-look", "held-by-a-later-look"):
        assert refused.value.filename == str(inside)
        assert refused.value.strerror == _refused_on_others_fuse(top=inside, folder="~/.anton")
        assert looks == ([] if case == "held-with-no-look" else [str(way.bob)])
        return
    assert refused.value.filename == str(way.bob)
    assert refused.value.strerror == _refused_holder_unseen(holder=way.bob, top=top, folder="~/.anton")


def test_a_failed_look_refuses_the_start_only_where_no_folders_walk_is_refused_by_a_mount(
    tmp_path, linux_table, monkeypatch
):
    """The gate can't tell whether another account's mount at ``bob/a/b/mnt`` sits inside ``~/.anton``, since its look at ``bob`` fails with EIO, while that account's other mount sits inside the ``.anton`` of the project ``--folder`` names.

    The gate refused the start at ``~/.anton``'s walk, with words that say
    to start anton again, which never helps while the project's mount
    stays. It now walks every folder before a failed look refuses the
    start, so the mount inside the project's ``.anton`` refuses it, named,
    with the command that unmounts it. The gate looks at ``bob`` once for
    the whole start, though each walk of ``~/.anton`` asks about it.
    """
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    project = way.base / "project"
    inside = project / ".anton" / "sub"
    inside.mkdir(parents=True)
    linux_table(
        _table(_fuse_line(40, str(way.top), uid=os.getuid() + 1), _fuse_line(41, str(inside), uid=os.getuid() + 1))
    )
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookup_fails(monkeypatch, way.bob, errno.EIO)
    looks = _looks_at(monkeypatch, way.bob)

    with pytest.raises(StartRefused) as refused:
        _gate(["--folder", str(project)])

    assert refused.value.filename == str(inside)
    assert refused.value.strerror == _refused_on_others_fuse(top=inside, folder=project / ".anton")
    assert looks == [str(way.bob)]


def test_a_failed_look_on_the_way_gives_way_to_a_mount_the_folders_own_path_shows_inside_it(
    tmp_path, linux_table, monkeypatch
):
    """The walk of ``~/.anton`` stands in the home folder, which doesn't list ``mnt``, where the table names another account's mount at ``bob/mnt`` beside it in a folder the user may search but not list, and the look at ``bob`` fails with EIO; that account's other mount sits inside ``~/.anton`` itself.

    The failed look ended the walk, and the gate refused the start with
    words that say only to start anton again, while the mount inside
    ``~/.anton``, which the folder's own path shows with no look, stays. It
    now refuses the start by that mount, named, with the command that
    unmounts it.
    """
    from anton.utils.private_dir import StartRefused

    way = _bobs_mount_off_the_way(tmp_path, monkeypatch)
    beside = way.bob / "mnt"
    beside.mkdir()
    inside = way.home / ".anton" / "sub"
    inside.mkdir()
    linux_table(
        _table(_fuse_line(40, str(beside), uid=os.getuid() + 1), _fuse_line(41, str(inside), uid=os.getuid() + 1))
    )
    _listing_of(monkeypatch, way.base, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    _lookup_fails(monkeypatch, way.bob, errno.EIO)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == str(inside)
    assert refused.value.strerror == _refused_on_others_fuse(top=inside, folder="~/.anton")


@pytest.mark.parametrize("look", ["works", "fails"])
@pytest.mark.parametrize("way", ["spelled-out", "past-a-dotdot"])
def test_another_accounts_mount_inside_where_the_users_link_leads_refuses_the_start_before_any_look_off_the_way(
    tmp_path, linux_table, monkeypatch, look, way
):
    """``~/.anton`` is the user's link to ``X/SHARE/u/anton`` on a disk that ignores case, where the user may search ``X/SHARE`` but not list it, and another account's mounts sit at ``X/share/bob`` and ``X/SHARE/u/anton/sub``.

    The walk stands in ``X/SHARE``, whose next name ``u`` may be the entry
    ``bob`` sits on if ``X/SHARE`` is ``X/share``, which only a look at
    ``X/share`` tells. The path the walk is walking holds the second mount
    by the table's own path, which refuses the start whatever that look
    shows. The gate made the look first: where it worked, it refused by
    ``bob``, whose unmount leaves the start refused by the second mount, and
    where it failed with EIO, it refused with words that say only to start
    anton again. It now takes the second mount before any look, names it,
    and looks at nothing of ``X/share``, as cowork's and cowork-server's
    gates do. Where the link's text is ``X/SHARE/u/past/../anton`` and
    ``past`` is the user's link to ``Y/deep``, the path leads to
    ``Y/anton``, which the names joined as they read don't show, so the gate
    takes no mount by them, and the look still tells.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "h" / "home"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    share = base / "X" / "SHARE"
    (share / "bob").mkdir(parents=True)
    bob = base / "X" / "share" / "bob"
    inside = share / "u" / "anton" / "sub"
    inside.mkdir(parents=True)
    if way == "spelled-out":
        (home / ".anton").symlink_to(share / "u" / "anton")
    else:
        (base / "Y" / "deep").mkdir(parents=True)
        (base / "Y" / "anton").mkdir()
        (share / "u" / "past").symlink_to(base / "Y" / "deep")
        (home / ".anton").symlink_to(f"{share}/u/past/../anton")
    linux_table(_table(_fuse_line(40, str(bob), uid=os.getuid() + 1), _fuse_line(41, str(inside), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, bob, inside)
    _lookups_find(monkeypatch, base / "X" / "share", share)
    _listing_of(monkeypatch, share, PermissionError(errno.EACCES, os.strerror(errno.EACCES)))
    if look == "fails":
        _lookup_fails(monkeypatch, base / "X" / "share", errno.EIO)
    looks = _looks_at(monkeypatch, base / "X" / "share")

    with pytest.raises(StartRefused) as refused:
        _gate([])

    if way == "spelled-out":
        assert refused.value.filename == str(inside)
        assert refused.value.strerror == _refused_on_others_fuse(top=inside, folder="~/.anton")
        assert looks == []
        return
    assert looks == [str(base / "X" / "share")]
    if look == "works":
        assert refused.value.filename == str(bob)
        assert refused.value.strerror == _refused_by_the_listing(top=bob, folder="~/.anton")
        return
    assert refused.value.filename == str(base / "X" / "share")
    assert refused.value.strerror == _refused_holder_unseen(holder=base / "X" / "share", top=bob, folder="~/.anton")


def test_another_accounts_fuse_mount_on_another_entry_the_folder_lists_lets_the_start_go_on(start_here, linux_table):
    """A name the folder lists byte for byte is that entry, so another account's mount on its own folder beside ``~/.anton``, such as ``~/shared``, whose name the folder lists too, lets the start go on."""
    (start_here.home / "shared").mkdir()
    linux_table(_table(_fuse_line(40, str(start_here.home / "shared"), uid=os.getuid() + 1)))

    _gate([])


def test_another_accounts_fuse_mount_in_a_folder_whose_name_only_starts_with_dot_anton_lets_the_start_go_on(
    start_here, linux_table, monkeypatch
):
    """The table names another account's mount at ``~/.antonx/mnt``, in a folder beside ``~/.anton`` whose name starts with ``.anton``.

    The gate compares the two paths a name at a time, and the home folder
    lists ``.anton`` and ``.antonx`` byte for byte, so ``~/.antonx`` is no
    folder at, above or inside ``~/.anton``, and the start goes on, with no
    look at the mount. A gate that took a top for one a folder holds by its
    path's text alone would refuse this start.
    """
    top = start_here.home / ".antonx" / "mnt"
    top.mkdir(parents=True)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, top)

    _gate([])


def test_a_dot_anton_not_made_yet_beside_another_accounts_fuse_mount_refuses_the_start(start_here, linux_table):
    """A name the folder doesn't list, such as ``~/.anton`` before anton made it, may be another spelling of the entry another account's mount sits on, so the start is refused, naming the mount.

    The gate looked the name up before on a filesystem it took for one
    that finds entries by their listed names alone, such as ext4, since
    the name was no case variant of the mount's own. The refusal names the
    ``.anton`` by its full path in the command that makes it, never by
    ``~``, which the quoted command would make a folder of.
    """
    from anton.utils.private_dir import StartRefused

    (start_here.home / ".anton" / "memory").rmdir()
    (start_here.home / ".anton").rmdir()
    top = start_here.home / "shared"
    top.mkdir()
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_by_the_listing(
        top=top, folder="~/.anton", missing=start_here.home / ".anton"
    )


def test_the_refusal_beside_another_accounts_mount_says_to_make_a_dot_anton_not_made_yet_and_the_start_then_goes_on(
    tmp_path, linux_table, monkeypatch
):
    """anton run in a folder such as ``/tmp``, whose ``.anton`` isn't made yet, beside another account's AppImage mount at ``/tmp/.mount_x``.

    The refusal said only to unmount the mount with sudo, or to ask an
    administrator to, which a standard user can do neither of, though
    making ``/tmp/.anton`` lets the start go on: the listing then shows it.
    The refusal now also says to make it, with the command that does, and
    the start goes on once it is made.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    (home / ".anton").mkdir(parents=True)
    shared = base / "tmp"
    top = shared / ".mount_x"
    top.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(shared)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_by_the_listing(
        top=top, folder=shared / ".anton", missing=shared / ".anton"
    )
    command = refused.value.strerror.rsplit("(", 1)[1].split(")", 1)[0]
    assert shlex.split(command) == ["mkdir", str(shared / ".anton")]
    subprocess.run(shlex.split(command), check=True)

    _gate([])


def test_a_users_dot_anton_link_into_tmp_that_dangles_beside_another_accounts_mount_refuses_and_says_to_make_its_folder(
    tmp_path, linux_table, monkeypatch
):
    """A ``~/.anton`` that is the user's link to ``/tmp/anton-home``, which a reboot emptied, beside another account's AppImage mount at ``/tmp/.mount_x``.

    ``/tmp`` lists no ``anton-home`` then, so the start is refused, naming
    the mount, and the refusal says to make the folder the link leads to,
    by its full path, after which the start goes on.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    home.mkdir()
    shared = base / "tmp"
    top = shared / ".mount_x"
    top.mkdir(parents=True)
    (home / ".anton").symlink_to(shared / "anton-home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_by_the_listing(top=top, folder="~/.anton", missing=shared / "anton-home")
    command = refused.value.strerror.rsplit("(", 1)[1].split(")", 1)[0]
    assert shlex.split(command) == ["mkdir", str(shared / "anton-home")]
    subprocess.run(shlex.split(command), check=True)

    _gate([])


@pytest.mark.parametrize("variant", [".anton.", ".anton ", ".antón"])
def test_a_folder_that_lists_both_spellings_byte_for_byte_keeps_a_name_apart_from_another_accounts_mount(
    start_here, linux_table, monkeypatch, variant
):
    """A folder that lists both ``.anton`` and ``.anton.`` byte for byte keeps the dots at a name's end, so another account's mount on its own ``.anton.``, ``.anton `` or ``.antón`` lets the user's ``~/.anton`` start: none of them folds to ``.anton`` (`_fold_to_one_name`)."""
    home = start_here.home
    _listing_of(monkeypatch, home, sorted({*os.listdir(home), variant}))
    linux_table(_table(_fuse_line(40, str(home / variant), uid=os.getuid() + 1)))

    _gate([])


@pytest.mark.parametrize(
    ("one", "other", "folded"),
    [
        ("THEIRMOUNT", "theirmount", True),
        ("caf\u00e9", "cafe\u0301", True),
        ("\u03b1\u0345\u0301", "\u1fb4", True),
        ("STRASSE", "stra\u00dfe", True),
        ("m\u0131ne", "mine", True),
        ("M\u0131NE", "MINE", True),
        (".anton.", ".anton", False),
        (".ant\u00f3n", ".anton", False),
        (os.fsdecode(b"x\xff"), os.fsdecode(b"x\xff"), True),
        (os.fsdecode(b"X\xff"), os.fsdecode(b"x\xff"), False),
    ],
    ids=[
        "case",
        "unicode-form",
        "unicode-form-before-case",
        "case-fold",
        "dotless-i",
        "dotless-i-in-upper-case",
        "trailing-dot",
        "accent",
        "not-utf-8-same",
        "not-utf-8-case",
    ],
)
def test_two_names_fold_to_one_by_nfc_and_lower_upper_and_lower_case_and_bytes_that_arent_utf_8_only_as_they_are(
    one, other, folded
):
    """The gate's fold compares names as a disk that ignores case and Unicode's form may: NFC, then lower, upper and lower case, then NFC again, so a dotless i (U+0131), which is I in upper case, folds to i; a name that isn't valid UTF-8 is compared byte for byte.

    The first NFC matters where a name's marks come in another order than
    NFC's: alpha, the ypogegrammeni (U+0345) and the acute accent, in that
    order, is U+1FB4 to NFC, which puts the accent first and composes the
    three. Upper case turns the ypogegrammeni into an iota, so with no NFC
    before it, the iota would come before the accent in that spelling and
    after it in U+1FB4's, and the two would fold apart.
    """
    from anton.utils import private_dir

    assert private_dir._fold_to_one_name(one, other) is folded
    assert private_dir._fold_to_one_name(other, one) is folded


class _NameFoldFixture(BaseModel):
    """What Python gave for the start gate's fold of each code point its Unicode version assigns, and the names ``str.casefold`` takes as one name after NFC (tests/fixtures/name-fold.json, which tests/fixtures/make-name-fold.py writes).

    cowork's and cowork-server's repositories hold the same fixture, written
    by the same script, and cowork's test checks its TypeScript fold against
    it, so the three start gates take the same names for one name where the
    fixture's Unicode version and each runtime's own assign every code point
    of those names. A code point only the newer version assigns may fold
    another way in it, as U+A7DC folds to U+019B in Unicode 16.0, which
    Python 3.12's Unicode 15.0 leaves as it is.
    """

    #: The Python version that wrote it.
    python: str
    #: That Python's Unicode version.
    unicode: str
    #: The code points that Unicode version assigns, as ranges whose ends are both in.
    assigned: list[tuple[int, int]]
    #: Each code point whose fold isn't the code point itself, with its fold.
    folded: list[tuple[int, str]]
    #: Each set of names ``str.casefold`` takes as one name, after NFC.
    casefold_joins: list[list[str]] = Field(alias="casefoldJoins")


_NAME_FOLD_FIXTURE = _NameFoldFixture.model_validate_json(
    (Path(__file__).parent / "fixtures" / "name-fold.json").read_text(encoding="utf-8")
)


def _assigned_here(name: str) -> bool:
    """Whether this Python's Unicode version assigns every code point of ``name``."""
    return all(unicodedata.category(character) != "Cn" for character in name)


def test_the_start_gate_folds_every_assigned_code_point_as_the_fold_fixture_does():
    """The fixture holds the fold of every code point its Python's Unicode version assigns: NFC, then lower, upper and lower case, then NFC again.

    TypeScript's ``toLowerCase`` and ``toUpperCase`` give the same fold for
    each of them, so cowork's start gate, which folds a name that way, takes
    the same names for one name as this one, and so does cowork-server's. A
    code point one Unicode version leaves unassigned may fold another way in
    it, as U+A7DC, which Unicode 16.0 assigns, folds to U+019B there, so the
    gate's fold must give the fixture's fold for every code point the
    fixture's Unicode version and this Python's both assign.
    """
    from anton.utils import private_dir

    folds = dict(_NAME_FOLD_FIXTURE.folded)
    compared = [
        chr(number)
        for start, end in _NAME_FOLD_FIXTURE.assigned
        for number in range(start, end + 1)
        if _assigned_here(chr(number))
    ]

    differ = [
        f"{ord(character):04X}"
        for character in compared
        if private_dir._folded_name(character) != folds.get(ord(character), character)
    ]

    assert differ == []
    assert len(compared) > 280_000
    assert len(folds) > 2000


def test_the_start_gate_folds_to_one_name_each_set_of_names_the_fold_fixtures_str_casefold_joins():
    """The fixture's Python took each of these sets for one name by NFC and ``str.casefold``, such as the capital sharp s (U+1E9E) with ss, and the gate's fold must join each set whose code points this Python's Unicode version assigns too."""
    from anton.utils import private_dir

    sets = [names for names in _NAME_FOLD_FIXTURE.casefold_joins if all(_assigned_here(name) for name in names)]

    apart = [names for names in sets if not all(private_dir._fold_to_one_name(names[0], name) for name in names)]

    assert apart == []
    assert len(sets) > 1000


def test_the_start_gates_fold_joins_each_character_with_what_nfc_and_str_casefold_give_it():
    """The fold joins each code point with the string NFC and ``str.casefold`` give it, such as the capital sharp s (U+1E9E) with ss, and so every two code points that NFC and ``str.casefold`` take as one name.

    It joins a dotless i (U+0131) with i besides, which ``str.casefold``
    keeps apart.
    """
    from anton.utils import private_dir

    folds_by_casefold: dict[str, set[str]] = {}
    apart: list[str] = []
    for number in range(0x110000):
        character = chr(number)
        if unicodedata.category(character) in ("Cn", "Cs", "Co"):
            continue
        casefolded = unicodedata.normalize("NFC", character).casefold()
        folds_by_casefold.setdefault(casefolded, set()).add(private_dir._folded_name(character))
        if not private_dir._fold_to_one_name(character, casefolded):
            apart.append(f"{number:04X}")

    assert apart == []
    assert [casefolded for casefolded, folds in folds_by_casefold.items() if len(folds) > 1] == []
    assert "\u0131".casefold() != "i"
    assert private_dir._fold_to_one_name("\u0131", "i")
    assert private_dir._fold_to_one_name("\u0131", "I")
    assert not private_dir._fold_to_one_name(".anton.", ".anton")


#: Names a folder that ignores case but keeps both spellings lists byte for
#: byte, as a CIFS share mounted with nocase over a server that keeps case
#: does: each as the name on the way and the name of the entry another
#: account's mount sits on. A dotless i (U+0131) is I in upper case, so
#: ``mıne`` is ``MINE`` there, as ``mine`` is, and ``theırmount`` is
#: ``THEIRMOUNT``. Alpha, the ypogegrammeni (U+0345) and the acute accent, in
#: that order, is U+1FB4 once NFC puts the accent first.
_LISTED_NAMES_THAT_FOLD_TO_ONE = {
    "case": ("THEIRMOUNT", "theirmount"),
    "unicode-form": ("caf\u00e9", "cafe\u0301"),
    "unicode-form-before-case": ("\u03b1\u0345\u0301", "\u1fb4"),
    "dotless-i-in-the-mounts-name": ("mine", "m\u0131ne"),
    "dotless-i-on-the-way": ("the\u0131rmount", "theirmount"),
}


@pytest.mark.parametrize("names", _LISTED_NAMES_THAT_FOLD_TO_ONE.values(), ids=_LISTED_NAMES_THAT_FOLD_TO_ONE.keys())
def test_a_listed_name_that_folds_to_another_accounts_mounts_own_name_refuses_the_start(
    tmp_path, linux_table, monkeypatch, names
):
    """A folder that lists ``THEIRMOUNT`` and ``theirmount`` byte for byte may still find the entry another account's mount sits on by either name.

    A CIFS share mounted with nocase over a server that keeps case, or an
    ntfs3 disk mounted with nocase, lists both, and the kernel compares
    names there without case, so a lookup of ``THEIRMOUNT`` can find the
    ``theirmount`` entry and cross into that account's mount. The gate took
    a name the folder lists byte for byte as its own entry, and looked
    ``share/THEIRMOUNT`` up on the way to ``~/.anton``. A listed name that
    folds to a mount's own name (`_fold_to_one_name`) now refuses the
    start, naming the mount, before any lookup of either name. The fold
    took NFC and ``str.casefold`` before, which keeps a dotless i apart from
    i, so ``mine`` beside a mount on ``mıne`` let the start go on; it now
    takes lower, upper and lower case in turn, which joins them.
    """
    from anton.utils.private_dir import StartRefused

    on_the_way, theirs = names
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    home.mkdir()
    share = base / "share"
    top = share / theirs
    top.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    (home / ".anton").symlink_to(share / on_the_way / ".anton")
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _listing_of(monkeypatch, share, [on_the_way, theirs])
    _no_look_at_or_below(monkeypatch, share / on_the_way, top)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_by_the_listing(top=top, folder="~/.anton")


def test_another_accounts_fuse_mount_on_dot_anton_in_another_case_beside_the_users_refuses_the_start_where_the_folder_lists_both(
    start_here, linux_table, monkeypatch
):
    """A folder that lists both ``.anton`` and ``.Anton`` byte for byte may find either entry by either name, where it ignores case but keeps both spellings, so another account's mount on ``.Anton`` refuses the start of the user's ``~/.anton``, naming it."""
    from anton.utils.private_dir import StartRefused

    home = start_here.home
    top = home / ".Anton"
    _listing_of(monkeypatch, home, sorted({*os.listdir(home), ".Anton"}))
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, home / ".anton")

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_by_the_listing(top=top, folder="~/.anton")


def test_a_folder_the_way_spells_another_way_from_another_accounts_way_is_looked_at_where_its_folder_lists_both_names(
    tmp_path, linux_table, monkeypatch
):
    """The table names another account's mount at ``share/x/mnt``, a gated folder's path spells that folder ``SHARE/x``, and the folder above lists both ``SHARE`` and ``share`` byte for byte, as a nocase CIFS share over a server that keeps case can.

    The gate took two names the listing shows byte for byte for two
    entries, so it never looked at ``share`` and passed the gated folder
    with that mount inside it. Two names that fold to one name
    (`_fold_to_one_name`) are now looked at by device and inode, and the
    start is refused, naming the mount.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    top = base / "share" / "x" / "mnt"
    top.mkdir(parents=True)
    gated = base / "SHARE" / "x"
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, top)
    _listing_of(monkeypatch, base, sorted({*os.listdir(base), "SHARE", "share"}))
    _lookups_find(monkeypatch, base / "SHARE", base / "share")

    with pytest.raises(StartRefused) as refused:
        _gate_folder(gated)

    assert refused.value.filename == str(top)
    assert refused.value.strerror == _refused_on_others_fuse(top=top, folder=gated)


def test_two_names_a_folder_lists_that_fold_to_one_but_find_two_folders_let_the_start_go_on(
    tmp_path, linux_table, monkeypatch
):
    """The table names another account's mount at ``share/x/mnt``, a gated folder's path spells that folder ``SHARE/x``, and the folder above lists both ``SHARE`` and ``share`` byte for byte, as a disk that keeps case does, where they are two folders.

    The two names fold to one name (`_fold_to_one_name`), so the
    listing can't tell them apart, and the gate compares the two folders by
    device and inode. They differ, so ``SHARE/x`` holds no mount of that
    account's, and the start goes on, with no look below ``share``. A gate
    that took two such listed names for one entry without that look would
    refuse this user's every start.
    """
    base = Path(os.path.realpath(tmp_path))
    top = base / "share" / "x" / "mnt"
    top.mkdir(parents=True)
    users = base / "users-own"
    (users / "x").mkdir(parents=True)
    linux_table(_table(_fuse_line(40, str(top), uid=os.getuid() + 1)))
    _no_look_at_or_below(monkeypatch, base / "share" / "x")
    _listing_of(monkeypatch, base, ["SHARE", "share"])
    _lookups_find(monkeypatch, base / "SHARE", users)

    _gate_folder(base / "SHARE" / "x")


def test_a_top_inside_another_accounts_top_is_passed_over_and_the_outer_top_refuses_the_start(
    tmp_path, linux_table, monkeypatch
):
    """The table names another account's mount inside another account's mount.

    The gate may look at a folder on a top's way to tell whether the walk
    stands in it, which for the inner top would be a look on the outer
    mount, so it passes the inner top over, and the outer top refuses the
    start.
    """
    from anton.utils.private_dir import StartRefused

    base = Path(os.path.realpath(tmp_path))
    outer = base / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    linux_table(
        _table(_fuse_line(40, str(outer), uid=os.getuid() + 1), _fuse_line(41, str(inner), uid=os.getuid() + 2))
    )
    _no_look_at_or_below(monkeypatch, outer)

    with pytest.raises(StartRefused) as refused:
        _gate_folder(inner / ".anton")

    assert refused.value.strerror == _refused_on_others_fuse(top=outer, folder=inner / ".anton")


def _link_to_a_spelling_on_a_shared_folder(tmp_path: Path, monkeypatch, *, spelling: str) -> SimpleNamespace:
    """``~/.anton`` linked to ``shared/l1``, a link of another account's in a folder every account can write, whose text names ``vf/<spelling>``, while that account's FUSE mount sits on ``vf/theirmount``, the one entry ``vf`` lists.

    A guard fails the case on any lookup at or below ``vf/<spelling>``,
    which a filesystem that finds an entry by that spelling takes to the
    mounted entry.
    """
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(home)
    (base / "shared").mkdir()
    (base / "vf" / "theirmount").mkdir(parents=True)
    top = base / "vf" / "theirmount"
    alias = base / "vf" / spelling
    (base / "shared" / "l1").symlink_to(alias)
    (home / ".anton").symlink_to(base / "shared" / "l1")
    _no_look_at_or_below(monkeypatch, alias)
    return SimpleNamespace(base=base, top=top)


#: Names vfat finds ``theirmount`` by and doesn't list: with the dots at
#: its end dropped, its 8.3 short name, and the short name it gives with
#: ``nonumtail``, which holds no ``~``; and names Linux's casefolding finds
#: it by: with a zero-width joiner or a soft hyphen, which it ignores.
_LINK_SPELLINGS = {
    "trailing-dot": "theirmount.",
    "trailing-dots": "theirmount..",
    "short-name": "THEIRM~1",
    "short-name-without-a-tilde": "THEIRMOU",
    "zero-width-joiner": "their\u200dmount",
    "soft-hyphen": "theirmount\u00ad",
}


@pytest.mark.parametrize("spelling", _LINK_SPELLINGS.values(), ids=_LINK_SPELLINGS.keys())
@pytest.mark.parametrize("folder", ["home", "folder-option"])
def test_a_link_to_a_name_the_folder_doesnt_list_refuses_the_start_beside_another_accounts_mount_on_a_listed_entry(
    tmp_path, linux_table, monkeypatch, spelling, folder
):
    """A filesystem may find an entry by a name its folder doesn't list, so the gate's own lookup of such a name reached another account's mount on the entry it lists.

    Another account that can write a folder on the way, such as
    ``/srv/shared``, mounted its filesystem on ``vf/theirmount`` and linked
    its ``l1`` to ``vf/theirmount.``, ``vf/THEIRM~1`` or ``vf/THEIRMOU``,
    which vfat finds as ``theirmount``, or to ``vf/their<ZWJ>mount``,
    which a casefolded ext4 or tmpfs folder finds as ``theirmount``, since
    Linux's casefolding ignores that code point. The gate kept such a name
    where the table put ``vf`` on a filesystem it took for one that finds
    entries by their listed names alone, such as ext4 here, and its lookup
    waited on that account's program, as a real vfat run showed. Such a
    name now refuses the start, naming the mount, before any lookup.
    """
    from anton.utils.private_dir import StartRefused

    way = _link_to_a_spelling_on_a_shared_folder(tmp_path, monkeypatch, spelling=spelling)
    linux_table(
        _table(
            f"50 21 8:2 / {way.base / 'vf'} rw - ext4 /dev/sdb1 rw",
            _fuse_line(40, str(way.top), uid=os.getuid() + 1),
        )
    )
    if folder == "home":
        args, shown = [], "~/.anton"
    else:
        (way.base / "home" / ".anton").unlink()
        (way.base / "home" / ".anton").mkdir()
        args, shown = ["--folder", str(way.base / "shared" / "l1")], way.base / "shared" / "l1" / ".anton"

    with pytest.raises(StartRefused) as refused:
        _gate(args)

    assert refused.value.strerror == _refused_by_the_listing(
        top=way.top, folder=shown, missing=_in_one_line(way.base / "vf" / spelling)
    )


@pytest.mark.parametrize(
    "filesystems",
    [
        ("ext4",),
        ("xfs",),
        ("btrfs",),
        ("f2fs",),
        ("tmpfs",),
        ("overlay",),
        ("vfat",),
        ("fuse.sshfs",),
        ("tmpfs", "vfat"),
    ],
    ids=["ext4", "xfs", "btrfs", "f2fs", "tmpfs", "overlay", "vfat", "the-users-own-fuse", "vfat-on-tmpfs"],
)
def test_a_name_the_folder_doesnt_list_refuses_the_start_whatever_filesystem_the_table_puts_the_folder_on(
    tmp_path, linux_table, monkeypatch, filesystems
):
    """The gate reads no filesystem type to judge a name: on every filesystem, a name the folder doesn't list beside another account's mount refuses the start.

    It took Linux's own local filesystems, such as ext4, xfs, btrfs, f2fs
    or tmpfs, and overlayfs, for ones that find an entry by its listed name
    and its case variants alone, and looked such a name up there. A
    casefolded ext4, f2fs or tmpfs folder also finds an entry by its name
    with a code point its casefolding ignores, such as a zero-width
    joiner, and overlayfs takes a lower layer that finds entries by other
    names, such as a network share.
    """
    from anton.utils.private_dir import StartRefused

    way = _link_to_a_spelling_on_a_shared_folder(tmp_path, monkeypatch, spelling="their\u200dmount")
    # A FUSE mount at vf is the user's own.
    options = f"rw,user_id={os.getuid()},group_id={os.getgid()}"
    linux_table(
        _table(
            *(
                f"{50 + index} 21 0:{50 + index} / {way.base / 'vf'} rw - {fs} src {options if fs.startswith('fuse') else 'rw'}"
                for index, fs in enumerate(filesystems)
            ),
            _fuse_line(40, str(way.top), uid=os.getuid() + 1),
        )
    )

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.strerror == _refused_by_the_listing(
        top=way.top, folder="~/.anton", missing=_in_one_line(way.base / "vf" / "their\u200dmount")
    )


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

    done = _start_anton_in(project, home)

    assert done.returncode == 1, done.stdout + done.stderr
    shown_top = str(top).replace("\r", "?")
    assert done.stderr.splitlines()[-1] == f"{_refused_on_others_fuse(top=shown_top, folder=project / '.anton')}."


def _start_anton_in(folder: Path, home: Path) -> subprocess.CompletedProcess[str]:
    """Start the ``anton`` command in ``folder`` with the home ``home``, as a user does, and return how it ended.

    The terms are taken and analytics are off, so a start the gate lets go
    on runs with no prompt and sends nothing. A lookup that reached a mount
    of `fuse_mount_of_another_account`, which answers nothing, would hold
    the start until the timeout ends the case.
    """
    module, _, function = _console_entry().partition(":")
    start = f"import sys; sys.path.insert(0, {str(REPO)!r}); from {module} import {function}; {function}()"
    env = {**os.environ, "HOME": str(home), "ANTON_TERMS_CONSENT": "true", "ANTON_ANALYTICS_ENABLED": "false"}
    return subprocess.run(
        [sys.executable, "-E", "-s", "-P", "-c", start, "--no-update", "version"],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_on_linux_a_dot_anton_not_made_yet_beside_another_accounts_real_fuse_mount_refuses_the_start_by_the_listing(
    tmp_path, fuse_mount_of_another_account
):
    """A project folder with no ``.anton`` yet, where another account's real FUSE mount sits at ``theirmount``.

    The gate lists the project folder, which asks nothing of the mount,
    and finds no ``.anton`` there, so it can't tell that a lookup of
    ``.anton`` reaches no entry the mount sits on. The start is refused at
    once, by the listing, naming the mount and saying to make ``.anton``,
    and no lookup reaches the mount, which answers nothing.
    """
    home = tmp_path / "home"
    (home / ".anton").mkdir(parents=True)
    project = Path(os.path.realpath(tmp_path)) / "project"
    top = project / "theirmount"
    top.mkdir(parents=True)
    fuse_mount_of_another_account(top)

    done = _start_anton_in(project, home)

    assert done.returncode == 1, done.stdout + done.stderr
    refusal = _refused_by_the_listing(top=top, folder=project / ".anton", missing=project / ".anton")
    assert done.stderr.splitlines()[-1] == f"{refusal}."


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists every folder")
def test_on_linux_another_accounts_real_fuse_mount_further_down_a_folder_the_user_may_search_but_not_list_lets_the_start_go_on(
    tmp_path, fuse_mount_of_another_account
):
    """A ``/home`` of mode 0711, which the user may search but not list, with another account's real FUSE mount at ``someone-else/remote``.

    The walk's way and that account's way part at ``/home``, which the
    gate can't list, so it looks at ``someone-else``, which holds the mount
    and isn't on it, and compares it with the user's home by device and
    inode. The start goes on, and no lookup reaches the mount, which
    answers nothing.
    """
    homes = Path(os.path.realpath(tmp_path)) / "homes"
    home = homes / "me"
    (home / ".anton").mkdir(parents=True)
    top = homes / "someone-else" / "remote"
    top.mkdir(parents=True)
    fuse_mount_of_another_account(top)
    homes.chmod(0o311)
    try:
        done = _start_anton_in(home, home)
    finally:
        homes.chmod(0o755)

    assert done.returncode == 0, done.stdout + done.stderr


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
