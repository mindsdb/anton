"""The start's gate: on Linux, another account's FUSE mount at, above or inside ``~/.anton`` or a project's ``.anton`` refuses the start.

fusermount lets an account mount its own filesystem on a folder or a file it
can write, and with ``user_allow_other`` the user's processes then read what
that account's program serves, with whatever owner and mode it reports. The
CLI's start reads the mount table once, before anything looks a name up in
those folders, the settings' read of their ``.env`` files included, and
refuses the start when such a mount sits there. It asks nothing of the
mount's program, so a program that never answers can't hold it.
"""

from __future__ import annotations

import errno
import io
import json
import os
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
# gates, with anton in place of Cowork, so the tests spell them out.


def _refused_on_others_fuse(*, top: Path | str, folder: Path | str) -> str:
    return (
        f"anton won't start, because another account's FUSE mount at {top} sits at, above or inside {folder}, "
        f"which anton keeps private to you. Unmount it (sudo umount {top}), or ask an administrator to, then start "
        "anton again"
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

    def open_mount_table(path, *args, **kwargs):
        assert path == "/proc/self/mountinfo"
        reads.append(path)
        text = state["text"]
        if isinstance(text, OSError):
            raise text
        return io.StringIO(str(text))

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


def test_a_name_on_the_way_the_gate_cant_look_up_refuses_the_start(start_here, linux_table, monkeypatch):
    """A lookup that fails for another reason than a missing name, such as EIO, leaves the question open, so the start is refused."""
    from anton.utils.private_dir import StartRefused

    linux_table(_table(_fuse_line(40, "/mnt/theirs", uid=os.getuid() + 1)))
    real_lstat = os.lstat
    failing = str(start_here.home)

    def lstat_failing(path, *args, **kwargs):
        if str(path) == failing:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat_failing)

    with pytest.raises(StartRefused) as refused:
        _gate([])

    assert refused.value.errno == errno.EIO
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
    top = "/mnt/theirs" if top_at == "elsewhere" else str(project / ".anton" / "memory")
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


@pytest.mark.parametrize("error", [errno.EACCES, errno.EPERM], ids=["EACCES", "EPERM"])
def test_a_name_on_the_way_the_user_is_denied_ends_the_gates_walk(start_here, linux_table, monkeypatch, error):
    """EACCES and EPERM, a folder on the way the user may not search, end the walk where they stand, and the start goes on."""
    linux_table(_table(_fuse_line(40, "/mnt/theirs", uid=os.getuid() + 1)))
    real_lstat = os.lstat
    denied = str(start_here.home)

    def lstat_denied(path, *args, **kwargs):
        if str(path) == denied:
            raise PermissionError(error, os.strerror(error), str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat_denied)

    _gate([])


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


def test_a_path_with_more_links_than_the_kernel_follows_refuses_the_start(start_here, linux_table, monkeypatch):
    """A link loop on the way, such as ``~/.anton`` linked to itself, leaves the question open, so past 40 links, as the kernel gives up, the start is refused."""
    from anton.utils.private_dir import StartRefused

    anton_dir = start_here.home / ".anton"
    (anton_dir / "memory").rmdir()
    anton_dir.rmdir()
    anton_dir.symlink_to(".anton")
    linux_table(_table(_fuse_line(40, "/mnt/theirs", uid=os.getuid() + 1)))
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


# The child the next tests start. Before it imports anything of anton's, it
# makes every lookup that anton's code makes through ``os`` and ``open``
# inside the folders ``setup["folders"]`` names, or at or below the mount's
# top, end the process with exit code 3, and shows the gate a Linux mount
# table with another account's FUSE mount there. The interpreter's own
# lookups, such as the import system's, go through ``posix`` and aren't
# seen. ``setup["as_on_linux"]`` says where anton runs as on Linux off
# Linux: ``"whole"`` for the whole process, which the gate refuses before
# anything else runs, or ``"gate"`` for the gate alone, with `is_anton_dir`
# as on Linux, so the rest of a start the gate lets go on runs as on this
# system. On Linux, ``"gate"`` changes nothing.
_CHILD = textwrap.dedent(
    """
    import builtins, io, json, os, sys
    from types import SimpleNamespace

    setup = json.loads(sys.argv[1])
    sys.path.insert(0, setup["repo"])
    inside = [os.path.join(folder, "") for folder in setup["folders"]]
    top = setup["top"]

    def guarded_path(path):
        if isinstance(path, int):
            return None
        path = os.path.join(os.getcwd(), os.fsdecode(path))
        if path == top or path.startswith(top + "/") or any(path.startswith(folder) for folder in inside):
            return path
        return None

    def guard(owner, name):
        real = getattr(owner, name)

        def call(path, *args, **kwargs):
            if owner is builtins and path == "/proc/self/mountinfo":
                return io.StringIO(setup["table"])
            if kwargs.get("dir_fd") is None and guarded_path(path) is not None:
                sys.stderr.write(f"LOOKUP {name} {path}\\n")
                sys.stderr.flush()
                os._exit(3)
            return real(path, *args, **kwargs)

        setattr(owner, name, call)

    for name in ("stat", "lstat", "open", "listdir", "scandir", "readlink", "access", "chmod", "mkdir",
                 "unlink", "rmdir", "rename", "replace"):
        guard(os, name)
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
