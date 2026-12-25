"""A project's ``.anton`` opens only for the user who runs anton.

It holds the project's memory, conversation records and ``.env``. On macOS and
Linux the folder is 0700, new or existing. On Windows its owner must be the
user, Administrators or SYSTEM, and it gets an access list that removes
inherited access before private writes. The global ``~/.anton`` keeps the
profile's list. What an older folder already holds is checked before anything
reads it. The last tests check the owner and the list on a real Windows runner.
"""

from __future__ import annotations

import errno
import fnmatch
import json
import logging
import os
import re
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.utils.private_dir import _windows_probe_owner_sid, make_private_dir, write_private_text
from anton.workspace import Workspace, append_env_flag

_posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX owners and modes")

#: Named as text for mocking the platform branch.
_HELPER = "anton.utils.private_dir"

#: Older development builds left this marker. It is repository data now.
_MARKER = ".owner-only-acl"

#: The marker the one-time walk leaves in a project's .anton; cowork-server
#: reads and writes the same name and body.
_TREE_MARKER = ".private-tree-checked"
#: A marker's body, as cowork and cowork-server write it.
_MARKER_BODY = '{"tightenedAt": "2026-01-01T00:00:00.000Z"}\n'

#: The user, as the Windows tests below name them.
_USER = "S-1-5-21-1-2-3-1001"
#: An account that is neither the user, Administrators nor SYSTEM.
_STRANGER = "S-1-5-21-9-9-9-1002"

#: The owner-only list for the user, as anton writes it and ``icacls /save``
#: reads it back: protected, with full control for SYSTEM, Administrators and
#: the user, and nothing else. cowork-server builds the same list.
_OWNER_ONLY_SDDL = f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})"
#: A list a folder inherits, as from ``C:\\``, with a read grant for Users.
_INHERITED_SDDL = f"D:AI(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)(A;OICIID;FA;;;{_USER})(A;OICIID;0x1200a9;;;BU)"

#: Users, Authenticated Users and Everyone: a rule for any of them lets
#: another local account in.
_BROAD_SIDS = {"S-1-5-32-545", "S-1-5-11", "S-1-1-0"}


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    yield
    os.umask(old)


# ── macOS and Linux ─────────────────────────────────────────────────────────


@_posix_only
def test_a_new_anton_folder_is_private_and_its_project_keeps_its_mode(tmp_path, umask_022):
    project = tmp_path / "project"

    Workspace(project).initialize(private=True)

    assert _mode(project / ".anton") == 0o700
    # The project is the user's folder, not anton's: created with the default mode.
    assert _mode(project) == 0o755


@_posix_only
def test_an_existing_anton_folder_is_made_private(tmp_path, umask_022):
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir(mode=0o755)
    os.chmod(anton_dir, 0o755)
    note = anton_dir / "note.md"
    note.write_text("kept")
    os.chmod(note, 0o644)

    Workspace(tmp_path).initialize(private=True)

    assert _mode(anton_dir) == 0o700
    # Files are private because their folder is; their own modes stay.
    assert _mode(note) == 0o644
    assert note.read_text() == "kept"


@_posix_only
def test_the_link_refusing_initialize_makes_anton_private_too(tmp_path, umask_022):
    Workspace(tmp_path).initialize(refuse_links=True, private=True)

    assert _mode(tmp_path / ".anton") == 0o700


@_posix_only
def test_a_saved_secret_creates_a_private_anton_folder(tmp_path, umask_022):
    Workspace(tmp_path).set_secret("ANTON_TEST_PRIVATE_KEY", "value")

    assert _mode(tmp_path / ".anton") == 0o700
    assert _mode(tmp_path / ".anton" / ".env") == 0o600
    os.environ.pop("ANTON_TEST_PRIVATE_KEY", None)


@_posix_only
def test_a_linked_private_project_is_refused_without_changing_its_target(tmp_path, umask_022):
    target = tmp_path / "elsewhere"
    target.mkdir()
    os.chmod(target, 0o755)
    project = tmp_path / "project"
    project.mkdir()
    (project / ".anton").symlink_to(target, target_is_directory=True)

    with pytest.raises(PermissionError):
        Workspace(project).initialize(private=True)

    assert _mode(target) == 0o755
    assert not (target / "memory").exists()


@_posix_only
@pytest.mark.parametrize("mode", [0o755, 0o777])
def test_an_anton_folder_another_account_owns_keeps_its_mode(tmp_path, give_to_another_account, umask_022, mode):
    """A real owner: a stubbed uid would read as a filesystem that records none.

    At 0777 the test file anton makes there reports this user, which shows the
    filesystem records owners, so the other account's ownership is real.
    """
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, mode)
    give_to_another_account(anton_dir)

    with pytest.raises(PermissionError, match="belongs to another account"):
        Workspace(tmp_path).initialize(private=True)

    assert not (anton_dir / ".env").exists()
    assert _mode(anton_dir) == mode
    assert os.listdir(anton_dir) == []


@_posix_only
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root owns past every owner check")
def test_a_folder_root_owns_is_refused_with_a_message_naming_root(monkeypatch):
    """One ``sudo anton`` can leave root's files in ~/.anton; the message says so rather than "another account"."""
    roots = Path("/usr/share")
    if os.stat(roots).st_uid != 0:
        pytest.skip(f"{roots} is not root's here")
    # Nothing may change it, whoever runs this.
    monkeypatch.setattr(os, "fchmod", _refuse_chmod(errno.EPERM))

    with pytest.raises(PermissionError, match="belongs to root, as running anton with sudo can leave it"):
        make_private_dir(path=roots)


@_posix_only
def test_a_filesystem_that_records_no_owner_is_used_with_a_warning(tmp_path, monkeypatch, caplog, umask_022):
    """A VirtualBox shared folder or a CIFS share without ``uid=`` reports one
    foreign uid for every entry, a file anton has just made included. A stubbed
    uid does exactly that. No mode protects such a folder, so refusing would
    stop the user and no reader."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, 0o755)
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    other_uid = os.getuid() + 1
    monkeypatch.setattr(os, "getuid", lambda: other_uid)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        workspace = Workspace(tmp_path)
        workspace.initialize(private=True)

    assert _mode(anton_dir) == 0o755
    assert workspace.load_env() == {"ANTON_TEST_KEPT": "1"}
    assert [
        (r.levelno, getattr(r, "event", None), getattr(r, "reason", None)) for r in caplog.records if r.name == _HELPER
    ] == [(logging.WARNING, "private_folder_modes_not_kept", "owner_not_kept")]
    # The one-time walk ran too, comparing no owners, and left its marker.
    assert sorted(os.listdir(anton_dir)) == [".env", ".private-tree-checked", "anton.md", "artifacts", "memory"]


@_posix_only
def test_a_foreign_folder_no_file_can_be_made_in_is_refused(tmp_path, monkeypatch):
    """The test file can't be made, so nothing shows the owner is unrecorded."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, 0o555)
    other_uid = os.getuid() + 1
    monkeypatch.setattr(os, "getuid", lambda: other_uid)
    try:
        with pytest.raises(PermissionError, match="belongs to another account"):
            make_private_dir(path=anton_dir)
    finally:
        os.chmod(anton_dir, 0o755)


def _refuse_chmod(code):
    def fchmod(fd, mode):
        raise OSError(code, os.strerror(code))

    return fchmod


def _ignore_chmod(fd, mode):
    """WSL's /mnt/c, exFAT and SMB report success and keep the old mode."""


_NO_MODES_ERRNOS = sorted({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


@_posix_only
@pytest.mark.parametrize(
    ("fchmod", "reason"),
    [*((_refuse_chmod(code), errno.errorcode[code]) for code in _NO_MODES_ERRNOS), (_ignore_chmod, "mode_not_kept")],
)
def test_initialize_carries_on_where_the_filesystem_keeps_no_modes(
    tmp_path, monkeypatch, caplog, umask_022, fchmod, reason
):
    """No mode protects a folder there, so refusing would stop the user and no reader."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, 0o755)
    monkeypatch.setattr(os, "fchmod", fchmod)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        workspace = Workspace(tmp_path)
        workspace.initialize(private=True)
        workspace.set_secret("TEST_KEY", "value")

    assert (anton_dir / ".env").is_file()
    assert _mode(anton_dir) == 0o755
    assert [
        (r.levelno, getattr(r, "event", None), getattr(r, "reason", None)) for r in caplog.records if r.name == _HELPER
    ] == [(logging.WARNING, "private_folder_modes_not_kept", reason)]


@_posix_only
@pytest.mark.parametrize("code", [errno.EIO, errno.ENOSPC, errno.EROFS, errno.EACCES])
def test_a_chmod_error_that_says_nothing_about_modes_is_raised(tmp_path, monkeypatch, umask_022, code):
    """A failing disk or a full one is not a filesystem without modes; the folder stays 0755."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, 0o755)
    monkeypatch.setattr(os, "fchmod", _refuse_chmod(code))

    with pytest.raises(OSError) as raised:
        Workspace(tmp_path).initialize(private=True)

    assert raised.value.errno == code
    # A chmod by descriptor names nothing, so the error names the folder.
    assert raised.value.filename == str(anton_dir)
    assert not (anton_dir / ".env").exists()


@_posix_only
@pytest.mark.parametrize("code", [errno.EMFILE, errno.EIO])
def test_a_folder_that_could_not_be_opened_is_not_reported_as_refused(tmp_path, monkeypatch, code):
    """EMFILE or EIO says nothing about the folder, so it raises as itself."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, 0o755)

    def cannot_open(*args, **kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(f"{_HELPER}.opened_dir_nofollow", cannot_open)

    with pytest.raises(OSError) as raised:
        make_private_dir(path=anton_dir)

    assert raised.value.errno == code


@_posix_only
def test_a_folder_swapped_in_after_the_check_keeps_its_mode(tmp_path, monkeypatch, umask_022):
    """The folder lstat saw is moved away, and another is put at its name before the open."""
    from anton.utils import private_dir

    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    os.chmod(anton_dir, 0o755)
    swapped = tmp_path / "swapped"
    swapped.mkdir()
    os.chmod(swapped, 0o755)
    real_open = private_dir.opened_dir_nofollow

    @contextmanager
    def swap_then_open(parent, parts, **kwargs):
        anton_dir.rename(tmp_path / "original")
        swapped.rename(anton_dir)
        with real_open(parent, parts, **kwargs) as fd:
            yield fd

    monkeypatch.setattr(private_dir, "opened_dir_nofollow", swap_then_open)

    assert make_private_dir(path=anton_dir) is False

    assert _mode(anton_dir) == 0o755
    assert _mode(tmp_path / "original") == 0o755


@_posix_only
def test_initialize_takes_an_existing_folder_whose_mkdir_reports_another_error(tmp_path, monkeypatch):
    """Some systems answer EROFS or EACCES, not EEXIST, for a folder that exists on a read-only mount."""
    Workspace(tmp_path).initialize(private=True)

    def read_only(path, mode=0o777, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system", str(path))

    monkeypatch.setattr(os, "mkdir", read_only)

    actions = Workspace(tmp_path).initialize(private=True)

    assert actions == [f"Created {tmp_path / '.anton'}"]


def test_a_file_at_the_anton_name_still_fails_initialize(tmp_path):
    (tmp_path / ".anton").write_text("not a folder")

    with pytest.raises(FileExistsError):
        Workspace(tmp_path).initialize(private=True)


@_posix_only
def test_posix_never_runs_icacls(tmp_path, monkeypatch):
    calls: list[Path] = []
    monkeypatch.setattr(f"{_HELPER}._apply_owner_only_acl", lambda *, path: calls.append(path))

    Workspace(tmp_path).initialize(private=True)
    Workspace(tmp_path).set_secret("ANTON_TEST_PRIVATE_KEY", "value")
    os.environ.pop("ANTON_TEST_PRIVATE_KEY", None)

    assert calls == []
    assert not (tmp_path / ".anton" / _MARKER).exists()


# ── Windows, with icacls replaced ───────────────────────────────────────────


def _save_as_icacls(argv: list[str], sddl: str) -> None:
    """Write the file an ``icacls <folder> /save <file>`` call names as icacls does: the folder's name, then ``sddl``, in UTF-16."""
    Path(argv[3]).write_bytes(f"{Path(argv[1]).name}\r\n{sddl}\r\n".encode("utf-16-le"))


def _restored(argv: list[str]) -> tuple[str, str]:
    """The folder an ``icacls /restore`` call sets the list of, and that list, from the file it reads.

    The file names the folder in the parent the call gives, then holds its
    list. Read during the call: the apply removes the file once it returns.
    """
    name, sddl = Path(argv[3]).read_bytes().decode("utf-16-le").split("\r\n")[:2]
    return os.path.join(argv[1], name), sddl


@pytest.fixture
def icacls_calls(monkeypatch):
    """Run the Windows branch, recording each icacls call that sets a list instead of making it.

    ``icacls /save`` writes the list the folder has, as Windows would: the
    one the last ``/restore`` call gave it, or else one it inherits
    (`_INHERITED_SDDL`). Those reads are not recorded. A ``/restore`` call is
    recorded with the folder it sets and the list it gives that folder, as
    ``folder`` and ``sddl`` beside its keyword arguments (`_restored`).
    """
    monkeypatch.setattr(f"{_HELPER}._IS_WINDOWS", True)
    calls: list[tuple[list[str], dict]] = []
    result = {"returncode": 0}
    lists: dict[str, str] = {}

    def fake_run(argv, **kwargs):
        if "/save" in argv:
            _save_as_icacls(argv, lists.get(argv[1], _INHERITED_SDDL))
            return subprocess.CompletedProcess(argv, 0)
        folder, sddl = _restored(argv) if "/restore" in argv else (None, None)
        calls.append((argv, {**kwargs, "folder": folder, "sddl": sddl}))
        if isinstance(result["returncode"], BaseException):
            raise result["returncode"]
        if result["returncode"] == 0 and folder is not None:
            lists[folder] = sddl
        return subprocess.CompletedProcess(argv, result["returncode"])

    # Libraries imported by the CLI use the real subprocess module as well.
    acl_subprocess = SimpleNamespace(**vars(subprocess))
    acl_subprocess.run = fake_run
    monkeypatch.setattr(f"{_HELPER}.subprocess", acl_subprocess)
    # Only the apply is recorded: the system folder, the user's SID, each
    # owner and the current list are read elsewhere. Every entry is the user's,
    # and the volume records who made a file, as NTFS does.
    monkeypatch.setattr(f"{_HELPER}._system32", lambda: "C:\\Windows\\System32")
    monkeypatch.setattr(f"{_HELPER}._current_user_sid", lambda: _USER)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: _USER)
    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", lambda *, folder, st: _USER)
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: False)
    return calls, result


def _assert_owner_only_call(call: tuple[list[str], dict], folder: Path) -> None:
    """One icacls call replaced ``folder``'s list, whose read held no deny entry, with the owner-only one."""
    argv, kwargs = call
    assert argv[0].lower() == "c:\\windows\\system32\\icacls.exe"
    assert argv[1:3] == [str(folder.parent), "/restore"]
    assert argv[4:] == ["/L", "/Q"]
    assert kwargs["folder"] == str(folder)
    assert kwargs["sddl"] == _OWNER_ONLY_SDDL
    assert not kwargs.get("shell")


def test_windows_reapplies_the_acl_before_each_private_write(tmp_path, icacls_calls):
    calls, _ = icacls_calls
    workspace = Workspace(tmp_path)
    workspace.initialize(private=True)
    workspace.initialize(private=True)
    workspace.set_secret("ANTON_TEST_PRIVATE_KEY", "value")
    os.environ.pop("ANTON_TEST_PRIVATE_KEY", None)

    assert len(calls) == 3
    for call in calls:
        _assert_owner_only_call(call, tmp_path / ".anton")
    assert not (tmp_path / ".anton" / _MARKER).exists()


def test_windows_acl_setup_preserves_repository_metadata_bytes(tmp_path, icacls_calls):
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    ignore = anton_dir / ".gitignore"
    original = "# café\n.env*\n".encode("cp1252")
    ignore.write_bytes(original)
    old_marker = anton_dir / _MARKER
    old_marker.write_bytes(b"previous release")

    Workspace(tmp_path).initialize(private=True)

    assert len(calls) == 1
    assert ignore.read_bytes() == original
    assert old_marker.read_bytes() == b"previous release"


def test_windows_leaves_the_home_anton_folder_to_the_profiles_list(tmp_path, monkeypatch, icacls_calls):
    """~/.anton sits in the profile, whose list already shuts out other standard accounts."""
    import io

    from rich.console import Console

    from anton.chat import _persist_first_run_done

    calls, _ = icacls_calls
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    Workspace(home).initialize(private=True)
    Workspace(home).set_secret("ANTON_TEST_PRIVATE_KEY", "value")
    os.environ.pop("ANTON_TEST_PRIVATE_KEY", None)
    _persist_first_run_done(Console(file=io.StringIO()), SimpleNamespace(first_run_done=False))

    assert calls == []
    assert (home / ".anton" / "anton.md").is_file()
    assert not (home / ".anton" / _MARKER).exists()


def _current_list(monkeypatch, sddl: str | None) -> None:
    """Make the first ``icacls /save`` give the folder's list as ``sddl``, after the folder's name; None when it can't read it.

    Each later save, such as the apply's read-back, reads the list the last
    ``icacls /restore`` set (`icacls_calls`).
    """
    from anton.utils import private_dir

    real_save = private_dir._save_own_list
    saves: list[Path] = []

    def save(*, path, saved):
        saves.append(path)
        if len(saves) > 1:
            return real_save(path=path, saved=saved)
        if sddl is None:
            return None
        saved.write_bytes(f"{path.name}\r\n{sddl}\r\n".encode("utf-16-le"))
        return saved.read_bytes()

    monkeypatch.setattr(f"{_HELPER}._save_own_list", save)


def test_windows_grants_the_user_by_sid_and_not_owner_rights(tmp_path, icacls_calls, monkeypatch):
    """OWNER RIGHTS means whoever owns the folder. A folder made from an
    elevated terminal is owned by Administrators; the user keeps access by SID.

    os.mkdir(mode=0o700) gives a folder it creates SYSTEM, Administrators and
    OWNER RIGHTS since Python 3.12.4: the owner-only list replaces that list whole.
    """
    calls, _ = icacls_calls
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: "S-1-5-32-544")
    _current_list(monkeypatch, "D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)")

    Workspace(tmp_path).make_anton_dir_private()

    _assert_owner_only_call(calls[-1], tmp_path / ".anton")
    assert "OW" not in calls[-1][1]["sddl"] and "S-1-3-4" not in calls[-1][1]["sddl"]


def test_windows_the_owner_only_list_replaces_every_grant_and_keeps_the_folders_deny_entries(
    tmp_path, icacls_calls, monkeypatch
):
    """A grant to another account goes, whoever added it, and so does OWNER RIGHTS.

    The folder's own plain deny entries stay, first, since they only take
    access away; an inherited one goes with the list it came from, and so
    does an object deny entry, as in cowork and cowork-server.
    """
    calls, _ = icacls_calls
    _current_list(
        monkeypatch,
        "D:PAI(D;OICI;0x2;;;S-1-5-21-9-9-9-1500)(D;OICIID;0x2;;;S-1-5-21-9-9-9-1501)"
        "(OD;OICI;0x2;bf967aba-0de6-11d0-a285-00aa003049e2;;S-1-5-21-9-9-9-1502)"
        f"(A;OICI;FA;;;OW)(A;OICI;0x1200a9;;;LS)(A;OICI;FA;;;{_USER})(A;OICIID;0x1200a9;;;BU)",
    )

    Workspace(tmp_path).make_anton_dir_private()

    [(_, kwargs)] = calls
    assert kwargs["sddl"] == (
        f"D:PAI(D;OICI;0x2;;;S-1-5-21-9-9-9-1500)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})"
    )


@pytest.mark.parametrize("mark", [b"", b"\xff\xfe"], ids=["no-byte-order-mark", "byte-order-mark"])
def test_windows_the_file_icacls_restores_from_keeps_the_folders_name_as_icacls_saved_it(
    tmp_path, icacls_calls, monkeypatch, mark
):
    """Only the list in the saved file changes, so ``/restore`` reads a file in the form icacls itself writes."""

    restored: list[bytes] = []

    def save(*, path, saved):
        # The read-back after the apply finds the list the restore set.
        saved.write_bytes(
            restored[-1] if restored else mark + f"{path.name}\r\n{_INHERITED_SDDL}\r\n".encode("utf-16-le")
        )
        return saved.read_bytes()

    def run(argv):
        if "/restore" in argv:
            restored.append(Path(argv[3]).read_bytes())
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(f"{_HELPER}._save_own_list", save)
    monkeypatch.setattr(f"{_HELPER}._run_system_tool", run)

    Workspace(tmp_path).make_anton_dir_private()

    assert restored == [mark + f".anton\r\n{_OWNER_ONLY_SDDL}\r\n".encode("utf-16-le")]


def test_the_file_icacls_restores_a_list_from_sits_in_the_profile_whatever_temp_says(tmp_path, monkeypatch):
    """TEMP is the environment's to set, and it can sit where another account could change the list file before icacls reads it."""
    import tempfile

    from anton.utils.private_dir import _list_file

    profile = tmp_path / "profile"
    profile.mkdir()
    configured = tmp_path / "configured-temp"
    configured.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: profile))
    monkeypatch.setattr(tempfile, "tempdir", str(configured))

    with _list_file() as saved:
        assert saved.parent.parent == profile
        assert list(configured.iterdir()) == []

    assert list(profile.iterdir()) == []


def test_windows_a_restore_that_exits_0_and_changes_nothing_refuses_the_folder_and_leaves_no_marker(
    tmp_path, icacls_calls, monkeypatch
):
    """icacls can report success for a list it didn't set, so the apply reads the list back before it counts it applied."""
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / _TREE_MARKER).write_text(_MARKER_BODY)

    def run(argv, **_kwargs):
        if "/save" in argv:
            _save_as_icacls(argv, _INHERITED_SDDL)
        else:
            calls.append((argv, {}))
        return subprocess.CompletedProcess(argv, 0)

    acl_subprocess = SimpleNamespace(**vars(subprocess))
    acl_subprocess.run = run
    monkeypatch.setattr(f"{_HELPER}.subprocess", acl_subprocess)

    with pytest.raises(PermissionError, match="the folder's list did not change"):
        Workspace(tmp_path).make_anton_dir_private()

    assert len(calls) == 1
    assert not [name for name in os.listdir(anton_dir) if name.startswith(_TREE_MARKER)]


def test_windows_a_list_it_cannot_read_back_after_the_restore_refuses_the_folder_and_leaves_no_marker(
    tmp_path, icacls_calls, monkeypatch
):
    """The apply counts only once the list it set reads back as owner-only, so a list it can't read back refuses the folder."""
    from anton.utils import private_dir

    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / _TREE_MARKER).write_text(_MARKER_BODY)
    real_save = private_dir._save_own_list
    saves: list[Path] = []

    def save(*, path, saved):
        saves.append(path)
        return real_save(path=path, saved=saved) if len(saves) == 1 else None

    monkeypatch.setattr(f"{_HELPER}._save_own_list", save)

    with pytest.raises(PermissionError, match="its list could not be read back"):
        Workspace(tmp_path).make_anton_dir_private()

    assert len(calls) == 1
    assert not [name for name in os.listdir(anton_dir) if name.startswith(_TREE_MARKER)]


def test_windows_a_list_it_cannot_read_refuses_the_folder_before_any_change(tmp_path, icacls_calls, monkeypatch):
    """The list that replaces it keeps the folder's deny entries, so it is built only from a list anton read."""
    calls, _ = icacls_calls
    _current_list(monkeypatch, None)

    with pytest.raises(PermissionError, match="its current list could not be read"):
        Workspace(tmp_path).make_anton_dir_private()

    assert calls == []


@pytest.mark.parametrize(
    ("owner", "accepted"),
    [(_USER, True), ("S-1-5-32-544", True), ("S-1-5-18", True), (_STRANGER, False)],
)
def test_windows_accepts_only_the_user_administrators_or_system_as_owner(
    tmp_path, icacls_calls, monkeypatch, owner, accepted
):
    """C:\\src lets any account create C:\\src\\app\\.anton first, and its owner keeps full control."""
    calls, _ = icacls_calls
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: owner)
    workspace = Workspace(tmp_path)

    if accepted:
        workspace.initialize(private=True)
        assert len(calls) == 1
        assert (tmp_path / ".anton" / ".env").is_file()
    else:
        with pytest.raises(PermissionError, match="belongs to another account"):
            workspace.initialize(private=True)
        assert calls == []
        assert not (tmp_path / ".anton" / ".env").exists()


def test_windows_refuses_when_the_users_sid_is_unknown(tmp_path, icacls_calls, monkeypatch):
    """Without the user's SID no owner can be checked, and a list without it would lock the user out."""
    calls, _ = icacls_calls
    monkeypatch.setattr(f"{_HELPER}._current_user_sid", lambda: None)

    with pytest.raises(PermissionError, match="current Windows account"):
        Workspace(tmp_path).initialize(private=True)

    assert calls == []
    assert not (tmp_path / ".anton" / ".env").exists()


def test_windows_refuses_a_folder_swapped_while_the_list_was_applied(tmp_path, icacls_calls, monkeypatch):
    """Before the list lands the folder keeps its inherited list, so another account could swap in a junction."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    def swap(*, path, user_sid, st):
        anton_dir.rename(tmp_path / "original")
        anton_dir.symlink_to(elsewhere, target_is_directory=True)

    monkeypatch.setattr(f"{_HELPER}._apply_owner_only_acl", swap)

    with pytest.raises(PermissionError, match="is a link, or changed"):
        Workspace(tmp_path).initialize(private=True)

    assert os.listdir(elsewhere) == []


@pytest.mark.parametrize(("tag", "refused"), [(0xA0000003, True), (0xA000000C, True), (0x9000601A, False)])
def test_windows_refuses_only_a_link_or_junction_reparse_tag(tmp_path, icacls_calls, monkeypatch, tag, refused):
    """A junction and a symbolic link redirect the name; a OneDrive placeholder's cloud tag doesn't."""
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    real_lstat = os.lstat

    def tagged(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.fspath(path) != str(anton_dir):
            return st
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_ino=st.st_ino,
            st_dev=st.st_dev,
            st_uid=st.st_uid,
            st_nlink=st.st_nlink,
            st_reparse_tag=tag,
        )

    monkeypatch.setattr(os, "lstat", tagged)
    workspace = Workspace(tmp_path)

    if refused:
        with pytest.raises(PermissionError, match="is a link"):
            workspace.make_anton_dir_private()
        assert calls == []
    else:
        workspace.make_anton_dir_private()
        assert len(calls) == 1


def test_windows_refuses_an_entry_another_account_owns(tmp_path, icacls_calls, monkeypatch):
    """An older .anton under C:\\src may hold a .env another account planted there."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").write_text("PYTHONPATH=C:\\planted\n")
    monkeypatch.setattr(
        f"{_HELPER}._windows_owner_sid",
        lambda *, path, follow: _STRANGER if Path(path).name == ".env" else _USER,
    )
    with pytest.raises(PermissionError, match=r"\.env belongs to another account"):
        Workspace(tmp_path).initialize(private=True)

    # Refused before initialize wrote anything.
    assert sorted(os.listdir(anton_dir)) == [".env"]


def _owner_unreadable_for(name: str):
    """`_windows_owner_sid` as Windows answers for a folder another account locked down."""

    def owner_sid(*, path, follow):
        if Path(path).name == name:
            raise OSError(errno.EACCES, "Access is denied")
        return _USER

    return owner_sid


def test_windows_names_a_folder_whose_owner_it_cannot_read(tmp_path, icacls_calls, monkeypatch):
    """A bare "Access is denied" names neither the folder nor the case."""
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_unreadable_for(".anton"))

    with pytest.raises(PermissionError, match="could not read who owns .*may belong to another account") as raised:
        make_private_dir(path=anton_dir, windows_acl=True)

    assert str(anton_dir) in str(raised.value)
    assert calls == []


def test_windows_names_an_entry_whose_owner_it_cannot_read(tmp_path, icacls_calls, monkeypatch):
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").write_text("PYTHONPATH=C:\\planted\n")
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_unreadable_for(".env"))

    with pytest.raises(PermissionError, match=re.escape(f"could not read who owns {os.path.join('.anton', '.env')}")):
        Workspace(tmp_path).initialize(private=True)


def test_windows_leaves_an_owner_only_list_alone(tmp_path, icacls_calls, monkeypatch):
    """Applying the list again rewrites every entry below, scratchpad venvs included."""
    calls, _ = icacls_calls
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: True)
    workspace = Workspace(tmp_path)

    workspace.initialize(private=True)
    workspace.set_secret("TEST_KEY", "value")

    assert calls == []
    assert (tmp_path / ".anton" / ".env").is_file()


#: The owner-only list for `_USER`, the first of the SDDL rows below. cowork's
#: ``sddlIsOwnerOnly`` and cowork-server's ``sddl_is_owner_only`` give the same
#: answer as `_sddl_is_owner_only` for each of these rows, and their own tests
#: pin each row. They differ on some lists no row here holds, where anton's
#: check fails and theirs may pass, for example a callback entry written
#: without a condition, a deny entry with an empty rights field, or a list
#: flag anton doesn't know (`_sddl_is_owner_only`).
_OWNER_ONLY = f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})"

#: The account-domain SID of the machine the SDDL cases below run on: the
#: user (`_USER`) is one of its accounts.
_MACHINE = "S-1-5-21-1-2-3"


@pytest.fixture
def machine_sid(monkeypatch):
    """Read `_MACHINE` as this machine's account-domain SID, which only Windows can give, so LA and LG can name its accounts."""
    monkeypatch.setattr(f"{_HELPER}._machine_account_domain_sid", lambda: _MACHINE)


@pytest.mark.parametrize(
    ("sddl", "user_sid", "expected"),
    [
        (_OWNER_ONLY, _USER, True),
        (f"D:AI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})", _USER, False),
        (f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})(A;OICIID;0x1200a9;;;BU)", _USER, False),
        ("D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)", _USER, False),
        ("D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;LA)", "S-1-5-21-1-2-3-500", True),
        # The owner-only list replaces every other grant, whoever added it.
        (
            f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})(A;OICI;0x1200a9;;;S-1-5-21-9-9-9-1500)",
            _USER,
            False,
        ),
        (f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})(A;OICI;FA;;;OW)", _USER, False),
        (
            f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})"
            "(OA;OICI;FA;bf967aba-0de6-11d0-a285-00aa003049e2;;S-1-5-21-9-9-9-1500)",
            _USER,
            False,
        ),
        # A deny entry only takes rights away, so it may name anyone.
        (
            f"D:PAI(D;OICI;FA;;;S-1-5-21-9-9-9-1500)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})",
            _USER,
            True,
        ),
        # A lesser grant to one of the three gives no other account anything.
        (f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})(A;;0x1200a9;;;{_USER})", _USER, True),
        # NP stops the grant one level down, which gives no other account anything.
        (f"D:PAI(A;OICINP;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})", _USER, True),
        # Windows writes full control as FA; a hex mask does not count.
        (f"D:PAI(A;OICI;0x1f01ff;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})", _USER, False),
        # SYSTEM and Administrators by their SIDs rather than the aliases Windows writes.
        (f"D:PAI(A;OICI;FA;;;S-1-5-18)(A;OICI;FA;;;S-1-5-32-544)(A;OICI;FA;;;{_USER})", _USER, True),
        # An entry with a condition sits in parentheses of its own, and could hold
        # for any account. The list is read whole, so it fails the check wherever
        # it sits, whether it allows or denies.
        (
            f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})(XA;OICI;FA;;;WD;(Member_of {{SID(WD)}}))",
            _USER,
            False,
        ),
        (
            f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})"
            "(ZA;OICI;FA;bf967aba-0de6-11d0-a285-00aa003049e2;;WD;(Member_of {SID(WD)}))",
            _USER,
            False,
        ),
        (
            f"D:PAI(XA;OICI;FA;;;WD;(Member_of {{SID(WD)}}))(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})",
            _USER,
            False,
        ),
        (
            f"D:PAI(XD;OICI;FA;;;WD;(Member_of {{SID(WD)}}))(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})",
            _USER,
            False,
        ),
    ],
)
def test_an_owner_only_list_is_read_from_its_sddl(machine_sid, sddl, user_sid, expected):
    """Protected, nothing inherited, full control for SYSTEM, Administrators
    and the user, and no grant to anyone else, OWNER RIGHTS included."""
    from anton.utils.private_dir import _sddl_is_owner_only

    assert _sddl_is_owner_only(sddl=sddl, user_sid=user_sid) is expected


@pytest.mark.parametrize(
    ("sddl", "expected"),
    [
        (f".anton\r\n{_OWNER_ONLY}\r\n", True),
        (_OWNER_ONLY + "(A;;0x1200a9;;;LS)", False),
        (_OWNER_ONLY.replace("D:PAI", "D:PAI(D;OICI;0x2;;;LS)"), True),
        (_OWNER_ONLY.replace(_USER, _STRANGER), False),
        # Flags are two-letter tokens: "CIOI" grants both and inherits, "OICIIO" is inherit-only.
        (_OWNER_ONLY.replace("(A;OICI;FA;;;SY)", "(A;CIOI;FA;;;SY)"), True),
        (_OWNER_ONLY.replace("(A;OICI;FA;;;SY)", "(A;OICIIO;FA;;;SY)"), False),
        ("not an access list", False),
    ],
)
def test_an_owner_only_list_is_read_from_what_icacls_saves(sddl, expected):
    from anton.utils.private_dir import _sddl_is_owner_only

    assert _sddl_is_owner_only(sddl=sddl, user_sid=_USER) is expected


@pytest.mark.parametrize("alias", ["OW", "LS", "NS", "AU", "BU", "WD", "CO", "IU"])
def test_a_grant_to_any_alias_but_the_three_owners_is_not_owner_only(alias):
    """SDDL writes these accounts and groups by alias. None is SYSTEM,
    Administrators or the user, so each leaves the list to the apply, which
    writes none of them, and the next check passes."""
    from anton.utils.private_dir import _sddl_is_owner_only

    assert _sddl_is_owner_only(sddl=f"{_OWNER_ONLY}(A;OICI;0x1200a9;;;{alias})", user_sid=_USER) is False


@pytest.mark.parametrize(
    "current",
    [
        "",
        _INHERITED_SDDL,
        "D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)",
        f"D:PAI(D;OICI;0x2;;;LS)(A;OICI;0x1200a9;;;LS)(A;OICI;FA;;;{_USER})(XA;;FA;;;WD;(Member_of {{SID(BA)}}))",
    ],
)
def test_the_owner_only_list_passes_its_own_check(current):
    """Otherwise every start would apply it again, and walk .anton again."""
    from anton.utils.private_dir import _sddl_is_owner_only, owner_only_sddl

    built = owner_only_sddl(current=current, user_sid=_USER)

    assert _sddl_is_owner_only(sddl=f".anton\r\n{built}\r\n", user_sid=_USER) is True


#: Entries with a condition, as Windows writes them: a grant to Everyone
#: that holds for members of Administrators, its object form, and a deny;
#: and a callback deny, and a callback grant to SYSTEM, written without
#: their condition, which are no plain deny and no plain grant. cowork and
#: cowork-server read those two by their kind and pass them.
_CONDITIONAL_ENTRIES = {
    "XA": "(XA;OICI;FA;;;WD;(Member_of {SID(BA)}))",
    "ZA": "(ZA;OICI;FA;bf967aba-0de6-11d0-a285-00aa003049e2;;WD;(Member_of {SID(BA)}))",
    "XD": "(XD;OICI;0x2;;;S-1-5-21-9-9-9-1500;(Member_of {SID(BU)}))",
    "XD-without-its-condition": "(XD;OICI;0x2;;;S-1-5-21-9-9-9-1500)",
    "XA-without-its-condition": "(XA;OICI;FA;;;SY)",
}


@pytest.mark.parametrize("kind", list(_CONDITIONAL_ENTRIES))
@pytest.mark.parametrize("where", ["before-the-owners", "after-the-owners"])
def test_a_list_with_an_entry_that_has_a_condition_is_not_owner_only_until_the_apply_drops_it(kind, where):
    """An entry with a condition could hold for any account, so the check fails on it wherever it sits.

    The list the apply writes from it holds no such entry, whether it
    allowed or denied, and passes the check, so the next start doesn't apply
    it again.
    """
    from anton.utils.private_dir import _sddl_is_owner_only, owner_only_sddl

    entry = _CONDITIONAL_ENTRIES[kind]
    grants = _OWNER_ONLY.removeprefix("D:PAI")
    sddl = f"D:PAI{entry}{grants}" if where == "before-the-owners" else f"{_OWNER_ONLY}{entry}"

    assert _sddl_is_owner_only(sddl=sddl, user_sid=_USER) is False
    built = owner_only_sddl(current=sddl, user_sid=_USER)
    assert built == _OWNER_ONLY
    assert _sddl_is_owner_only(sddl=f".anton\r\n{built}\r\n", user_sid=_USER) is True


@pytest.mark.parametrize(
    "sddl",
    [f"D:PAI(D;OICI;;;;WD){_OWNER_ONLY.removeprefix('D:PAI')}", f"D:PX{_OWNER_ONLY.removeprefix('D:PAI')}"],
    ids=["deny-with-no-rights", "unknown-list-flag"],
)
def test_a_list_only_anton_s_check_fails_gets_the_three_grants_once(sddl):
    """cowork's and cowork-server's checks pass these lists and anton's fails them; anton's apply then writes a list all three pass, so the applies don't alternate."""
    from anton.utils.private_dir import _sddl_is_owner_only, owner_only_sddl

    assert _sddl_is_owner_only(sddl=sddl, user_sid=_USER) is False
    built = owner_only_sddl(current=sddl, user_sid=_USER)
    assert built == _OWNER_ONLY
    assert _sddl_is_owner_only(sddl=built, user_sid=_USER) is True


@pytest.mark.parametrize("kind", ["XD", "XA"])
def test_a_plain_deny_entry_after_an_entry_with_a_condition_stays(kind):
    """The list is read whole, so a plain deny entry after an entry with a condition is kept like any other."""
    from anton.utils.private_dir import _sddl_is_owner_only, owner_only_sddl

    deny = "(D;OICI;0x2;;;S-1-5-21-9-9-9-1501)"
    current = f"D:AI{_CONDITIONAL_ENTRIES[kind]}{deny}(A;OICIID;0x1200a9;;;BU)"

    built = owner_only_sddl(current=current, user_sid=_USER)

    assert built == f"D:PAI{deny}(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_USER})"
    assert _sddl_is_owner_only(sddl=built, user_sid=_USER) is True


@pytest.mark.parametrize(
    "saved",
    [
        f"D:PAI(D;OICI;0x2;;;S-1-5-21-9-9-9-1500)(A;OICI;FA;;;{_USER}",
        f"D:PAI(XA;OICI;FA;;;WD;(Member_of {{SID(BA)}})(D;OICI;0x2;;;S-1-5-21-9-9-9-1500)(A;OICI;FA;;;{_USER})",
        f"D:PAI(A;OICI;FA;;;{_USER})junk",
        "",
        "S:",
    ],
    ids=["entry-never-closes", "condition-never-closes", "text-after-the-entries", "missing", "wrong-kind"],
)
def test_windows_a_list_it_cannot_read_whole_refuses_the_folder_before_any_change(
    tmp_path, icacls_calls, monkeypatch, saved
):
    """The apply keeps the folder's plain deny entries, so it never builds a list from one it read only in part."""
    calls, _ = icacls_calls
    _current_list(monkeypatch, saved)

    with pytest.raises(PermissionError, match="its current list could not be read whole"):
        Workspace(tmp_path).make_anton_dir_private()

    assert calls == []


@pytest.mark.parametrize(
    ("sid", "alias", "expected"),
    [
        ("S-1-5-21-1-2-3-500", "LA", True),
        ("S-1-5-21-1-2-3-501", "LG", True),
        ("S-1-5-21-1-2-3-1001", "LA", False),
        # A domain account with RID 500 or 501 is not the local one SDDL names LA or LG.
        ("S-1-5-21-9-9-9-500", "LA", False),
    ],
)
def test_an_owner_only_list_reads_the_users_sddl_alias(machine_sid, sid, alias, expected):
    """SDDL writes the built-in Administrator of this machine, as a CI runner runs, as LA."""
    from anton.utils.private_dir import _sddl_is_owner_only

    sddl = f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{alias})"
    assert _sddl_is_owner_only(sddl=sddl, user_sid=sid) is expected


@pytest.mark.parametrize("user", ["S-1-5-18", "S-1-5-32-544"], ids=["system", "administrators"])
def test_the_list_written_for_system_or_administrators_passes_as_windows_writes_it_back(user):
    """Windows writes SYSTEM back as SY and Administrators as BA, and a service runs as SYSTEM.

    The list holds no second grant for such a user, and the check reads the
    alias as the user, so the next start doesn't apply the list again.
    """
    from anton.utils.private_dir import _sddl_is_owner_only, owner_only_sddl

    built = owner_only_sddl(current=_INHERITED_SDDL, user_sid=user)

    assert built == "D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
    assert _sddl_is_owner_only(sddl="D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)", user_sid=user) is True


@pytest.mark.parametrize(
    ("user", "alias", "expected"),
    [("S-1-5-21-9-9-9-501", "LG", False), ("S-1-5-21-1-2-3-500", "LA", True)],
    ids=["domain-guest", "local-administrator"],
)
def test_a_read_grant_to_la_or_lg_counts_as_the_users_only_for_an_account_of_this_machine(
    machine_sid, user, alias, expected
):
    """LG on a domain user's folder grants this machine's Guest, another account, though the user's RID is 501 too."""
    from anton.utils.private_dir import _sddl_is_owner_only

    sddl = f"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{user})(A;OICI;0x1200a9;;;{alias})"
    assert _sddl_is_owner_only(sddl=sddl, user_sid=user) is expected


def test_la_and_lg_name_no_one_where_the_machines_sid_cannot_be_read(monkeypatch):
    """Without the machine's SID the alias can't be tied to the user, so it counts as another account."""
    from anton.utils.private_dir import _sddl_is_owner_only

    monkeypatch.setattr(f"{_HELPER}._machine_account_domain_sid", lambda: None)

    assert (
        _sddl_is_owner_only(sddl="D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;LA)", user_sid="S-1-5-21-1-2-3-500")
        is False
    )


def test_the_system_folder_comes_from_windows_and_not_the_environment(monkeypatch):
    """SystemRoot is the caller's to set, so a planted value must not choose which icacls runs."""
    import ctypes

    from anton.utils import private_dir

    def get_system_directory(buffer, size):
        buffer.value = "C:\\Real\\System32"
        return len(buffer.value)

    kernel32 = SimpleNamespace(GetSystemDirectoryW=get_system_directory)
    monkeypatch.setattr(
        f"{_HELPER}._win32",
        lambda: private_dir._Win32(
            ctypes=ctypes,
            kernel32=kernel32,
            advapi32=None,
            file_information=None,
            file_id_information=None,
            file_rename_information=None,
            file_basic_information=None,
        ),
    )
    monkeypatch.setenv("SystemRoot", "C:\\Planted")
    monkeypatch.setenv("windir", "C:\\Planted")
    private_dir._system32.cache_clear()
    try:
        assert private_dir._system_tool("icacls.exe") == "C:\\Real\\System32\\icacls.exe"
    finally:
        private_dir._system32.cache_clear()


@pytest.mark.parametrize(
    ("owner", "accepted"),
    [(_USER, True), ("S-1-5-32-544", True), ("S-1-5-18", True), (_STRANGER, False)],
)
def test_the_owners_a_private_folder_may_have(owner, accepted):
    from anton.utils.private_dir import _owner_is_accepted

    assert _owner_is_accepted(owner_sid=owner, user_sid=_USER) is accepted


@_posix_only
@pytest.mark.parametrize("outside", [True, False])
def test_windows_lists_a_linked_home_only_outside_the_profile(tmp_path, icacls_calls, monkeypatch, outside):
    """A home linked to another disk lands where the profile's list doesn't reach."""
    from anton.utils.private_dir import make_private_dir

    calls, _ = icacls_calls
    profile = tmp_path / "profile"
    target = (tmp_path / "other-disk" if outside else profile / "dotfiles") / "anton"
    target.mkdir(parents=True)
    profile.mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: profile)
    (profile / ".anton").symlink_to(target, target_is_directory=True)

    assert make_private_dir(path=profile / ".anton", follow_link=True)

    assert [kwargs["folder"] for _, kwargs in calls] == ([os.path.realpath(target)] if outside else [])


@_posix_only
@pytest.mark.parametrize("outside", [True, False])
def test_windows_refuses_a_linked_home_into_another_accounts_folder(tmp_path, icacls_calls, monkeypatch, outside):
    """Inside the profile or out, a junction into another account's folder is not the user's home."""
    from anton.utils.private_dir import make_private_dir

    calls, _ = icacls_calls
    profile = tmp_path / "profile"
    target = (tmp_path / "other-disk" if outside else profile / "dotfiles") / "anton"
    target.mkdir(parents=True)
    profile.mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: profile)
    (profile / ".anton").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(
        f"{_HELPER}._windows_owner_sid",
        lambda *, path, follow: _STRANGER if os.path.realpath(path) == os.path.realpath(target) else _USER,
    )

    with pytest.raises(PermissionError, match="belongs to another account"):
        make_private_dir(path=profile / ".anton", follow_link=True)

    assert calls == []


def _owner_for(name: str, owner: str):
    """`_windows_owner_sid` with ``owner`` for the entry called ``name``, and the user for the rest."""

    def owner_sid(*, path, follow):
        return owner if Path(path).name == name else _USER

    return owner_sid


def test_windows_the_walk_refuses_an_entry_another_account_owns_two_levels_down(tmp_path, icacls_calls, monkeypatch):
    """The walk runs once the owner-only list is on .anton, so no account can add an entry after it."""
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))

    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        Workspace(tmp_path).initialize(private=True)

    assert len(calls) == 1
    assert not (anton_dir / _TREE_MARKER).exists()


def test_windows_the_walk_names_an_entry_whose_owner_it_cannot_read(tmp_path, icacls_calls, monkeypatch):
    """Windows keeps only another account from reading an entry's owner."""
    _deep_file(tmp_path / ".anton")
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_unreadable_for("data.csv"))

    with pytest.raises(
        PermissionError, match=re.escape(f"could not read who owns {_DEEP}, so it may belong to another account")
    ):
        Workspace(tmp_path).initialize(private=True)


def test_windows_a_marker_another_account_owns_is_refused_by_the_walk(tmp_path, icacls_calls, monkeypatch):
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / _TREE_MARKER).write_text(_MARKER_BODY)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for(_TREE_MARKER, _STRANGER))

    with pytest.raises(
        PermissionError, match=re.escape(f"{os.path.join('.anton', _TREE_MARKER)} belongs to another account")
    ):
        Workspace(tmp_path).initialize(private=True)


def test_windows_a_marker_whose_owner_it_cannot_read_is_refused(tmp_path, icacls_calls, monkeypatch):
    """Another account could deny the user reading its owner, so that marker can't be told from the user's."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    shared = _deep_file(anton_dir)
    (anton_dir / _TREE_MARKER).write_text(_MARKER_BODY)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_unreadable_for(_TREE_MARKER))

    with pytest.raises(
        PermissionError,
        match=re.escape(
            f"could not read who owns {os.path.join('.anton', _TREE_MARKER)}, so it may belong to another account"
        ),
    ):
        Workspace(tmp_path).initialize(private=True)

    assert shared.read_text() == "kept\n"


def test_windows_the_walk_enters_no_junction(tmp_path, icacls_calls, monkeypatch):
    """A junction, like a link, counts by its own owner; what it leads to is not the walk's."""
    from anton.utils.private_dir import _long_path

    anton_dir = tmp_path / ".anton"
    junction = anton_dir / "artifacts" / "elsewhere"
    (junction / "theirs").mkdir(parents=True)
    (junction / "theirs" / "data.csv").write_text("x")
    real_lstat = os.lstat

    def tagged(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        # A real Windows walk reads each entry by its \\?\ path (`_long_path`).
        if os.fspath(path) not in (str(junction), str(_long_path(junction))):
            return st
        return SimpleNamespace(
            st_mode=st.st_mode,
            st_ino=st.st_ino,
            st_dev=st.st_dev,
            st_uid=st.st_uid,
            st_nlink=st.st_nlink,
            st_reparse_tag=0xA0000003,
        )

    monkeypatch.setattr(os, "lstat", tagged)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))

    Workspace(tmp_path).initialize(private=True)

    assert (anton_dir / _TREE_MARKER).is_file()


@pytest.mark.parametrize(
    ("path", "opened"),
    [
        ("C:\\src\\app\\.anton", "\\\\?\\C:\\src\\app\\.anton"),
        ("\\\\server\\share\\app\\.anton", "\\\\?\\UNC\\server\\share\\app\\.anton"),
        ("\\\\?\\C:\\src\\app\\.anton", "\\\\?\\C:\\src\\app\\.anton"),
    ],
)
def test_a_windows_path_is_opened_past_260_characters(path, opened):
    """The walk opens each entry with the prefix that lifts MAX_PATH, a share's path included."""
    from anton.utils.private_dir import _extended_windows_path

    assert _extended_windows_path(path) == opened


def _probe_cannot_be_made(*, folder, st):
    raise OSError(errno.EACCES, "Access is denied")


@pytest.mark.parametrize(
    ("probe", "refused"),
    [(lambda *, folder, st: _STRANGER, False), (lambda *, folder, st: _USER, True), (_probe_cannot_be_made, True)],
    ids=["share-reports-the-server-for-the-users-file-too", "users-file-is-the-users", "no-file-can-be-made"],
)
def test_windows_a_foreign_owner_is_tested_with_a_file_anton_makes(
    tmp_path, icacls_calls, monkeypatch, caplog, probe, refused
):
    """A non-domain SMB or NAS share reports the server's own SIDs as every owner, such as Samba's S-1-22-1-<uid>.

    On a network volume anton makes a file in the folder and reads its
    owner. Only when that file reports a foreign owner too does the volume
    record no creator, and the folder is used as it is, its entries and its
    walk with no owner compared. A file that reports the user's SID shows
    that the folder's foreign owner is real, and a folder where no file can
    be made is refused too. On a local volume anton makes no file and
    refuses the foreign owner.
    """
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    _deep_file(anton_dir)
    server_sid = "S-1-22-1-1000"
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: server_sid)
    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", probe)
    workspace = Workspace(tmp_path)

    if refused:
        with pytest.raises(PermissionError, match=r"\.anton belongs to another account"):
            with caplog.at_level(logging.WARNING, logger=_HELPER):
                workspace.initialize(private=True)
        assert [r for r in caplog.records if r.name == _HELPER] == []
    else:
        with caplog.at_level(logging.WARNING, logger=_HELPER):
            workspace.initialize(private=True)
        assert workspace.load_env() == {"ANTON_TEST_KEPT": "1"}
        assert (anton_dir / _TREE_MARKER).is_file()
        assert [
            (r.levelno, getattr(r, "event", None), getattr(r, "reason", None))
            for r in caplog.records
            if r.name == _HELPER
        ] == [(logging.WARNING, "private_folder_modes_not_kept", "owner_not_kept")]
    assert calls == []


@pytest.mark.parametrize(("probe", "refused"), [(_STRANGER, False), (_USER, True)])
def test_windows_an_entry_with_a_foreign_owner_is_tested_with_a_file_anton_makes(
    tmp_path, icacls_calls, monkeypatch, probe, refused
):
    """The same test for an entry whose folder is the user's: refused only where the user's own new file is the user's."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for(".env", _STRANGER))
    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", lambda *, folder, st: probe)
    workspace = Workspace(tmp_path)

    if refused:
        with pytest.raises(PermissionError, match=r"\.env belongs to another account"):
            workspace.initialize(private=True)
    else:
        workspace.initialize(private=True)
        assert workspace.load_env() == {"ANTON_TEST_KEPT": "1"}


@_posix_only
def test_windows_a_folder_swapped_for_a_link_before_the_file_anton_makes_is_refused(
    tmp_path, icacls_calls, monkeypatch
):
    """Another account that made .anton first can put a link to its own share at the name before that file is made.

    The file then lands on the share, which reports the server's SID for it
    as for every entry, so the folder is checked again afterwards: it must
    still be the one whose owner anton read.
    """
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").write_text("PYTHONPATH=C:\\planted\n")
    share = tmp_path / "their-share"
    share.mkdir()
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: _STRANGER)

    def made_through_the_link(*, folder, st):
        anton_dir.rename(tmp_path / ".anton-theirs")
        anton_dir.symlink_to(share, target_is_directory=True)
        return "S-1-22-1-1000"

    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", made_through_the_link)

    with pytest.raises(PermissionError, match="is a link, or changed while anton made it private"):
        Workspace(tmp_path).make_anton_dir_private()

    assert calls == []
    assert os.listdir(share) == []


_SERVER_SID = "S-1-22-1-1000"


@_posix_only
@pytest.mark.parametrize(
    ("case", "accepted"),
    [
        ("swap-back", False),
        ("swap-back-spoofing-the-serial", False),
        ("project-swapped-spoofing-the-serial", False),
        ("folder-on-the-share", True),
    ],
)
def test_windows_the_file_anton_makes_must_land_in_the_folder_it_checked(
    tmp_path, icacls_calls, monkeypatch, caplog, case, accepted
):
    """Another account that made .anton first swaps in a link to its share, and back, as each file anton makes is created.

    The file lands on the share, which reports the server's SID for it, and
    a share can report the local volume's serial. So the folder is held open
    while the file is made, it must be the folder anton checked, by its file
    ID, and the folder Windows names as the file's parent must be that one.
    On a share that records no owner the folder and the file are both there,
    and the folder is used as it is. Every folder here is on a network
    volume, the only place anton makes that file. Only the Win32 calls are
    stood in for: each handle answers for where its name led when it was
    opened.
    """
    import ctypes
    from ctypes import wintypes

    calls, _ = icacls_calls
    root = Path(os.path.realpath(tmp_path))
    share = root / "their-share"
    project = share / "app" if case == "folder-on-the-share" else root / "app"
    anton_dir = project / ".anton"
    anton_dir.mkdir(parents=True)
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    (share / "app" / ".anton").mkdir(parents=True, exist_ok=True)
    local_serial = os.lstat(root).st_dev & 0xFFFFFFFF
    share_serial = 0xDEADBEEF if case == "swap-back" else local_serial
    # The name swapped for a link, what the link leads to, and the CreateFileW
    # dispositions it is swapped for: CREATE_NEW (1) and OPEN_EXISTING (3).
    swapped, swapped_to, swapped_for = {
        "swap-back": (anton_dir, share, {1}),
        "swap-back-spoofing-the-serial": (anton_dir, share, {1}),
        "project-swapped-spoofing-the-serial": (project, share / "app", {1, 3}),
        "folder-on-the-share": (None, None, set()),
    }[case]

    @contextmanager
    def swapped_in(active):
        if not active:
            yield
            return
        theirs = swapped.with_name(swapped.name + "-theirs")
        swapped.rename(theirs)
        swapped.symlink_to(swapped_to, target_is_directory=True)
        try:
            yield
        finally:
            swapped.unlink()
            theirs.rename(swapped)

    class FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    class FileIdInformation(ctypes.Structure):
        _fields_ = [("VolumeSerialNumber", ctypes.c_ulonglong), ("FileId", ctypes.c_ubyte * 16)]

    opened: dict[int, Path] = {}

    def create_file(name, _access, _share_mode, _security, disposition, _flags, _template):
        path = Path(name)
        with swapped_in(disposition in swapped_for):
            if disposition == 1 or os.path.islink(path):
                # A new file, or a link opened as itself (FILE_FLAG_OPEN_REPARSE_POINT).
                resolved = Path(os.path.realpath(path.parent)) / path.name
            else:
                resolved = Path(os.path.realpath(path))
        handle = 100 + len(opened)
        opened[handle] = resolved
        return handle

    def file_information(handle, reference):
        path = opened[handle]
        st = os.lstat(path if os.path.lexists(path) else path.parent)
        information = reference._obj
        information.dwFileAttributes = (0x10 if stat.S_ISDIR(st.st_mode) else 0) | (
            0x400 if stat.S_ISLNK(st.st_mode) else 0
        )
        information.dwVolumeSerialNumber = share_serial if path.is_relative_to(share) else local_serial
        information.nFileIndexHigh = (st.st_ino >> 32) & 0xFFFFFFFF
        information.nFileIndexLow = st.st_ino & 0xFFFFFFFF
        return 1

    def final_path(handle, buffer, size, _flags):
        text = "\\Device\\Mup\\" + str(opened[handle])
        if len(text) >= size:
            return len(text) + 1
        buffer.value = text
        return len(text)

    win = SimpleNamespace(
        ctypes=SimpleNamespace(
            **vars(ctypes),
            WinError=lambda code=None: OSError(errno.EACCES, f"winerror {code}"),
            get_last_error=lambda: 0,
        ),
        kernel32=SimpleNamespace(
            CreateFileW=create_file,
            CloseHandle=lambda _handle: 1,
            GetFileInformationByHandle=file_information,
            GetFileInformationByHandleEx=lambda *_args: 0,
            GetFinalPathNameByHandleW=final_path,
        ),
        advapi32=None,
        file_information=FileInformation,
        file_id_information=FileIdInformation,
    )

    def owner_sid(*, path, follow):
        resolved = Path(os.path.realpath(path))
        if resolved.is_relative_to(share):
            return _SERVER_SID
        return _STRANGER if resolved.is_relative_to(anton_dir) else _USER

    monkeypatch.setattr(f"{_HELPER}._win32", lambda: win)
    # The real probe, which icacls_calls stands in for.
    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", _windows_probe_owner_sid)
    monkeypatch.setattr(
        f"{_HELPER}._handle_owner_sid",
        lambda *, win, handle, path: _SERVER_SID if opened[handle].is_relative_to(share) else _USER,
    )
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", owner_sid)
    workspace = Workspace(project)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        if accepted:
            workspace.initialize(private=True)
            assert workspace.load_env() == {"ANTON_TEST_KEPT": "1"}
        else:
            with pytest.raises(PermissionError, match=r"\.anton belongs to another account"):
                workspace.make_anton_dir_private()

    assert calls == []
    assert [getattr(r, "reason", None) for r in caplog.records if r.name == _HELPER] == (
        ["owner_not_kept"] if accepted else []
    )
    # Each case opened something on the share, so none passes by never reaching it.
    assert any(path.is_relative_to(share) for path in opened.values())


@_posix_only
@pytest.mark.parametrize("owned", ["folder", "entry"])
def test_windows_a_foreign_owner_on_a_local_volume_is_refused_with_no_file_made(
    tmp_path, icacls_calls, monkeypatch, caplog, owned
):
    """On NTFS the file anton would make inherits the folder's list, which the folder's owner controls.

    That owner could open the file and make itself its owner before anton
    read it, so the file would report the folder owner's SID, as on a share
    that records no owner. On a local volume anton makes no such file, and a
    folder or an entry another account owns is refused. Only the Win32 calls
    are stood in for, and the folder's owner has taken over any file made.
    """
    import ctypes
    from ctypes import wintypes

    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").write_text("PYTHONPATH=C:\\planted\n")
    st = os.lstat(anton_dir)

    class FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    class FileIdInformation(ctypes.Structure):
        _fields_ = [("VolumeSerialNumber", ctypes.c_ulonglong), ("FileId", ctypes.c_ubyte * 16)]

    dispositions: list[int] = []

    def create_file(_name, _access, _share_mode, _security, disposition, _flags, _template):
        dispositions.append(disposition)
        return 100 + len(dispositions)

    def file_information(_handle, reference):
        information = reference._obj
        information.dwFileAttributes = 0x10
        information.dwVolumeSerialNumber = st.st_dev & 0xFFFFFFFF
        information.nFileIndexHigh = (st.st_ino >> 32) & 0xFFFFFFFF
        information.nFileIndexLow = st.st_ino & 0xFFFFFFFF
        return 1

    def final_path(_handle, buffer, _size, _flags):
        buffer.value = "\\Device\\HarddiskVolume3\\src\\app\\.anton"
        return len(buffer.value)

    win = SimpleNamespace(
        ctypes=SimpleNamespace(
            **vars(ctypes),
            WinError=lambda code=None: OSError(errno.EACCES, f"winerror {code}"),
            get_last_error=lambda: 0,
        ),
        kernel32=SimpleNamespace(
            CreateFileW=create_file,
            CloseHandle=lambda _handle: 1,
            GetFileInformationByHandle=file_information,
            GetFileInformationByHandleEx=lambda *_args: 0,
            GetFinalPathNameByHandleW=final_path,
        ),
        advapi32=None,
        file_information=FileInformation,
        file_id_information=FileIdInformation,
        file_rename_information=None,
    )
    monkeypatch.setattr(f"{_HELPER}._win32", lambda: win)
    # The real probe, which icacls_calls stands in for.
    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", _windows_probe_owner_sid)
    monkeypatch.setattr(f"{_HELPER}._handle_owner_sid", lambda *, win, handle, path: _STRANGER)
    owner = _STRANGER if owned == "folder" else _USER
    monkeypatch.setattr(
        f"{_HELPER}._windows_owner_sid", lambda *, path, follow: _STRANGER if Path(path).name == ".env" else owner
    )
    refused = r"\.anton belongs to another account" if owned == "folder" else r"\.env belongs to another account"

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        with pytest.raises(PermissionError, match=refused):
            Workspace(tmp_path).make_anton_dir_private()

    # The folder was held open to read its volume, and no file was created (CREATE_NEW).
    assert dispositions and 1 not in dispositions
    assert [r for r in caplog.records if r.name == _HELPER] == []
    # A folder another account owns gets no list; the user's folder got it before its entries were read.
    assert len(calls) == (0 if owned == "folder" else 1)


@pytest.mark.parametrize(
    ("nt_path", "remote"),
    [
        ("\\Device\\Mup\\server\\share\\app\\.anton", True),
        ("\\device\\mup\\;LanmanRedirector\\;Z:0000000000012345\\server\\share\\.anton", True),
        ("\\Device\\HarddiskVolume3\\src\\app\\.anton", False),
        ("\\Device\\Mupper\\src\\.anton", False),
    ],
)
def test_only_a_network_volume_gets_the_file_anton_makes(nt_path, remote):
    """GetFinalPathNameByHandleW names every network volume, a mapped drive's included, under \\Device\\Mup."""
    from anton.utils.private_dir import _is_remote_nt_path

    assert _is_remote_nt_path(nt_path) is remote


@pytest.mark.parametrize("name", ["data.csv", ".env"], ids=["walk", "entries"])
def test_windows_an_owner_it_cannot_read_passes_where_the_volume_records_no_owner(
    tmp_path, icacls_calls, monkeypatch, name
):
    """On a share that reports the server's SIDs as every owner, a denied owner read tells no account's entry from another's, as on POSIX."""
    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    server_sid = "S-1-22-1-1000"

    def owner_sid(*, path, follow):
        if Path(path).name == name:
            raise OSError(errno.EACCES, "Access is denied")
        return server_sid

    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", owner_sid)
    monkeypatch.setattr(f"{_HELPER}._windows_probe_owner_sid", lambda *, folder, st: server_sid)
    workspace = Workspace(tmp_path)

    workspace.initialize(private=True)

    assert workspace.load_env() == {"ANTON_TEST_KEPT": "1"}
    assert (anton_dir / _TREE_MARKER).is_file()


_GONE = FileNotFoundError(errno.ENOENT, "The system cannot find the file specified")
_IO_ERROR = OSError(errno.EIO, "The request could not be performed because of an I/O device error")


@pytest.mark.parametrize(
    ("name", "cause", "refused"),
    [
        ("data.csv", _GONE, False),
        (".env", _GONE, False),
        ("data.csv", _IO_ERROR, True),
        (_TREE_MARKER, _IO_ERROR, True),
    ],
    ids=["gone-from-the-walk", "gone-from-the-entries", "another-error-in-the-walk", "another-error-at-the-marker"],
)
def test_windows_only_a_denied_owner_read_names_an_entry_as_another_accounts(
    tmp_path, icacls_calls, monkeypatch, name, cause, refused
):
    """An entry gone since it was listed passes, and leaves no marker, so the next start walks again.

    Any other error is no marker and stops the walk, which says to try again.
    """
    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    if name != "data.csv":
        (anton_dir / name).write_text(_MARKER_BODY if name == _TREE_MARKER else "ANTON_TEST_KEPT=1\n")

    def owner_sid(*, path, follow):
        if Path(path).name == name:
            raise cause
        return _USER

    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", owner_sid)
    if name == _TREE_MARKER:
        # The list is in place already, so the marker is read, as it isn't in a run that reapplies it.
        monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: True)
    workspace = Workspace(tmp_path)

    if refused:
        with pytest.raises(PermissionError, match=r"could not finish checking what \.anton holds .*Try again"):
            workspace.initialize(private=True)
        markers = {entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)}
        assert markers == ({_TREE_MARKER} if name == _TREE_MARKER else set())
    else:
        workspace.initialize(private=True)
        assert not (anton_dir / _TREE_MARKER).exists()
        monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: _USER)
        workspace.initialize(private=True)
        assert (anton_dir / _TREE_MARKER).is_file()


class _SharingViolation(PermissionError):
    """What ``ctypes.WinError(32)`` is on Windows: errno EACCES, with winerror 32 (ERROR_SHARING_VIOLATION)."""

    winerror = 32


@pytest.mark.parametrize(
    ("through_link", "cause"),
    [
        (False, _IO_ERROR),
        (
            False,
            _SharingViolation(
                errno.EACCES, "The process cannot access the file because it is being used by another process"
            ),
        ),
        (True, _IO_ERROR),
        (
            True,
            _SharingViolation(
                errno.EACCES, "The process cannot access the file because it is being used by another process"
            ),
        ),
    ],
    ids=["entry-io-error", "entry-sharing-violation", "link-target-io-error", "link-target-sharing-violation"],
)
def test_windows_an_entry_owner_read_that_fails_once_refuses_and_says_to_try_again(
    tmp_path, icacls_calls, monkeypatch, through_link, cause
):
    """An error reading a named entry's owner, or its link target's, says nothing about who owns it, so the folder isn't used as it is.

    The folder already has the owner-only list, so using it as it is would
    skip the one-time walk and leave a file another account planted deeper
    down. The next start reads the owner and walks.
    """
    import anton.cli as cli_mod

    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    env = anton_dir / ".env"
    if through_link:
        kept = tmp_path / "kept.env"
        kept.write_text("ANTON_TEST_KEPT=1\n")
        env.symlink_to(kept)
    else:
        env.write_text("ANTON_TEST_KEPT=1\n")
    failed: list[Path] = []

    def owner_sid(*, path, follow):
        if Path(path) == env and follow == through_link and not failed:
            failed.append(Path(path))
            raise cause
        return _USER

    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", owner_sid)
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )
    shown = os.path.join(".anton", ".env")
    checked = f"the file {shown} links to" if through_link else shown

    with pytest.raises(
        PermissionError, match=re.escape(f"anton could not finish checking {checked} (") + ".*Try again"
    ):
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))

    assert failed == [env]
    assert not [line for line in printed if "stays as it is" in line]
    assert not [entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)]
    assert cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir)) is True
    assert (anton_dir / _TREE_MARKER).is_file()


@pytest.mark.parametrize("folder", ["memory", "skills"])
def test_windows_a_folder_whose_listing_fails_once_refuses_and_says_to_try_again(
    tmp_path, icacls_calls, monkeypatch, folder
):
    """An entry left unlisted is an entry left unchecked, so the folder isn't used as it is.

    The folder already has the owner-only list, so using it as it is would
    skip the one-time walk and leave a file another account planted deeper
    down. The next start lists the folder and walks.
    """
    import anton.cli as cli_mod

    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    (anton_dir / "memory").mkdir()
    (anton_dir / "memory" / "lessons.md").write_text("x\n")
    (anton_dir / "skills" / "csv-summary").mkdir(parents=True)
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))
    listed = anton_dir / folder
    real_listdir, real_scandir = os.listdir, os.scandir
    failed: list[Path] = []

    def fail_once(path):
        if Path(os.fspath(path)) == listed and not failed:
            failed.append(listed)
            raise OSError(
                errno.EIO, "The request could not be performed because of an I/O device error", os.fspath(path)
            )

    def listdir(path="."):
        fail_once(path)
        return real_listdir(path)

    def scandir(path="."):
        fail_once(path)
        return real_scandir(path)

    monkeypatch.setattr(os, "listdir", listdir)
    # os.walk lists the skills with scandir.
    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )

    with pytest.raises(
        PermissionError,
        match=re.escape(f"anton could not finish checking what {os.path.join('.anton', folder)} holds (")
        + ".*Try again",
    ):
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))

    assert failed == [listed]
    assert not [line for line in printed if "stays as it is" in line]
    assert not [entry for entry in real_listdir(anton_dir) if entry.startswith(_TREE_MARKER)]
    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))


@pytest.mark.parametrize(
    ("entry", "reader"),
    [(".env", "lstat"), ("memory", "stat"), ("skills", "stat")],
    ids=["an-entrys-lstat", "the-memory-folders-stat", "the-skills-folders-stat"],
)
def test_windows_an_entry_that_fails_to_read_once_refuses_and_says_to_try_again(
    tmp_path, icacls_calls, monkeypatch, entry, reader
):
    """An error reading a named entry, or whether a folder to list is one, says nothing about who owns it.

    The folder already has the owner-only list, so using it as it is would
    skip the one-time walk and leave a file another account planted deeper
    down. The next start reads the entry and walks.
    """
    import anton.cli as cli_mod

    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    (anton_dir / ".env").write_text("ANTON_TEST_KEPT=1\n")
    (anton_dir / "memory").mkdir()
    (anton_dir / "memory" / "lessons.md").write_text("x\n")
    (anton_dir / "skills" / "csv-summary").mkdir(parents=True)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))
    read = anton_dir / entry
    real_reader = getattr(os, reader)
    failed: list[Path] = []

    def fail_once(path, *args, **kwargs):
        if Path(os.fspath(path)) == read and not failed:
            failed.append(read)
            raise OSError(
                errno.EIO, "The request could not be performed because of an I/O device error", os.fspath(path)
            )
        return real_reader(path, *args, **kwargs)

    monkeypatch.setattr(os, reader, fail_once)
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )

    with pytest.raises(
        PermissionError,
        match=re.escape(f"anton could not finish checking {os.path.join('.anton', entry)} (") + ".*Try again",
    ):
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))

    assert failed == [read]
    assert not [line for line in printed if "stays as it is" in line]
    assert not [name for name in os.listdir(anton_dir) if name.startswith(_TREE_MARKER)]
    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))


@pytest.mark.parametrize("when", ["before-the-list", "after-the-list"])
def test_windows_a_disk_error_refuses_the_folder_before_or_after_applying_the_list(
    tmp_path, icacls_calls, monkeypatch, when
):
    import anton.cli as cli_mod

    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))
    applied: list[str] = []

    def run(argv, **_kwargs):
        if "/save" in argv:
            sddl = _OWNER_ONLY_SDDL if applied else _INHERITED_SDDL
            _save_as_icacls(argv, sddl)
        elif "/restore" in argv:
            applied.append(_restored(argv)[0])
        return subprocess.CompletedProcess(argv, 0)

    acl_subprocess = SimpleNamespace(**vars(subprocess))
    acl_subprocess.run = run
    monkeypatch.setattr(f"{_HELPER}.subprocess", acl_subprocess)
    real_lstat = os.lstat
    failed: list[str] = []

    def lstat(path, *args, **kwargs):
        if Path(os.fspath(path)) == anton_dir and bool(applied) == (when == "after-the-list") and not failed:
            failed.append(when)
            raise OSError(
                errno.EIO, "The request could not be performed because of an I/O device error", os.fspath(path)
            )
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )

    with pytest.raises(OSError, match="I/O device error") as raised:
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))
    assert raised.value.errno == errno.EIO
    assert not [line for line in printed if "stays as it is" in line]
    assert failed == [when]
    assert not [name for name in os.listdir(anton_dir) if name.startswith(_TREE_MARKER)]


@pytest.mark.parametrize(
    "unknown", ["list-unreadable", "account-unreadable", pytest.param("linked-home", marks=_posix_only)]
)
def test_windows_an_error_after_the_list_refuses_a_folder_not_known_to_be_open(
    tmp_path, icacls_calls, monkeypatch, unknown
):
    """An error raised once the owner-only list is applied leaves the folder as it is only when its list is known to be open.

    "list-unreadable": ``icacls /save`` fails. "account-unreadable": the
    user's SID can't be read any more. "linked-home": ``~/.anton`` is a
    link to a folder outside the profile, which got the list, while the
    link keeps the profile's inherited one, so the list the CLI reads is
    the folder's. Using any of these as it is would skip the one-time walk,
    and leave a file another account planted deeper down.
    """
    import anton.cli as cli_mod

    if unknown == "linked-home":
        base = tmp_path / "profile"
        base.mkdir()
        listed = tmp_path / "other-disk" / "anton"
        listed.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", lambda: base)
        (base / ".anton").symlink_to(listed, target_is_directory=True)
    else:
        base = tmp_path
        listed = tmp_path / ".anton"
    listed = Path(os.path.realpath(listed))
    _deep_file(listed)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))
    applied: list[str] = []
    saved_after: list[str] = []

    def run(argv, **_kwargs):
        if "/save" in argv:
            if applied:
                saved_after.append(argv[1])
            # The apply reads its list back once; each read after that fails.
            if unknown == "list-unreadable" and len(saved_after) > 1:
                return subprocess.CompletedProcess(argv, 1)
            sddl = _OWNER_ONLY_SDDL if argv[1] in applied else _INHERITED_SDDL
            _save_as_icacls(argv, sddl)
        elif "/restore" in argv:
            applied.append(_restored(argv)[0])
        return subprocess.CompletedProcess(argv, 0)

    acl_subprocess = SimpleNamespace(**vars(subprocess))
    acl_subprocess.run = run
    monkeypatch.setattr(f"{_HELPER}.subprocess", acl_subprocess)
    if unknown == "account-unreadable":
        monkeypatch.setattr(f"{_HELPER}._current_user_sid", lambda: None if applied else _USER)
    real_lstat = os.lstat
    failed: list[Path] = []

    def lstat(path, *args, **kwargs):
        # The check, after the list, that the folder is still the one anton checked.
        if applied and not failed and Path(os.fspath(path)) == listed:
            failed.append(listed)
            raise OSError(
                errno.EIO, "The request could not be performed because of an I/O device error", os.fspath(path)
            )
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )

    with pytest.raises(OSError, match="I/O device error") as raised:
        cli_mod._open_anton_dir(base=base, shown=str(base / ".anton"))

    assert raised.value.errno == errno.EIO
    assert applied == [str(listed)]
    assert failed == [listed]
    assert not [line for line in printed if "stays as it is" in line]
    assert not [name for name in os.listdir(listed) if name.startswith((_TREE_MARKER, ".hard-links-cut"))]


#: How the check after the list, that the folder is still the one anton
#: checked, refuses: by the message each case gives.
_REFUSED_AFTER_THE_LIST = {
    "raw-error": "I/O device error",
    "swapped": "is a link, or changed while anton made it private",
}


def _refuse_once_after_the_list(monkeypatch, *, folder: Path, how: str) -> tuple[list[str], Callable[[], None]]:
    """Give ``folder`` a list that is owner-only once applied, and make the check after the apply refuse once.

    ``icacls /save`` writes the folder's list as it is then, and the check
    that a list is owner-only reads the same state, so a start after the
    apply finds the list in place, as on Windows. "raw-error": the check's
    lstat raises EIO. "swapped": an account that held ``folder`` open from
    before the list moves it away once the list is on it, leaving an empty
    folder at its name. Returns the folders the list was applied to, and
    what moves ``folder`` back, as that account does after anton refused.
    """
    applied: list[str] = []
    away = folder.with_name(f"{folder.name}-away")

    def run(argv, **_kwargs):
        if "/save" in argv:
            sddl = _OWNER_ONLY_SDDL if argv[1] in applied else _INHERITED_SDDL
            _save_as_icacls(argv, sddl)
        elif "/restore" in argv:
            applied.append(_restored(argv)[0])
            if how == "swapped":
                folder.rename(away)
                folder.mkdir()
        return subprocess.CompletedProcess(argv, 0)

    acl_subprocess = SimpleNamespace(**vars(subprocess))
    acl_subprocess.run = run
    monkeypatch.setattr(f"{_HELPER}.subprocess", acl_subprocess)
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: str(path) in applied)
    if how == "raw-error":
        real_lstat = os.lstat
        failed: list[str] = []

        def lstat(path, *args, **kwargs):
            if applied and not failed and Path(os.fspath(path)) == folder:
                failed.append(how)
                raise OSError(
                    errno.EIO, "The request could not be performed because of an I/O device error", os.fspath(path)
                )
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", lstat)

    def move_back() -> None:
        if how == "swapped":
            folder.rmdir()
            away.rename(folder)

    return applied, move_back


@pytest.mark.parametrize("how", sorted(_REFUSED_AFTER_THE_LIST))
def test_windows_a_start_refused_after_the_list_leaves_no_marker_for_the_next_start(
    tmp_path, icacls_calls, monkeypatch, how
):
    """The start that gives a reopened .anton the owner-only list takes the user's old markers away just before it applies the list.

    The check after the list refuses that start. With the folder moved away
    then, a marker removal after the list would reach only the folder left
    at the name. The next start finds the list in place, so it doesn't count
    as closing the folder: with an old marker still there, it would have
    skipped the walk and passed the file another account planted deep
    inside while the folder was open.
    """
    import anton.cli as cli_mod

    anton_dir = Path(os.path.realpath(tmp_path)) / ".anton"
    _deep_file(anton_dir)
    for name in (_TREE_MARKER, f"{_TREE_MARKER}.done"):
        (anton_dir / name).write_text(_MARKER_BODY)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))
    applied, move_back = _refuse_once_after_the_list(monkeypatch, folder=anton_dir, how=how)
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )

    with pytest.raises(OSError, match=_REFUSED_AFTER_THE_LIST[how]):
        cli_mod._open_anton_dir(base=anton_dir.parent, shown=str(anton_dir))
    move_back()

    assert applied == [str(anton_dir)]
    assert not [name for name in os.listdir(anton_dir) if name.startswith(_TREE_MARKER)]
    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        cli_mod._open_anton_dir(base=anton_dir.parent, shown=str(anton_dir))
    assert applied == [str(anton_dir)]
    assert not [line for line in printed if "stays as it is" in line]


@_posix_only
@pytest.mark.parametrize("how", sorted(_REFUSED_AFTER_THE_LIST))
def test_windows_a_linked_home_refused_after_the_list_leaves_no_marker_for_the_next_start(
    tmp_path, icacls_calls, monkeypatch, how
):
    """anton_home() gives a ~/.anton linked outside the profile the owner-only list, and takes cowork's old marker away just before.

    The check after the list refuses that call, as in the project's case
    above. The CLI's next start finds the list in place: with the old marker
    still there, it would have skipped the walk and passed the file another
    account planted deep inside.
    """
    import anton.cli as cli_mod
    from anton.utils.private_dir import HARD_LINKS_CUT_MARKER, anton_home

    profile = tmp_path / "profile"
    profile.mkdir()
    target = Path(os.path.realpath(tmp_path)) / "other-disk" / "anton"
    target.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("USERPROFILE", str(profile))
    (profile / ".anton").symlink_to(target, target_is_directory=True)
    _deep_file(target)
    (target / HARD_LINKS_CUT_MARKER).write_text(_MARKER_BODY)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))
    applied, move_back = _refuse_once_after_the_list(monkeypatch, folder=target, how=how)

    with pytest.raises(OSError, match=_REFUSED_AFTER_THE_LIST[how]):
        anton_home()
    move_back()

    assert applied == [str(target)]
    assert not [name for name in os.listdir(target) if name.startswith(HARD_LINKS_CUT_MARKER)]
    monkeypatch.setattr(cli_mod, "_LEFT_AS_THEY_ARE", set())
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )
    assert cli_mod._secure_anton_home() is False
    assert [line for line in printed if f"{_DEEP} belongs to another account" in line], printed
    assert applied == [str(target)]


@pytest.mark.parametrize("list_reapplied", [True, False], ids=["list-reapplied", "list-already-owner-only"])
def test_windows_a_marker_counts_only_where_the_list_was_already_owner_only(
    tmp_path, icacls_calls, monkeypatch, list_reapplied
):
    """A copy with Explorer or a restore gives .anton the destination's grants and keeps the user's own marker.

    Windows checks no mode, so that marker still is the user's. Another
    account can then plant a file deep inside, such as one in its
    artifacts. The run that reapplies the list walks despite the
    marker, as cowork does (``closedThisRun``), and takes that marker away
    first, so a walk that refuses leaves none; a run that finds the list in
    place takes a marker that is there.
    """
    calls, _ = icacls_calls
    anton_dir = tmp_path / ".anton"
    planted = anton_dir / "artifacts" / "pad" / "planted.pth"
    planted.parent.mkdir(parents=True)
    planted.write_text("import planted\n")
    (anton_dir / _TREE_MARKER).write_text(_MARKER_BODY)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("planted.pth", _STRANGER))
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: not list_reapplied)

    planted_shown = os.path.join(".anton", "artifacts", "pad", "planted.pth")
    if list_reapplied:
        with pytest.raises(PermissionError, match=re.escape(f"{planted_shown} belongs")):
            Workspace(tmp_path).make_anton_dir_private()
        assert len(calls) == 1
        # The walk took the old marker away before it refused, so the next
        # run, which finds the list in place, walks and refuses too.
        assert not (anton_dir / _TREE_MARKER).exists()
        monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: True)
        with pytest.raises(PermissionError, match=re.escape(f"{planted_shown} belongs")):
            Workspace(tmp_path).make_anton_dir_private()
        assert len(calls) == 1
        assert not [entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)]
    else:
        Workspace(tmp_path).make_anton_dir_private()
        assert calls == []
        assert (anton_dir / _TREE_MARKER).read_text() == _MARKER_BODY


@pytest.mark.parametrize(
    ("case", "advice"),
    [
        ("icacls-failed", "Check that your account can change the folder's permissions, then try again"),
        ("icacls-did-not-run", "Check that your account can change the folder's permissions, then try again"),
        ("account-unknown", "Try again"),
    ],
)
def test_windows_a_refused_list_or_account_says_what_to_do(tmp_path, icacls_calls, monkeypatch, case, advice):
    """Every refusal says which case it is and what to do (R7)."""
    _, result = icacls_calls
    if case == "icacls-failed":
        result["returncode"] = 5
    elif case == "icacls-did-not-run":
        result["returncode"] = FileNotFoundError(2, "icacls not found")
    else:
        monkeypatch.setattr(f"{_HELPER}._current_user_sid", lambda: None)

    with pytest.raises(PermissionError) as raised:
        Workspace(tmp_path).make_anton_dir_private()

    message = str(raised.value)
    what = "Could not read the current Windows account" if case == "account-unknown" else "an owner-only access list"
    assert what in message
    assert message.split(": '")[0].endswith(advice), message


def test_windows_a_marker_it_cannot_read_the_owner_of_is_refused_beside_the_users_own(
    tmp_path, icacls_calls, monkeypatch
):
    """The user's marker at the second name stops the walk, so only the marker rule is left to refuse the first."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / _TREE_MARKER).write_text(_MARKER_BODY)
    (anton_dir / f"{_TREE_MARKER}.done").write_text(_MARKER_BODY)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_unreadable_for(_TREE_MARKER))
    # The list is in place already, so the markers count, as they don't in a run that reapplies it.
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: True)

    with pytest.raises(
        PermissionError,
        match=re.escape(
            f"could not read who owns {os.path.join('.anton', _TREE_MARKER)}, so it may belong to another account"
        ),
    ):
        Workspace(tmp_path).initialize(private=True)


def test_windows_a_file_anton_cannot_give_a_single_name_refuses_the_folder(
    tmp_path, icacls_calls, monkeypatch, umask_022, unprotected_hard_links
):
    """Windows keeps no mode that would show the folder stayed open, and its list now shuts out every reader but that file's other name.

    A program that has the file open or loaded, such as another anton
    session's scratchpad, is the usual reason Windows won't replace it, so
    the message names that case.
    """
    import tempfile

    import anton.cli as cli_mod

    anton_dir = tmp_path / ".anton"
    (anton_dir / "memory").mkdir(parents=True)
    lessons = anton_dir / "memory" / "lessons.md"
    lessons.write_text("# lessons\n")
    os.link(lessons, tmp_path / "their-name.md")

    def mkstemp(*_args, **_options):
        raise PermissionError(errno.EACCES, "Access is denied")

    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )

    with pytest.raises(PermissionError) as raised:
        cli_mod._open_anton_dir(base=tmp_path, shown=str(anton_dir))

    message = str(raised.value)
    assert f"anton could not give {os.path.join('.anton', 'memory', 'lessons.md')} a single name" in message
    assert "Another program, such as another anton session, may be using it" in message
    assert not [line for line in printed if "stays as it is" in line]
    assert os.lstat(lessons).st_nlink == 2


@_posix_only
@pytest.mark.parametrize("target_owner", ["another-account", "unreadable"])
def test_windows_a_linked_home_outside_the_profile_names_the_link(tmp_path, icacls_calls, monkeypatch, target_owner):
    """A junction to D:\\anton: the target is not the user's to remove or take, but the link is theirs."""
    from anton.utils.private_dir import anton_home

    profile = tmp_path / "profile"
    profile.mkdir()
    target = tmp_path / "other-disk" / "anton"
    target.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("USERPROFILE", str(profile))
    (profile / ".anton").symlink_to(target, target_is_directory=True)

    def owner_sid(*, path, follow):
        if os.path.realpath(path) != os.path.realpath(target):
            return _USER
        if target_owner == "unreadable":
            raise OSError(errno.EACCES, "Access is denied")
        return _STRANGER

    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", owner_sid)

    with pytest.raises(PermissionError) as raised:
        anton_home()

    message = str(raised.value)
    assert "links to" in message
    assert "Remove the link" in message
    assert "make it yours" not in message
    assert os.listdir(target) == []


@_posix_only
@pytest.mark.parametrize("linked", [False, True], ids=["in-the-profile", "linked-outside-the-profile"])
def test_windows_walks_a_home_only_outside_the_profile(tmp_path, icacls_calls, monkeypatch, linked):
    """The profile's list kept other accounts out of ~/.anton; a folder on another disk had only that disk's list."""
    profile = tmp_path / "profile"
    profile.mkdir()
    folder = tmp_path / "other-disk" / "anton" if linked else profile / ".anton"
    _deep_file(folder)
    if linked:
        (profile / ".anton").symlink_to(folder, target_is_directory=True)
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))

    if linked:
        with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
            Workspace(profile).make_anton_dir_private()
    else:
        Workspace(profile).make_anton_dir_private()
        assert not (folder / ".hard-links-cut").exists()


@_posix_only
@pytest.mark.parametrize("linked", [False, True], ids=["in-the-profile", "linked-outside-the-profile"])
def test_windows_a_hosts_calls_walk_a_home_only_outside_the_profile(tmp_path, icacls_calls, monkeypatch, linked):
    """A host's calls to anton_home() find ~/.anton's list in place, so none of them closes the folder.

    Each call still walks a ``~/.anton`` linked outside the profile behind
    its marker, and so refuses, every time, a file another account planted
    deep inside. One in the profile is never walked, as at the CLI's start,
    so the file there, which the profile's list kept from other accounts,
    refuses no call on a locked-down machine.
    """
    from anton.utils.private_dir import HARD_LINKS_CUT_MARKER, anton_home

    calls, _ = icacls_calls
    profile = tmp_path / "profile"
    profile.mkdir()
    folder = Path(os.path.realpath(tmp_path)) / "other-disk" / "anton" if linked else profile / ".anton"
    _deep_file(folder)
    if linked:
        (profile / ".anton").symlink_to(folder, target_is_directory=True)
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: True)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", _owner_for("data.csv", _STRANGER))

    for _ in range(2):
        if linked:
            with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
                anton_home()
        else:
            assert anton_home() == profile / ".anton"

    assert calls == []
    assert not [name for name in os.listdir(folder) if name.startswith(HARD_LINKS_CUT_MARKER)]


@_posix_only
@pytest.mark.parametrize("reach", ["anton_home", "host_anton_home"])
def test_windows_every_call_refuses_a_link_in_the_profiles_home_to_another_accounts_folder(
    tmp_path, icacls_calls, monkeypatch, reach
):
    """~/.anton in the profile is never walked, so only the check of the entries anton reads looks inside it.

    Its ``memory`` is the user's link to a folder another account owns. The
    profile's list keeps other accounts out of ~/.anton, but not out of the
    folder a link in it leads to. Each call, from `anton_home` or a private
    host's `host_anton_home`, runs that check, as the CLI's start does, so
    every call refuses the link, and none of them runs icacls.
    """
    from anton.utils import private_dir

    calls, _ = icacls_calls
    profile = tmp_path / "profile"
    anton_dir = profile / ".anton"
    anton_dir.mkdir(parents=True)
    theirs = tmp_path / "theirs" / "memory"
    theirs.mkdir(parents=True)
    (theirs / "lessons.md").write_text("their lesson\n")
    link = anton_dir / "memory"
    link.symlink_to(theirs, target_is_directory=True)
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setattr(f"{_HELPER}._acl_is_owner_only", lambda *, path, user_sid: True)
    # The link is the user's; the folder it leads to is another account's.
    monkeypatch.setattr(
        f"{_HELPER}._windows_owner_sid",
        lambda *, path, follow: _STRANGER if follow and Path(path) == link else _USER,
    )
    private_dir.set_private_home(enabled=True)
    assert private_dir.keeps_profile_list(path=anton_dir)
    refused = re.escape(f"{os.path.join('.anton', 'memory')} is a link to a file anton can't confirm is yours")

    for _ in range(2):
        with pytest.raises(PermissionError, match=refused):
            getattr(private_dir, reach)()

    assert calls == []
    assert os.listdir(theirs) == ["lessons.md"]


def test_windows_uses_a_volume_without_access_lists_as_it_is(tmp_path, icacls_calls, monkeypatch):
    """A FAT or exFAT drive keeps no access list, so icacls is skipped rather than refused."""
    calls, result = icacls_calls
    result["returncode"] = 5
    monkeypatch.setattr(f"{_HELPER}._volume_keeps_acls", lambda *, path: False)
    workspace = Workspace(tmp_path)

    workspace.initialize(private=True)
    workspace.set_secret("TEST_KEY", "value")

    assert calls == []
    assert (tmp_path / ".anton" / ".env").is_file()


@pytest.mark.parametrize("outcome", [5, FileNotFoundError(2, "icacls not found")])
def test_windows_refuses_private_writes_until_icacls_succeeds(tmp_path, icacls_calls, outcome):
    calls, result = icacls_calls
    result["returncode"] = outcome
    workspace = Workspace(tmp_path)

    with pytest.raises(PermissionError):
        workspace.initialize(private=True)
    assert not (tmp_path / ".anton" / ".env").exists()
    with pytest.raises(PermissionError):
        workspace.set_secret("TEST_KEY", "value")
    assert not (tmp_path / ".anton" / ".env").exists()

    result["returncode"] = 0
    workspace.initialize(private=True)

    assert len(calls) == 3
    assert (tmp_path / ".anton" / ".env").is_file()


@_posix_only
@pytest.mark.parametrize("refuse_links", [True, False])
def test_managed_initialization_preserves_operator_permissions(tmp_path, refuse_links):
    directory = tmp_path / ".anton"
    directory.mkdir()
    directory.chmod(0o770)

    workspace = Workspace(tmp_path)
    workspace.initialize(create_anton_md=False, refuse_links=refuse_links)
    workspace.set_secret("TEST_SHARED_PROJECT_SETTING", "setting")
    workspace.remove_secret("TEST_SHARED_PROJECT_SETTING")

    assert _mode(directory) == 0o770
    assert (directory / "memory").is_dir()


# ── What an older folder already holds ──────────────────────────────────────
#
# Making .anton private keeps other accounts out from then on, but not out of
# what they put there while it was open, such as on a group share with umask
# 002. Each name anton reads or writes there is checked before anything reads it.


@pytest.fixture
def unprotected_hard_links(tmp_path, monkeypatch):
    """Hard links as on macOS, which has no protected_hardlinks: any account can make one."""
    monkeypatch.setattr(f"{_HELPER}._PROTECTED_HARDLINKS", tmp_path / "no-such-setting")


@pytest.fixture
def protected_hard_links(tmp_path, monkeypatch):
    """Hard links as on Linux with fs.protected_hardlinks = 1."""
    setting = tmp_path / "protected_hardlinks"
    setting.write_text("1\n")
    monkeypatch.setattr(f"{_HELPER}._PROTECTED_HARDLINKS", setting)


@_posix_only
@pytest.mark.parametrize("entry", [".env", "anton.md", "memory/lessons.md", "memory/topics/stocks.md", "episodes"])
def test_an_entry_another_account_planted_in_an_older_anton_is_refused(tmp_path, give_to_another_account, entry):
    """A planted .env can set PYTHONPATH for the user's process; a planted memory file reaches the prompt."""
    anton_dir = tmp_path / ".anton"
    (anton_dir / "memory" / "topics").mkdir(parents=True)
    os.chmod(anton_dir, 0o777)
    planted = anton_dir / entry
    if entry == "episodes":
        planted.mkdir()
    else:
        planted.write_text("PYTHONPATH=/planted\n")
    give_to_another_account(planted)
    workspace = Workspace(tmp_path)

    with pytest.raises(PermissionError, match=re.escape(f"{os.path.join('.anton', entry)} belongs to another account")):
        workspace.initialize(private=True)

    assert _mode(anton_dir) == 0o700
    with pytest.raises(PermissionError):
        workspace.set_secret("ANTON_TEST_PRIVATE_KEY", "value")
    assert "ANTON_TEST_PRIVATE_KEY" not in os.environ


@_posix_only
@pytest.mark.parametrize("given", ["target", "link"])
def test_a_link_into_another_accounts_file_is_refused(tmp_path, give_to_another_account, given):
    """The user's next lesson would land in a file another account reads."""
    theirs = tmp_path / "theirs.md"
    theirs.write_text("planted\n")
    anton_dir = tmp_path / ".anton"
    (anton_dir / "memory").mkdir(parents=True)
    link = anton_dir / "memory" / "lessons.md"
    link.symlink_to(theirs)
    give_to_another_account(theirs if given == "target" else link)

    with pytest.raises(PermissionError, match=re.escape(f"{os.path.join('.anton', 'memory', 'lessons.md')} is a link")):
        Workspace(tmp_path).initialize(private=True)

    assert theirs.read_text() == "planted\n"


@_posix_only
def test_a_link_to_a_missing_file_is_refused(tmp_path):
    """Whoever makes the missing file later decides what the link reads."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / ".env").symlink_to(tmp_path / "not-yet.env")

    with pytest.raises(PermissionError, match=r"\.env is a link"):
        Workspace(tmp_path).initialize(private=True)


@_posix_only
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root owns past every owner check")
@pytest.mark.parametrize("entry", ["context/notes.md", "skills/csv-summary/scripts/run.py"])
def test_an_entry_in_a_folder_that_reaches_the_prompt_is_checked(tmp_path, entry):
    """Each context file joins the prompt every turn, and a skill's scripts run as the user.

    The entry leads to a file root owns, a real foreign owner with no sudo.
    """
    roots = Path("/etc/hosts")
    if os.stat(roots).st_uid != 0:
        pytest.skip(f"{roots} is not root's here")
    link = tmp_path / ".anton" / entry
    link.parent.mkdir(parents=True)
    link.symlink_to(roots)

    with pytest.raises(PermissionError, match=re.escape(f"{os.path.join('.anton', entry)} is a link")):
        Workspace(tmp_path).initialize(private=True)


@_posix_only
def test_a_link_the_user_made_to_their_own_file_keeps_working(tmp_path, umask_022):
    """``anton.md -> ../AGENTS.md`` is a common setup, and both are the user's."""
    (tmp_path / "AGENTS.md").write_text("# house rules\n")
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    (anton_dir / "anton.md").symlink_to("../AGENTS.md")
    workspace = Workspace(tmp_path)

    workspace.initialize(private=True)

    assert workspace.read_anton_md() == "# house rules\n"
    assert (anton_dir / "anton.md").is_symlink()


@_posix_only
@pytest.mark.parametrize("entry", [".env", "anton.md", "memory/lessons.md", "memory/topics/stocks.md"])
def test_a_file_with_a_second_name_is_given_a_single_name(tmp_path, umask_022, unprotected_hard_links, entry):
    """Another account that linked the file while .anton was open would read every later write."""
    anton_dir = tmp_path / ".anton"
    (anton_dir / "memory" / "topics").mkdir(parents=True)
    path = anton_dir / entry
    path.write_text("kept\n")
    os.chmod(path, 0o644)
    theirs = tmp_path / "their-name"
    os.link(path, theirs)

    Workspace(tmp_path).initialize(private=True)

    st = os.lstat(path)
    assert (st.st_nlink, stat.S_IMODE(st.st_mode)) == (1, 0o600)
    assert path.read_text() == "kept\n"
    with path.open("a") as handle:
        handle.write("later\n")
    assert theirs.read_text() == "kept\n"


@_posix_only
@pytest.mark.parametrize("through_directory", [False, True], ids=["direct", "directory-walk"])
def test_hard_link_copy_reads_an_artifact_in_chunks(tmp_path, monkeypatch, through_directory):
    from anton.utils import private_dir

    path = tmp_path / "report.bin"
    payload = bytes(range(256)) * 8192
    path.write_bytes(payload)
    other = tmp_path / "original.bin"
    os.link(path, other)
    seen = path.lstat()
    fdopen = os.fdopen
    requests = []

    class ChunkReader:
        def __init__(self, handle):
            self.handle = handle

        def fileno(self):
            return self.handle.fileno()

        def read(self, size=-1):
            assert 0 < size <= 1024 * 1024
            requests.append(size)
            return self.handle.read(size)

    @contextmanager
    def checked_fdopen(fd, mode, **kwargs):
        with fdopen(fd, mode, **kwargs) as handle:
            if mode == "rb" and os.path.samestat(os.fstat(fd), seen):
                yield ChunkReader(handle)
            else:
                yield handle

    monkeypatch.setattr(os, "fdopen", checked_fdopen)
    if through_directory:
        with private_dir._opened_tree(folder=tmp_path, shown_from=tmp_path) as folder:
            folder.cut_extra_names(path.name, st=seen)
    else:
        private_dir.cut_extra_names(path=path, st=seen)

    assert len(requests) > 1
    assert path.read_bytes() == other.read_bytes() == payload
    assert not path.samefile(other)


@_posix_only
def test_a_hard_link_only_the_user_can_have_made_is_left_alone(tmp_path, umask_022, protected_hard_links):
    """With protected_hardlinks no other account can link a file it can't write."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    env = anton_dir / ".env"
    env.write_text("KEY=value\n")
    os.chmod(env, 0o644)
    os.link(env, tmp_path / "dotfiles.env")

    Workspace(tmp_path).initialize(private=True)

    st = os.lstat(env)
    assert (st.st_nlink, stat.S_IMODE(st.st_mode)) == (2, 0o644)


@_posix_only
def test_a_home_reached_through_a_link_is_still_the_home(tmp_path, monkeypatch):
    """``/home -> /export/home``: the home's own .anton may be a link the user made."""
    real_home = tmp_path / "export" / "home"
    real_home.mkdir(parents=True)
    linked_home = tmp_path / "home"
    linked_home.symlink_to(real_home, target_is_directory=True)
    monkeypatch.setenv("HOME", str(linked_home))
    target = tmp_path / "dotfiles-anton"
    target.mkdir()
    os.chmod(target, 0o755)
    (real_home / ".anton").symlink_to(target, target_is_directory=True)

    # The resolved path, as `anton` run from `~` sees its working folder.
    Workspace(real_home).make_anton_dir_private()

    assert _mode(target) == 0o700


# ── The one-time walk of a whole .anton ─────────────────────────────────────
#
# Once .anton is private no other account can add to it, so one walk of every
# entry then sees all they could have left anywhere in it, such as a file in a
# scratchpad venv that runs as the user. A marker stops the walk running again.


def _deep_file(anton_dir: Path, text: str = "kept\n") -> Path:
    """A file two levels down, where only the walk looks."""
    path = anton_dir / "artifacts" / "report" / "data.csv"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


_DEEP = os.path.join(".anton", "artifacts", "report", "data.csv")


@_posix_only
@pytest.mark.parametrize("entry", ["file", "link"])
def test_the_walk_refuses_an_entry_another_account_owns_two_levels_down(
    tmp_path, give_to_another_account, umask_022, entry
):
    """Under umask 002 a teammate could leave a file or a link anywhere in an open .anton."""
    anton_dir = tmp_path / ".anton"
    if entry == "file":
        planted = _deep_file(anton_dir)
    else:
        planted = anton_dir / "artifacts" / "report" / "data.csv"
        planted.parent.mkdir(parents=True)
        planted.symlink_to(tmp_path / "anywhere")
    give_to_another_account(planted)

    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        Workspace(tmp_path).initialize(private=True)

    assert _mode(anton_dir) == 0o700
    assert not (anton_dir / ".env").exists()
    assert not (anton_dir / _TREE_MARKER).exists()


@_posix_only
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root owns past every owner check")
def test_the_walk_refuses_a_file_root_owns_two_levels_down(tmp_path):
    """A real foreign owner with no sudo: macOS lets any account give root's file a second name."""
    planted = tmp_path / ".anton" / "artifacts" / "report" / "hosts"
    planted.parent.mkdir(parents=True)
    try:
        os.link("/etc/hosts", planted)
    except OSError:
        pytest.skip("this system won't link another account's file, as Linux's protected_hardlinks doesn't")
    if os.lstat(planted).st_uid != 0:
        pytest.skip("/etc/hosts is not root's here")

    shown = os.path.join(".anton", "artifacts", "report", "hosts")
    refusal = (
        f"{shown} belongs to root and has another name, which another account may have made, so anton won't use it. "
        f"Delete {shown}, then try again. Don't change its owner: that would change it at every name"
    )
    with pytest.raises(PermissionError, match=re.escape(refusal)) as refused:
        Workspace(tmp_path).initialize(private=True)

    assert "chown" not in str(refused.value)
    assert os.lstat(planted).st_nlink > 1


@_posix_only
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root owns past every owner check")
def test_the_walk_refuses_a_link_root_owns_two_levels_down(tmp_path):
    """A link counts by its own owner, with no sudo: macOS lets any account give root's symbolic link a second name."""
    planted = tmp_path / ".anton" / "artifacts" / "report" / "zone"
    planted.parent.mkdir(parents=True)
    try:
        os.link("/etc/localtime", planted, follow_symlinks=False)
    except (OSError, NotImplementedError):
        pytest.skip("this system won't link another account's link, as Linux's protected_hardlinks doesn't")
    st = os.lstat(planted)
    if not stat.S_ISLNK(st.st_mode) or st.st_uid != 0:
        pytest.skip("/etc/localtime is not a link root owns here")

    with pytest.raises(
        PermissionError, match=re.escape(f"{os.path.join('.anton', 'artifacts', 'report', 'zone')} belongs to root")
    ):
        Workspace(tmp_path).initialize(private=True)

    assert not (tmp_path / ".anton" / _TREE_MARKER).exists()


@_posix_only
@pytest.mark.parametrize(
    ("links", "mode"),
    [("unprotected_hard_links", 0o644), ("protected_hard_links", 0o664)],
    ids=["any-account", "group-writable"],
)
def test_the_walk_gives_a_file_with_a_second_name_deep_inside_a_single_name(tmp_path, request, umask_022, links, mode):
    """On macOS any account can link a file it can read; under protected_hardlinks a group member can link one it can write."""
    request.getfixturevalue(links)
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.chmod(shared, mode)
    theirs = tmp_path / "their-name.csv"
    os.link(shared, theirs)

    Workspace(tmp_path).initialize(private=True)

    st = os.lstat(shared)
    assert (st.st_nlink, stat.S_IMODE(st.st_mode)) == (1, 0o600)
    assert shared.read_text() == "kept\n"
    with shared.open("a") as handle:
        handle.write("later\n")
    assert theirs.read_text() == "kept\n"


@_posix_only
def test_the_walk_runs_once(tmp_path, umask_022, unprotected_hard_links):
    """The marker the first walk leaves stops the next; a name made after that is the user's own doing."""
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    workspace = Workspace(tmp_path)

    workspace.initialize(private=True)

    marker = anton_dir / _TREE_MARKER
    st = os.lstat(marker)
    assert (stat.S_IMODE(st.st_mode), st.st_nlink) == (0o600, 1)
    assert isinstance(json.loads(marker.read_text())["tightenedAt"], str)
    os.link(shared, tmp_path / "later-name.csv")
    workspace.initialize(private=True)
    assert os.lstat(shared).st_nlink == 2


def test_the_walks_markers_are_the_names_and_body_cowork_and_cowork_server_share():
    """cowork-server's ``PRIVATE_TREE_MARKER`` and ``PrivateTreeMarker``, and cowork's
    ``HARD_LINKS_CUT_MARKER``, ``markerNames`` and ``writeMarker``, hold the same
    names and field: a rename on one side must fail here rather than make each
    app walk what another already walked."""
    from anton.utils import private_dir

    assert private_dir.PRIVATE_TREE_MARKER == _TREE_MARKER
    assert private_dir.HARD_LINKS_CUT_MARKER == ".hard-links-cut"
    assert private_dir._marker_names(_TREE_MARKER) == (_TREE_MARKER, f"{_TREE_MARKER}.done")
    assert private_dir._MARKER_MAX_BYTES == 256
    body = private_dir._MarkerBody.model_validate_json(_MARKER_BODY)
    assert set(json.loads(body.model_dump_json(by_alias=True))) == {"tightenedAt"}
    for invalid in (
        _MARKER_BODY.replace("tightenedAt", "tightened_at"),
        _MARKER_BODY.replace("}", ', "extra":1}'),
        _MARKER_BODY.replace(".000Z", "Z"),
        _MARKER_BODY.replace(".000Z", ".000+00:00"),
        _MARKER_BODY.replace("-01-", "-13-"),
    ):
        with pytest.raises(ValueError):
            private_dir._MarkerBody.model_validate_json(invalid)


#: cowork's ``MARKER_INSTANT``: the only ``tightenedAt`` its ``isMarkerBody`` takes.
_COWORK_MARKER_INSTANT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")


@pytest.mark.parametrize("marker", [_TREE_MARKER, ".hard-links-cut"])
def test_the_marker_anton_writes_is_one_cowork_reads(tmp_path, marker):
    """cowork's reader takes exactly one key, tightenedAt, in UTC to the millisecond with a Z.

    It reads ``~/.anton``'s marker, so a body it refuses would have it walk
    the home again after anton has, and write its own marker beside anton's.
    """
    from anton.utils.private_dir import check_private_tree_once

    folder = tmp_path / ".anton"
    folder.mkdir(mode=0o700)

    check_private_tree_once(
        folder=folder, shown_from=tmp_path, marker=marker, closed_this_run=False, close_folders=marker == _TREE_MARKER
    )

    body = json.loads((folder / marker).read_text())
    assert list(body) == ["tightenedAt"]
    assert _COWORK_MARKER_INSTANT.fullmatch(body["tightenedAt"]), body


def test_a_marker_whose_write_fails_leaves_no_file_at_its_name(tmp_path, monkeypatch, caplog):
    """An empty file left at the first name would send the next marker to the second, and the one after nowhere."""
    from anton.utils.private_dir import check_private_tree_once

    folder = tmp_path / ".anton"
    folder.mkdir(mode=0o700)
    real_fdopen = os.fdopen

    class _FullDisk:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self._handle.close()

        def write(self, _data):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def fdopen(fd, mode="r", *args, **kwargs):
        handle = real_fdopen(fd, mode, *args, **kwargs)
        return _FullDisk(handle) if mode == "wb" else handle

    monkeypatch.setattr(os, "fdopen", fdopen)
    with caplog.at_level(logging.WARNING, logger=_HELPER):
        check_private_tree_once(
            folder=folder, shown_from=tmp_path, marker=_TREE_MARKER, closed_this_run=False, close_folders=True
        )

    assert os.listdir(folder) == []
    assert [getattr(r, "event", None) for r in caplog.records if r.name == _HELPER] == [
        "private_tree_marker_not_written"
    ]
    monkeypatch.setattr(os, "fdopen", real_fdopen)
    check_private_tree_once(
        folder=folder, shown_from=tmp_path, marker=_TREE_MARKER, closed_this_run=False, close_folders=True
    )
    assert os.listdir(folder) == [_TREE_MARKER]


@_posix_only
def test_a_marker_with_the_shared_body_stops_the_walk(tmp_path, umask_022, unprotected_hard_links):
    """cowork-server walks the same .anton and leaves the same marker, so the folder is walked once between them.

    It leaves the folder private, so this run finds it closed already.
    """
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "their-name.csv")
    marker = anton_dir / _TREE_MARKER
    marker.write_text(_MARKER_BODY)
    os.chmod(marker, 0o600)
    os.chmod(anton_dir, 0o700)

    Workspace(tmp_path).initialize(private=True)

    assert os.lstat(shared).st_nlink == 2


@_posix_only
@pytest.mark.parametrize("mode", [0o755, 0o700], ids=["reopened", "still-private"])
def test_a_marker_counts_only_in_a_folder_that_was_already_private(tmp_path, umask_022, seen_with, mode):
    """A copy or a restore leaves .anton open with its old marker, and another account can then plant a file deep inside.

    The run that has to close the folder again walks it despite the marker,
    as cowork does (``closedThisRun``), and takes that marker away first, so
    a walk that refuses leaves no marker for the next start to take. A run
    that finds it private already takes the marker.
    """
    anton_dir = tmp_path / ".anton"
    planted = _deep_file(anton_dir)
    seen_with(planted, st_uid=os.getuid() + 1)
    marker = anton_dir / _TREE_MARKER
    marker.write_text(_MARKER_BODY)
    os.chmod(marker, 0o600)
    os.chmod(anton_dir, mode)

    if mode == 0o755:
        with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
            Workspace(tmp_path).initialize(private=True)
        assert _mode(anton_dir) == 0o700
        # The walk took the old marker away before it refused, so the next
        # start, which finds the folder private already, walks and refuses too.
        assert not marker.exists()
        with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
            Workspace(tmp_path).initialize(private=True)
        assert not [entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)]
    else:
        Workspace(tmp_path).initialize(private=True)
        assert marker.read_text() == _MARKER_BODY


@_posix_only
def test_a_marker_in_a_reopened_folder_leaves_another_accounts_file_refused(
    tmp_path, give_to_another_account, umask_022
):
    """The same case with a real owner: nobody owns a file two levels down in a .anton reopened with its old marker."""
    anton_dir = tmp_path / ".anton"
    planted = _deep_file(anton_dir)
    marker = anton_dir / _TREE_MARKER
    marker.write_text(_MARKER_BODY)
    os.chmod(marker, 0o600)
    give_to_another_account(planted)

    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        Workspace(tmp_path).initialize(private=True)

    assert _mode(anton_dir) == 0o700
    assert not (anton_dir / ".env").exists()


@_posix_only
def test_a_closing_start_the_entry_check_refuses_leaves_no_marker_for_the_next_start(tmp_path, umask_022, seen_with):
    """The start that closes a reopened .anton takes the old marker away before it checks the named entries.

    Another account planted anton.md, which that check refuses, and a file
    deep inside, where only the walk looks. The user removes anton.md, as
    the message says, and the next start finds .anton private: with the old
    marker still there, it would have skipped the walk and passed the file.
    """
    anton_dir = tmp_path / ".anton"
    planted = _deep_file(anton_dir)
    named = anton_dir / "anton.md"
    named.write_text("theirs\n")
    for path in (planted, named):
        seen_with(path, st_uid=os.getuid() + 1)
    marker = anton_dir / _TREE_MARKER
    marker.write_text(_MARKER_BODY)
    os.chmod(marker, 0o600)
    os.chmod(anton_dir, 0o755)

    with pytest.raises(
        PermissionError, match=re.escape(f"{os.path.join('.anton', 'anton.md')} belongs to another account")
    ):
        Workspace(tmp_path).initialize(private=True)

    assert _mode(anton_dir) == 0o700
    assert not marker.exists()
    named.unlink()
    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        Workspace(tmp_path).initialize(private=True)
    assert not [entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)]


@_posix_only
@pytest.mark.parametrize(
    "goes",
    ["os-unlink", "path-unlink", "os-remove", "os-rmdir", "replaced-over", "renamed-over", "a-second-name-stays"],
)
def test_seen_with_forgets_an_entry_once_its_last_name_goes(tmp_path, seen_with, goes):
    """``seen_with`` kept an entry's values on its inode after the test removed its last name.

    ext4 gives a freed inode to the next new file at once. In
    `test_a_closing_start_the_entry_check_refuses_leaves_no_marker_for_the_next_start`,
    the next start's owner probe took the inode of the ``anton.md`` the test
    removed and read as another account's, so the check took the folder's
    filesystem for one that records no owner and passed the planted file,
    when the ubuntu jobs ran that file alone. A descriptor kept open on the
    entry holds its inode here, so this doesn't depend on the filesystem
    giving it out again. An entry with another name keeps its values.
    """
    entry = tmp_path / "entry"
    if goes == "os-rmdir":
        entry.mkdir()
    else:
        entry.write_text("theirs\n")
    seen_with(entry, st_uid=os.getuid() + 1)
    fd = os.open(entry, os.O_RDONLY)
    try:
        assert os.fstat(fd).st_uid == os.getuid() + 1
        newer = tmp_path / "newer"
        newer.write_text("mine\n")
        if goes == "os-unlink":
            os.unlink(entry)
        elif goes == "path-unlink":
            entry.unlink()
        elif goes == "os-remove":
            os.remove(entry)
        elif goes == "os-rmdir":
            os.rmdir(entry)
        elif goes == "replaced-over":
            os.replace(newer, entry)
        elif goes == "renamed-over":
            os.rename(newer, entry)
        else:
            os.link(entry, tmp_path / "second-name")
            entry.unlink()
        kept = goes == "a-second-name-stays"
        assert os.fstat(fd).st_uid == os.getuid() + (1 if kept else 0)
    finally:
        os.close(fd)


@_posix_only
@pytest.mark.parametrize("failing", ["unlink", "stat"], ids=["cannot-remove", "cannot-read"])
def test_an_old_marker_a_closing_start_cannot_take_away_refuses_the_folder(
    tmp_path, monkeypatch, umask_022, failing, unprotected_hard_links
):
    """A marker the closing start can't remove, or can't read, stops it with a message that says to try again.

    That is what a walk that can't finish does. The start neither walks past
    the marker nor counts a marker it couldn't read as gone.
    """
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "outside")
    marker = anton_dir / _TREE_MARKER
    marker.write_text(_MARKER_BODY)
    os.chmod(marker, 0o600)
    os.chmod(anton_dir, 0o755)
    real = getattr(os, failing)
    failed: list[str] = []

    def fail_once(path, *args, dir_fd=None, **kwargs):
        if path == _TREE_MARKER and dir_fd is not None and not failed:
            failed.append(failing)
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real(path, *args, dir_fd=dir_fd, **kwargs)

    monkeypatch.setattr(os, failing, fail_once)

    with pytest.raises(PermissionError, match=r"could not finish checking what \.anton holds \(.*Try again"):
        Workspace(tmp_path).initialize(private=True)

    assert failed == [failing]
    assert marker.read_text() == _MARKER_BODY
    assert not (anton_dir / ".env").exists()
    assert _mode(anton_dir) == 0o755
    Workspace(tmp_path).initialize(private=True)
    assert shared.stat().st_nlink == 1
    assert _mode(anton_dir) == 0o700


@_posix_only
@pytest.mark.parametrize(
    ("body", "mode"), [(_MARKER_BODY, 0o664), ("# notes\n", 0o600)], ids=["group-writable", "not-a-marker"]
)
def test_a_file_of_the_users_renamed_to_the_marker_leaves_the_walk_to_run(
    tmp_path, umask_022, unprotected_hard_links, body, mode
):
    """Renaming needs only write access to the folder, which another account had while .anton was open.

    It can't make the user's file 0600 or write the marker's body into a 0600
    one, so either tells the renamed file from the user's marker.
    """
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "their-name.csv")
    renamed = anton_dir / _TREE_MARKER
    renamed.write_text(body)
    os.chmod(renamed, mode)

    Workspace(tmp_path).initialize(private=True)

    assert os.lstat(shared).st_nlink == 1
    # The first name holds the user's file, so the marker went to the second.
    assert json.loads((anton_dir / f"{_TREE_MARKER}.done").read_text())["tightenedAt"]


@_posix_only
def test_a_walk_that_cannot_finish_refuses_and_leaves_no_marker(tmp_path, monkeypatch, umask_022):
    """A walk that stops must never let the folder through; the next visit walks again."""
    anton_dir = tmp_path / ".anton"
    _deep_file(anton_dir)
    report = os.lstat(anton_dir / "artifacts" / "report")
    real_listdir = os.listdir

    def failing_listdir(path="."):
        if _is_entry(path, report):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", failing_listdir)
    workspace = Workspace(tmp_path)

    with pytest.raises(PermissionError, match=r"could not finish checking what \.anton holds .*Try again"):
        workspace.initialize(private=True)

    assert not (anton_dir / _TREE_MARKER).exists()
    assert not (anton_dir / ".env").exists()
    monkeypatch.setattr(os, "listdir", real_listdir)
    workspace.initialize(private=True)
    assert (anton_dir / _TREE_MARKER).is_file()


def _is_entry(path, st: os.stat_result) -> bool:
    """Whether ``path``, a path or a folder descriptor as the walk lists one, is the entry ``st`` describes."""
    try:
        found = os.fstat(path) if isinstance(path, int) else os.stat(path)
    except OSError:
        return False
    return os.path.samestat(found, st)


@_posix_only
@pytest.mark.parametrize("race", ["none", "gone", "decoy"])
def test_a_folder_moved_while_the_walk_reads_it_hides_nothing(tmp_path, monkeypatch, umask_022, seen_with, race):
    """An account that can rename .anton, as in a group share with umask 002, moves it while the walk reads it.

    "gone": it moves .anton away while the walk reads the planted file, and
    back after. "decoy": it moves .anton away while the walk lists
    .anton/artifacts, puts an empty .anton/artifacts at the name, and moves
    the real one back once the listing returns. The walk reads each folder
    through the folder it opened, so neither race hides the planted file:
    every start refuses it, and no marker lands in the real .anton.
    """
    anton_dir = tmp_path / ".anton"
    planted = _deep_file(anton_dir)
    artifacts = os.lstat(anton_dir / "artifacts")
    away = tmp_path / ".anton-away"
    seen_with(planted, st_uid=os.getuid() + 1)
    # seen_with's readers, which report the planted file as another account's.
    seen_lstat, seen_stat, real_listdir = os.lstat, os.stat, os.listdir
    raced: list[str] = []

    @contextmanager
    def moved_away(decoy: bool):
        raced.append(race)
        anton_dir.rename(away)
        if decoy:
            (anton_dir / "artifacts").mkdir(parents=True)
        try:
            yield
        finally:
            if decoy:
                (anton_dir / "artifacts").rmdir()
                anton_dir.rmdir()
            away.rename(anton_dir)

    def lstat(path, *args, **kwargs):
        if race == "gone" and not raced and os.fspath(path) == str(planted):
            with moved_away(decoy=False):
                return seen_lstat(path, *args, **kwargs)
        return seen_lstat(path, *args, **kwargs)

    def stat_at(path, *args, dir_fd=None, **kwargs):
        if race == "gone" and not raced and dir_fd is not None and path == planted.name:
            with moved_away(decoy=False):
                return seen_stat(path, *args, dir_fd=dir_fd, **kwargs)
        return seen_stat(path, *args, dir_fd=dir_fd, **kwargs)

    def listdir(path="."):
        if race == "decoy" and not raced and _is_entry(path, artifacts):
            with moved_away(decoy=True):
                return real_listdir(path)
        return real_listdir(path)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "stat", stat_at)
    monkeypatch.setattr(os, "listdir", listdir)
    workspace = Workspace(tmp_path)

    for _start in range(2):
        with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
            workspace.initialize(private=True)
        assert not [entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)]
        assert planted.exists()
    assert raced == ([] if race == "none" else [race])


@_posix_only
def test_a_link_swapped_in_while_the_walk_asks_whether_owners_are_recorded_hides_nothing(
    tmp_path, monkeypatch, umask_022, seen_with
):
    """An account that can rename .anton swaps in a link to its own folder on a filesystem that records no owner.

    It does so just as the walk first meets the planted file and asks
    whether the filesystem records owners. Such a folder can be on a FAT
    disk image that any macOS account can attach, where a file anyone makes
    reports a foreign uid. Had the walk asked .anton's path, past the link,
    it would have compared no owner, passed the planted file, and left its
    marker in the real .anton through the folder it opened. The walk asks
    the folder it opened, so the planted file is refused and no marker is
    left.
    """
    anton_dir = tmp_path / ".anton"
    planted = _deep_file(anton_dir)
    away = tmp_path / ".anton-away"
    attached = tmp_path / "attached" / "folder"
    attached.mkdir(parents=True)
    attached_st = os.lstat(attached)
    seen_with(planted, st_uid=os.getuid() + 1)
    # seen_with's stat, which reports the planted file as another account's.
    seen_stat, real_open, real_fstat = os.stat, os.open, os.fstat
    made_there: set[tuple[int, int]] = set()
    swapped: list[str] = []

    def stat_at(path, *args, dir_fd=None, **kwargs):
        if not swapped and dir_fd is not None and path == planted.name:
            swapped.append("link")
            anton_dir.rename(away)
            anton_dir.symlink_to(attached, target_is_directory=True)
        return seen_stat(path, *args, dir_fd=dir_fd, **kwargs)

    def open_at(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if flags & os.O_CREAT and dir_fd is not None and os.path.samestat(real_fstat(dir_fd), attached_st):
            made = real_fstat(fd)
            made_there.add((made.st_dev, made.st_ino))
        return fd

    def fstat(fd):
        st = real_fstat(fd)
        if (st.st_dev, st.st_ino) not in made_there:
            return st
        # A file made on the attached disk reports the disk's one uid.
        values = list(st[:10])
        values[stat.ST_UID] = os.getuid() + 2
        return os.stat_result(values)

    monkeypatch.setattr(os, "stat", stat_at)
    monkeypatch.setattr(os, "open", open_at)
    monkeypatch.setattr(os, "fstat", fstat)
    try:
        with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
            Workspace(tmp_path).initialize(private=True)
    finally:
        if swapped:
            # The account moves the real .anton back.
            anton_dir.unlink()
            away.rename(anton_dir)

    assert swapped == ["link"]
    assert not [entry for entry in os.listdir(anton_dir) if entry.startswith(_TREE_MARKER)]
    assert planted.exists()


@_posix_only
def test_a_link_swapped_in_while_the_walk_reads_the_marker_leaves_a_shared_file_no_marker(
    tmp_path, monkeypatch, umask_022, seen_with
):
    """A file at the marker's name that group members may write is no marker, wherever the folder keeps modes.

    An account that can rename .anton swaps in a link to an open folder of
    its own just as the walk reads that file. Had the walk asked .anton's
    path, past the link, whether the folder keeps modes, the open folder's
    0755 would have said no, the file's group bits would not have counted,
    and the walk would have stopped there. The walk asks the folder it
    opened, so it runs and refuses the planted file.
    """
    anton_dir = tmp_path / ".anton"
    planted = _deep_file(anton_dir)
    shared = anton_dir / _TREE_MARKER
    shared.write_text(_MARKER_BODY)
    os.chmod(shared, 0o664)
    os.chmod(anton_dir, 0o700)
    away = tmp_path / ".anton-away"
    theirs = tmp_path / "theirs"
    theirs.mkdir(mode=0o755)
    seen_with(planted, st_uid=os.getuid() + 1)
    seen_stat = os.stat
    swapped: list[str] = []

    def stat_at(path, *args, dir_fd=None, **kwargs):
        if not swapped and dir_fd is not None and path == _TREE_MARKER:
            swapped.append("link")
            anton_dir.rename(away)
            anton_dir.symlink_to(theirs, target_is_directory=True)
        return seen_stat(path, *args, dir_fd=dir_fd, **kwargs)

    monkeypatch.setattr(os, "stat", stat_at)
    try:
        with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
            Workspace(tmp_path).initialize(private=True)
    finally:
        if swapped:
            anton_dir.unlink()
            away.rename(anton_dir)

    assert swapped == ["link"]
    assert planted.exists()


@_posix_only
def test_a_folder_moved_while_the_walk_cuts_a_second_name_gets_the_copy_in_place(
    tmp_path, monkeypatch, umask_022, unprotected_hard_links
):
    """An account that can rename .anton swaps a decoy in while the walk cuts a second name, and moves the real one back after.

    It does so once the walk has opened the user's file. Had the cut made
    its copy and renamed it by the file's path, the copy would have landed
    in the decoy, and the user's file would have kept the account's name
    for good, behind the marker the walk then leaves in the real .anton.
    The walk cuts through the folder it opened, so the user's file has one
    name and the decoy gets nothing.
    """
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "their-name.csv")
    away = tmp_path / ".anton-away"
    decoy = tmp_path / ".anton-decoy"
    (decoy / "artifacts" / "report").mkdir(parents=True)
    real_open, real_replace = os.open, os.replace
    swapped: list[str] = []

    def open_file(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if not swapped and os.path.basename(os.fspath(path)) == shared.name:
            swapped.append("decoy")
            anton_dir.rename(away)
            decoy.rename(anton_dir)
        return fd

    def replace(*args, **kwargs):
        try:
            return real_replace(*args, **kwargs)
        finally:
            if swapped == ["decoy"]:
                swapped.append("back")
                anton_dir.rename(decoy)
                away.rename(anton_dir)

    monkeypatch.setattr(os, "open", open_file)
    monkeypatch.setattr(os, "replace", replace)

    Workspace(tmp_path).initialize(private=True)

    assert swapped == ["decoy", "back"]
    assert os.lstat(shared).st_nlink == 1
    assert shared.read_text() == "kept\n"
    assert os.listdir(decoy / "artifacts" / "report") == []
    assert (anton_dir / _TREE_MARKER).is_file()


@_posix_only
def test_the_walks_cut_makes_its_copy_only_at_a_free_name(tmp_path, monkeypatch, umask_022, unprotected_hard_links):
    """A link planted at the name the cut's copy takes leads nowhere: the copy is made only where nothing holds the name.

    The test fixes the copy's random name to plant the link there. Opened
    through the link, the copy would have overwritten the file it leads to,
    and the rename would have left the link at the user's file's name.
    """
    import secrets

    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "their-name.csv")
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text("elsewhere\n")
    monkeypatch.setattr(secrets, "token_hex", lambda nbytes=None: "0" * 16)
    planted = shared.with_name(f"{shared.name}.anton-write-{'0' * 16}.tmp")
    planted.symlink_to(elsewhere)

    with pytest.raises(PermissionError, match=re.escape(f"anton could not give {_DEEP} a single name")):
        Workspace(tmp_path).initialize(private=True)

    assert elsewhere.read_text() == "elsewhere\n"
    assert os.path.islink(planted)
    assert (shared.read_text(), os.lstat(shared).st_nlink) == ("kept\n", 2)


@_posix_only
def test_the_walks_cut_sweeps_a_stale_copy_and_keeps_a_fresh_one(tmp_path, umask_022, unprotected_hard_links):
    """A cut that stopped, such as on a full disk, leaves its copy beside the file: five minutes on, the next cut there removes it."""
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "their-name.csv")
    stale = shared.with_name(f"{shared.name}.anton-write-0123456789abcdef.tmp")
    fresh = shared.with_name(f"{shared.name}.anton-write-fedcba9876543210.tmp")
    for path in (stale, fresh):
        path.write_text("partial")
    old = time.time() - 6 * 60
    os.utime(stale, (old, old))

    Workspace(tmp_path).initialize(private=True)

    assert os.lstat(shared).st_nlink == 1
    assert not stale.exists()
    assert fresh.read_text() == "partial"


@_posix_only
@pytest.mark.parametrize(
    ("mode", "failure", "cut"),
    [(0o644, errno.EPERM, True), (0o755, errno.EPERM, True), (0o755, errno.EIO, False)],
    ids=["copy-0600", "copy-0700-keeps-no-modes", "copy-0700-another-error"],
)
def test_the_walks_cut_follows_the_chmod_rule_where_a_file_keeps_no_mode(
    tmp_path, monkeypatch, caplog, umask_022, unprotected_hard_links, mode, failure, cut
):
    """A filesystem that keeps no modes can refuse a file's chmod, with EPERM, while it takes a folder's.

    A copy that keeps only the owner's read and write bits (0600) needs no
    chmod. Any other copy that such a filesystem refuses the owner's mode
    keeps the 0600 it was made with, after a warning, and the cut goes on,
    as `make_private_dir` uses such a folder as it is. Any other error
    refuses the folder, naming the file.
    """
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.chmod(shared, mode)
    os.link(shared, tmp_path / "their-name.csv")
    real_fchmod = os.fchmod
    refused: list[int] = []

    def fchmod(fd, new_mode):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            refused.append(new_mode)
            raise OSError(failure, os.strerror(failure))
        return real_fchmod(fd, new_mode)

    monkeypatch.setattr(os, "fchmod", fchmod)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        if cut:
            Workspace(tmp_path).initialize(private=True)
        else:
            with pytest.raises(PermissionError, match=re.escape(f"anton could not give {_DEEP} a single name")):
                Workspace(tmp_path).initialize(private=True)

    assert refused == ([] if mode == 0o644 else [0o700])
    st = os.lstat(shared)
    assert (st.st_nlink, stat.S_IMODE(st.st_mode)) == ((1, 0o600) if cut else (2, mode))
    assert shared.read_text() == "kept\n"
    warned = [
        getattr(record, "reason", None)
        for record in caplog.records
        if record.name == _HELPER and getattr(record, "event", None) == "private_folder_modes_not_kept"
    ]
    assert warned == (["EPERM"] if cut and refused else [])


@_posix_only
@pytest.mark.parametrize(
    ("mode", "failure", "cut"),
    [(0o644, errno.EPERM, True), (0o755, errno.EPERM, True), (0o755, errno.EIO, False)],
    ids=["copy-0600", "copy-0700-keeps-no-modes", "copy-0700-another-error"],
)
def test_the_named_entry_checks_cut_follows_the_chmod_rule_where_a_file_keeps_no_mode(
    tmp_path, monkeypatch, caplog, umask_022, unprotected_hard_links, mode, failure, cut
):
    """A name anton reads, such as memory/lessons.md, is checked before the walk, and its second name is cut by the file's path.

    That cut follows the walk's chmod rule: a copy that keeps only the
    owner's read and write bits (0600) needs no chmod, a copy whose owner's
    mode the filesystem refuses with EPERM keeps the 0600 it was made with,
    after a warning, and any other error refuses the folder, naming the file.
    """
    lessons = tmp_path / ".anton" / "memory" / "lessons.md"
    lessons.parent.mkdir(parents=True)
    lessons.write_text("kept\n")
    os.chmod(lessons, mode)
    os.link(lessons, tmp_path / "their-name.md")
    real_fchmod = os.fchmod
    refused: list[int] = []

    def fchmod(fd, new_mode):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            refused.append(new_mode)
            raise OSError(failure, os.strerror(failure))
        return real_fchmod(fd, new_mode)

    monkeypatch.setattr(os, "fchmod", fchmod)
    shown = os.path.join(".anton", "memory", "lessons.md")

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        if cut:
            Workspace(tmp_path).initialize(private=True)
        else:
            with pytest.raises(PermissionError, match=re.escape(f"anton could not give {shown} a single name")):
                Workspace(tmp_path).initialize(private=True)

    assert refused == ([] if mode == 0o644 else [0o700])
    st = os.lstat(lessons)
    assert (st.st_nlink, stat.S_IMODE(st.st_mode)) == ((1, 0o600) if cut else (2, mode))
    assert lessons.read_text() == "kept\n"
    warned = [
        getattr(record, "reason", None)
        for record in caplog.records
        if record.name == _HELPER and getattr(record, "event", None) == "private_folder_modes_not_kept"
    ]
    assert warned == (["EPERM"] if cut and refused else [])


@_posix_only
def test_the_walk_refuses_the_folder_it_opened_when_another_account_owns_it(tmp_path, monkeypatch):
    """`make_private_dir` checked the folder by its name; the walk checks the folder it opened, past any link, again."""
    from anton.utils.private_dir import check_private_tree_once

    folder = tmp_path / ".anton"
    folder.mkdir(mode=0o700)
    (folder / "notes.md").write_text("kept\n")
    root = os.lstat(folder)
    real_fstat = os.fstat

    def fstat(fd):
        st = real_fstat(fd)
        if not os.path.samestat(st, root):
            return st
        values = list(st[:10])
        values[stat.ST_UID] = os.getuid() + 1
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", fstat)

    with pytest.raises(PermissionError, match=r"^\[Errno 13\] \.anton belongs to another account"):
        check_private_tree_once(
            folder=folder, shown_from=tmp_path, marker=_TREE_MARKER, closed_this_run=False, close_folders=True
        )
    assert os.listdir(folder) == ["notes.md"]


@_posix_only
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root reads every folder")
def test_the_walk_refuses_an_entry_it_cannot_read(tmp_path, umask_022):
    anton_dir = tmp_path / ".anton"
    sealed = anton_dir / "artifacts" / "sealed"
    sealed.mkdir(parents=True)
    os.chmod(sealed, 0)
    try:
        with pytest.raises(
            PermissionError,
            match=re.escape(
                f"anton could not read {os.path.join('.anton', 'artifacts', 'sealed')}, so it may belong to another account"
            ),
        ):
            Workspace(tmp_path).initialize(private=True)
    finally:
        os.chmod(sealed, 0o700)

    assert not (anton_dir / _TREE_MARKER).exists()


@_posix_only
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root owns past every owner check")
def test_the_walk_follows_no_link(tmp_path, umask_022):
    """A link counts by its own owner: the user's link into root's folder leads the walk nowhere."""
    roots = Path("/usr/share")
    if os.stat(roots).st_uid != 0:
        pytest.skip(f"{roots} is not root's here")
    link = tmp_path / ".anton" / "artifacts" / "shared"
    link.parent.mkdir(parents=True)
    link.symlink_to(roots, target_is_directory=True)

    Workspace(tmp_path).initialize(private=True)

    assert (tmp_path / ".anton" / _TREE_MARKER).is_file()


@_posix_only
@pytest.mark.parametrize("mount_owner", ["another-account", "user"])
def test_the_walk_checks_a_mounted_folders_owner_and_never_enters_it(tmp_path, umask_022, seen_with, mount_owner):
    """A folder inside .anton that another filesystem is mounted on: its own owner is compared, and what it holds is not the walk's.

    The owner comes before the device, as in cowork-server's walk, which
    shares the marker: a mounted folder another account owns is refused and
    leaves no marker, and one the user owns is passed but not entered, so a
    file of another account's inside it goes unseen.
    """
    anton_dir = tmp_path / ".anton"
    mounted = anton_dir / "artifacts" / "mounted"
    inside = mounted / "data.csv"
    inside.parent.mkdir(parents=True)
    inside.write_text("x")
    other_device = {"st_dev": lambda device: device + 1}
    mounted_owner = {"st_uid": os.getuid() + 1} if mount_owner == "another-account" else {}
    seen_with(mounted, **other_device, **mounted_owner)
    seen_with(inside, **other_device, st_uid=os.getuid() + 1)

    if mount_owner == "another-account":
        with pytest.raises(
            PermissionError,
            match=re.escape(f"{os.path.join('.anton', 'artifacts', 'mounted')} belongs to another account"),
        ):
            Workspace(tmp_path).initialize(private=True)
        assert not (anton_dir / _TREE_MARKER).exists()
    else:
        Workspace(tmp_path).initialize(private=True)
        assert (anton_dir / _TREE_MARKER).is_file()


@_posix_only
@pytest.mark.parametrize("umask", [0o002, 0o022], ids=["0775", "0755"])
def test_the_walk_closes_each_folder_it_enters_to_other_accounts(tmp_path, monkeypatch, umask):
    """Under umask 002 every folder anton made is 0775, and a group member that holds one as its working folder could add a file there after the walk.

    So the walk takes the group and other bits off each folder, read bits
    included, before it lists it: an entry added after the listing would go
    unchecked. A file keeps its mode: the closed folder above it leaves it
    unreachable by name.
    """
    old = os.umask(umask)
    try:
        anton_dir = tmp_path / ".anton"
        planted_here = _deep_file(anton_dir)
        # Not a scratchpad folder: under umask 002 the walk removes those
        # (test_a_project_walk_removes_scratchpad_folders_another_account_could_write).
        nested = anton_dir / "output" / "pad" / "lib"
        nested.mkdir(parents=True)
    finally:
        os.umask(old)
    report = planted_here.parent
    folders = (anton_dir, anton_dir / "artifacts", report, anton_dir / "output", nested.parent, nested)
    assert {_mode(folder) for folder in folders} == {0o777 & ~umask}
    assert _mode(planted_here) == 0o666 & ~umask
    real_listdir = os.listdir
    listed_with: dict[tuple[int, int], int] = {}

    def listdir(path="."):
        if isinstance(path, int):
            # The walk lists each folder through its descriptor: the mode it has then.
            st = os.fstat(path)
            listed_with[(st.st_dev, st.st_ino)] = stat.S_IMODE(st.st_mode)
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", listdir)

    Workspace(tmp_path).initialize(private=True)

    for folder in folders:
        st = os.lstat(folder)
        assert (listed_with.get((st.st_dev, st.st_ino)), stat.S_IMODE(st.st_mode)) == (0o700, 0o700), folder
    assert _mode(planted_here) == 0o666 & ~umask
    assert (anton_dir / _TREE_MARKER).is_file()


@_posix_only
@pytest.mark.parametrize(
    ("failure", "warned"),
    [
        (OSError(errno.EPERM, os.strerror(errno.EPERM)), "EPERM"),
        (OSError(errno.EIO, os.strerror(errno.EIO)), None),
        (None, "mode_not_kept"),
    ],
    ids=["keeps-no-modes", "another-error", "mode-not-kept"],
)
def test_closing_a_folder_follows_the_chmod_rule_of_the_folder_itself(
    tmp_path, umask_022, monkeypatch, caplog, failure, warned
):
    """A chmod error that says the filesystem keeps no modes warns once and lets the walk go on; any other stops it.

    So does a chmod that succeeds while the folder still reads its old mode
    ("mode-not-kept"), as `make_private_dir` treats .anton itself.
    """
    refused = warned is None
    anton_dir = tmp_path / ".anton"
    report = _deep_file(anton_dir).parent
    os.chmod(report, 0o775)
    report_st = os.lstat(report)
    real_fchmod = os.fchmod
    tried: list[int] = []

    def fchmod(fd, mode):
        if not os.path.samestat(os.fstat(fd), report_st):
            return real_fchmod(fd, mode)
        tried.append(mode)
        if failure is not None:
            raise failure

    monkeypatch.setattr(os, "fchmod", fchmod)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        if refused:
            with pytest.raises(PermissionError, match=r"could not finish checking what \.anton holds \(.*Try again"):
                Workspace(tmp_path).initialize(private=True)
        else:
            Workspace(tmp_path).initialize(private=True)

    assert tried == [0o700]
    assert _mode(report) == 0o775
    assert (anton_dir / _TREE_MARKER).is_file() is not refused
    warnings = [(getattr(r, "event", None), getattr(r, "reason", None)) for r in caplog.records if r.name == _HELPER]
    assert warnings == ([] if refused else [("private_folder_modes_not_kept", warned)])


@_posix_only
def test_the_walk_still_cuts_where_the_filesystem_records_no_owner(
    tmp_path, monkeypatch, umask_022, unprotected_hard_links
):
    """Every entry there reports the same foreign uid, so owners are not compared, but a second name is still cut."""
    anton_dir = tmp_path / ".anton"
    shared = _deep_file(anton_dir)
    os.link(shared, tmp_path / "their-name.csv")
    other_uid = os.getuid() + 1
    monkeypatch.setattr(os, "getuid", lambda: other_uid)

    Workspace(tmp_path).initialize(private=True)

    assert os.lstat(shared).st_nlink == 1
    assert (anton_dir / _TREE_MARKER).is_file()


# ── Scratchpad folders another account could write ──────────────────────────
#
# The next scratchpad loads a saved session with dill and runs its
# environment's code, so what another account wrote into either runs as the
# user. The walk can't tell what changed, only who could write, and the
# scratchpad makes both folders again.


def _scratchpad_folders(anton_dir: Path) -> tuple[Path, Path]:
    """A saved session and a file in a scratchpad environment, at the modes the umask gives."""
    session = anton_dir / "scratchpad-sessions" / "conv-1" / "main.pkl"
    session.parent.mkdir(parents=True)
    session.write_bytes(b"saved namespace")
    venv_file = anton_dir / "scratchpad-venvs" / "main" / "lib" / "site.py"
    venv_file.parent.mkdir(parents=True)
    venv_file.write_text("import os\n")
    return session, venv_file


def _scratchpad_removals(caplog) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == _HELPER and getattr(record, "event", None) == "scratchpad_folders_removed"
    ]


def test_the_scratchpad_folders_are_the_ones_the_scratchpad_makes():
    from anton.core.backends.local import default_venvs_base, snapshot_dir
    from anton.workspace import SCRATCHPAD_FOLDERS

    venvs = default_venvs_base(Path("/project"))
    assert (snapshot_dir(venvs, "conv-1").parent.name, venvs.name) == SCRATCHPAD_FOLDERS
    assert venvs.parent == Path("/project/.anton")


@_posix_only
@pytest.mark.parametrize("shared", ["session-file", "sessions-folder", "venv-folder"])
def test_a_project_walk_removes_scratchpad_folders_another_account_could_write(tmp_path, umask_022, caplog, shared):
    """Under umask 002 a saved session is 0664, and another account in the group could append to it or rewrite it.

    One such entry anywhere in either folder removes both, and one warning
    names the removal. What else the folder holds stays.
    """
    anton_dir = tmp_path / ".anton"
    session, venv_file = _scratchpad_folders(anton_dir)
    kept = _deep_file(anton_dir)
    writable = {
        "session-file": session,
        "sessions-folder": anton_dir / "scratchpad-sessions",
        "venv-folder": venv_file.parent,
    }[shared]
    writable.chmod(_mode(writable) | stat.S_IWGRP)
    anton_dir.chmod(0o775)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        Workspace(tmp_path).initialize(private=True)

    assert not os.path.lexists(anton_dir / "scratchpad-sessions")
    assert not os.path.lexists(anton_dir / "scratchpad-venvs")
    assert kept.read_text() == "kept\n"
    (removal,) = _scratchpad_removals(caplog)
    assert removal.levelno == logging.WARNING
    assert removal.count == 2
    assert (anton_dir / _TREE_MARKER).is_file()


@_posix_only
def test_a_project_walk_keeps_scratchpad_folders_no_other_account_could_write(tmp_path, umask_022, caplog):
    """Under umask 022 the walk only closes their folders, as it closes every folder it enters.

    The environment's link to its interpreter has mode 0777 on Linux, which
    means nothing, so it counts for nothing.
    """
    anton_dir = tmp_path / ".anton"
    session, venv_file = _scratchpad_folders(anton_dir)
    link = venv_file.parent / "python"
    link.symlink_to(sys.executable)
    if os.chmod in os.supports_follow_symlinks:
        # macOS gives a link the umask's mode; give it Linux's.
        os.chmod(link, 0o777, follow_symlinks=False)
    anton_dir.chmod(0o755)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        Workspace(tmp_path).initialize(private=True)

    assert session.read_bytes() == b"saved namespace"
    assert venv_file.read_text() == "import os\n"
    assert not _scratchpad_removals(caplog)
    for folder in (anton_dir / "scratchpad-sessions", session.parent, anton_dir / "scratchpad-venvs", venv_file.parent):
        assert _mode(folder) == 0o700, folder


def _scratchpad_kept_unproven(caplog) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == _HELPER and getattr(record, "event", None) == "scratchpad_folders_not_proven"
    ]


@_posix_only
@pytest.mark.parametrize(
    ("mode", "members", "removed"),
    [
        (0o664, {"USER"}, False),
        (0o664, {"USER", "someone"}, True),
        (0o664, {"USER", "an-admin"}, False),
        (0o646, {"USER"}, True),
        (0o664, None, True),
    ],
    ids=[
        "group-of-the-user-alone",
        "group-with-another-member",
        "group-of-administrators",
        "others-can-write",
        "group-unknown",
    ],
)
def test_a_project_walk_removes_scratchpad_folders_only_on_proven_exposure(
    tmp_path, umask_022, caplog, account_directory, mode, members, removed
):
    """Under umask 002 every saved session is 0664; that lets another account in only when the file's group has one.

    Ubuntu gives each user a group of their own, so its scratchpad folders
    stay. A group with another member, a group whose members can't be read,
    and the other-write bit each let another account write, so both folders
    go. Administrators can already act as root, so a group of them lets no
    other account in.
    """
    anton_dir = tmp_path / ".anton"
    session, venv_file = _scratchpad_folders(anton_dir)
    session.chmod(mode)
    if members is not None:
        account_directory(members={os.lstat(session).st_gid: members}, administrators={"an-admin"})

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        Workspace(tmp_path).initialize(private=True)

    assert os.path.lexists(anton_dir / "scratchpad-sessions") is not removed
    assert os.path.lexists(anton_dir / "scratchpad-venvs") is not removed
    assert len(_scratchpad_removals(caplog)) == (1 if removed else 0)
    assert not _scratchpad_kept_unproven(caplog)
    if not removed:
        assert session.read_bytes() == b"saved namespace"


@_posix_only
def test_a_project_walk_removes_scratchpad_folders_that_hold_another_accounts_file(
    tmp_path, umask_022, seen_with, caplog
):
    """Another account can write its own file, whatever the file's mode, so the folders go instead of the walk refusing the project."""
    anton_dir = tmp_path / ".anton"
    session, _ = _scratchpad_folders(anton_dir)
    seen_with(session, st_uid=os.getuid() + 1)

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        Workspace(tmp_path).initialize(private=True)

    assert not os.path.lexists(anton_dir / "scratchpad-sessions")
    assert len(_scratchpad_removals(caplog)) == 1
    assert (anton_dir / _TREE_MARKER).is_file()


@_posix_only
@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root reads past every mode")
@pytest.mark.parametrize(
    ("name", "mode"),
    [("conv-2", 0o755), ("conv-2", 0), ("", 0o755)],
    ids=["one-in-it-can-open", "one-in-it-cannot-open", "the-folder-itself"],
)
def test_a_scratchpad_folder_another_account_owns_is_exposed_by_its_owner_before_the_check_opens_it(
    tmp_path, umask_022, seen_with, caplog, name, mode
):
    """Another account can write its own folder, whatever it holds, so the folder's lstat proves the exposure.

    The folders go when the user can remove them. When the user can't open
    that folder, as with another account's 0700 folder, the removal can't
    empty it either: the project is refused, and the message says the
    folders other accounts could write could not be removed, not that anton
    could not tell whether they could.
    """
    anton_dir = tmp_path / ".anton"
    _scratchpad_folders(anton_dir)
    theirs = anton_dir / "scratchpad-sessions" / name
    theirs.mkdir(exist_ok=True)
    seen_with(theirs, st_uid=os.getuid() + 1)
    theirs.chmod(mode)
    try:
        with caplog.at_level(logging.WARNING, logger=_HELPER):
            if mode:
                Workspace(tmp_path).initialize(private=True)
            else:
                shown = re.escape(os.path.join(".anton", "scratchpad-sessions"))
                with pytest.raises(
                    PermissionError, match=f"anton could not remove {shown}, which other accounts could write"
                ):
                    Workspace(tmp_path).initialize(private=True)

        assert not _scratchpad_kept_unproven(caplog)
        if mode:
            assert not os.path.lexists(anton_dir / "scratchpad-sessions")
            assert len(_scratchpad_removals(caplog)) == 1
    finally:
        if theirs.exists():
            theirs.chmod(0o700)


@_posix_only
@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root reads past every mode")
@pytest.mark.parametrize("mode", [0, 0o600], ids=["cannot-open", "cannot-search"])
def test_a_scratchpad_entry_the_walk_cannot_read_is_not_proven_and_keeps_the_folders(tmp_path, umask_022, caplog, mode):
    """A folder the user can't open, or can list but not search, may or may not hold what another account wrote; it is kept, with a warning, and the walk then refuses it by name.

    In the folder the user can list but not search, the check sees each
    entry's name and can't read who owns it or its mode.
    """
    anton_dir = tmp_path / ".anton"
    session, _ = _scratchpad_folders(anton_dir)
    locked = session.parent / "locked"
    locked.mkdir()
    (locked / "inside.pkl").write_bytes(b"saved namespace")
    locked.chmod(mode)
    try:
        with caplog.at_level(logging.WARNING, logger=_HELPER), pytest.raises(
            PermissionError, match="anton could not read"
        ):
            Workspace(tmp_path).initialize(private=True)

        assert session.read_bytes() == b"saved namespace"
        assert not _scratchpad_removals(caplog)
        assert len(_scratchpad_kept_unproven(caplog)) == 1
    finally:
        locked.chmod(0o700)


@_posix_only
def test_scratchpad_folders_stay_once_the_walk_has_run(tmp_path, umask_022):
    """The scratchpad makes its environments under the user's umask, 0775 under 002, inside a .anton that is 0700 by then.

    No other account can reach them there, so a start that finds its marker
    keeps them.
    """
    anton_dir = tmp_path / ".anton"
    session, venv_file = _scratchpad_folders(anton_dir)
    venv_file.parent.chmod(0o775)
    anton_dir.chmod(0o700)
    marker = anton_dir / _TREE_MARKER
    marker.write_text(_MARKER_BODY)
    marker.chmod(0o600)

    Workspace(tmp_path).initialize(private=True)

    assert session.read_bytes() == b"saved namespace"
    assert venv_file.read_text() == "import os\n"


@_posix_only
def test_scratchpad_cleanup_preserves_files_on_a_nested_volume(tmp_path, seen_with, umask_022):
    anton_dir = tmp_path / ".anton"
    session, _ = _scratchpad_folders(anton_dir)
    session.parent.chmod(0o775)
    mounted = session.parent / "volume"
    mounted.mkdir()
    kept = mounted / "dataset.csv"
    kept.write_text("keep")
    seen_with(mounted, st_dev=lambda device: device + 1)

    with pytest.raises(PermissionError, match="mount point"):
        Workspace(tmp_path).initialize(private=True)
    assert kept.read_text() == "keep"
    assert not (anton_dir / _TREE_MARKER).exists()


@_posix_only
def test_scratchpad_cleanup_stops_at_a_bind_mount_on_the_same_device(tmp_path, monkeypatch, umask_022):
    """A bind mount keeps its filesystem's device, so only its mount ID stops the cleanup from emptying it (`_remove_tree_at`)."""
    from anton.utils import private_dir

    anton_dir = tmp_path / ".anton"
    session, _ = _scratchpad_folders(anton_dir)
    (anton_dir / "scratchpad-sessions").chmod(0o775)
    volume = session.parent / "volume"
    volume.mkdir()
    kept = volume / "dataset.csv"
    kept.write_text("keep")
    mounted = volume.stat()
    monkeypatch.setattr(private_dir, "_mount_id", lambda fd: "2" if os.path.samestat(os.fstat(fd), mounted) else "1")

    with pytest.raises(PermissionError, match="mount point"):
        Workspace(tmp_path).initialize(private=True)
    assert kept.read_text() == "keep"
    assert not (anton_dir / _TREE_MARKER).exists()


@_posix_only
def test_mount_permissions_alone_do_not_trigger_scratchpad_cleanup(tmp_path, monkeypatch, umask_022):
    from anton.utils import private_dir

    project = tmp_path / ".anton"
    session, _ = _scratchpad_folders(project)
    volume = session.parent / "mounted"
    volume.mkdir()
    volume.chmod(0o775)
    sample = volume / "data.csv"
    sample.write_text("keep")
    sample.chmod(0o664)
    mounted = volume.stat()

    def mount_id(fd):
        return "volume" if os.path.samestat(os.fstat(fd), mounted) else "home"

    monkeypatch.setattr(private_dir, "_mount_id", mount_id)
    Workspace(tmp_path).initialize(private=True)
    assert session.read_bytes() == b"saved namespace"
    assert stat.S_IMODE(volume.stat().st_mode) == 0o775
    assert stat.S_IMODE(sample.stat().st_mode) == 0o664


_linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux mount IDs from /proc")

#: What gVisor's fdinfo held before it gave a mount ID: no ``mnt_id:`` line.
_FDINFO_WITHOUT_A_MOUNT_ID = "pos:\t0\nflags:\t02100000\n"


def _fdinfo_reads(monkeypatch, read: Callable[[], str]) -> None:
    """Make each open of ``/proc/self/fdinfo/<fd>`` in private_dir return what ``read()`` returns, or raise what it raises.

    Only those opens: `_mount_id` is the code under test, so the test
    replaces what Linux gives it, not the function.
    """
    import builtins
    import io

    from anton.utils import private_dir

    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        if isinstance(file, str) and file.startswith("/proc/self/fdinfo/"):
            return io.StringIO(read())
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(private_dir, "open", fake_open, raising=False)


def _no_proc() -> str:
    raise FileNotFoundError(errno.ENOENT, "No such file or directory", "/proc/self/fdinfo/3")


@_linux_only
@pytest.mark.parametrize(
    ("read", "found"),
    [
        (lambda: "pos:\t0\nflags:\t02100000\nmnt_id:\t42\n", "42"),
        (lambda: _FDINFO_WITHOUT_A_MOUNT_ID, None),
        (_no_proc, None),
    ],
    ids=["a-mount-id", "no-mount-id-line", "no-proc"],
)
def test_a_descriptors_mount_id_is_unknown_only_where_linux_gives_none(tmp_path, monkeypatch, read, found):
    from anton.utils.private_dir import _mount_id

    _fdinfo_reads(monkeypatch, read)
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        assert _mount_id(fd) == found
    finally:
        os.close(fd)


@_linux_only
@pytest.mark.parametrize("read", [lambda: _FDINFO_WITHOUT_A_MOUNT_ID, _no_proc], ids=["no-mount-id-line", "no-proc"])
def test_a_walk_where_linux_gives_no_mount_id_finishes_by_devices_alone(tmp_path, monkeypatch, umask_022, read):
    """Linux before 3.15 and older gVisor sandboxes give no mount ID, and a system without /proc gives none either.

    The walk then tells folders apart by their devices, closes, cuts and
    removes as it does elsewhere, and leaves its marker, rather than
    refusing the project at every start.
    """
    anton_dir = tmp_path / ".anton"
    notes = anton_dir / "context" / "notes"
    notes.mkdir(parents=True)
    notes.chmod(0o775)
    linked = notes / "linked.md"
    linked.write_text("kept\n")
    linked.chmod(0o664)
    elsewhere = tmp_path / "linked-elsewhere.md"
    os.link(linked, elsewhere)
    _, venv_file = _scratchpad_folders(anton_dir)
    venv_file.chmod(0o664)
    _fdinfo_reads(monkeypatch, read)

    Workspace(tmp_path).initialize(private=True)

    assert _mode(notes) == 0o700
    assert os.lstat(linked).st_nlink == 1 and os.lstat(elsewhere).st_nlink == 1
    assert not os.path.lexists(anton_dir / "scratchpad-venvs")
    assert (anton_dir / _TREE_MARKER).is_file()


@_linux_only
@pytest.mark.parametrize("scratchpad", [False, True], ids=["walk", "scratchpad-check"])
def test_a_walk_whose_fdinfo_read_fails_otherwise_is_refused_and_leaves_no_marker(
    tmp_path, monkeypatch, umask_022, scratchpad
):
    """Any other error is no "unknown": an ID missing for one folder beside another's would read as a mount, and the walk would pass it unchecked.

    The folder is refused with the walk's own message, which says to try
    again, whether the read fails at the walk's start or in the scratchpad's
    check before it.
    """
    from anton.utils.private_dir import PrivateFolderRefused

    anton_dir = tmp_path / ".anton"
    notes = anton_dir / "context" / "notes"
    notes.mkdir(parents=True)
    notes.chmod(0o775)
    if scratchpad:
        _, venv_file = _scratchpad_folders(anton_dir)
        venv_file.chmod(0o664)

    def too_many_files() -> str:
        raise OSError(errno.EMFILE, "Too many open files")

    _fdinfo_reads(monkeypatch, too_many_files)

    with pytest.raises(PrivateFolderRefused, match=r"Too many open files\), so it won't use it yet\. Try again"):
        Workspace(tmp_path).initialize(private=True)

    assert not (anton_dir / _TREE_MARKER).exists()
    if scratchpad:
        assert venv_file.is_file()


@_posix_only
def test_a_scratchpad_folder_the_walk_cannot_remove_refuses_the_folder_and_the_next_start_tries_again(
    tmp_path, umask_022, monkeypatch
):
    """The folder is 0700 by the next start, so only a walk that left no marker gets to remove what another account could write."""
    import anton.utils.private_dir as private_dir

    anton_dir = tmp_path / ".anton"
    session, _ = _scratchpad_folders(anton_dir)
    session.chmod(0o664)
    remove_tree = private_dir._remove_tree_at

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(private_dir, "_remove_tree_at", fail)
    shown = os.path.join(".anton", "scratchpad-sessions")

    with pytest.raises(
        PermissionError, match=re.escape(f"anton could not remove {shown}, which other accounts could write")
    ):
        Workspace(tmp_path).initialize(private=True)

    assert session.read_bytes() == b"saved namespace"
    assert not (anton_dir / _TREE_MARKER).exists()
    monkeypatch.setattr(private_dir, "_remove_tree_at", remove_tree)
    Workspace(tmp_path).initialize(private=True)
    assert not os.path.lexists(anton_dir / "scratchpad-sessions")
    assert (anton_dir / _TREE_MARKER).is_file()


@_posix_only
def test_a_scratchpad_folder_the_walk_cannot_read_refuses_the_folder_and_says_to_try_again(
    tmp_path, umask_022, monkeypatch
):
    """An error such as EIO says nothing about who could write the folder, so it neither keeps nor removes it."""
    anton_dir = tmp_path / ".anton"
    session, _ = _scratchpad_folders(anton_dir)
    session.chmod(0o664)
    real_fwalk = os.fwalk

    def fwalk(top=".", *args, **kwargs):
        if top in ("scratchpad-sessions", "scratchpad-venvs"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_fwalk(top, *args, **kwargs)

    monkeypatch.setattr(os, "fwalk", fwalk)

    with pytest.raises(PermissionError, match=re.escape("anton could not finish checking what .anton holds")):
        Workspace(tmp_path).initialize(private=True)

    assert session.read_bytes() == b"saved namespace"
    assert not (anton_dir / _TREE_MARKER).exists()


@pytest.mark.parametrize("in_profile", [False, True], ids=["outside-the-profile", "in-the-profile"])
def test_windows_a_project_walk_removes_scratchpad_folders_only_outside_the_profile(
    tmp_path, icacls_calls, monkeypatch, caplog, in_profile
):
    """A mode says nothing about other accounts on Windows.

    Outside the profile, the list a folder inherits, as from ``C:\\``, lets
    other accounts write it; the profile's own list keeps them out.
    """
    project = tmp_path / "project"
    anton_dir = project / ".anton"
    session, venv_file = _scratchpad_folders(anton_dir)
    profile = tmp_path if in_profile else tmp_path / "elsewhere"
    profile.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("USERPROFILE", str(profile))

    with caplog.at_level(logging.WARNING, logger=_HELPER):
        Workspace(project).initialize(private=True)

    assert os.path.lexists(anton_dir / "scratchpad-sessions") is in_profile
    assert os.path.lexists(anton_dir / "scratchpad-venvs") is in_profile
    assert len(_scratchpad_removals(caplog)) == (0 if in_profile else 1)
    assert (anton_dir / _TREE_MARKER).is_file()


# ── Reads that must reach the file the check judged ─────────────────────────


def test_a_projects_env_is_read_and_saved_through_the_settings_check_once_the_chain_is_checked(tmp_path, monkeypatch):
    """Once the start checked the settings' chain, the workspace reads and rewrites its ``.anton/.env`` through that check.

    `Workspace.load_env` reads the file as the check reads it
    (`anton.config.settings.checked_env_text`), and `Workspace.set_secret`
    keeps the lines that read gives (`anton.config.settings.env_text_to_rewrite`).
    A project that ``--folder`` names is outside the chain, so only these
    reads check its file. The cases that pin what they leave out are in
    tests/test_anton_home_private.py; this one runs on the Windows runner
    too, where the check reads the owner through the open's handle.
    """
    from anton.config import settings as settings_mod

    monkeypatch.setattr(settings_mod, "_ENV_FILES", [])
    monkeypatch.setenv("ANTON_TEST_SAVED", "__sentinel__")
    monkeypatch.delenv("ANTON_TEST_SAVED")
    project = tmp_path / "project"
    project.mkdir()
    workspace = Workspace(project)
    workspace.initialize(private=True)
    env = project / ".anton" / ".env"
    env.write_text("ANTON_TEST_KEPT=1\n")
    assert settings_mod.leave_out_env_files_not_own() == []
    assert settings_mod.env_chain_checked()

    assert workspace.load_env() == {"ANTON_TEST_KEPT": "1"}
    workspace.set_secret("ANTON_TEST_SAVED", "2")
    assert workspace.load_env() == {"ANTON_TEST_KEPT": "1", "ANTON_TEST_SAVED": "2"}
    assert settings_mod.env_refusal(env) is None


def test_the_named_entry_check_reads_a_file_through_the_open_it_judged(tmp_path, monkeypatch):
    """`OwnEntryCheck.read_file` gives the user's own file's bytes, and refuses a file renamed over the name between its look and its open.

    The settings' ``.env`` chain reads each file this way, once (review
    thread r4751505655). On Windows the open's owner is read through the
    open itself (`_opened_owner_sid`), which this case runs on the Windows
    runner.
    """
    from anton.utils import private_dir

    folder = tmp_path / ".cowork"
    folder.mkdir()
    env = folder / ".env"
    env.write_bytes(b"ANTON_PLANNING_MODEL=users-model\r\n")
    check = private_dir.OwnEntryCheck(folder=folder, shown_from=tmp_path, cut_names=False)

    read = check.read_file(env)

    assert read is not None
    assert read.data == b"ANTON_PLANNING_MODEL=users-model\r\n"
    assert os.path.samestat(read.st, os.stat(env))
    assert check.read_file(folder / "none.env") is None

    other = folder / "other"
    other.write_bytes(b"ANTON_PLANNING_MODEL=other-model\n")
    real_require = private_dir.OwnEntryCheck.require

    def require_then_rename(check, path):
        passed = real_require(check, path)
        os.replace(other, env)
        return passed

    monkeypatch.setattr(private_dir.OwnEntryCheck, "require", require_then_rename)

    with pytest.raises(private_dir.PrivateFolderRefused, match="changed while anton read it") as raised:
        check.read_file(env)
    assert raised.value.errno == errno.EAGAIN


@pytest.mark.parametrize("opened_owner", [_USER, _STRANGER])
def test_on_windows_the_named_entry_check_reads_a_file_only_when_its_open_is_the_users(
    tmp_path, monkeypatch, opened_owner
):
    """Windows reads an owner by path at the look, so the read compares the owner of the file its open reached too."""
    from anton.utils import private_dir

    monkeypatch.setattr(f"{_HELPER}._IS_WINDOWS", True)
    monkeypatch.setattr(f"{_HELPER}._volume_keeps_acls", lambda *, path: True)
    monkeypatch.setattr(f"{_HELPER}._windows_keeps_no_owner", lambda *, folder, st: False)
    monkeypatch.setattr(f"{_HELPER}._current_user_sid", lambda: _USER)
    monkeypatch.setattr(f"{_HELPER}._windows_owner_sid", lambda *, path, follow: _USER)
    monkeypatch.setattr(f"{_HELPER}._opened_owner_sid", lambda *, fd, path: opened_owner)
    folder = tmp_path / "project" / ".anton"
    folder.mkdir(parents=True)
    env = folder / ".env"
    env.write_bytes(b"ANTON_PLANNING_MODEL=users-model\n")
    check = private_dir.OwnEntryCheck(folder=folder, shown_from=folder.parent, cut_names=False)

    if opened_owner == _USER:
        assert check.read_file(env).data == b"ANTON_PLANNING_MODEL=users-model\n"
    else:
        with pytest.raises(private_dir.PrivateFolderRefused, match="changed while anton read it"):
            check.read_file(env)


@_posix_only
def test_the_named_entry_check_never_waits_on_a_named_pipe_put_at_a_file(tmp_path, monkeypatch):
    """A named pipe at the name, put there after the check's look, is refused at once: its open doesn't wait for a writer."""
    from anton.utils import private_dir

    folder = tmp_path / ".cowork"
    folder.mkdir()
    env = folder / ".env"
    env.write_text("ANTON_PLANNING_MODEL=users-model\n")
    real_require = private_dir.OwnEntryCheck.require

    def require_then_pipe(check, path):
        passed = real_require(check, path)
        os.unlink(env)
        os.mkfifo(env)
        return passed

    monkeypatch.setattr(private_dir.OwnEntryCheck, "require", require_then_pipe)

    with pytest.raises(private_dir.PrivateFolderRefused, match="changed while anton read it"):
        private_dir.OwnEntryCheck(folder=folder, shown_from=tmp_path, cut_names=False).read_file(env)


# ── Writes that must not reach another name ────────────────────────────────


@_posix_only
def test_appending_a_flag_to_a_hard_linked_env_leaves_the_other_name_alone(tmp_path):
    env = tmp_path / ".env"
    env.write_text("SETTING=value\n")
    theirs = tmp_path / "their-name"
    os.link(env, theirs)

    append_env_flag(env_path=env, key="ANTON_TEST_FLAG")

    assert env.read_text() == "SETTING=value\nANTON_TEST_FLAG=true\n"
    assert os.lstat(env).st_nlink == 1
    assert theirs.read_text() == "SETTING=value\n"


@_posix_only
def test_a_second_name_made_between_the_check_and_the_append_is_refused(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("SETTING=value\n")
    theirs = tmp_path / "their-name"
    real_open = os.open

    def link_then_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(env) and flags & os.O_APPEND:
            os.link(env, theirs)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", link_then_open)

    with pytest.raises(PermissionError):
        append_env_flag(env_path=env, key="ANTON_TEST_FLAG")

    assert theirs.read_text() == "SETTING=value\n"


@_posix_only
def test_a_hard_linked_gitignore_is_not_appended_to(tmp_path):
    from anton.utils.gitignore import ensure_gitignored

    ignore = tmp_path / ".gitignore"
    ignore.write_text("node_modules\n")
    theirs = tmp_path / "their-name"
    os.link(ignore, theirs)

    with pytest.raises(OSError, match="linked or non-regular"):
        ensure_gitignored(folder=tmp_path, pattern=".env*")

    assert theirs.read_text() == "node_modules\n"


@_posix_only
def test_a_dangling_link_at_env_never_creates_its_target(tmp_path):
    """The managed path checks no entries, so the exclusive create is what refuses the link."""
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    planted = tmp_path / "elsewhere" / "planted.env"
    planted.parent.mkdir()
    (anton_dir / ".env").symlink_to(planted)

    Workspace(tmp_path).initialize()

    assert not planted.exists()


# ── Temp names ──────────────────────────────────────────────────────────────


@pytest.fixture
def replaced_from(monkeypatch) -> list[str]:
    """The name of each temp file `write_private_text` moves into place.

    A real Windows moves it through its handle (`_replace_on_windows`), with
    no os.replace, so both moves are recorded.
    """
    from anton.utils import private_dir

    seen: list[str] = []
    real_replace = os.replace
    real_replace_on_windows = private_dir._replace_on_windows

    def record(src, dst, *args, **kwargs):
        seen.append(Path(src).name)
        return real_replace(src, dst, *args, **kwargs)

    def record_on_windows(*, win, source, target):
        seen.append(source.name)
        return real_replace_on_windows(win=win, source=source, target=target)

    monkeypatch.setattr(os, "replace", record)
    monkeypatch.setattr(f"{_HELPER}._replace_on_windows", record_on_windows)
    return seen


def test_a_vault_record_is_written_through_a_name_ending_in_tmp(tmp_path, replaced_from):
    """cowork-server's vault readers skip only names ending in .tmp, so a save a crash
    stops must leave one, or the next start refuses the vault."""
    from anton.core.datasources.data_vault import LocalDataVault

    record = LocalDataVault(tmp_path / "vault").save("postgres", "prod", {"host": "db.internal"})

    assert replaced_from
    assert all(name.startswith(f"{record.name}.") and name.endswith(".tmp") for name in replaced_from)


def test_an_env_temp_matches_the_gitignore_pattern(tmp_path, replaced_from):
    """A crash mid-write leaves the project's keys in the temp, which `git add -A` must skip."""
    write_private_text(tmp_path / ".env", "ANTON_ANTHROPIC_API_KEY=secret\n")

    assert replaced_from
    assert all(fnmatch.fnmatch(name, ".env*") for name in replaced_from)


def test_a_stale_temp_is_swept_and_a_fresh_one_kept(tmp_path):
    """Five minutes on, a temp is left from a write that stopped; a younger one may be a writer still running."""
    target = tmp_path / "postgres-prod"
    stale = tmp_path / "postgres-prod.anton-write-k3j2h1r1.tmp"
    fresh = tmp_path / "postgres-prod.anton-write-a8s7d6r1.tmp"
    backup = tmp_path / "postgres-prod.manual-backup.tmp"
    backup.write_text("user backup")
    os.utime(backup, (1, 1))
    other_record = tmp_path / "postgres-prod-2.q1w2e3.tmp"
    for path in (stale, fresh, other_record):
        path.write_text("partial")
    old = time.time() - 6 * 60
    os.utime(stale, (old, old))
    os.utime(other_record, (old, old))

    write_private_text(target, "{}")

    assert target.read_text() == "{}"
    assert not stale.exists()
    assert fresh.exists()
    assert other_record.exists()
    assert backup.read_text() == "user backup"


@_posix_only
@pytest.mark.parametrize("held", ["dangling", "existing"])
def test_a_write_with_the_umask_s_mode_follows_no_link_at_its_temp_name(tmp_path, monkeypatch, held):
    """`write_text_with_umask_mode` names its temp ``<name>.<random hex>.tmp``, and only O_EXCL and O_NOFOLLOW keep a link there from being used.

    With the random part fixed, a link planted at that name stops the write:
    nothing is written through it or made where it points, and it is not
    moved over the file.
    """
    from anton.utils.private_dir import write_text_with_umask_mode

    monkeypatch.setattr("anton.utils.private_dir.secrets.token_hex", lambda nbytes=None: "f1xed")
    target = tmp_path / "lessons.md"
    target.write_text("the user's lessons\n")
    elsewhere = tmp_path / "elsewhere"
    if held == "existing":
        elsewhere.write_text("another file\n")
    (tmp_path / "lessons.md.anton-write-f1xed.tmp").symlink_to(elsewhere)

    with pytest.raises(OSError):
        write_text_with_umask_mode(target, "new\n")

    assert elsewhere.exists() is (held == "existing")
    if held == "existing":
        assert elsewhere.read_text() == "another file\n"
    assert not target.is_symlink()
    assert target.read_text() == "the user's lessons\n"


@pytest.mark.parametrize("accepted", [True, False])
def test_a_write_replaces_the_file_only_when_its_temp_is_accepted(tmp_path, accepted):
    """A caller that checks the new text, as a custom engine's save parses it, sees the temp file that would replace the name."""
    target = tmp_path / "datasources.md"
    target.write_text("old\n")
    seen: list[str] = []

    def accept(draft: Path) -> bool:
        seen.append(draft.read_text(encoding="utf-8"))
        return accepted

    replaced = write_private_text(target, "new\n", accept=accept)

    assert seen == ["new\n"]
    assert replaced is accepted
    assert target.read_text() == ("new\n" if accepted else "old\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["datasources.md"]


# ── Windows replaces a read-only file, as a rename does on POSIX ────────────


def _file_structures() -> SimpleNamespace:
    """The structures `_win32` declares for the file calls `_replace_on_windows` makes, as ctypes builds them anywhere."""
    import ctypes
    from ctypes import wintypes

    class FileRenameInformation(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.DWORD),
            ("FileName", wintypes.WCHAR * 1),
        ]

    class FileInformation(ctypes.Structure):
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

    class FileBasicInformation(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_int64),
            ("LastAccessTime", ctypes.c_int64),
            ("LastWriteTime", ctypes.c_int64),
            ("ChangeTime", ctypes.c_int64),
            ("FileAttributes", wintypes.DWORD),
        ]

    return SimpleNamespace(rename=FileRenameInformation, information=FileInformation, basic=FileBasicInformation)


def _rename_request(structures: SimpleNamespace, buffer, size: int) -> tuple[int, str]:
    """The flags and the new name of the FILE_RENAME_INFO that SetFileInformationByHandle got in ``buffer``."""
    import ctypes

    raw = ctypes.string_at(ctypes.addressof(buffer._obj), size)
    information = structures.rename.from_buffer_copy(raw[: ctypes.sizeof(structures.rename)])
    offset = structures.rename.FileName.offset
    return information.Flags, raw[offset : offset + information.FileNameLength].decode("utf-16-le")


def _rename_win32(*, renamed: int, read_only: bool) -> tuple[SimpleNamespace, list[tuple]]:
    """A stand-in for `_win32` whose SetFileInformationByHandle answers ``renamed`` to every rename, and the calls it got.

    0 says Windows takes no FileRenameInfoEx rename, as before Windows 10
    1607 or on a share. The target reports the read-only attribute when
    ``read_only`` is set, by its path and by its handle, and an attribute
    set through a handle is recorded as a "basic" call.
    """
    import ctypes

    structures = _file_structures()
    calls: list[tuple] = []

    def set_information(handle, kind, buffer, size):
        if kind == 0:
            calls.append(("basic", handle, buffer._obj.FileAttributes))
            return 1
        flags, name = _rename_request(structures, buffer, size)
        calls.append(("rename", kind, flags, name))
        return renamed

    def get_information(handle, information):
        information._obj.dwFileAttributes = 0x21 if read_only else 0x20
        return 1

    win = SimpleNamespace(
        # Windows's ctypes has its own WinError and get_last_error, which these replace.
        ctypes=SimpleNamespace(
            **{
                **vars(ctypes),
                "WinError": lambda code=None: OSError(errno.EACCES, f"winerror {code}"),
                "get_last_error": lambda: 87,
            }
        ),
        kernel32=SimpleNamespace(
            CreateFileW=lambda name, access, *_rest: calls.append(("open", name, access)) or 7,
            CloseHandle=lambda handle: calls.append(("close", handle)) or 1,
            SetFileInformationByHandle=set_information,
            GetFileInformationByHandle=get_information,
            GetFileAttributesW=lambda name: 0x21 if read_only else 0x20,
            SetFileAttributesW=lambda name, attributes: calls.append(("attributes", name, attributes)) or 1,
        ),
        file_rename_information=structures.rename,
        file_information=structures.information,
        file_basic_information=structures.basic,
    )
    return win, calls


def test_windows_replaces_a_file_through_its_handle_read_only_or_not(tmp_path, monkeypatch):
    """FileRenameInfoEx with REPLACE_IF_EXISTS and IGNORE_READONLY_ATTRIBUTE replaces even a read-only file, which os.replace refuses."""
    from anton.utils.private_dir import _long_path, _replace_on_windows

    source, target = tmp_path / "data.csv.x.tmp", tmp_path / "data.csv"
    source.write_text("new\n")
    target.write_text("old\n")
    win, calls = _rename_win32(renamed=1, read_only=True)
    monkeypatch.setattr(os, "replace", lambda *_args: pytest.fail("the rename went through the handle"))

    _replace_on_windows(win=win, source=source, target=target)

    # On Windows each path has the prefix that lifts the 260-character limit.
    assert calls == [
        ("open", str(_long_path(source)), 0x00010000),
        ("rename", 22, 0x41, str(_long_path(target))),
        ("close", 7),
    ]


@pytest.mark.parametrize("replaced", [True, False], ids=["replaced", "replace-failed"])
def test_windows_without_file_rename_info_ex_clears_the_read_only_attribute_for_the_replace(
    tmp_path, monkeypatch, replaced
):
    """Without FileRenameInfoEx the target loses its read-only attribute for os.replace, and gets it back when that fails."""
    from anton.utils.private_dir import _long_path, _replace_on_windows

    source, target = tmp_path / "data.csv.x.tmp", tmp_path / "data.csv"
    source.write_text("new\n")
    target.write_text("old\n")
    win, calls = _rename_win32(renamed=0, read_only=True)
    real_replace = os.replace

    def replace(src, dst):
        if not replaced:
            raise PermissionError(errno.EACCES, "Access is denied")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)

    if replaced:
        _replace_on_windows(win=win, source=source, target=target)
        assert target.read_text() == "new\n"
    else:
        with pytest.raises(PermissionError):
            _replace_on_windows(win=win, source=source, target=target)
        assert target.read_text() == "old\n"
    attributes = [call for call in calls if call[0] == "attributes"]
    opened = str(_long_path(target))
    # 0x21 is READONLY and ARCHIVE: ARCHIVE stays, and READONLY comes back only when the replace failed.
    assert attributes == [("attributes", opened, 0x20)] + ([] if replaced else [("attributes", opened, 0x21)])


class _WindowsFiles:
    """The Windows file calls `_replace_on_windows` makes, played on real files.

    Attributes belong to a file, not to one of its names, so each name of a
    file reports the read-only attribute alike. A rename over a read-only
    file fails unless it ignores the attribute, and a rename, ``os.replace``
    included, over a file a handle holds open fails unless it has POSIX
    semantics. ``renames_taken`` names the FileRenameInfoEx renames this
    Windows takes: "ignore-read-only" from Windows 10 1809, "posix" from 1607.
    """

    _INVALID = 2**64 - 1

    def __init__(self, *, renames_taken: set[str]) -> None:
        self.renames_taken = renames_taken
        self.read_only: set[int] = set()
        self.tried: list[str] = []
        self.handles: dict[int, tuple[Path, int]] = {}
        self._next_handle = 100
        self._structures = _file_structures()
        self._real_replace = os.replace

    def win32(self) -> SimpleNamespace:
        import ctypes

        return SimpleNamespace(
            # Windows's ctypes has its own WinError and get_last_error, which these replace.
            ctypes=SimpleNamespace(
                **{
                    **vars(ctypes),
                    "WinError": lambda code=None: OSError(errno.EACCES, f"winerror {code}"),
                    "get_last_error": lambda: 5,
                }
            ),
            kernel32=SimpleNamespace(
                CreateFileW=self._create_file,
                CloseHandle=lambda handle: self.handles.pop(handle) and 1,
                GetFileInformationByHandle=self._get_information,
                SetFileInformationByHandle=self._set_information,
                GetFileAttributesW=self._get_attributes,
                SetFileAttributesW=self._set_attributes,
            ),
            file_rename_information=self._structures.rename,
            file_information=self._structures.information,
            file_basic_information=self._structures.basic,
        )

    def replace(self, source, target) -> None:
        """``os.replace`` as Windows runs it: no read-only target, and none a handle holds open."""
        if os.path.lexists(target) and not self._may_replace(Path(target), flags=0):
            raise PermissionError(errno.EACCES, "Access is denied", os.fspath(target))
        self._real_replace(source, target)

    def _may_replace(self, target: Path, *, flags: int) -> bool:
        inode = os.lstat(target).st_ino
        if inode in self.read_only and not flags & 0x40:
            return False
        held = any(held_inode == inode for _path, held_inode in self.handles.values())
        return not held or bool(flags & 0x2)

    def _create_file(self, name, _access, *_rest):
        try:
            inode = os.lstat(name).st_ino
        except FileNotFoundError:
            return self._INVALID
        self._next_handle += 1
        self.handles[self._next_handle] = (Path(name), inode)
        return self._next_handle

    def _get_information(self, handle, information) -> int:
        inode = self.handles[handle][1]
        information._obj.dwFileAttributes = 0x20 | (0x1 if inode in self.read_only else 0)
        return 1

    def _set_information(self, handle, kind, buffer, size) -> int:
        path, inode = self.handles[handle]
        if kind == 0:
            self._mark(inode, read_only=bool(buffer._obj.FileAttributes & 0x1))
            return 1
        flags, name = _rename_request(self._structures, buffer, size)
        rename = "ignore-read-only" if flags & 0x40 else "posix" if flags & 0x2 else "plain"
        self.tried.append(rename)
        target = Path(name)
        if rename not in self.renames_taken or (os.path.lexists(target) and not self._may_replace(target, flags=flags)):
            return 0
        self._real_replace(path, target)
        self.handles[handle] = (target, inode)
        return 1

    def _get_attributes(self, name) -> int:
        try:
            inode = os.lstat(name).st_ino
        except FileNotFoundError:
            return 0xFFFFFFFF
        return 0x20 | (0x1 if inode in self.read_only else 0)

    def _set_attributes(self, name, attributes) -> int:
        self._mark(os.lstat(name).st_ino, read_only=bool(attributes & 0x1))
        return 1

    def _mark(self, inode: int, *, read_only: bool) -> None:
        (self.read_only.add if read_only else self.read_only.discard)(inode)


@pytest.mark.parametrize(
    ("renames_taken", "tried", "supported"),
    [
        ({"ignore-read-only", "posix"}, ["ignore-read-only"], True),
        ({"posix"}, ["ignore-read-only", "posix"], True),
        (set(), ["ignore-read-only", "posix"], False),
    ],
    ids=["windows-10-1809-and-later", "windows-10-1607-to-1803", "a-share-or-an-older-windows"],
)
def test_windows_a_read_only_files_other_name_stays_read_only_where_windows_can_hold_it(
    tmp_path, monkeypatch, renames_taken, tried, supported
):
    """Git for Windows hard-links a local clone's objects and makes them read-only; a cut gives such a file one name.

    Before Windows 10 1809, which doesn't take IGNORE_READONLY_ATTRIBUTE,
    the old file is held open while it is replaced, and its read-only
    attribute goes back on through that handle, which still reaches its
    other name. Where neither rename is supported, the operation is refused.
    """
    from anton.utils.private_dir import _replace_on_windows

    target = tmp_path / "objects" / "pack.idx"
    target.parent.mkdir()
    target.write_text("old\n")
    twin = tmp_path / "clone" / "pack.idx"
    twin.parent.mkdir()
    os.link(target, twin)
    source = tmp_path / "objects" / "pack.idx.x.tmp"
    source.write_text("new\n")
    files = _WindowsFiles(renames_taken=renames_taken)
    files.read_only.add(os.lstat(target).st_ino)
    monkeypatch.setattr(os, "replace", files.replace)

    if supported:
        _replace_on_windows(win=files.win32(), source=source, target=target)
        assert target.read_text() == "new\n"
        assert os.lstat(target).st_nlink == 1 and os.lstat(twin).st_nlink == 1
        assert os.lstat(target).st_ino not in files.read_only
    else:
        with pytest.raises(PermissionError, match="read-only"):
            _replace_on_windows(win=files.win32(), source=source, target=target)
        assert os.path.samefile(target, twin)
    assert twin.read_text() == "old\n"
    assert os.lstat(twin).st_ino in files.read_only
    assert files.tried == tried
    assert files.handles == {}


# ── Windows, on a real runner ───────────────────────────────────────────────


def _system_tool(name: str) -> str:
    """A Windows tool by its full path in System32, as anton runs its own."""
    from anton.utils.private_dir import _system_tool as system_tool

    return system_tool(name)


def _icacls(path: Path, *args: str) -> None:
    subprocess.run([_system_tool("icacls.exe"), str(path), *args], check=True, capture_output=True)


def _acl(path: Path) -> tuple[bool, set[str]]:
    """Whether ``path``'s access list ignores its parent's, and the SIDs its rules name.

    Windows PowerShell 5.1 runs with the inherited PSModulePath removed: a
    PowerShell 7 parent, such as a CI step's shell, puts its own module folders
    there, and Get-Acl then fails to load. The errors are made terminating, so
    a failed read fails the test instead of reading as an empty list.
    """
    script = (
        "$ErrorActionPreference = 'Stop'; "
        "$acl = Get-Acl -LiteralPath $env:ANTON_ACL_PATH; "
        "$sids = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) "
        "| ForEach-Object { $_.IdentityReference.Value }); "
        # Joined, because 5.1 can serialize an array inside a hashtable as an object.
        "@{ protected = $acl.AreAccessRulesProtected; sids = ($sids -join ',') } | ConvertTo-Json -Compress"
    )
    done = subprocess.run(
        [_system_tool("WindowsPowerShell\\v1.0\\powershell.exe"), "-NoProfile", "-NonInteractive", "-Command", script],
        env={
            **{key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"},
            "ANTON_ACL_PATH": str(path),
        },
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)
    return bool(data["protected"]), {sid for sid in data["sids"].split(",") if sid}


_windows_only = pytest.mark.skipif(sys.platform != "win32", reason="reads a real Windows access list")


@_windows_only
def test_windows_the_machine_account_domain_is_the_local_accounts_sid_without_its_rid():
    """Every real apply reads an LA or LG grant by this SID, so a failed read shows here first, with its cause.

    Windows writes the grant of a machine's own administrator or guest
    account back as LA or LG, and the apply's read-back takes them as the
    user only when the user's SID sits in this domain
    (`_machine_account_domain_sid`). A local account's SID is that domain
    plus its RID.
    """
    from anton.utils.private_dir import _current_user_sid, _machine_account_domain_sid

    if os.environ.get("USERDOMAIN", "").upper() != os.environ.get("COMPUTERNAME", "").upper():
        pytest.skip("the account is not one of this machine's own")
    user = _current_user_sid()
    assert user is not None
    assert _machine_account_domain_sid() == user.rsplit("-", 1)[0]


@pytest.fixture
def users_readable_project(tmp_path) -> Path:
    """A project folder that grants Users read, as a folder under ``C:\\`` does."""
    project = tmp_path / "project"
    project.mkdir()
    _icacls(project, "/grant", "*S-1-5-32-545:(OI)(CI)RX")
    return project


@_windows_only
def test_windows_anton_folder_shuts_out_a_users_grant_on_its_project(users_readable_project):
    project = users_readable_project
    # A plain folder in the same project inherits that grant, so the check below can fire.
    plain = project / "plain"
    plain.mkdir()
    plain_protected, plain_sids = _acl(plain)
    assert not plain_protected
    assert "S-1-5-32-545" in plain_sids

    Workspace(project).initialize(private=True)

    protected, sids = _acl(project / ".anton")
    assert protected
    assert not sids & _BROAD_SIDS, sids
    assert not (project / ".anton" / _MARKER).exists()
    # The files inside take the folder's list.
    _, env_sids = _acl(project / ".anton" / ".env")
    assert not env_sids & _BROAD_SIDS, env_sids


@_windows_only
@pytest.mark.parametrize("missing_privilege", [False, True])
def test_windows_existing_anton_folder_and_its_files_lose_a_users_grant(
    users_readable_project, monkeypatch, missing_privilege
):
    """An .anton an earlier version made inherits the project's grant, and so does each file in it.

    Python's os.mkdir(mode=0o700) protects only a folder it creates, so this
    case passes only when Anton replaces the existing folder's list and the
    change reaches the files already inside.
    """
    anton_dir = users_readable_project / ".anton"
    if missing_privilege:
        from anton.utils import private_dir

        run = private_dir._run_system_tool

        def without_restore(argv):
            if "/restore" in argv:
                return subprocess.CompletedProcess(argv, 1300)
            return run(argv)

        monkeypatch.setattr(private_dir, "_run_system_tool", without_restore)
    (anton_dir / "memory").mkdir(parents=True)
    (anton_dir / ".env").write_text("ANTON_TEST_PRIVATE_KEY=value\n")
    (anton_dir / "memory" / "x.md").write_text("a note\n")
    existing = (anton_dir, anton_dir / ".env", anton_dir / "memory" / "x.md")
    for path in existing:
        assert "S-1-5-32-545" in _acl(path)[1], path

    Workspace(users_readable_project).initialize(private=True)

    assert _acl(anton_dir)[0]
    for path in existing:
        _, sids = _acl(path)
        assert not sids & _BROAD_SIDS, (path, sids)
    assert (anton_dir / ".env").read_text() == "ANTON_TEST_PRIVATE_KEY=value\n"


@_windows_only
def test_windows_revisiting_project_repairs_reenabled_inheritance(users_readable_project):
    workspace = Workspace(users_readable_project)
    directory = users_readable_project / ".anton"
    workspace.initialize(private=True)
    # An explicit grant goes with the inherited access: the list is replaced whole.
    service_sid = "S-1-5-19"
    _icacls(directory, "/grant", f"*{service_sid}:RX")
    _icacls(directory, "/inheritance:e")
    assert "S-1-5-32-545" in _acl(directory)[1]

    workspace.initialize(private=True)

    protected, sids = _acl(directory)
    assert protected
    assert service_sid not in sids
    assert not sids & _BROAD_SIDS


@_windows_only
def test_windows_second_visit_reads_the_list_and_applies_nothing(users_readable_project, monkeypatch):
    from anton.utils import private_dir

    workspace = Workspace(users_readable_project)
    workspace.initialize(private=True)
    seen: list[list[str]] = []
    real = private_dir._run_system_tool
    monkeypatch.setattr(private_dir, "_run_system_tool", lambda argv: seen.append(argv) or real(argv))

    workspace.make_anton_dir_private()

    assert seen
    assert not any("/restore" in argv for argv in seen)


@_windows_only
def test_windows_owner_only_list_names_the_user(users_readable_project):
    Workspace(users_readable_project).initialize(private=True)

    assert _windows_user_sid() in _acl(users_readable_project / ".anton")[1]


@_windows_only
def test_windows_refuses_directory_junction_before_changing_acl(tmp_path):
    from _winapi import CreateJunction

    target = tmp_path / "original"
    target.mkdir()
    directory = tmp_path / ".anton"
    CreateJunction(str(target), str(directory))
    before = _acl(target)

    with pytest.raises(PermissionError):
        Workspace(tmp_path).make_anton_dir_private()

    assert _acl(target) == before


#: LOCAL SERVICE: an account that is neither the user, Administrators nor SYSTEM.
_LOCAL_SERVICE = "S-1-5-19"


@_windows_only
def test_windows_refuses_an_anton_folder_another_account_owns(users_readable_project):
    """Any account can create C:\\src\\app\\.anton first, and its owner keeps full control.

    The runner is elevated, so icacls can give the folder another owner.
    """
    anton_dir = users_readable_project / ".anton"
    anton_dir.mkdir()
    _icacls(anton_dir, "/setowner", f"*{_LOCAL_SERVICE}")
    before = _acl(anton_dir)

    with pytest.raises(PermissionError, match="belongs to another account"):
        Workspace(users_readable_project).initialize(private=True)

    assert not (anton_dir / ".env").exists()
    assert _acl(anton_dir) == before


@_windows_only
def test_windows_refuses_an_env_another_account_planted(users_readable_project):
    """An older .anton under C:\\src took the project's grants, so another account could add a .env."""
    anton_dir = users_readable_project / ".anton"
    anton_dir.mkdir()
    env = anton_dir / ".env"
    env.write_text("PYTHONPATH=C:\\planted\n")
    _icacls(env, "/setowner", f"*{_LOCAL_SERVICE}")
    workspace = Workspace(users_readable_project)

    with pytest.raises(PermissionError, match=r"\.env belongs to another account"):
        workspace.initialize(private=True)

    with pytest.raises(PermissionError):
        workspace.set_secret("ANTON_TEST_PRIVATE_KEY", "value")
    assert "ANTON_TEST_PRIVATE_KEY" not in os.environ


@_windows_only
@pytest.mark.parametrize("inside_profile", [True, False])
def test_windows_refuses_a_home_junction_into_another_accounts_folder(tmp_path, monkeypatch, inside_profile):
    from _winapi import CreateJunction

    from anton.utils.private_dir import anton_home

    profile = tmp_path / "profile"
    profile.mkdir()
    theirs = (profile / "theirs") if inside_profile else (tmp_path / "theirs")
    theirs.mkdir()
    _icacls(theirs, "/setowner", f"*{_LOCAL_SERVICE}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: profile))
    CreateJunction(str(theirs), str(profile / ".anton"))

    with pytest.raises(PermissionError, match="belongs to another account"):
        anton_home()

    assert os.listdir(theirs) == []


@_windows_only
def test_windows_the_walk_refuses_a_file_another_account_owns_two_levels_down(users_readable_project):
    """The runner is elevated, so icacls can give the file another owner."""
    anton_dir = users_readable_project / ".anton"
    planted = _deep_file(anton_dir)
    _icacls(planted, "/setowner", f"*{_LOCAL_SERVICE}")

    with pytest.raises(PermissionError, match=re.escape(f"{_DEEP} belongs to another account")):
        Workspace(users_readable_project).initialize(private=True)

    assert not (anton_dir / _TREE_MARKER).exists()


@pytest.fixture
def project_outside_the_profile():
    """A project folder outside the user's profile that lets Users change it, as a folder under ``C:\\`` does.

    A GitHub runner's ``RUNNER_TEMP`` sits on another drive than the profile.
    """
    import shutil
    import tempfile

    from anton.utils.private_dir import _is_within

    runner_temp = os.environ.get("RUNNER_TEMP")
    if not runner_temp or _is_within(path=Path(runner_temp), root=Path.home()):
        if os.environ.get("CI"):
            pytest.fail("this case needs RUNNER_TEMP outside the user's profile")
        pytest.skip("needs a folder outside the user's profile, as RUNNER_TEMP is on a GitHub runner")
    project = Path(tempfile.mkdtemp(dir=runner_temp, prefix="anton-project-"))
    _icacls(project, "/grant", "*S-1-5-32-545:(OI)(CI)M")
    yield project
    shutil.rmtree(project, ignore_errors=True)


@_windows_only
def test_windows_a_project_walk_outside_the_profile_removes_its_scratchpad_folders(project_outside_the_profile):
    """A saved session another account owns, which it could write while .anton took the drive's list, is removed, not loaded.

    The runner is elevated, so icacls can give the file another owner.
    """
    anton_dir = project_outside_the_profile / ".anton"
    session, venv_file = _scratchpad_folders(anton_dir)
    _icacls(session, "/setowner", f"*{_LOCAL_SERVICE}")

    Workspace(project_outside_the_profile).initialize(private=True)

    assert not os.path.lexists(anton_dir / "scratchpad-sessions")
    assert not os.path.lexists(anton_dir / "scratchpad-venvs")
    assert (anton_dir / _TREE_MARKER).is_file()


@_windows_only
def test_windows_the_walk_reads_an_entry_past_260_characters(users_readable_project, monkeypatch):
    """Claude Code and uv nest folders deep; a path past MAX_PATH must not stop the walk.

    A runner with long paths turned on reads such a path without the prefix
    too, so the test also records the paths the walk hands Windows.
    """
    anton_dir = users_readable_project / ".anton"
    deep = anton_dir / "artifacts" / ("d" * 120) / ("e" * 120)
    os.makedirs("\\\\?\\" + str(deep))
    long_file = deep / "data.csv"
    assert len(str(long_file)) > 260
    with open("\\\\?\\" + str(long_file), "w", encoding="utf-8") as handle:
        handle.write("x")
    real_lstat, real_listdir = os.lstat, os.listdir
    lstat_paths: list[object] = []
    listdir_paths: list[object] = []

    def lstat(path, *args, **kwargs):
        lstat_paths.append(path)
        return real_lstat(path, *args, **kwargs)

    def listdir(path="."):
        listdir_paths.append(path)
        return real_listdir(path)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "listdir", listdir)

    Workspace(users_readable_project).initialize(private=True)

    assert (anton_dir / _TREE_MARKER).is_file()
    assert "\\\\?\\" + str(long_file) in {os.fspath(p) for p in lstat_paths if isinstance(p, (str, os.PathLike))}
    assert "\\\\?\\" + str(deep) in {os.fspath(p) for p in listdir_paths if isinstance(p, (str, os.PathLike))}


@_windows_only
def test_windows_the_walk_gives_a_read_only_file_with_a_second_name_a_single_name(users_readable_project, tmp_path):
    """os.replace refuses a read-only file on Windows, so the cut replaces it through the new file's handle."""
    anton_dir = users_readable_project / ".anton"
    shared = _deep_file(anton_dir)
    theirs = tmp_path / "their-name.csv"
    os.link(shared, theirs)
    os.chmod(shared, stat.S_IREAD)
    try:
        Workspace(users_readable_project).initialize(private=True)

        assert os.lstat(shared).st_nlink == 1
        assert shared.read_text() == "kept\n"
        with shared.open("a") as handle:
            handle.write("later\n")
        assert theirs.read_text() == "kept\n"
        assert (anton_dir / _TREE_MARKER).is_file()
    finally:
        os.chmod(theirs, stat.S_IREAD | stat.S_IWRITE)


@_windows_only
def test_windows_the_owner_only_list_keeps_no_owner_rights_entry(users_readable_project):
    """os.mkdir(mode=0o700) gives a new folder an OWNER RIGHTS entry since Python 3.12.4; the list removes it, as cowork-server's does."""
    anton_dir = users_readable_project / ".anton"
    anton_dir.mkdir()
    _icacls(anton_dir, "/grant", "*S-1-3-4:(OI)(CI)F")
    assert "S-1-3-4" in _acl(anton_dir)[1]

    Workspace(users_readable_project).initialize(private=True)

    protected, sids = _acl(anton_dir)
    assert protected
    assert "S-1-3-4" not in sids


def _saved_list(path: Path) -> str:
    """``path``'s own list in SDDL, as ``icacls /save`` writes it, read apart from anton's own reader."""
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        saved = Path(folder) / "acl"
        _icacls(path, "/save", str(saved), "/L", "/Q")
        return saved.read_bytes().decode("utf-16")


def _windows_user_sid() -> str:
    whoami = subprocess.run(
        [_system_tool("whoami.exe"), "/user", "/fo", "csv", "/nh"], capture_output=True, text=True, check=True
    )
    return re.search(r'"(S-1-[0-9-]+)"', whoami.stdout).group(1)


@_windows_only
@pytest.mark.parametrize(
    "grant", [f"*{_LOCAL_SERVICE}:(OI)(CI)R", "*S-1-3-4:(OI)(CI)F"], ids=["another-account", "owner-rights"]
)
def test_windows_a_grant_added_to_an_owner_only_anton_goes_at_its_next_use(users_readable_project, grant):
    """The owner-only list replaces the folder's list whole, so a grant someone with the right to change it added later goes too."""
    anton_dir = users_readable_project / ".anton"
    workspace = Workspace(users_readable_project)
    workspace.initialize(private=True)
    _icacls(anton_dir, "/grant", grant)
    assert grant.split(":")[0][1:] in _acl(anton_dir)[1]

    workspace.initialize(private=True)

    assert _acl(anton_dir) == (True, {"S-1-5-18", "S-1-5-32-544", _windows_user_sid()})


@_windows_only
def test_windows_the_owner_only_list_keeps_a_deny_entry_on_the_folder(users_readable_project):
    """A plain deny entry only takes access away, so it stays; the grant beside it goes."""
    anton_dir = users_readable_project / ".anton"
    anton_dir.mkdir()
    _icacls(anton_dir, "/deny", f"*{_LOCAL_SERVICE}:(OI)(CI)(W)")
    _icacls(anton_dir, "/grant", f"*{_LOCAL_SERVICE}:(OI)(CI)R")

    Workspace(users_readable_project).initialize(private=True)

    saved = _saved_list(anton_dir)
    assert re.search(r"\(D;[A-Z]*;[A-Za-z0-9]+;;;(LS|S-1-5-19)\)", saved), saved
    assert not re.search(r"\(A;[A-Z]*;[A-Za-z0-9]+;;;(LS|S-1-5-19)\)", saved), saved
    assert _acl(anton_dir) == (True, {"S-1-5-18", "S-1-5-32-544", _windows_user_sid(), _LOCAL_SERVICE})


@_windows_only
def test_windows_the_apply_leaves_the_list_of_a_folder_a_junction_in_anton_leads_to_alone(
    users_readable_project, tmp_path
):
    """Windows passes the new list's grants down to every entry below .anton, and a junction there is one of them.

    ``icacls /restore`` sets the folder's list in one call, and Windows then
    carries the entries it passes down through the tree below
    (`_apply_owner_only_acl`). A junction the user made inside .anton leads
    to a folder outside it, whose own list, and its file's, must stay as
    they were: the apply changes only what .anton holds.
    """
    from _winapi import CreateJunction

    outside = tmp_path / "outside"
    outside.mkdir()
    _icacls(outside, "/grant", f"*{_LOCAL_SERVICE}:(OI)(CI)R")
    (outside / "shared.txt").write_text("shared\n")
    anton_dir = users_readable_project / ".anton"
    (anton_dir / "artifacts").mkdir(parents=True)
    CreateJunction(str(outside), str(anton_dir / "artifacts" / "elsewhere"))
    before = (_saved_list(outside), _saved_list(outside / "shared.txt"))
    assert not _acl(anton_dir)[0]

    Workspace(users_readable_project).initialize(private=True)

    assert _acl(anton_dir)[0]
    assert (_saved_list(outside), _saved_list(outside / "shared.txt")) == before


@_windows_only
def test_windows_a_file_anton_makes_is_the_users_and_leaves_nothing(tmp_path, monkeypatch):
    """The test that tells a share that records no owner from a folder another account owns.

    The runner's disk is local, where anton makes no file, so the test then
    makes it as on a network volume.
    """
    from anton.utils import private_dir

    assert private_dir._windows_probe_owner_sid(folder=tmp_path, st=os.lstat(tmp_path)) is None
    assert os.listdir(tmp_path) == []
    monkeypatch.setattr(private_dir, "_is_remote_nt_path", lambda _nt_path: True)

    owner = private_dir._windows_probe_owner_sid(folder=tmp_path, st=os.lstat(tmp_path))

    assert private_dir._owner_is_accepted(owner_sid=owner, user_sid=private_dir._current_user_sid())
    assert os.listdir(tmp_path) == []


def _stat_with(st: os.stat_result, **fields: int) -> os.stat_result:
    """``st`` with its st_ino or st_dev replaced, as another folder's lstat reports them."""
    values = list(st[:10])
    for name, value in fields.items():
        values[{"st_ino": 1, "st_dev": 2}[name]] = value
    return os.stat_result(values)


@_windows_only
@pytest.mark.parametrize(
    ("fields", "message"),
    [({"st_dev": 1}, "another volume"), ({"st_ino": 1}, "changed while anton checked it")],
    ids=["another-volume", "another-folder"],
)
def test_windows_a_file_anton_makes_tells_nothing_about_another_folder(tmp_path, fields, message):
    """A link another account swapped in at the folder's name would put the file on that account's share.

    The folder held open must still be the one anton checked, by its volume
    serial and its file ID, before the file is made.
    """
    from anton.utils.private_dir import _windows_probe_owner_sid

    st = os.lstat(tmp_path)
    changed = {name: getattr(st, name) ^ flip for name, flip in fields.items()}

    with pytest.raises(OSError, match=message):
        _windows_probe_owner_sid(folder=tmp_path, st=_stat_with(st, **changed))

    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("step", ["open", "create", "history"])
def test_a_refused_project_anton_ends_the_command_with_a_message(tmp_path, monkeypatch, step):
    """On every platform a refusal of the project's .anton ends the command with exit code 1 and a line that says why.

    tests/test_anton_home_private.py runs the real refusals end to end on
    macOS and Linux; this runs the exit path on Windows too. An existing
    folder is opened (`_open_anton_dir`), a new one created (`initialize`),
    and the history commands open it on their own (`_history_directory`).
    """
    import typer

    import anton.cli as cli_mod
    from anton.utils.private_dir import PrivateFolderRefused

    anton_dir = tmp_path / ".anton"
    reason = "anton could not read who owns .anton, so it may belong to another account"
    refused = PrivateFolderRefused(errno.EACCES, reason, str(anton_dir))

    def refuse(*_args, **_options):
        raise refused

    monkeypatch.setattr(Workspace, "is_initialized", lambda self: step != "create")
    monkeypatch.setattr(Workspace, "initialize", refuse)
    monkeypatch.setattr(cli_mod, "_open_anton_dir", refuse)
    printed: list[str] = []
    monkeypatch.setattr(
        cli_mod, "console", SimpleNamespace(print=lambda *args, **_options: printed.extend(map(str, args)))
    )
    settings = SimpleNamespace(workspace_path=tmp_path, memory_dir=str(anton_dir / "episodes"))

    with pytest.raises(typer.Exit) as raised:
        if step == "history":
            cli_mod._history_directory(settings)
        else:
            cli_mod._ensure_workspace(settings)

    assert raised.value.exit_code == 1
    assert [line for line in printed if f"anton won't use {anton_dir}: {reason}." in line], printed
    assert [line for line in printed if "pass --folder <path>" in line], printed


def test_a_folder_by_the_short_name_ntfs_gives_dot_anton_counts_as_a_dot_anton_off_linux_only(tmp_path, monkeypatch):
    """NTFS can give ``.anton`` an 8.3 short name, such as ``ANTON~1``, which no comparison of names expands, so off Linux `is_anton_dir` reads the folder's own entry, and on Linux it looks nothing up.

    The tests of a working folder set by that name turned the look on on
    every platform, so none of them showed that it stays on off Linux,
    where Windows needs it. This one keeps the platform's own setting.
    """
    from anton.utils.private_dir import is_anton_dir

    anton_dir = tmp_path / "proj" / ".anton"
    anton_dir.mkdir(parents=True)
    alias = anton_dir.parent / "ANTON~1"
    real_lstat = os.lstat
    looked_up: list[str] = []

    def lstat_by_the_short_name(path, *args, **kwargs):
        # Windows' lstat of the short name is the entry of ``.anton``.
        looked_up.append(os.fspath(path))
        return real_lstat(anton_dir if os.fspath(path) == str(alias) else path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat_by_the_short_name)
    on_linux = sys.platform.startswith("linux")

    assert is_anton_dir(alias) is not on_linux
    assert looked_up == ([] if on_linux else [str(alias), str(anton_dir)])


@_posix_only
def test_another_process_waits_for_the_marker_before_using_the_private_directory(tmp_path):
    from anton.utils.private_dir import private_anton_dir
    from anton.workspace import check_anton_dir

    root = tmp_path / ".anton"
    root.mkdir()
    root.chmod(0o755)
    for marker in (_TREE_MARKER, _TREE_MARKER + ".done"):
        (root / marker).write_text(_MARKER_BODY)
        (root / marker).chmod(0o600)
    probe = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("waiting", flush=True)
    fcntl.flock(fd, fcntl.LOCK_EX)
print(sys.argv[2] in os.listdir(fd))
"""
    with private_anton_dir(base=tmp_path, at_home=False) as closed:
        assert closed
        assert not list(root.iterdir())
        child = subprocess.Popen([sys.executable, "-I", "-c", probe, str(root), _TREE_MARKER],
                                 stdout=subprocess.PIPE, text=True)
        assert child.stdout.readline().strip() == "waiting"
        check_anton_dir(base=tmp_path, at_home=False, closed_this_run=closed)
        assert child.poll() is None
    output, _ = child.communicate(timeout=10)
    assert output.strip() == "True"
    assert child.returncode == 0


@_posix_only
def test_a_walk_splits_long_aliases_and_lists_each_directory_once(tmp_path, unprotected_hard_links, monkeypatch):
    root = tmp_path / ".anton"
    folder = root / "artifacts" / "report"
    folder.mkdir(parents=True)
    outside = tmp_path / "shared"
    outside.write_text("shared")
    names = ["é" * 120 + ".csv", *(f"{i}.csv" for i in range(32))]
    for name in names:
        os.link(outside, folder / name)
    scans = []
    real_listdir = os.listdir
    real_scandir = os.scandir

    def count(method, path):
        if isinstance(path, int) and os.path.samestat(os.fstat(path), folder.stat()):
            scans.append(method.__name__)
        return method(path)

    monkeypatch.setattr(os, "listdir", lambda path=".": count(real_listdir, path))
    monkeypatch.setattr(os, "scandir", lambda path=".": count(real_scandir, path))
    Workspace(tmp_path).initialize(private=True)

    assert scans == ["listdir"]
    assert all((folder / name).stat().st_nlink == 1 for name in names)
    assert outside.stat().st_nlink == 1


@_posix_only
@pytest.mark.parametrize("link", ["sessions", "conversation", "snapshot", "venvs", "environment"])
def test_no_local_scratchpad_restores_or_saves_through_a_redirect_in_a_marked_project(tmp_path, link):
    from anton.core.backends.local import LocalScratchpadRuntime, snapshot_file

    Workspace(tmp_path).initialize(private=True)
    root = tmp_path / ".anton"
    assert (root / _TREE_MARKER).exists()
    venvs = root / "scratchpad-venvs"
    snapshot = snapshot_file(venvs, "conversation", "main")
    path = {
        "sessions": snapshot.parent.parent,
        "conversation": snapshot.parent,
        "snapshot": snapshot,
        "venvs": venvs,
        "environment": venvs / "main",
    }[link]
    external = tmp_path / "external"
    path.parent.mkdir(parents=True, exist_ok=True)
    if link == "snapshot":
        external.write_text("outside")
    else:
        external.mkdir()
        external.chmod(0o755)
    path.symlink_to(external, target_is_directory=link != "snapshot")
    pad = LocalScratchpadRuntime(
        "main", coding_provider="", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, session_id="conversation",
    )
    if link == "environment":
        with pytest.raises(ValueError):
            pad._venv_path()
    else:
        for create in (False, True):
            actual = pad._session_snapshot_path(create=create)
            assert actual is None or not actual.resolve().is_relative_to(external)
            if actual is not None and create:
                actual.write_text("private")
    if link == "snapshot":
        assert external.read_text() == "outside"
    else:
        assert _mode(external) == 0o755
        assert not list(external.iterdir())


def test_windows_an_intact_empty_dacl_can_be_replaced(tmp_path, icacls_calls, monkeypatch):
    calls, _ = icacls_calls
    _current_list(monkeypatch, "D:")
    Workspace(tmp_path).make_anton_dir_private()
    _assert_owner_only_call(calls[0], tmp_path / ".anton")


@pytest.mark.parametrize("capture", [".anton\r\n", ".anton\r\nD:", "different\r\nD:\r\n"])
def test_windows_a_truncated_or_mismatched_capture_never_reaches_restore(tmp_path, icacls_calls, monkeypatch, capture):
    calls, _ = icacls_calls
    monkeypatch.setattr(f"{_HELPER}._save_own_list", lambda **kw: capture.encode("utf-16-le"))
    with pytest.raises(PermissionError, match="could not be read whole"):
        Workspace(tmp_path).make_anton_dir_private()
    assert not calls


@pytest.mark.parametrize("source", ["COWORK_SOURCE_DIR", "COWORK_SERVER_SOURCE_DIR"])
def test_cross_repo_folder_constants(source):
    """Check only explicitly supplied source paths. No other checkout is needed to run Anton's tests."""
    import ast

    from anton.config.settings import COWORK_HOME_NAMES
    from anton.utils.private_dir import _SDDL_DENY_KINDS
    from anton.workspace import SCRATCHPAD_FOLDERS

    if not os.environ.get(source):
        pytest.skip(f"Set {source} to compare folder conventions across projects")
    root = Path(os.environ[source])
    if source == "COWORK_SOURCE_DIR":
        channels = (root / "src/main/channels.ts").read_text(encoding="utf-8")
        homes = re.findall(r"""\bhomeDirName:\s*['"]([^'"]+)['"]""", channels)
        assert set(homes) == set(COWORK_HOME_NAMES)
        code = (root / "src/main/private-files.ts").read_text(encoding="utf-8")

        def declaration(name):
            assignment = re.search(rf"\bconst\s+{name}\s*=\s*(?:new Set\(\s*)?(\[[^]]+])", code)
            assert assignment is not None, name
            return ast.literal_eval(assignment.group(1))

        folders = declaration("SCRATCHPAD_FOLDERS")
        deny = declaration("SDDL_DENY_KINDS")
    else:
        code = (root / "cowork/common/private_project.py").read_text(encoding="utf-8")
        constants = {}
        for statement in ast.parse(code).body:
            if isinstance(statement, ast.Assign):
                target = statement.targets[0]
            elif isinstance(statement, ast.AnnAssign):
                target = statement.target
            else:
                continue
            if isinstance(target, ast.Name) and target.id in {"_SCRATCHPAD_FOLDERS", "_SDDL_DENY_KINDS"}:
                value = statement.value
                if isinstance(value, ast.Call):
                    assert isinstance(value.func, ast.Name) and value.func.id == "frozenset"
                    value = value.args[0]
                constants[target.id] = ast.literal_eval(value)
        folders = constants["_SCRATCHPAD_FOLDERS"]
        deny = constants["_SDDL_DENY_KINDS"]
    assert tuple(folders) == SCRATCHPAD_FOLDERS
    assert set(deny) == _SDDL_DENY_KINDS


@_posix_only
@pytest.mark.parametrize("mode", [0o700, 0o755])
def test_a_hard_link_at_the_marker_cannot_certify_a_failed_walk(tmp_path, seen_with, unprotected_hard_links, mode):
    root = tmp_path / ".anton"
    planted = _deep_file(root)
    seen_with(planted, st_uid=os.getuid() + 1)
    root.chmod(mode)
    outside = tmp_path / "outside"
    outside.write_text(_MARKER_BODY)
    outside.chmod(0o664)
    os.link(outside, root / _TREE_MARKER)

    for _ in range(2):
        with pytest.raises(PermissionError, match="belongs to another account"):
            Workspace(tmp_path).initialize(private=True)
        assert _mode(outside) == 0o664
        assert outside.read_text() == _MARKER_BODY


@pytest.mark.parametrize("outcome", ["applied", "refused", "unchanged"])
def test_windows_missing_restore_privilege_requires_verified_directory_acl(tmp_path, icacls_calls, monkeypatch, outcome):
    from anton.utils import private_dir

    calls, result = icacls_calls
    result["returncode"] = 1300
    applied = []

    def set_dacl(*, path, st, user_sid, sddl):
        assert path == tmp_path / ".anton" and os.path.samestat(st, os.lstat(path))
        assert user_sid == _USER and sddl == calls[0][1]["sddl"]
        applied.append(path)
        if outcome == "refused":
            raise PermissionError()
        if outcome == "applied":
            monkeypatch.setattr(private_dir, "_read_own_list", lambda *, path: sddl)

    monkeypatch.setattr(private_dir, "_set_directory_dacl", set_dacl)
    if outcome == "applied":
        Workspace(tmp_path).make_anton_dir_private()
    else:
        with pytest.raises(PermissionError, match="could not set its list|list did not change"):
            Workspace(tmp_path).make_anton_dir_private()
    assert applied == [tmp_path / ".anton"]
