"""Anti-thrash guard for the CLI self-updater (ENG-655).

When a release tag's installed version never matches the tag (version drift),
the updater must NOT re-run `uv tool install --force` for that same tag on every
launch — that repeated reinstall of the running tool corrupts the env (Windows).
"""
from __future__ import annotations

import os
import stat
import sys

import pytest
from packaging.version import Version

import anton.updater as updater


class _FailProc:
    # returncode != 0 → updater stops right after the install attempt, so tests
    # that only need to observe "did we attempt?" don't have to stub `uv tool list`.
    returncode = 1
    stdout = b""


def _stub_env(monkeypatch, tmp_path, *, latest_tag, local_version, proc=None):
    """Stub network/uv so only the guard logic runs; record install calls."""
    calls = {"install": 0}
    result_proc = proc or _FailProc()

    monkeypatch.setattr(updater.shutil, "which", lambda _: "/usr/bin/uv")
    monkeypatch.setattr(updater, "_fetch_latest_release_tag", lambda: latest_tag)
    monkeypatch.setattr(updater, "_SKIP_MARKER", tmp_path / ".update_skip_tag")

    import anton
    monkeypatch.setattr(anton, "__version__", local_version)

    def _rec_run(*a, **k):
        calls["install"] += 1
        return result_proc

    monkeypatch.setattr(updater, "_install_release", _rec_run)
    return calls


def test_marked_tag_is_not_reinstalled(monkeypatch, tmp_path):
    # A newer tag exists (would normally trigger an update)...
    calls = _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0")
    # ...but we already recorded it as a failed attempt.
    (tmp_path / ".update_skip_tag").write_text("v9.9.9.9.9")

    result: dict = {}
    updater._check_and_update(result, settings=None)

    assert calls["install"] == 0  # guard short-circuited before the reinstall
    assert not any("Updating" in m for m in result.get("messages", []))


def test_different_tag_is_not_suppressed(monkeypatch, tmp_path):
    # Marker holds an OLD tag; a genuinely newer tag must still be attempted.
    calls = _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0")
    (tmp_path / ".update_skip_tag").write_text("v1.1.1.1.1")

    result: dict = {}
    updater._check_and_update(result, settings=None)

    assert calls["install"] == 1  # newer tag → install attempted


def test_an_update_refused_over_anton_s_python_folder_says_why(monkeypatch, tmp_path):
    """The refusal names the folder and what to do; a bare "Update failed" would leave the user to guess."""
    from anton.utils.private_dir import PrivateFolderRefused

    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0")
    message = "Another account on this computer could have changed /h/.anton-python. Run the installer again"

    def refuse(tag):
        raise PrivateFolderRefused(13, message, "/h/.anton-python")

    monkeypatch.setattr(updater, "_install_release", refuse)
    result: dict = {}
    updater._check_and_update(result, settings=None)

    assert result["messages"][-1] == f"  [dim]Update failed: {message}[/]"
    assert "new_version" not in result


def test_an_update_waits_for_the_rebuild_onto_anton_s_own_python(monkeypatch, tmp_path):
    """The first start's check makes the environment again on anton's own interpreter, with the time that takes."""
    calls = _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0")
    monkeypatch.setattr("anton.tool_environment.waits_for_private_python", lambda: True)

    result: dict = {}
    updater._check_and_update(result, settings=None)

    assert calls["install"] == 0
    assert "new_version" not in result


def test_skip_marker_written_on_version_mismatch(monkeypatch, tmp_path):
    # Install "succeeds" but the verified version still diverges from the tag →
    # record the tag so the next launch doesn't reinstall it again.
    class _OkProc:
        returncode = 0
        stdout = b""

    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0", proc=_OkProc())
    # Verified installed version != remote tag (the drift case).
    monkeypatch.setattr(updater, "_read_installed_anton_version", lambda: Version("2.0.0"))

    result: dict = {}
    updater._check_and_update(result, settings=None)

    marker = tmp_path / ".update_skip_tag"
    assert marker.is_file() and marker.read_text().strip() == "v9.9.9.9.9"
    assert "new_version" not in result


def test_skip_marker_written_even_when_its_folder_cannot_be_made_private(monkeypatch, tmp_path):
    # The marker holds only a public release tag, so a folder that cannot be
    # made private (a link, another owner) must not leave it unwritten.
    class _OkProc:
        returncode = 0
        stdout = b""

    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0", proc=_OkProc())
    monkeypatch.setattr(updater, "_read_installed_anton_version", lambda: Version("2.0.0"))

    def _refuse(*, home):
        raise PermissionError("not private")

    monkeypatch.setattr(updater, "require_private_home", _refuse)

    updater._check_and_update({}, settings=None)

    marker = tmp_path / ".update_skip_tag"
    assert marker.is_file() and marker.read_text().strip() == "v9.9.9.9.9"


class _OkProc:
    returncode = 0
    stdout = b""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
def test_the_skip_marker_is_written_through_no_link_at_its_name(monkeypatch, tmp_path):
    """The marker was written by its fixed name, ``.update_skip_tag``, through whatever held that name.

    A link there emptied the file it points at and wrote the tag into it,
    even when the folder's check refused the link, since the marker is
    written anyway then.
    """
    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0", proc=_OkProc())
    monkeypatch.setattr(updater, "_read_installed_anton_version", lambda: Version("2.0.0"))
    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir(mode=0o700)
    target = tmp_path / "shell-setup"
    target.write_text("the user's shell setup\n")
    marker = anton_dir / ".update_skip_tag"
    marker.symlink_to(target)
    monkeypatch.setattr(updater, "_SKIP_MARKER", marker)

    updater._check_and_update({}, settings=None)

    assert target.read_text() == "the user's shell setup\n"
    assert not marker.is_symlink()
    assert marker.read_text() == "v9.9.9.9.9"


def _refused_home_marker(monkeypatch, tmp_path, *, holds: str | None):
    """The skip marker in a ~/.anton the CLI's start refused, holding ``holds`` when given.

    Such a folder may be another account's, which could plant a tag there to
    hold back an update.
    """
    from anton.utils.private_dir import refuse_anton_dir

    anton_dir = tmp_path / ".anton"
    anton_dir.mkdir()
    marker = anton_dir / ".update_skip_tag"
    if holds is not None:
        marker.write_text(holds)
    monkeypatch.setattr(updater, "_SKIP_MARKER", marker)
    refuse_anton_dir(anton_dir)
    return marker


def test_a_tag_in_a_refused_home_holds_no_update_back(monkeypatch, tmp_path):
    calls = _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0")
    _refused_home_marker(monkeypatch, tmp_path, holds="v9.9.9.9.9")

    updater._check_and_update({}, settings=None)

    assert calls["install"] == 1


def test_a_refused_home_takes_no_skip_marker(monkeypatch, tmp_path):
    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0", proc=_OkProc())
    monkeypatch.setattr(updater, "_read_installed_anton_version", lambda: Version("2.0.0"))
    marker = _refused_home_marker(monkeypatch, tmp_path, holds=None)

    updater._check_and_update({}, settings=None)

    assert not marker.exists()


def test_an_update_leaves_a_refused_homes_skip_marker_alone(monkeypatch, tmp_path):
    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0", proc=_OkProc())
    monkeypatch.setattr(updater, "_read_installed_anton_version", lambda: Version("9.9.9.9.9"))
    marker = _refused_home_marker(monkeypatch, tmp_path, holds="v1.1.1.1.1")
    result: dict = {}

    updater._check_and_update(result, settings=None)

    assert result["new_version"] == "9.9.9.9.9"
    assert marker.read_text() == "v1.1.1.1.1"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and hard links")
def test_a_reopened_home_the_updater_closes_first_is_walked_then(monkeypatch, tmp_path):
    """Writing the skip marker can be the first step to close a ~/.anton that a restore left open.

    It walks the folder despite cowork's old marker, as `anton_home` does, so
    a file of the user's whose second name another account made while the
    folder was open has one name again, and the next start, which finds the
    folder private, finds nothing left to cut.
    """
    import anton.utils.private_dir as private_dir

    _stub_env(monkeypatch, tmp_path, latest_tag="v9.9.9.9.9", local_version="2.0.0", proc=_OkProc())
    monkeypatch.setattr(updater, "_read_installed_anton_version", lambda: Version("2.0.0"))
    # macOS has no protected_hardlinks, so any account can link a file it can see.
    monkeypatch.setattr(private_dir, "_PROTECTED_HARDLINKS", tmp_path / "no-such-setting")
    anton_dir = tmp_path / ".anton"
    notes = anton_dir / "artifacts" / "csv-summary" / "notes.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("kept\n")
    os.link(notes, tmp_path / "their-name.md")
    old_marker = anton_dir / private_dir.HARD_LINKS_CUT_MARKER
    old_marker.write_text('{"tightenedAt": "2026-01-01T00:00:00.000Z"}\n')
    os.chmod(old_marker, 0o600)
    os.chmod(anton_dir, 0o755)
    monkeypatch.setattr(updater, "_SKIP_MARKER", anton_dir / ".update_skip_tag")

    updater._check_and_update({}, settings=None)

    assert stat.S_IMODE(os.stat(anton_dir).st_mode) == 0o700
    assert os.lstat(notes).st_nlink == 1
    assert notes.read_text() == "kept\n"
    assert (anton_dir / ".update_skip_tag").read_text() == "v9.9.9.9.9"


def test_read_installed_version_picks_anton_agent_not_legacy_anton(monkeypatch):
    """Real dual-tool state (confirmed on a live machine): a leftover legacy
    `anton` tool is listed BEFORE `anton-agent`. `_read_installed_anton_version`
    must read anton-agent's version, not the legacy tool's (ENG-655)."""
    class _Proc:
        returncode = 0
        stdout = (
            b"anton v2.26.5.13.1\n- anton\n"
            b"anton-agent v2.26.7.6.2\n- anton\n"
            b"cowork-server v0.26.7.6.4\n- cowork-server\n"
        )

    monkeypatch.setattr(updater.subprocess, "run", lambda *a, **k: _Proc())
    ver = updater._read_installed_anton_version()
    assert str(ver) == "2.26.7.6.2"


def test_read_installed_version_none_when_anton_agent_absent(monkeypatch):
    # Only the legacy tool present → no anton-agent to verify → None (safe;
    # caller treats it as "could not verify" and bails without corruption).
    class _Proc:
        returncode = 0
        stdout = b"anton v2.26.5.13.1\n- anton\n"

    monkeypatch.setattr(updater.subprocess, "run", lambda *a, **k: _Proc())
    assert updater._read_installed_anton_version() is None
