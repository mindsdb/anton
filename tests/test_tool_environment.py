"""anton's own uv tool environment is the user's alone.

An install under umask 002 left ``<uv tools>/anton-agent`` and its ``anton``
command writable by the group, so another account in it could change the code
the user runs, and an older install ran it on uv's shared interpreters, which
the user's own ``uv python install`` leaves under the same umask. The
installer and the updater run uv under umask 077 now, from no cache another
account can reach, onto an interpreter of anton's own in a folder only the
user can enter. The first start that finds the environment open, or on any
other interpreter, closes it and builds it again once, into a new folder,
since a reinstall into the old one would keep a file another account added.
"""

from __future__ import annotations

import asyncio
import errno
import os
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import anton.tool_environment as tool_environment
import anton.updater as updater
from anton.utils.private_dir import PrivateFolderRefused, has_own_marker

#: The cache arguments the fixture's fake `private_cache_args` hands out.
_CACHE = ["--cache-dir", "/fixture/anton-cache"]
_PRIVATE_CACHE_ARGS = tool_environment.private_cache_args
#: An interpreter's folder, as uv names it by its key.
_KEY = "cpython-3.12.99-test-none"
#: The minor-version link uv keeps beside it, which a tool environment's ``pyvenv.cfg`` may name.
_MINOR = "cpython-3.12-test-none"
#: The Python version the rebuild asks uv for: the one this process runs.
_RUNNING = f"{sys.version_info.major}.{sys.version_info.minor}"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and umask")

_SHARED_WRITE = stat.S_IWGRP | stat.S_IWOTH


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _receipt(command: Path) -> str:
    """A ``uv-receipt.toml`` as uv 0.11 writes it for an install from a release commit."""
    return (
        "[tool]\n"
        'requirements = [{ name = "anton-agent", git = "https://github.com/mindsdb/anton.git?rev=1111" }]\n'
        "entrypoints = [\n"
        f'    {{ name = "anton", install-path = "{command}", from = "anton-agent" }},\n'
        "]\n"
    )


def _make_interpreter(folder: Path) -> None:
    (folder / "lib" / "python3.12").mkdir(parents=True)
    (folder / "lib" / "python3.12" / "os.py").write_text("# os\n")
    (folder / "bin").mkdir()


def _make_environment(folder: Path, *, command: Path, version: str) -> None:
    """A tool environment with anton in it, a command that links into it, and the files uv leaves there."""
    package = folder / "lib" / "python3.12" / "site-packages" / "anton"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f"__version__ = {version!r}\n")
    (folder / "bin").mkdir()
    (folder / "bin" / "python").symlink_to(sys.executable)
    (folder / "bin" / "anton").write_text("#!/bin/sh\n")
    (folder / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (folder / "uv-receipt.toml").write_text(_receipt(command))
    command.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(command):
        command.unlink()
    command.symlink_to(folder / "bin" / "anton")


@pytest.fixture
def tool_env(tmp_path, monkeypatch):
    """anton's tool environment and command in a fresh home, made under umask 002, and the release install faked.

    The environment runs on anton's own interpreter, as the installer now
    makes it, unless a test says otherwise. The fake install records what the
    old environment looked like when uv ran, then makes the new environment and launcher under uv's staging root.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in ("XDG_DATA_HOME", "UV_PYTHON_INSTALL_DIR"):
        monkeypatch.delenv(name, raising=False)
    folder = home / ".local" / "share" / "uv" / "tools" / "anton-agent"
    command = home / ".local" / "bin" / "anton"
    old = os.umask(0o002)
    try:
        _make_environment(folder, command=command, version="old")
    finally:
        os.umask(old)
    monkeypatch.setattr(sys, "prefix", str(folder))
    private = home / ".local" / "share" / "uv" / tool_environment.PRIVATE_PYTHON
    old = os.umask(0o077)
    try:
        _make_interpreter(private / _KEY)
    finally:
        os.umask(old)
    monkeypatch.setattr(sys, "base_prefix", str(private / _KEY))
    monkeypatch.setattr("anton.__version__", "9.8.7")
    monkeypatch.setattr(tool_environment.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(tool_environment, "private_cache_args", lambda: list(_CACHE))
    rebuild = SimpleNamespace(tags=[], installs=[], seen_when_installing=[], returncode=0, resolve_error=None, latest="", installed_version=None)
    monkeypatch.setattr(updater, "_fetch_latest_release_tag", lambda: rebuild.latest)

    def resolve_release(tag, *, deadline):
        rebuild.tags.append(tag)
        if rebuild.resolve_error is not None:
            raise rebuild.resolve_error
        return updater.Release(commit="1" * 40, contract=b"fixture-dependency==1.2.3\n")

    def install_release(release, *, deadline, cache, python_env, python=None, refresh=False, stage):
        rebuild.installs.append(
            {"commit": release.commit, "refresh": refresh, "cache": cache, "python_env": python_env, "python": python}
        )
        rebuild.seen_when_installing.append({
            "old_open": _open_entries(folder),
            "launcher_usable": command.samefile(folder / "bin" / "anton"),
        })
        replacement = stage / "tools" / tool_environment.TOOL_NAME
        made = os.umask(0o077)
        try:
            _make_environment(replacement, command=stage / "bin" / "anton", version="new")
        finally:
            os.umask(made)
        if rebuild.returncode != 0:
            (replacement / "uv-receipt.toml").unlink()
        version = rebuild.installed_version or rebuild.tags[-1].lstrip("v")
        return subprocess.CompletedProcess(["uv"], rebuild.returncode, stdout=version.encode())

    monkeypatch.setattr(updater, "resolve_release", resolve_release)
    monkeypatch.setattr(updater, "install_release", install_release)
    return SimpleNamespace(home=home, folder=folder, command=command, private=private, rebuild=rebuild)


def _python_env(tool_env) -> dict[str, str]:
    """What `private_python_env` hands the rebuild in the fixture's home."""
    return {
        "UV_PYTHON_INSTALL_DIR": str(tool_env.private),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_PYTHON_INSTALL_BIN": "0",
    }


def _open_entries(folder: Path) -> list[str]:
    return sorted(
        str(path.relative_to(folder))
        for path in [folder, *folder.rglob("*")]
        if not path.is_symlink() and _mode(path) & _SHARED_WRITE
    )


def _site_packages(folder: Path) -> Path:
    return folder / "lib" / "python3.12" / "site-packages"


def test_an_environment_others_could_write_is_closed_then_built_again_once(tool_env):
    """Under umask 002 a group member could add a .pth file, which a reinstall into the same folder would keep."""
    planted = _site_packages(tool_env.folder) / "zz-added.pth"
    planted.write_text("import os\n")
    said: list[str] = []

    restart = tool_environment.secure_own_tool_environment(say=said.append)

    assert restart is True
    assert tool_env.rebuild.tags == ["v9.8.7"]
    # Not from uv's shared cache either, whose files an install under umask 002 left for the group to change,
    # and onto anton's own interpreter of the version that ran.
    assert tool_env.rebuild.installs == [
        {"commit": "1" * 40, "refresh": True, "cache": _CACHE, "python_env": _python_env(tool_env), "python": _RUNNING}
    ]
    (seen,) = tool_env.rebuild.seen_when_installing
    # The installed launcher stays connected throughout the potentially long install.
    assert seen["launcher_usable"] is True
    assert seen["old_open"] == []
    assert not planted.exists()
    assert (_site_packages(tool_env.folder) / "anton" / "__init__.py").read_text() == "__version__ = 'new'\n"
    assert not os.path.lexists(tool_env.folder / tool_environment.REBUILD_PENDING)
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    # The old environment is gone, and uv's folder holds nothing but its tools and anton's interpreter.
    assert sorted(entry.name for entry in tool_env.folder.parent.parent.iterdir()) == [
        tool_environment.PRIVATE_PYTHON, "tools"
    ]
    for above in (tool_env.home / ".local", tool_env.home / ".local" / "share", tool_env.folder.parent, tool_env.command.parent):
        assert not _mode(above) & _SHARED_WRITE, above
    assert any("Reinstalling anton once" in line for line in said)

    assert tool_environment.secure_own_tool_environment(say=said.append) is False
    assert len(tool_env.rebuild.installs) == 1


def test_an_interrupted_install_keeps_its_command_and_retries(tool_env, monkeypatch):
    install = updater.install_release

    def interrupted(*args, **kwargs):
        install(*args, **kwargs)
        assert tool_env.command.samefile(tool_env.folder / "bin" / "anton")
        raise KeyboardInterrupt

    monkeypatch.setattr(updater, "install_release", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tool_environment.secure_own_tool_environment(say=lambda line: None)
    assert (_site_packages(tool_env.folder) / "anton" / "__init__.py").read_text() == "__version__ = 'old'\n"
    assert tool_env.command.samefile(tool_env.folder / "bin" / "anton")
    monkeypatch.setattr(updater, "install_release", install)
    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is True
    assert tool_environment.own_tool_environment().command == tool_env.command


@pytest.mark.parametrize("shared_inode", [False, True])
def test_repointed_launcher_survives_retiring_an_old_install(tool_env, tmp_path, monkeypatch, shared_inode):
    new_launcher = tmp_path / "new-anton"
    if shared_inode:
        os.link(tool_env.folder / "bin" / "anton", new_launcher)
    else:
        new_launcher.write_text("new command\n")
    tool_env.command.unlink()
    tool_env.command.symlink_to(new_launcher)
    monkeypatch.setattr(sys, "base_prefix", str(_shared_interpreter(tool_env)))
    with pytest.raises(tool_environment.ToolEnvironmentRefused):
        tool_environment.secure_own_tool_environment(say=lambda line: None)
    assert tool_env.command.samefile(new_launcher)
    assert not tool_env.folder.exists()


def test_migration_with_updates_disabled_closes_the_tool_without_network(tool_env, monkeypatch):
    def unexpected_network():
        pytest.fail("a disabled update contacted the release service")

    monkeypatch.setattr(updater, "_fetch_latest_release_tag", unexpected_network)
    assert not tool_environment.secure_own_tool_environment(say=lambda line: None, allow_network=False)
    assert _mode(tool_env.folder) == 0o700
    assert (tool_env.folder / tool_environment.REBUILD_PENDING).is_file()
    assert tool_env.rebuild.tags == []


def test_migration_of_an_untagged_tool_uses_a_newer_verified_release(tool_env, monkeypatch):
    monkeypatch.setattr("anton.__version__", "9.8.7.dev42")
    tool_env.rebuild.latest = "v10.0"
    assert tool_environment.secure_own_tool_environment(say=lambda line: None)
    assert tool_env.rebuild.tags == ["v10.0"]
    assert tool_env.rebuild.installs[0]["commit"] == "1" * 40


def test_unexpected_staged_version_keeps_the_installed_command_and_retries(tool_env):
    tool_env.rebuild.installed_version = "1.0"
    said = []
    assert not tool_environment.secure_own_tool_environment(say=said.append)
    assert any("staged package version does not match" in line for line in said)
    assert (_site_packages(tool_env.folder) / "anton" / "__init__.py").read_text() == "__version__ = 'old'\n"
    assert (tool_env.folder / tool_environment.REBUILD_PENDING).is_file()


def test_cleanup_failure_after_activation_preserves_the_new_install(tool_env, monkeypatch):
    def unavailable(path):
        raise OSError(errno.EBUSY, "cleanup unavailable", str(path))

    monkeypatch.setattr(tool_environment, "remove_tree_on_parent_mount", unavailable)
    assert tool_environment.secure_own_tool_environment(say=lambda line: None)
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert tool_env.command.samefile(tool_env.folder / "bin" / "anton")


@pytest.mark.parametrize("after_exchange", [False, True])
def test_durability_failure_retains_a_complete_tool(tool_env, monkeypatch, after_exchange):
    sync = tool_environment._sync_directory

    def fail_at_activation(path):
        if (path == tool_env.folder.parent) != after_exchange:
            raise OSError(errno.EIO, "simulated storage error")
        sync(path)

    monkeypatch.setattr(tool_environment, "_sync_directory", fail_at_activation)
    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is after_exchange
    assert tool_env.command.samefile(tool_env.folder / "bin" / "anton")
    version = "new" if after_exchange else "old"
    assert (_site_packages(tool_env.folder) / "anton" / "__init__.py").read_text() == f"__version__ = {version!r}\n"
    # Unconfirmed activation retains the old copy in private staging.
    assert bool(list(tool_env.folder.parent.glob(".anton-rebuild-*"))) is after_exchange


def test_a_closed_environment_is_not_built_again_and_is_checked_once(tool_env, monkeypatch):
    """An install under umask 022 left nothing another account can write."""
    for path in [tool_env.home / ".local", *(tool_env.home / ".local").rglob("*")]:
        if not path.is_symlink():
            path.chmod(_mode(path) & ~_SHARED_WRITE)
    before = os.lstat(tool_env.folder)

    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is False

    assert tool_env.rebuild.installs == []
    assert os.path.samestat(before, os.lstat(tool_env.folder))
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    closed = mock.Mock(side_effect=AssertionError("checked again"))
    monkeypatch.setattr(tool_environment, "close_to_other_accounts", closed)
    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is False
    closed.assert_not_called()


def test_an_unrelated_launcher_at_the_old_receipt_path_is_unchanged(tool_env):
    tool_env.command.unlink()
    tool_env.command.write_text("#!/bin/sh\n")
    tool_env.command.chmod(0o775)

    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is False
    assert tool_env.rebuild.installs == []
    assert not tool_env.command.is_symlink()
    assert _mode(tool_env.command) == 0o775


def test_a_rebuild_that_fails_puts_the_closed_environment_back_and_the_next_start_tries_again(tool_env):
    """The old environment is closed by then, so it no longer reads as open: only the pending mark says it still needs a rebuild."""
    planted = _site_packages(tool_env.folder) / "zz-added.pth"
    planted.write_text("import os\n")
    before = os.lstat(tool_env.folder)
    tool_env.rebuild.returncode = 2
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert os.path.samestat(before, os.lstat(tool_env.folder))
    assert planted.read_text() == "import os\n"
    assert _open_entries(tool_env.folder) == []
    # A __pycache__ folder Python makes there later, under umask 002, is out of other accounts' reach.
    assert _mode(tool_env.folder) == 0o700
    assert os.path.lexists(tool_env.folder / tool_environment.REBUILD_PENDING)
    assert not has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert sorted(entry.name for entry in tool_env.folder.parent.parent.iterdir()) == [
        tool_environment.PRIVATE_PYTHON, "tools"
    ]
    assert any("Could not reinstall anton (uv tool install exited with 2)" in line for line in said)

    tool_env.rebuild.returncode = 0
    assert tool_environment.secure_own_tool_environment(say=said.append) is True
    assert len(tool_env.rebuild.installs) == 2
    assert not planted.exists()
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)


def test_a_start_that_cannot_read_the_release_moves_nothing(tool_env):
    """Offline, the release lookup fails before the old environment moves, so anton keeps running from it."""
    before = os.lstat(tool_env.folder)
    tool_env.rebuild.resolve_error = OSError(51, "Network is unreachable")
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert tool_env.rebuild.installs == []
    assert os.path.samestat(before, os.lstat(tool_env.folder))
    assert _open_entries(tool_env.folder) == []
    assert os.path.lexists(tool_env.folder / tool_environment.REBUILD_PENDING)
    assert any("Could not reinstall anton (Network is unreachable)" in line for line in said)


@pytest.mark.parametrize("name", [".venv", "cowork-server"])
def test_only_anton_s_own_tool_environment_is_checked(tool_env, monkeypatch, name):
    """A checkout's .venv, or cowork-server's environment, which holds anton as a library, is not anton's to rebuild."""
    other = tool_env.folder.parent / name
    tool_env.folder.rename(other)
    monkeypatch.setattr(sys, "prefix", str(other))

    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is False

    assert tool_env.rebuild.installs == []
    assert _mode(other) == 0o775


def test_an_environment_another_account_owns_is_left_alone(tool_env, monkeypatch):
    """Such as one an administrator installed for others to run: this user can't change it, and it isn't theirs to rebuild."""
    monkeypatch.setattr(os, "getuid", lambda: os.geteuid() + 1)
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert said == []
    assert tool_env.rebuild.installs == []
    assert _mode(tool_env.folder) == 0o775
    assert len(_open_entries(tool_env.folder)) > 1


def test_the_receipt_names_the_command(tool_env):
    assert tool_environment.own_tool_environment() == tool_environment.ToolEnvironment(
        folder=tool_env.folder, command=tool_env.command
    )


def test_a_start_that_finds_the_environment_built_again_starts_anton_again(monkeypatch, tmp_path):
    """The old files are gone once the environment is built again, so the start runs anton from the new ones."""
    from typer.testing import CliRunner

    import anton.cli as cli_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    restarted = mock.Mock(side_effect=SystemExit(0))
    with (
        mock.patch("anton.tool_environment.secure_own_tool_environment", return_value=True) as secure,
        mock.patch.object(cli_mod, "_reexec", restarted),
        mock.patch("anton.diagnostics.configure_logging"),
        mock.patch.object(cli_mod, "_secure_anton_home") as secure_home,
    ):
        result = CliRunner().invoke(cli_mod.app, ["--no-update", "version"])

    assert result.exit_code == 0, result.output
    secure.assert_called_once()
    restarted.assert_called_once_with()
    assert secure.call_args.kwargs["allow_network"]() is False
    secure_home.assert_not_called()


@pytest.mark.parametrize("source", ["environment", "settings-file"])
def test_migration_honors_the_configured_update_preference_before_restarting(monkeypatch, tmp_path, source):
    from typer.testing import CliRunner

    import anton.cli as cli
    from anton.config import settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    preferences = tmp_path / "test-preferences"
    preferences.write_text("ANTON_DISABLE_AUTOUPDATES=true\n" if source == "settings-file" else "")
    monkeypatch.setattr(settings, "_ENV_FILES", [str(preferences)])
    monkeypatch.setitem(settings.AntonSettings.model_config, "env_file", [str(preferences)])
    monkeypatch.delenv("ANTON_DISABLE_AUTOUPDATES", raising=False)
    if source == "environment":
        monkeypatch.setenv("ANTON_DISABLE_AUTOUPDATES", "true")
    decisions = []

    def migration(*, say, allow_network):
        decisions.append(allow_network())
        return True

    with (
        mock.patch("anton.tool_environment.secure_own_tool_environment", migration),
        mock.patch.object(cli, "_reexec", side_effect=SystemExit(0)),
        mock.patch("anton.diagnostics.configure_logging"),
    ):
        result = CliRunner().invoke(cli.app, ["version"])
    assert result.exit_code == 0, result.output
    assert decisions == [False]


# ── What counts as open: what another account could have changed ───────────


def _remake_environment(tool_env, *, umask: int) -> None:
    """Make the environment again as uv makes it under ``umask``, below the folders the fixture made under 002."""
    shutil.rmtree(tool_env.folder)
    old = os.umask(umask)
    try:
        _make_environment(tool_env.folder, command=tool_env.command, version="old")
    finally:
        os.umask(old)


def test_a_fresh_install_under_umask_077_is_not_built_again_for_the_folders_python_makes_later(tool_env):
    """Started under umask 002, Python makes each ``__pycache__`` 0775, inside the folders uv made 0700 under 077.

    No other account can enter those. A ``~/.local`` that umask 002 left
    0775 above them lets another account add only entries of its own, which
    the check would see. So the start closes them and builds nothing again.
    """
    _remake_environment(tool_env, umask=0o077)
    pycache = _site_packages(tool_env.folder) / "anton" / "__pycache__"
    old = os.umask(0o002)
    try:
        pycache.mkdir()
        # Python gives a .pyc its source's mode, 0600 here.
        os.close(os.open(pycache / "__init__.cpython-312.pyc", os.O_WRONLY | os.O_CREAT, 0o600))
    finally:
        os.umask(old)
    assert (_mode(pycache), _mode(tool_env.home / ".local")) == (0o775, 0o775)
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert said == []
    assert tool_env.rebuild.tags == []
    assert tool_env.rebuild.installs == []
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert not os.path.lexists(tool_env.folder / tool_environment.REBUILD_PENDING)
    for path in (tool_env.home / ".local", tool_env.folder.parent, tool_env.command.parent, pycache):
        assert not _mode(path) & _SHARED_WRITE, path


@pytest.mark.parametrize("folders", [0o700, 0o755], ids=["no-other-account-can-enter", "others-can-enter"])
def test_a_file_others_could_write_is_open_only_where_they_could_reach_it(tool_env, folders):
    """A 0664 file in folders only the user can enter is out of other accounts' reach; in folders they can search, they could change it.

    The environment's own folder counts with the mode uv gave it, from
    before the check makes it 0700.
    """
    _remake_environment(tool_env, umask=0o077)
    for path in [tool_env.folder, *tool_env.folder.rglob("*")]:
        if path.is_dir() and not path.is_symlink():
            path.chmod(folders)
    (_site_packages(tool_env.folder) / "anton" / "__init__.py").chmod(0o664)

    restart = tool_environment.secure_own_tool_environment(say=lambda line: None)

    assert restart is (folders == 0o755)
    assert len(tool_env.rebuild.installs) == (1 if folders == 0o755 else 0)
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)


def test_a_file_with_a_second_name_others_could_write_is_open_inside_folders_they_cannot_enter(tool_env):
    """On Linux uv links each file it installs to its copy in uv's cache, which an install under umask 002 left 0664 in 0775 folders."""
    _remake_environment(tool_env, umask=0o077)
    cached = tool_env.home / ".cache" / "uv" / "archive-v0" / "x" / "api.py"
    old = os.umask(0o002)
    try:
        cached.parent.mkdir(parents=True)
        cached.write_text("cached\n")
    finally:
        os.umask(old)
    installed = _site_packages(tool_env.folder) / "api.py"
    os.link(cached, installed)
    assert (_mode(installed), os.lstat(installed).st_nlink) == (0o664, 2)

    assert tool_environment.secure_own_tool_environment(say=lambda line: None) is True

    assert len(tool_env.rebuild.installs) == 1


def test_an_environment_in_a_home_no_other_account_can_enter_is_closed_and_not_built_again(tool_env):
    """A home of 0700, as Fedora makes it, keeps other accounts from everything in it, whatever modes the umask gave uv's files."""
    tool_env.home.chmod(0o700)
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert said == []
    assert tool_env.rebuild.installs == []
    assert _open_entries(tool_env.folder) == []
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)


# ── The interpreter: anton's own, in a folder only the user can enter ───────


def _shared_interpreter(tool_env, *, umask: int = 0o002) -> Path:
    """An interpreter in uv's shared ``python`` folder, made under ``umask``, as the user's own ``uv python install`` makes it."""
    interpreter = tool_env.home / ".local" / "share" / "uv" / "python" / _KEY
    old = os.umask(umask)
    try:
        _make_interpreter(interpreter)
    finally:
        os.umask(old)
    return interpreter


@pytest.mark.parametrize(
    "reached_through",
    ["uv-s-shared-folder", "a-system-python", "a-shared-minor-link-into-anton-s-folder", "anton-s-minor-link-out"],
)
def test_an_environment_on_any_other_python_is_built_again_once_onto_anton_s_own(tool_env, monkeypatch, reached_through):
    """An older install ran it on uv's shared interpreters, where another account in the group could change one, swap its folder or replace its minor-version link.

    The environment itself is closed here, so only the name it reaches its
    interpreter through, and where that name leads, decide.
    """
    _remake_environment(tool_env, umask=0o077)
    shared = _shared_interpreter(tool_env)
    if reached_through == "uv-s-shared-folder":
        base = shared
    elif reached_through == "a-system-python":
        base = tool_env.home.parent / "system-python"
    elif reached_through == "a-shared-minor-link-into-anton-s-folder":
        base = shared.parent / _MINOR
        base.symlink_to(tool_env.private / _KEY)
    else:
        base = tool_env.private / _MINOR
        base.symlink_to(shared)
    monkeypatch.setattr(sys, "base_prefix", str(base))
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is True

    assert tool_env.rebuild.tags == ["v9.8.7"]
    assert tool_env.rebuild.installs == [
        {"commit": "1" * 40, "refresh": True, "cache": _CACHE, "python_env": _python_env(tool_env), "python": _RUNNING}
    ]
    assert any("Reinstalling anton once on a private Python" in line for line in said)
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert not os.path.lexists(tool_env.folder / tool_environment.REBUILD_PENDING)
    assert _mode(tool_env.private) == 0o700
    # uv's shared interpreters are the user's own projects': anton leaves them as they are.
    assert (_mode(shared.parent), _mode(shared)) == (0o775, 0o775)

    assert tool_environment.secure_own_tool_environment(say=said.append) is False
    assert len(tool_env.rebuild.installs) == 1


@pytest.mark.parametrize("name", ["its-folder", "the-minor-version-link-beside-it", "a-home-folder-reached-through-a-link"])
def test_an_environment_on_anton_s_own_python_is_not_built_again(tool_env, monkeypatch, name):
    """The name the environment reaches it through and the folder it leads to both sit in anton's folder, which no other account can enter.

    A ``$HOME`` that is a link, as when home folders moved to another disk,
    names that folder another way than the real path uv may write.
    """
    _remake_environment(tool_env, umask=0o077)
    if name == "the-minor-version-link-beside-it":
        (tool_env.private / _MINOR).symlink_to(tool_env.private / _KEY)
        monkeypatch.setattr(sys, "base_prefix", str(tool_env.private / _MINOR))
    elif name == "a-home-folder-reached-through-a-link":
        linked = tool_env.home.parent / "linked-home"
        linked.symlink_to(tool_env.home)
        monkeypatch.setenv("HOME", str(linked))
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert said == []
    assert tool_env.rebuild.installs == []
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)


@pytest.mark.parametrize("interpreter", ["uv-s-shared-folder-made-under-umask-022", "a-system-python-root-owns"])
def test_a_rebuild_onto_anton_s_own_python_that_fails_keeps_the_environment_and_the_next_start_tries_again(
    tool_env, monkeypatch, interpreter
):
    """The environment no longer reads as open by then, and needs no mark: it still runs on the other Python, which no other account could change."""
    _remake_environment(tool_env, umask=0o077)
    if interpreter == "a-system-python-root-owns":
        base = Path("/usr")
    else:
        base = _shared_interpreter(tool_env, umask=0o022)
    monkeypatch.setattr(sys, "base_prefix", str(base))
    before = os.lstat(tool_env.folder)
    tool_env.rebuild.returncode = 2
    said: list[str] = []

    assert tool_environment.secure_own_tool_environment(say=said.append) is False

    assert os.path.samestat(before, os.lstat(tool_env.folder))
    assert not os.path.lexists(tool_env.folder / tool_environment.REBUILD_PENDING)
    assert not has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert any(
        "Could not reinstall anton (uv tool install exited with 2). It keeps running on the Python it used until now"
        in line
        for line in said
    )

    tool_env.rebuild.returncode = 0
    assert tool_environment.secure_own_tool_environment(say=said.append) is True
    assert len(tool_env.rebuild.installs) == 2
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)


@pytest.mark.parametrize("fails", ["offline", "uv-exits"])
def test_a_rebuild_that_fails_removes_an_environment_on_a_python_others_could_change_and_stops_anton(
    tool_env, monkeypatch, fails
):
    """Python loads what was planted there before anton's first line, so every start offline would run it again."""
    _remake_environment(tool_env, umask=0o077)
    shared = _shared_interpreter(tool_env)
    monkeypatch.setattr(sys, "base_prefix", str(shared))
    if fails == "offline":
        tool_env.rebuild.resolve_error = OSError(errno.ENETUNREACH, "Network is unreachable")
    else:
        tool_env.rebuild.returncode = 2
    said: list[str] = []

    with pytest.raises(tool_environment.ToolEnvironmentRefused):
        tool_environment.secure_own_tool_environment(say=said.append)

    assert not os.path.lexists(tool_env.folder)
    assert not os.path.lexists(tool_env.command)
    assert any(
        "another account on this computer could have changed the Python it ran on, so anton removed its own install" in line
        for line in said
    )
    # Judged without changing a mode: uv's shared interpreters are the user's own projects'.
    assert (_mode(shared), _mode(shared / "lib" / "python3.12" / "os.py")) == (0o775, 0o664)


def test_an_environment_anton_cannot_remove_still_stops_anton_and_says_how_to_remove_it(tool_env, monkeypatch):
    _remake_environment(tool_env, umask=0o077)
    monkeypatch.setattr(sys, "base_prefix", str(_shared_interpreter(tool_env)))
    tool_env.rebuild.resolve_error = OSError(errno.ENETUNREACH, "Network is unreachable")

    def refused(path, *args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(tool_environment, "remove_tree_on_parent_mount", refused)
    said: list[str] = []

    with pytest.raises(tool_environment.ToolEnvironmentRefused):
        tool_environment.secure_own_tool_environment(say=said.append)

    assert any("Could not remove it (Permission denied). Remove it with `uv tool uninstall anton-agent`" in line for line in said)


def test_an_updater_refusal_stops_a_tool_already_marked_checked(tool_env):
    _remake_environment(tool_env, umask=0o077)
    assert not tool_environment.secure_own_tool_environment(say=lambda line: None)
    assert has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    (tool_env.private / tool_environment.REFUSED_PYTHON).touch(mode=0o600)
    said = []
    with pytest.raises(tool_environment.ToolEnvironmentRefused):
        tool_environment.secure_own_tool_environment(say=said.append)
    assert any("previously refused Python" in line for line in said)
    assert tool_env.rebuild.tags == []


def test_an_environment_on_anton_s_own_python_another_account_could_have_changed_is_not_marked_checked(tool_env):
    """The folder only the user can enter was opened to others, and its files to the group: anton won't vouch for what runs there."""
    _remake_environment(tool_env, umask=0o077)
    for path in [tool_env.private, *tool_env.private.rglob("*")]:
        path.chmod(0o775 if path.is_dir() else 0o664)
    said: list[str] = []

    with pytest.raises(tool_environment.ToolEnvironmentRefused):
        tool_environment.secure_own_tool_environment(say=said.append)
    assert (tool_env.private / tool_environment.REFUSED_PYTHON).is_file()
    for path in [tool_env.private, *tool_env.private.rglob("*")]:
        path.chmod(0o700 if path.is_dir() else 0o600)
    with pytest.raises(tool_environment.ToolEnvironmentRefused):
        tool_environment.secure_own_tool_environment(say=said.append)

    assert tool_env.rebuild.installs == []
    assert not has_own_marker(folder=tool_env.folder, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert any(
        f"Another account on this computer could have changed {tool_env.private}" in line
        and "Run the installer again, which makes that folder again" in line
        for line in said
    )


@pytest.mark.parametrize(
    ("case", "waits"),
    [("on-anton-s-own-python", False), ("on-uv-s-shared-python", True), ("not-anton-s-tool-environment", False)],
)
def test_the_updater_waits_for_the_rebuild_onto_anton_s_own_python(tool_env, monkeypatch, case, waits):
    """uv makes the environment again for another interpreter, after downloading one; stopped by the updater's time limit half-way, it leaves none that starts."""
    if case == "on-uv-s-shared-python":
        monkeypatch.setattr(sys, "base_prefix", str(_shared_interpreter(tool_env)))
    elif case == "not-anton-s-tool-environment":
        monkeypatch.setattr(sys, "base_prefix", str(_shared_interpreter(tool_env)))
        other = tool_env.folder.parent / ".venv"
        tool_env.folder.rename(other)
        monkeypatch.setattr(sys, "prefix", str(other))

    assert tool_environment.waits_for_private_python() is waits


@pytest.fixture
def private_python(tmp_path, monkeypatch) -> Path:
    """Where `private_python_env` keeps anton's interpreters, in a fresh 0755 home whose uv data folder umask 002 made."""
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o755)
    data = home / ".local" / "share" / "uv"
    old = os.umask(0o002)
    try:
        data.mkdir(parents=True)
    finally:
        os.umask(old)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return data / tool_environment.PRIVATE_PYTHON


@pytest.mark.parametrize("tree", ["tool", "python", "cache"])
def test_nested_mount_refuses_tool_and_python_and_bypasses_cache(tool_env, monkeypatch, tree):
    from anton.utils import private_dir

    cache = tool_env.private.parent / tool_environment.PRIVATE_CACHE
    root = {"tool": tool_env.folder, "python": tool_env.private, "cache": cache}[tree]
    volume = root / "attached-data"
    volume.mkdir(parents=True)
    document = volume / "working-copy"
    document.write_text("authored fixture")
    volume.chmod(0o775)
    document.chmod(0o664)
    monkeypatch.setattr(private_dir, "_path_mount", lambda path, **kw: "other" if Path(path).is_relative_to(volume) else "home")
    if tree == "cache":
        # The standard fixture stubs the cache flags when installing; exercise the real cache check.
        assert _PRIVATE_CACHE_ARGS() == ["--no-cache"]
    elif tree == "python":
        with pytest.raises(PrivateFolderRefused, match="mount"):
            tool_environment.private_python_env()
    else:
        said = []
        with pytest.raises(tool_environment.ToolEnvironmentRefused):
            tool_environment.secure_own_tool_environment(say=said.append)
        assert any("mount" in line for line in said)
        assert not has_own_marker(folder=root, marker=tool_environment.TOOL_ENVIRONMENT_MARKER)
    assert document.read_text() == "authored fixture"
    assert (_mode(volume), _mode(document)) == (0o775, 0o664)


def test_private_python_supports_a_verified_external_data_directory(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    external = tmp_path / "user-data"
    external.mkdir(mode=0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(external))
    value = tool_environment.private_python_env()
    folder = external / "uv" / tool_environment.PRIVATE_PYTHON
    assert value["UV_PYTHON_INSTALL_DIR"] == str(folder)
    assert _mode(folder) == 0o700


def test_anton_s_python_folder_is_private_and_the_folders_above_it_closed(private_python):
    """No other account can then move it aside, put another folder at its name, or reach what uv installs there."""
    assert tool_environment.private_python_env() == {
        "UV_PYTHON_INSTALL_DIR": str(private_python),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_PYTHON_INSTALL_BIN": "0",
    }

    assert _mode(private_python) == 0o700
    for above in (private_python.parent, private_python.parent.parent, private_python.parent.parent.parent):
        assert not _mode(above) & _SHARED_WRITE, above


def test_anton_s_python_folder_and_the_folders_above_it_are_made_where_none_exists_yet(tmp_path, monkeypatch):
    """A first install, before uv made its data folder: the folders above anton's are made under the user's umask, then closed."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    old = os.umask(0o002)
    try:
        env = tool_environment.private_python_env()
    finally:
        os.umask(old)

    folder = home / ".local" / "share" / "uv" / tool_environment.PRIVATE_PYTHON
    assert env["UV_PYTHON_INSTALL_DIR"] == str(folder)
    assert _mode(folder) == 0o700
    for above in (folder.parent, folder.parent.parent, folder.parent.parent.parent):
        assert _mode(above) == 0o755, above


@pytest.mark.parametrize("held_by", ["a-link", "a-file", "an-open-folder"])
def test_a_python_folder_anton_cannot_vouch_for_is_refused_and_nothing_in_it_is_removed(private_python, tmp_path, held_by):
    """The message says to run the installer again, which makes the folder again."""
    target = tmp_path / "elsewhere"
    target.mkdir()
    if held_by == "a-link":
        private_python.symlink_to(target)
        expected = "is a link or a file, so anton won't use it"
    elif held_by == "a-file":
        private_python.write_text("x\n")
        # The user's own, which no other account could have changed, whatever the runner's umask.
        private_python.chmod(0o600)
        expected = "is a link or a file, so anton won't use it"
    else:
        old = os.umask(0o002)
        try:
            _make_interpreter(private_python / _KEY)
        finally:
            os.umask(old)
        expected = f"Another account on this computer could have changed {private_python}"

    with pytest.raises(PrivateFolderRefused) as refused:
        tool_environment.private_python_env()

    assert expected in str(refused.value)
    assert "Run the installer again, which makes that folder again" in str(refused.value)
    if held_by == "a-link":
        assert private_python.is_symlink()
    elif held_by == "a-file":
        assert private_python.read_text() == "x\n"
    else:
        assert (private_python / _KEY / "lib" / "python3.12" / "os.py").read_text() == "# os\n"
    assert list(target.iterdir()) == []


def test_windows_keeps_uv_s_own_python(private_python, monkeypatch):
    """uv's interpreters sit in the profile there, whose permissions keep other accounts out."""
    monkeypatch.setattr(sys, "platform", "win32")

    assert tool_environment.private_python_env() == {}
    assert not os.path.lexists(private_python)


# ── anton's own uv cache ────────────────────────────────────────────────────


@pytest.fixture
def uv_data(tmp_path, monkeypatch) -> Path:
    """uv's data folder in a fresh home, made under umask 002, as uv makes it there."""
    home = tmp_path / "home"
    data = home / ".local" / "share" / "uv"
    old = os.umask(0o002)
    try:
        data.mkdir(parents=True)
    finally:
        os.umask(old)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return data


def test_anton_s_own_cache_is_private_and_the_folders_above_it_closed(uv_data):
    """No other account can then move it aside while uv runs, or reach a file in it."""
    cache = uv_data / tool_environment.PRIVATE_CACHE

    assert tool_environment.private_cache_args() == ["--cache-dir", str(cache)]

    assert _mode(cache) == 0o700
    for above in (uv_data, uv_data.parent, uv_data.parent.parent):
        assert not _mode(above) & _SHARED_WRITE, above


def test_a_cache_another_account_could_have_changed_is_made_again_empty(uv_data):
    """uv links a cached file into the environment without hashing it again, so what another account changed would be installed."""
    cache = uv_data / tool_environment.PRIVATE_CACHE
    cached = cache / "archive-v0" / "x" / "api.py"
    old = os.umask(0o002)
    try:
        cached.parent.mkdir(parents=True)
        cached.write_text("changed\n")
    finally:
        os.umask(old)

    assert tool_environment.private_cache_args() == ["--cache-dir", str(cache)]

    assert _mode(cache) == 0o700
    assert list(cache.iterdir()) == []


def test_a_private_cache_keeps_what_uv_put_there(uv_data, tmp_path):
    """uv makes its lock 0666 whatever the umask, and links each installed file to its cached copy; neither is in another account's reach."""
    cache = uv_data / tool_environment.PRIVATE_CACHE
    cached = cache / "archive-v0" / "x" / "api.py"
    old = os.umask(0o077)
    try:
        cached.parent.mkdir(parents=True)
        cached.write_text("cached\n")
        lock = cache / ".lock"
        os.close(os.open(lock, os.O_WRONLY | os.O_CREAT, 0o600))
        lock.chmod(0o666)
    finally:
        os.umask(old)
    os.link(cached, tmp_path / "installed-api.py")

    assert tool_environment.private_cache_args() == ["--cache-dir", str(cache)]

    assert cached.read_text() == "cached\n"


@pytest.mark.parametrize("case", ["link", "no-uv-data-folder"])
def test_no_cache_where_anton_cannot_keep_its_own_private(uv_data, tmp_path, case):
    """uv then installs from a temporary folder of its own."""
    cache = uv_data / tool_environment.PRIVATE_CACHE
    target = tmp_path / "elsewhere"
    target.mkdir()
    if case == "link":
        cache.symlink_to(target)
    else:
        shutil.rmtree(uv_data)

    assert tool_environment.private_cache_args() == ["--no-cache"]

    if case == "link":
        assert cache.is_symlink()
    else:
        assert not uv_data.exists()
    assert list(target.iterdir()) == []


def test_windows_keeps_uv_s_own_cache(uv_data, monkeypatch):
    """uv's cache sits in the profile there, whose permissions keep other accounts out."""
    monkeypatch.setattr(sys, "platform", "win32")

    assert tool_environment.private_cache_args() == []
    assert not os.path.lexists(uv_data / tool_environment.PRIVATE_CACHE)


# ── The updater and the installer run uv under umask 077 ────────────────────


_FAKE_UV = r'''
import json, os, sys
mask = os.umask(0)
os.umask(mask)
made = os.path.join(os.environ["ANTON_TEST_OUT"], "made-by-uv")
with open(made, "w") as handle:
    handle.write("x")
python_env = {name: os.environ.get(name) for name in ("UV_PYTHON_INSTALL_DIR", "UV_PYTHON_PREFERENCE", "UV_PYTHON_INSTALL_BIN")}
with open(os.environ["ANTON_TEST_OUT"] + "/calls.jsonl", "a") as handle:
    handle.write(json.dumps({"args": sys.argv[1:], "umask": mask, "python_env": python_env}) + "\n")
'''

#: What the updater tests hand `install_release` as `private_python_env`'s settings.
_PYTHON_ENV = {
    "UV_PYTHON_INSTALL_DIR": "/fixture/anton-python",
    "UV_PYTHON_PREFERENCE": "only-managed",
    "UV_PYTHON_INSTALL_BIN": "0",
}


def _fake_uv(tmp_path, monkeypatch) -> Callable[[], list[dict]]:
    """A ``uv`` on the PATH that records its arguments and the umask it started with, and makes one file."""
    import json

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(f"#!{sys.executable}\n" + _FAKE_UV)
    uv.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("ANTON_TEST_OUT", str(out))
    return lambda: [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("fresh", [False, True], ids=["update", "rebuild"])
def test_the_updater_runs_uv_under_umask_077(tmp_path, monkeypatch, fresh):
    """Under umask 002 uv left anton's tool environment 0775 and its files 0664, for the group to change."""
    calls = _fake_uv(tmp_path, monkeypatch)
    for name in _PYTHON_ENV:
        monkeypatch.delenv(name, raising=False)
    release = updater.Release(commit="1" * 40, contract=b"fixture-dependency==1.2.3\n")
    old = os.umask(0o002)
    try:
        done = updater.install_release(
            release,
            deadline=time.monotonic() + 30,
            cache=_CACHE,
            python_env=_PYTHON_ENV,
            python="3.12" if fresh else None,
            refresh=fresh,
        )
        during = os.umask(0o002)
    finally:
        os.umask(old)

    assert done.returncode == 0, done.stderr
    (call,) = calls()
    assert call["umask"] == 0o077
    assert _mode(tmp_path / "out" / "made-by-uv") == 0o600
    assert call["args"][:4] == ["tool", "install", f"git+https://github.com/mindsdb/anton.git@{'1' * 40}", "--force"]
    # From the cache it was given, never uv's shared one.
    assert call["args"][6:8] == _CACHE
    # Onto anton's own interpreter, never one outside its folder; the rebuild asks for the version that ran.
    assert call["python_env"] == _PYTHON_ENV
    assert call["args"][8:] == (["--python", "3.12", "--refresh"] if fresh else [])
    # Only the child's umask and environment changed, never this process's.
    assert during == 0o002
    assert not any(name in os.environ for name in _PYTHON_ENV)


def test_the_updater_s_release_install_goes_through_install_release_from_anton_s_own_cache(monkeypatch):
    """The update and the rebuild install a release the same way: neither reads uv's shared cache, and both run on anton's own interpreter."""
    seen: list[tuple] = []
    release = updater.Release(commit="2" * 40, contract=b"x==1\n")
    monkeypatch.setattr(updater, "resolve_release", lambda tag, *, deadline: seen.append(("resolve", tag)) or release)
    monkeypatch.setattr(tool_environment, "private_cache_args", lambda: ["--cache-dir", "/private"])
    monkeypatch.setattr(tool_environment, "private_python_env", lambda: dict(_PYTHON_ENV))
    monkeypatch.setattr(
        updater,
        "install_release",
        lambda got, *, deadline, cache, python_env, python=None, refresh=False: (
            seen.append(("install", got, cache, python_env, python, refresh)) or "done"
        ),
    )

    assert updater._install_release("v9.9.9") == "done"
    assert seen == [("resolve", "v9.9.9"), ("install", release, ["--cache-dir", "/private"], _PYTHON_ENV, None, False)]


# ── Installs into the environment from the running CLI ─────────────────────


def test_the_cli_installs_a_missing_dependency_under_umask_077_from_no_cache(tmp_path, monkeypatch):
    """It installs into anton's own environment, as the updater does, so it reads nothing from uv's shared cache."""
    import anton.cli as cli_mod

    calls = _fake_uv(tmp_path, monkeypatch)
    monkeypatch.setattr(cli_mod, "_check_dependencies", lambda: ["pydantic>=2.0"])
    monkeypatch.setattr(cli_mod, "_find_uv", lambda: str(tmp_path / "bin" / "uv"))
    monkeypatch.setattr(cli_mod.Confirm, "ask", lambda *args, **kwargs: True)
    monkeypatch.setattr(cli_mod, "_reexec", mock.Mock(side_effect=SystemExit(0)))
    old = os.umask(0o002)
    try:
        with pytest.raises(SystemExit):
            cli_mod._ensure_dependencies(mock.Mock())
    finally:
        os.umask(old)

    (call,) = calls()
    assert call["umask"] == 0o077
    assert call["args"] == ["pip", "install", "--python", sys.executable, "--no-cache", "pydantic>=2.0"]


def test_the_clipboard_installs_pillow_under_umask_077_from_no_cache(monkeypatch):
    """uv links from its shared cache, and pip installs a wheel it cached; the user's umask may have left either for the group to change."""
    from anton.utils import clipboard

    seen: list[tuple[list[str], int]] = []

    def run(args, **kwargs):
        seen.append((args, kwargs.get("umask")))
        return subprocess.CompletedProcess(args, 1 if args[0] == "uv" else 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(clipboard, "clipboard_unavailable_reason", lambda: "missing_pillow")
    console = mock.Mock()
    console.input.return_value = "y"

    assert asyncio.run(clipboard.ensure_clipboard(console)) is True

    assert seen == [
        (["uv", "pip", "install", "--python", sys.executable, "--no-cache", "Pillow"], 0o077),
        ([sys.executable, "-m", "pip", "install", "--no-cache-dir", "Pillow"], 0o077),
    ]
