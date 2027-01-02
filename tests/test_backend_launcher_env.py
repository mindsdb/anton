import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import anton_state
from anton.core.artifacts import backend_launcher
from anton.core.artifacts.backend_launcher import (
    _anton_state_pythonpath_dir,
    build_backend_env,
    launch_artifact_backend,
)


def test_pythonpath_dir_contains_only_anton_state():
    d = _anton_state_pythonpath_dir()
    assert os.listdir(d) == ["anton_state"]
    # resolves to the real package
    assert (Path(d) / "anton_state" / "__init__.py").resolve() == Path(
        anton_state.__file__
    ).resolve()


# ── who can create or fill the import folder ────────────────────────────────
#
# The folder sits in the temp folder, which every account shares on Linux, and
# Python imports any module on PYTHONPATH (`sitecustomize` at every start). So
# a name another account could have made first must never reach PYTHONPATH.

_posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX owners and modes")


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    """The temp folder as `tempfile.gettempdir()` reports it, fresh per test.

    Linux's runtime folder, which comes first when it is set, is unset, so the
    tests below reach the shared temp folder they plant names in. The folder is
    0700 whatever the umask: under umask 002 it would be group-writable, and the
    launcher would rightly pass it over for ``/tmp``.
    """
    temp = tmp_path / "temp"
    temp.mkdir()
    os.chmod(temp, 0o700)
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    # raising=False: the tests below also run against code without a fallback.
    monkeypatch.setattr(backend_launcher, "_fallback_pythonpath_root", None, raising=False)
    return temp


def _names_another_account_could_take() -> list[str]:
    """Every name in the temp folder the launcher may use: the old fixed one and the per-user one."""
    return ["anton_state_pp", f"anton_state_pp-{os.getuid()}"]


@_posix_only
def test_the_import_folder_is_a_real_folder_only_this_user_can_open(temp_dir):
    old_umask = os.umask(0o022)
    try:
        folder = _anton_state_pythonpath_dir()
    finally:
        os.umask(old_umask)

    st = os.lstat(folder)
    assert stat.S_ISDIR(st.st_mode)
    assert st.st_uid == os.getuid()
    assert stat.S_IMODE(st.st_mode) == 0o700
    assert os.listdir(folder) == ["anton_state"]


@_posix_only
def test_a_world_writable_folder_planted_at_the_name_never_runs_its_code(temp_dir, tmp_path):
    """Another account's `mkdir -m 1777` plus a sitecustomize.py: nothing it holds may run."""
    marker = tmp_path / "planted-code-ran"
    planted = []
    for name in _names_another_account_could_take():
        folder = temp_dir / name
        folder.mkdir()
        os.chmod(folder, 0o1777)
        (folder / "sitecustomize.py").write_text(f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n")
        planted.append(str(folder))

    env = build_backend_env(None)
    subprocess.run([sys.executable, "-c", "pass"], env=env, check=True)

    assert not marker.exists()
    assert env["PYTHONPATH"].split(os.pathsep)[0] not in planted
    for folder in planted:
        assert sorted(os.listdir(folder)) == ["sitecustomize.py"]


@_posix_only
def test_a_symlink_planted_at_the_name_is_never_followed(temp_dir, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.chmod(elsewhere, 0o777)
    for name in _names_another_account_could_take():
        (temp_dir / name).symlink_to(elsewhere, target_is_directory=True)

    folder = _anton_state_pythonpath_dir()

    assert os.listdir(elsewhere) == []
    assert not os.path.islink(folder)
    assert elsewhere.resolve() not in Path(folder).resolve().parents
    assert Path(folder).resolve() != elsewhere.resolve()


@_posix_only
def test_a_folder_another_account_owns_is_not_used(temp_dir, monkeypatch):
    """Simulated with a stubbed uid: the folders below are this test's, so to
    that uid they belong to someone else."""
    other_uid = os.getuid() + 1
    # Only the candidate ownership is simulated. Keep this fixture's real
    # temporary parent pinned while the effective uid is mocked.
    monkeypatch.setattr(backend_launcher, "_trusted_temp_parent", lambda: temp_dir)
    monkeypatch.setattr(os, "getuid", lambda: other_uid)
    planted = []
    for name in _names_another_account_could_take():
        folder = temp_dir / name
        folder.mkdir(mode=0o700)
        planted.append(str(folder))

    folder = _anton_state_pythonpath_dir()

    assert folder not in planted
    for name in planted:
        assert os.listdir(name) == []


@_posix_only
def test_a_refused_name_gives_one_folder_for_the_life_of_the_process(temp_dir):
    """The fallback is made once and kept: backends started from it go on
    importing from it, and later launches reuse it."""
    for name in _names_another_account_could_take():
        (temp_dir / name).write_text("not a folder")

    first = _anton_state_pythonpath_dir()
    second = _anton_state_pythonpath_dir()

    assert first == second
    assert os.listdir(first) == ["anton_state"]
    assert stat.S_IMODE(os.lstat(first).st_mode) == 0o700


@_posix_only
def test_configured_temp_with_writable_ancestor_uses_trusted_parent(temp_dir, monkeypatch):
    shared = temp_dir.parent / "shared"
    child = shared / "subdirectory"
    child.mkdir(parents=True)
    shared.chmod(0o777)
    try:
        monkeypatch.setattr(tempfile, "tempdir", str(child))
        parent = backend_launcher._trusted_temp_parent()
        assert shared not in (parent, *parent.parents)
        assert parent != child
    finally:
        shared.chmod(0o700)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows profile lookup and ACLs")
def test_windows_imports_use_the_profile_despite_configured_temp(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    profile.mkdir()
    unrelated = tmp_path / "configured-temp"
    unrelated.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: profile))
    monkeypatch.setattr(tempfile, "tempdir", str(unrelated))

    directory = Path(_anton_state_pythonpath_dir())

    assert directory == profile / ".anton" / "anton_state_pp"
    assert list(unrelated.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="a real directory junction")
def test_windows_imports_follow_a_junctioned_home(tmp_path, monkeypatch):
    """A ~/.anton moved to another folder and linked back with `mklink /J` still serves every backend."""
    from _winapi import CreateJunction

    profile = tmp_path / "profile"
    profile.mkdir()
    moved = profile / "moved-anton"
    moved.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: profile))
    CreateJunction(str(moved), str(profile / ".anton"))

    directory = Path(_anton_state_pythonpath_dir())

    assert directory == profile / ".anton" / "anton_state_pp"
    assert (moved / "anton_state_pp" / "anton_state").exists()


@_posix_only
def test_the_windows_import_folder_follows_a_linked_home(tmp_path, monkeypatch):
    """The Windows branch, run where a symbolic link stands in for the junction."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    moved = tmp_path / "moved-anton"
    moved.mkdir()
    (home / ".anton").symlink_to(moved, target_is_directory=True)
    monkeypatch.setattr(backend_launcher, "sys", SimpleNamespace(platform="win32"))

    root = backend_launcher._anton_state_pythonpath_root()

    assert root == home / ".anton" / "anton_state_pp"
    assert (moved / "anton_state_pp").is_dir()


def test_windows_backends_can_start_after_chat_refuses_the_legacy_home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(backend_launcher, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(backend_launcher, "_fallback_pythonpath_root", None)

    def refused():
        raise PermissionError("legacy home unavailable")

    monkeypatch.setattr(backend_launcher, "anton_home", refused)
    first = Path(backend_launcher._anton_state_pythonpath_dir())
    assert first.parent == tmp_path
    assert (first / "anton_state").is_dir()
    assert Path(backend_launcher._anton_state_pythonpath_dir()) == first


@_posix_only
def test_a_temp_folder_inside_another_accounts_folder_is_not_trusted(
    temp_dir, tmp_path, monkeypatch, give_to_another_account
):
    """That account could rename the import folder away and plant another at its name."""
    theirs = tmp_path / "theirs"
    inner = theirs / "temp"
    inner.mkdir(parents=True)
    # Modes that pass on their own, whatever the umask: only the owner refuses.
    os.chmod(inner, 0o700)
    os.chmod(theirs, 0o755)
    give_to_another_account(theirs)
    monkeypatch.setattr(tempfile, "tempdir", str(inner))

    parent = backend_launcher._trusted_temp_parent()

    assert theirs.resolve() not in (parent, *parent.parents)


@_posix_only
def test_a_process_with_no_home_still_finds_a_temp_parent(temp_dir, monkeypatch):
    def no_home(cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))

    assert backend_launcher._trusted_temp_parent() == temp_dir.resolve()


@_posix_only
def test_the_fallback_import_folder_is_removed_when_the_process_exits(temp_dir):
    """While another account holds the per-user name, each process would otherwise leave one more folder."""
    for name in _names_another_account_could_take():
        (temp_dir / name).write_text("not a folder")
    env = {**os.environ, "TMPDIR": str(temp_dir)}
    env.pop("XDG_RUNTIME_DIR", None)
    script = (
        "from anton.core.artifacts.backend_launcher import _anton_state_pythonpath_dir\n"
        "print(_anton_state_pythonpath_dir())\n"
    )

    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)

    folder = Path(done.stdout.strip().splitlines()[-1])
    assert folder.parent == temp_dir.resolve()
    assert folder.name.startswith(f"anton_state_pp-{os.getuid()}-")
    assert not folder.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG_RUNTIME_DIR is Linux's")
def test_linux_prefers_the_users_runtime_folder(temp_dir, tmp_path, monkeypatch):
    """/run/user/<uid> is the user's alone, and no distribution ages it out under a running backend."""
    runtime = tmp_path / "run-user"
    runtime.mkdir()
    os.chmod(runtime, 0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))

    assert backend_launcher._trusted_temp_parent() == runtime.resolve()

    os.chmod(runtime, 0o755)
    assert backend_launcher._trusted_temp_parent() == temp_dir.resolve()


def test_build_env_prepends_isolated_dir_to_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/existing")
    env = build_backend_env(None)
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == _anton_state_pythonpath_dir()
    assert "/existing" in parts


def test_a_project_dotenv_cannot_set_the_backends_pythonpath(monkeypatch):
    """The rule a cell follows: a .env must not repoint the interpreter. A
    host that keeps the server's environment (the CLI) keeps the old merge."""
    monkeypatch.delenv("PYTHONPATH", raising=False)

    assert build_backend_env({"PYTHONPATH": "/planted"})["PYTHONPATH"] == _anton_state_pythonpath_dir()
    cli = build_backend_env({"PYTHONPATH": "/planted"}, inherit_server_env=True)
    assert "/planted" in cli["PYTHONPATH"].split(os.pathsep)


def test_build_env_without_existing_pythonpath():
    env = build_backend_env(None)
    assert env["PYTHONPATH"] == _anton_state_pythonpath_dir()


def test_build_env_merges_extra_env():
    env = build_backend_env({"DS_X__Y": "z"})
    assert env["DS_X__Y"] == "z"
    assert env["PATH"] == os.environ["PATH"]  # inherits parent env


def test_build_env_disables_bytecode_writes(monkeypatch):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)

    assert build_backend_env(None)["PYTHONDONTWRITEBYTECODE"] == "1"


def test_ds_env_replaces_inherited_ds_vars(monkeypatch):
    """A backend must see only the datasources its artifact declared, not
    whatever DS_* happen to be in the parent process."""
    monkeypatch.setenv("DS_LEFTOVER__PASSWORD", "from-another-turn")

    env = build_backend_env(None, {"DS_DECLARED__PASSWORD": "mine"})

    assert env["DS_DECLARED__PASSWORD"] == "mine"
    assert "DS_LEFTOVER__PASSWORD" not in env
    assert env["PATH"] == os.environ["PATH"]  # non-DS_ vars still inherited


def test_ds_env_none_keeps_inherited_ds_vars_only_for_the_cli(monkeypatch):
    """Callers that route DS_* through extra_env keep the old merge, but only
    a CLI backend gets the server's own DS_*, as only a CLI cell does."""
    monkeypatch.setenv("DS_LEFTOVER__PASSWORD", "inherited")

    assert build_backend_env(None, inherit_server_env=True)["DS_LEFTOVER__PASSWORD"] == "inherited"
    env = build_backend_env({"DS_ROUTED__HOST": "routed"})
    assert "DS_LEFTOVER__PASSWORD" not in env
    assert env["DS_ROUTED__HOST"] == "routed"


def test_empty_ds_env_still_strips(monkeypatch):
    """An artifact declaring no datasources gets no DS_* at all."""
    monkeypatch.setenv("DS_LEFTOVER__PASSWORD", "inherited")

    env = build_backend_env(None, {})

    assert "DS_LEFTOVER__PASSWORD" not in env


def test_a_project_dotenv_cannot_override_a_vault_credential(monkeypatch):
    """extra_env is applied before the DS_* strip, so a project .env cannot
    replace or smuggle in a credential — same order a scratchpad uses."""
    env = build_backend_env(
        {"DS_POSTGRES_PROD__PASSWORD": "from-dotenv", "OTHER": "kept"},
        {"DS_POSTGRES_PROD__PASSWORD": "from-vault"},
    )

    assert env["DS_POSTGRES_PROD__PASSWORD"] == "from-vault"
    assert env["OTHER"] == "kept"


def test_a_project_dotenv_cannot_add_an_undeclared_ds_var():
    env = build_backend_env({"DS_SNEAKY__TOKEN": "from-dotenv"}, {})

    assert "DS_SNEAKY__TOKEN" not in env


# ── the same DS_* rule on both launch paths ─────────────────────────────────
#
# `handle_launch_backend` is what the agent calls; `generate_artifact` launches
# the backend itself at the end of its pipeline and never reaches that handler.
# Building the credential set in only one of them makes an artifact's exposure
# depend on WHO started it, which is not a property anyone would choose.

from types import SimpleNamespace
from unittest.mock import AsyncMock

from anton.core.artifacts.backend_launcher import build_datasource_env
from anton.core.artifacts.models import DatasourceRef


class _Vault:
    def __init__(self, envs: dict[str, dict[str, str]]):
        self._envs = envs

    def env_for(self, engine: str, name: str, *, flat: bool = False):
        return self._envs.get(f"{engine}-{name}")


def _ref(engine="postgres", name="prod_db") -> DatasourceRef:
    return DatasourceRef(engine=engine, name=name)


def test_declared_datasource_credentials_are_collected():
    ref = _ref()
    vault = _Vault({"postgres-prod_db": {f"{ref.env_prefix}__HOST": "db.internal"}})
    assert build_datasource_env(vault, [ref]) == {f"{ref.env_prefix}__HOST": "db.internal"}


def test_bookkeeping_fields_never_reach_the_backend():
    """The launcher drops `_`-prefixed fields itself, whatever the vault
    returns."""
    ref = _ref()
    vault = _Vault({"postgres-prod_db": {
        f"{ref.env_prefix}__HOST": "db.internal",
        f"{ref.env_prefix}___user_label": "Prod DB",
    }})
    env = build_datasource_env(vault, [ref])
    assert env == {f"{ref.env_prefix}__HOST": "db.internal"}


def test_one_unresolvable_source_does_not_deny_the_others():
    good, gone = _ref(), _ref(name="missing")
    vault = _Vault({"postgres-prod_db": {f"{good.env_prefix}__HOST": "db"}})
    env = build_datasource_env(vault, [gone, good])
    assert env == {f"{good.env_prefix}__HOST": "db"}


def test_no_vault_yields_nothing_rather_than_raising():
    assert build_datasource_env(None, [_ref()]) == {}


def test_nothing_declared_yields_an_empty_set_not_none():
    """`{}` and None mean opposite things downstream: `{}` strips the inherited
    DS_*, None leaves them. An artifact that declared no datasource must get
    the strip."""
    assert build_datasource_env(_Vault({}), []) == {}
    assert build_datasource_env(_Vault({}), None) == {}


def test_an_undeclared_variable_is_stripped_from_the_backend_env(monkeypatch):
    ref = _ref()
    monkeypatch.setenv("DS_SOMEONE_ELSE__PASSWORD", "not-yours")
    vault = _Vault({"postgres-prod_db": {f"{ref.env_prefix}__HOST": "db"}})

    env = build_backend_env(None, build_datasource_env(vault, [ref]))

    assert env[f"{ref.env_prefix}__HOST"] == "db"
    assert "DS_SOMEONE_ELSE__PASSWORD" not in env


async def test_the_generator_launches_with_only_the_declared_credentials(tmp_path, monkeypatch):
    """The pipeline's own launch must pass ds_env, not inherit the process's.

    Without it the generator's launch is the single path the declared-only
    rule does not cover — and it runs on every fullstack generation.
    """
    from anton.core.tools.generate_artifact import orchestrator
    from anton.core.tools.generate_artifact.state import GenState

    ref = _ref()
    monkeypatch.setenv("DS_SOMEONE_ELSE__PASSWORD", "not-yours")
    session = AsyncMock()
    session._data_vault = _Vault({"postgres-prod_db": {f"{ref.env_prefix}__HOST": "db"}})
    session._tracked_backends = {}
    state = GenState(
        session=session, artifact_type="fullstack-stateless-app",
        artifact_path=tmp_path, slug="s", user_request="r", agent_understanding="u",
    )
    # Patched where it is defined, not on `orchestrator`: the node imports it
    # inside the function body, so a module attribute here would never be read
    # and this test would pass on an inert patch.
    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.resolve_artifact_store",
        lambda s: SimpleNamespace(
            open=lambda slug: SimpleNamespace(datasources=[ref]),
            update=lambda *a, **k: None,
        ),
    )
    seen = {}

    async def _fake_launch(**kw):
        seen.update(kw)
        return "launcher refused"  # short-circuits the rest of the node

    monkeypatch.setattr(orchestrator, "_launch_backend", _fake_launch)
    monkeypatch.setattr(orchestrator, "_tail_log", AsyncMock(return_value=""))
    monkeypatch.setattr(orchestrator, "_gen_verify_backend", AsyncMock(return_value=None))

    await orchestrator._run_and_verify_app(state)

    assert seen["ds_env"] == {f"{ref.env_prefix}__HOST": "db"}


def test_both_launch_paths_build_ds_env_through_the_shared_helper():
    """An inventory lock, not a style rule: the drift this prevents is silent
    and only visible at runtime, in a subprocess, under the right vault."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "anton"
    callers = set()
    for rel in ("core/tools/tool_handlers.py",
                "core/tools/generate_artifact/orchestrator.py"):
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "id", "") == "build_datasource_env"):
                callers.add(rel)
    assert callers == {
        "core/tools/tool_handlers.py",
        "core/tools/generate_artifact/orchestrator.py",
    }, f"a launch path stopped using the shared helper: {sorted(callers)}"


class _PoolWithHostPython:
    def __init__(self, pad: object | None = None) -> None:
        self.pad = pad if pad is not None else SimpleNamespace()

    async def venv_python(self, slug):
        return sys.executable

    async def get_or_create(self, slug):
        return self.pad


@pytest.mark.parametrize("interrupt_at", ["spawn", "readiness"])
async def test_cancelled_worktree_backend_belongs_to_its_turn_before_it_is_ready(tmp_path, monkeypatch, interrupt_at):
    import asyncio

    from anton.core.artifacts import backend_record
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    (tmp_path / "backend.py").write_text("import time\ntime.sleep(60)")
    admitted = asyncio.Event()
    continue_spawn = asyncio.Event()
    loop = asyncio.get_running_loop()
    start = asyncio.create_subprocess_exec
    children = []
    unrelated = await start(sys.executable, "-c", "import time; time.sleep(60)")

    async def delayed_start(*args, **kwargs):
        proc = await start(*args, **kwargs)
        children.append(proc)
        if interrupt_at == "spawn":
            admitted.set()
            await continue_spawn.wait()
        return proc

    write_record = backend_record.write_record

    def signal_readiness(*args, **kwargs):
        write_record(*args, **kwargs)
        if interrupt_at == "readiness":
            loop.call_soon_threadsafe(admitted.set)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_start)
    monkeypatch.setattr(backend_record, "write_record", signal_readiness)
    session = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), workspace=Workspace(tmp_path), cell_working_directory=tmp_path,
    ))
    tracked = session._tracked_backends
    launch = asyncio.create_task(launch_artifact_backend(
        slug="app", artifact_folder=tmp_path, scratchpad_pool=_PoolWithHostPython(), tracked_backends=tracked,
        backend_owner=session._backend_owner,
    ))
    try:
        await asyncio.wait_for(admitted.wait(), 10)
        launch.cancel()
        if interrupt_at == "spawn":
            await asyncio.sleep(0)
            launch.cancel()
        continue_spawn.set()
        with pytest.raises(asyncio.CancelledError):
            await launch
        assert "app" not in tracked
        assert len(children) == 1 and children[0].returncode is None
        await asyncio.wait_for(session.close_worktree_backends(), 10)
        assert children[0].returncode is not None
        assert unrelated.returncode is None
    finally:
        continue_spawn.set()
        if not launch.done():
            launch.cancel()
            await asyncio.gather(launch, return_exceptions=True)
        for proc in [*children, unrelated]:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        await session.close()


async def test_worktree_worker_drains_after_its_launcher_exits():
    """A grandchild whose parent exited has left psutil's tree: on POSIX the
    process group holds it, on Windows with no sandbox the owner's job."""
    import asyncio
    import psutil
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    workers = WorktreeBackendOwner()
    child = None
    try:
        launcher = await workers.spawn(sys.executable, "-c", (
            "import subprocess,sys; print(subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(60)'], stdout=subprocess.DEVNULL).pid, flush=True)"
        ), stdout=asyncio.subprocess.PIPE, env={k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"})
        output, _ = await launcher.communicate()
        child = psutil.Process(int(output))
        assert child.is_running()
        await workers.close()
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
    finally:
        if child is not None and child.is_running():
            child.kill()
        await workers.close()


async def test_the_launcher_starts_a_backend_through_the_owner_it_is_given(tmp_path):
    """Any owner the caller passes starts the process; nothing asks its type."""
    from anton.core.artifacts.backend_launcher import BackendOwner

    (tmp_path / "backend.py").write_text("raise SystemExit(3)\n")
    spawned = []

    class Recording(BackendOwner):
        async def spawn(self, *cmd, **kwargs):
            proc = await super().spawn(*cmd, **kwargs)
            spawned.append(proc)
            return proc

    result = await launch_artifact_backend(
        slug="app", artifact_folder=tmp_path, scratchpad_pool=_PoolWithHostPython(), tracked_backends={},
        backend_owner=Recording(),
    )

    assert isinstance(result, str) and "exited early (rc=3)" in result
    assert [proc.returncode for proc in spawned] == [3]


async def test_backend_spawn_applies_one_sandbox_with_the_preview_grant(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from anton.core.backends.seatbelt import SeatbeltSandbox

    pool = _PoolWithHostPython()
    pool.seatbelt_sandbox = SeatbeltSandbox(project_dir=tmp_path / "project", private_dir=tmp_path / "private",
                                            denied_roots=(tmp_path / "state",))
    prepared = Mock()
    captured = []

    def wrap(policy, argv):
        captured.append((policy, argv))
        return ["sandbox-launcher", *argv]

    monkeypatch.setattr(SeatbeltSandbox, "prepare", prepared)
    monkeypatch.setattr(SeatbeltSandbox, "wrap", wrap)
    spawn = AsyncMock(side_effect=OSError("end of spawn probe"))
    monkeypatch.setattr(backend_launcher.asyncio, "create_subprocess_exec", spawn)
    directory = backend_launcher.BackendPreviewDirectory()
    try:
        folder = directory.root / "app"
        folder.mkdir()
        (folder / "backend.py").write_text("pass\n")
        result = await launch_artifact_backend(
            slug="app", artifact_folder=folder, scratchpad_pool=pool, tracked_backends={}, preview_directory=directory,
        )
        assert "end of spawn probe" in result
        prepared.assert_called_once()
        (policy, argv), = captured
        assert directory.root in policy.read_only_dirs
        assert argv[0] == sys.executable
        assert spawn.await_args.args == ("sandbox-launcher", *argv)
    finally:
        directory.cleanup()


async def test_the_launcher_wraps_a_sandboxed_backend_once(tmp_path):
    """The spawn wraps the backend in the session's sandbox; the launch path hands it over unwrapped."""
    from anton.core.backends.seatbelt import SeatbeltSandbox

    project, home = tmp_path / "project", tmp_path / "home"
    folder = project / "app"
    folder.mkdir(parents=True)
    home.mkdir()
    (folder / "backend.py").write_text("raise SystemExit(3)\n")
    wrapped = []

    class Recording(SeatbeltSandbox):
        def prepare(self):
            pass

        def wrap(self, argv):
            wrapped.append(list(argv))
            return list(argv)

        def child_env(self, env):
            return dict(env)

    pool = _PoolWithHostPython()
    pool.seatbelt_sandbox = Recording(project_dir=project, private_dir=tmp_path / "private", denied_roots=(home,))
    result = await launch_artifact_backend(
        slug="app", artifact_folder=folder, scratchpad_pool=pool, tracked_backends={},
    )

    assert isinstance(result, str) and "exited early (rc=3)" in result
    assert [argv[:2] for argv in wrapped] == [[sys.executable, str(folder / "backend.py")]]


def test_a_tracked_backend_reads_back_the_entry_hosts_hold():
    from anton.core.artifacts.backend_launcher import TrackedBackend

    backend = TrackedBackend(proc=None, port=5000, pid=42, log_path="backend.log")
    # cowork-server reads this dict as its LaunchedBackend.
    assert backend.as_entry() == {"proc": None, "port": 5000, "pid": 42, "log_path": "backend.log"}
    assert TrackedBackend.from_entry(entry=backend.as_entry()) == backend
    # The table is the caller's, so a stray value reads as no process.
    assert TrackedBackend.from_entry(entry="stray") == TrackedBackend(proc=None, port=None)


def test_a_session_double_s_backends_start_through_the_plain_owner():
    from unittest.mock import MagicMock

    from anton.core.artifacts.backend_launcher import (
        PLAIN_BACKEND_OWNER,
        WorktreeBackendOwner,
        backend_owner_of,
    )

    # A mock's attribute is a mock, which can't start a process.
    assert backend_owner_of(session=MagicMock()) is PLAIN_BACKEND_OWNER
    assert backend_owner_of(session=object()) is PLAIN_BACKEND_OWNER
    owner = WorktreeBackendOwner()
    assert backend_owner_of(session=MagicMock(_backend_owner=owner)) is owner


async def test_a_stop_during_a_failing_worktree_spawn_still_stops_the_caller(monkeypatch):
    """The spawn finishes under a shield; when it then fails, the Stop that
    came meanwhile is what the caller gets, not the spawn's error."""
    import asyncio
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    entered, fail = asyncio.Event(), asyncio.Event()

    async def failing_spawn(*cmd, **kwargs):
        entered.set()
        await fail.wait()
        raise OSError("the venv's python is gone")

    monkeypatch.setattr(backend_launcher, "_spawn_backend", failing_spawn)
    owner = WorktreeBackendOwner()
    call = asyncio.create_task(owner.spawn(sys.executable, env={}))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        call.cancel()
        await asyncio.sleep(0)
        fail.set()
        with pytest.raises(asyncio.CancelledError):
            await call
    finally:
        fail.set()
        await owner.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals; Windows has no SIGTERM handler to wait for")
async def test_a_stopping_worktree_backend_gets_time_to_flush_its_state(tmp_path):
    """Between SIGTERM and SIGKILL a worktree backend gets the grace a tracked
    backend gets, so one that saves its state on SIGTERM finishes the save."""
    import asyncio
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    saved = tmp_path / "state.json"
    code = (
        "import signal, sys, time\n"
        "def stop(*_):\n"
        "    time.sleep(0.8)\n"
        f"    open({str(saved)!r}, 'w').write('saved')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    owner = WorktreeBackendOwner()
    proc = await owner.spawn(sys.executable, "-c", code, stdout=asyncio.subprocess.PIPE, env={})
    try:
        assert await asyncio.wait_for(proc.stdout.readline(), 10) == b"ready\n"
        await asyncio.wait_for(owner.close(), 10)
        assert saved.read_text() == "saved"
        assert proc.returncode == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals and process groups")
async def test_a_group_member_whose_launcher_exited_gets_the_floor_to_flush(tmp_path):
    """The drain can't name a process whose own launcher already exited, so the
    group's SIGTERM still gives it the floor before SIGKILL."""
    import asyncio
    import time
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    saved, ready = tmp_path / "state.json", tmp_path / "ready"
    child = (
        "import signal, sys, time\n"
        "def stop(*_):\n"
        f"    open({str(saved)!r}, 'w').write('saved')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"open({str(ready)!r}, 'w').close()\n"
        "time.sleep(60)\n"
    )
    launcher_code = (
        "import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.DEVNULL)"
    )
    owner = WorktreeBackendOwner()
    launcher = await owner.spawn(sys.executable, "-c", launcher_code, env={})
    try:
        await asyncio.wait_for(launcher.wait(), 10)
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline, "the backend's child never started"
            await asyncio.sleep(0.02)
        await asyncio.wait_for(owner.close(), 10)
        assert saved.read_text() == "saved"
    finally:
        await owner.close()


class _FakeJob:
    """A kill-on-close job that records its calls and ends its members by pid."""

    instances: list["_FakeJob"] = []

    def __init__(self, *, empties: bool = True, refuses: bool = False) -> None:
        self.pids: list[int] = []
        self.stops: list[float] = []
        self.closed = False
        self.empties, self.refuses = empties, refuses
        _FakeJob.instances.append(self)

    def add(self, *, pid: int) -> None:
        if self.refuses:
            raise OSError("AssignProcessToJobObject")
        self.pids.append(pid)

    def stop(self, *, timeout: float) -> bool:
        import psutil

        self.stops.append(timeout)
        for pid in self.pids:
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        return self.empties

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def windows_without_a_sandbox(monkeypatch):
    """The owner's Windows branch, with a fake job and a spawn that ignores the sandbox."""
    _FakeJob.instances = []
    start = backend_launcher._spawn_backend

    async def spawn_ignoring_the_sandbox(*cmd, seatbelt=None, **kwargs):
        return await start(*cmd, **kwargs)

    monkeypatch.setattr(backend_launcher, "_WINDOWS", True)
    monkeypatch.setattr(backend_launcher, "_spawn_backend", spawn_ignoring_the_sandbox)
    return monkeypatch


async def test_on_windows_a_worktree_backend_with_no_sandbox_joins_the_owner_s_job(windows_without_a_sandbox):
    """The drain ends the job, which holds what a backend started even after its
    own child exited. Under the sandbox the launcher's own job holds that."""
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    windows_without_a_sandbox.setattr(backend_launcher, "KillOnCloseJob", _FakeJob)
    owner = WorktreeBackendOwner()
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    plain = await owner.spawn(*sleep, env={})
    sandboxed = await owner.spawn(*sleep, env={}, seatbelt=object())
    try:
        [job] = _FakeJob.instances
        assert job.pids == [plain.pid]
        await owner.close()
        assert job.stops == [backend_launcher._TERM_GRACE] and job.closed
        assert plain.returncode is not None and sandboxed.returncode is not None
    finally:
        for proc in (plain, sandboxed):
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


async def test_on_windows_a_job_that_will_not_empty_fails_the_drain(windows_without_a_sandbox):
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    windows_without_a_sandbox.setattr(backend_launcher, "KillOnCloseJob", lambda: _FakeJob(empties=False))
    owner = WorktreeBackendOwner()
    proc = await owner.spawn(sys.executable, "-c", "import time; time.sleep(60)", env={})
    try:
        with pytest.raises(RuntimeError, match="still running"):
            await owner.close()
        assert not _FakeJob.instances[0].closed
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def test_on_windows_a_backend_the_job_refuses_is_stopped_and_not_started(windows_without_a_sandbox):
    """Without the job the drain could miss what the backend starts, so the
    launch fails closed rather than run it uncontained."""
    import asyncio
    from anton.core.artifacts.backend_launcher import WorktreeBackendOwner

    windows_without_a_sandbox.setattr(backend_launcher, "KillOnCloseJob", lambda: _FakeJob(refuses=True))
    started = []
    spawn = backend_launcher._spawn_backend

    async def recording(*cmd, **kwargs):
        started.append(await spawn(*cmd, **kwargs))
        return started[-1]

    windows_without_a_sandbox.setattr(backend_launcher, "_spawn_backend", recording)
    owner = WorktreeBackendOwner()
    with pytest.raises(OSError, match="AssignProcessToJobObject"):
        await owner.spawn(sys.executable, "-c", "import time; time.sleep(60)", env={})
    [proc] = started
    assert await asyncio.wait_for(proc.wait(), 10) is not None
    await owner.close()


async def test_close_closes_the_pads_and_the_profile_when_a_worktree_backend_will_not_stop(tmp_path, monkeypatch):
    """The drain's failure still reaches the host, after everything else closed."""
    import asyncio
    from anton.core.artifacts.backend_launcher import TrackedBackend
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.workspace import Workspace
    from tests.conftest import make_mock_llm

    session = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), workspace=Workspace(tmp_path), cell_working_directory=tmp_path,
    ))
    closed = []

    async def stuck():
        raise RuntimeError("A worktree backend is still running.")

    async def close_pads():
        closed.append("pads")

    async def release_profile():
        closed.append("profile")

    monkeypatch.setattr(session._backend_owner, "close", stuck)
    monkeypatch.setattr(session._scratchpads, "close_all", close_pads)
    monkeypatch.setattr(session, "_release_worktree_profile", release_profile)
    other = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
    session._tracked_backends["other"] = TrackedBackend(proc=other, port=1, pid=other.pid).as_entry()
    try:
        with pytest.raises(RuntimeError, match="still running"):
            await session.close()
        assert closed == ["pads", "profile"]
        assert other.returncode is not None and session._tracked_backends == {}
    finally:
        if other.returncode is None:
            other.kill()
            await other.wait()


async def test_a_launched_backend_leaves_no_bytecode_in_the_artifact_folder(tmp_path, monkeypatch):
    """`backend.py` runs with the artifact folder on sys.path, so its local
    imports would otherwise leave `__pycache__` next to them."""
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    (tmp_path / "helpers.py").write_text("VALUE = 1\n")
    (tmp_path / "routes").mkdir()
    (tmp_path / "routes" / "x.py").write_text("VALUE = 2\n")
    (tmp_path / "backend.py").write_text(
        "import helpers\nimport routes.x\nraise SystemExit(1)\n"
    )

    result = await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_PoolWithHostPython(),
        tracked_backends={},
    )

    assert isinstance(result, str) and "exited early" in result
    assert list(tmp_path.rglob("__pycache__")) == []
    assert list(tmp_path.rglob("*.pyc")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no O_NOFOLLOW; the host follows links there (anton.utils.nofollow)")
async def test_a_backend_log_link_planted_by_agent_code_is_not_written_through(tmp_path):
    """The host appends to backend.log; a link there must not send that write elsewhere."""
    folder = tmp_path / "artifacts" / "app"
    folder.mkdir(parents=True)
    (folder / "backend.py").write_text("raise SystemExit(1)\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched")
    (folder / "backend.log").symlink_to(outside)

    result = await launch_artifact_backend(
        slug="app", artifact_folder=folder, scratchpad_pool=_PoolWithHostPython(), tracked_backends={},
    )

    assert isinstance(result, str) and result.startswith("Error: could not open the backend log")
    assert outside.read_text() == "untouched"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no O_NOFOLLOW; the host follows links there (anton.utils.nofollow)")
async def test_under_the_seatbelt_sandbox_a_linked_artifact_folder_is_not_written_through(tmp_path):
    """Without a sandbox the host follows a linked artifact folder, as it always
    has (test_host_writes_refuse_links); under one it refuses it."""
    from anton.core.backends.seatbelt import SeatbeltSandbox

    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "backend.py").write_text("raise SystemExit(1)\n")
    (real / "requirements.txt").write_text("somepkg\n")
    (tmp_path / "artifacts").mkdir()
    folder = tmp_path / "artifacts" / "app"
    folder.symlink_to(real)

    class Pad:
        async def install_packages(self, packages):
            return "Installed somepkg"

    pool = _PoolWithHostPython(Pad())
    pool.seatbelt_sandbox = SeatbeltSandbox(
        project_dir=tmp_path / "artifacts", private_dir=tmp_path / "private", denied_roots=(tmp_path / "home",),
    )
    result = await launch_artifact_backend(
        slug="app", artifact_folder=folder, scratchpad_pool=pool, tracked_backends={},
    )

    assert isinstance(result, str) and result.startswith("Error: could not read `requirements.txt`")
    assert "refused to follow a symlink" in result
    assert not (real / "backend.log").exists()


def test_a_project_dotenv_key_the_server_also_holds_reaches_a_backend(monkeypatch):
    """A cell sees the project's value for a key the server holds and the
    allowlist drops; a backend gets it too, not nothing."""
    monkeypatch.setenv("SERVER_ONLY_SETTING", "from-the-server")
    env = build_backend_env(
        None, {}, inherit_server_env=False,
        workspace_overlay={"SERVER_ONLY_SETTING": "from-the-project", "ONLY_IN_DOTENV": "x"},
    )
    assert env["SERVER_ONLY_SETTING"] == "from-the-project"
    assert "ONLY_IN_DOTENV" not in env


def test_explicit_backend_setting_wins_over_project_and_server(monkeypatch):
    monkeypatch.setenv("REPORTING_URL", "server")
    env = build_backend_env(
        {"REPORTING_URL": "launch"},
        workspace_overlay={"REPORTING_URL": "project"},
    )
    assert env["REPORTING_URL"] == "launch"


async def test_preview_directory_cannot_authorize_an_unrelated_folder(tmp_path):
    directory = backend_launcher.BackendPreviewDirectory()
    try:
        with pytest.raises(ValueError, match="inside its allocated directory"):
            await launch_artifact_backend(
                slug="report", artifact_folder=tmp_path, scratchpad_pool=_PoolWithHostPython(),
                tracked_backends={}, preview_directory=directory,
            )
    finally:
        directory.cleanup()


async def test_preview_requirements_and_log_stay_in_the_allocated_folder(tmp_path):
    from anton.core.backends.seatbelt import SeatbeltSandbox

    class Pad:
        async def install_packages(self, packages):
            assert packages == ["demo"]
            return "Installed demo"

    pool = _PoolWithHostPython(Pad())
    pool.seatbelt_sandbox = SeatbeltSandbox(
        project_dir=tmp_path / "project", private_dir=tmp_path / "cache",
        denied_roots=(tmp_path / "state",),
    )
    directory = backend_launcher.BackendPreviewDirectory()
    try:
        folder = directory.root / "app"
        folder.mkdir()
        (folder / "requirements.txt").write_text("demo\n")
        assert await backend_launcher._install_requirements(
            "app", folder, pool, preview_directory=directory
        ) is None
        assert "Installed demo" in (folder / "backend.log").read_text()
    finally:
        directory.cleanup()


@pytest.mark.parametrize("explicit", [False, True])
def test_no_backend_keeps_the_obsolete_shared_import_directory(monkeypatch, explicit):
    old = "/tmp/anton_state_pp"
    pythonpath = os.pathsep.join(["/first", old, "/tmp/./anton_state_pp/", "/last"])
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    env = build_backend_env({"PYTHONPATH": pythonpath} if explicit else None, inherit_server_env=True)
    assert env["PYTHONPATH"].split(os.pathsep) == [_anton_state_pythonpath_dir(), "/first", "/last"]
