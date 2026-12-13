import os
import sys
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


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
async def test_worktree_worker_drains_after_its_launcher_exits():
    import asyncio
    import psutil
    from anton.core.artifacts.backend_launcher import WorktreeBackends

    workers = WorktreeBackends()
    child = None
    try:
        launcher = await workers.spawn(sys.executable, "-c", (
            "import subprocess,sys; print(subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(60)'], stdout=subprocess.DEVNULL).pid, flush=True)"
        ), stdout=asyncio.subprocess.PIPE, env={})
        output, _ = await launcher.communicate()
        child = psutil.Process(int(output))
        assert child.is_running()
        await workers.close()
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
    finally:
        if child is not None and child.is_running():
            child.kill()
        await workers.close()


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
