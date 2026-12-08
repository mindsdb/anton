import os
import sys
import tempfile
import threading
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


_LOGGED_TOKEN = "FAKE0tok3nZr1xK2mN4pL7vT9wY3sB6dF"


async def test_an_early_exit_log_tail_redacts_a_logged_token(tmp_path):
    """A backend that logs a token response and dies returns its log tail as
    the tool result; the token must not ride along to the model."""
    (tmp_path / "backend.py").write_text(
        f"print({{'access_token': '{_LOGGED_TOKEN}'}}, flush=True)\n"
        "raise SystemExit(1)\n"
    )

    result = await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_PoolWithHostPython(),
        tracked_backends={},
    )

    assert isinstance(result, str) and "exited early" in result
    assert "access_token" in result
    assert _LOGGED_TOKEN not in result


async def test_a_not_ready_log_tail_redacts_a_logged_token(tmp_path):
    """The readiness timeout path returns the same log tail."""
    (tmp_path / "backend.py").write_text(
        "import time\n"
        f"print('Authorization: Bearer {_LOGGED_TOKEN}', flush=True)\n"
        "time.sleep(30)\n"
    )

    result = await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_PoolWithHostPython(),
        tracked_backends={},
        health_timeout=1.0,
    )

    assert isinstance(result, str) and "did not become ready" in result
    assert "Authorization: Bearer" in result
    assert _LOGGED_TOKEN not in result


async def test_a_log_tail_cut_between_key_and_token_still_redacts_it(tmp_path):
    """The tail is the last 2000 characters; a cut just before the token must
    not leave it without the key that identifies it."""
    filler = "x" * (2000 - len(_LOGGED_TOKEN) - len('"}') - len("\n"))
    (tmp_path / "backend.py").write_text(
        f"print('INFO got {{\"access_token\": \"{_LOGGED_TOKEN}\"}}{filler}', flush=True)\n"
        "raise SystemExit(1)\n"
    )

    result = await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_PoolWithHostPython(),
        tracked_backends={},
    )

    assert isinstance(result, str) and "exited early" in result
    assert _LOGGED_TOKEN not in result


async def test_the_log_tail_is_scrubbed_off_the_event_loop(tmp_path, monkeypatch):
    """The whole log is scrubbed and it grows across relaunches, so the work
    must not block the event loop."""
    loop_thread = threading.get_ident()
    scrub_threads: list[int] = []

    def recording_scrub(text):
        scrub_threads.append(threading.get_ident())
        return text

    monkeypatch.setattr(backend_launcher, "scrub_output", recording_scrub)
    (tmp_path / "backend.py").write_text("raise SystemExit(1)\n")

    await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_PoolWithHostPython(),
        tracked_backends={},
    )

    assert scrub_threads and loop_thread not in scrub_threads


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


async def test_backend_launcher_reaps_proc_on_cancel_during_readiness(tmp_path, monkeypatch):
    """Cancelling a launch mid-readiness must stop the spawned backend and
    drop its record, then still raise the cancellation."""
    import asyncio
    import sys
    from types import SimpleNamespace
    import psutil
    import pytest

    folder = tmp_path / "my-app"
    folder.mkdir()
    # Never binds the port, so the launcher keeps polling until cancelled.
    (folder / "backend.py").write_text("import time; time.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(backend_launcher, "_anton_state_pythonpath_dir", lambda: str(tmp_path))

    class _DummyPool:
        cell_sandbox = None

        async def venv_python(self, name: str):
            return sys.executable

        async def get_or_create(self, name: str):
            return SimpleNamespace(venv_python=lambda: sys.executable)

    tracked: dict = {}
    task = asyncio.create_task(
        launch_artifact_backend(
            slug="my-app",
            artifact_folder=folder,
            scratchpad_pool=_DummyPool(),  # type: ignore[arg-type]
            tracked_backends=tracked,
            health_timeout=30.0,
        )
    )
    pid = None
    for _ in range(100):
        await asyncio.sleep(0.1)
        recorded = await asyncio.to_thread(backend_launcher.backend_record.find_recorded_process, folder)
        if recorded is not None:
            pid = recorded.process.pid
            break
    assert pid is not None, "backend was never recorded"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    for _ in range(50):
        if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            break
        await asyncio.sleep(0.1)
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    assert "my-app" not in tracked
    assert await asyncio.to_thread(backend_launcher.backend_record.find_recorded_process, folder) is None


def test_anton_state_copy_fallback_refreshes_after_upgrade(monkeypatch, tmp_path):
    """Without symlink support the copied package must be replaced when the
    installed anton_state changes, not kept forever."""
    import anton_state

    pkg = tmp_path / "pkg" / "anton_state"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("VERSION = 1\n")
    monkeypatch.setattr(anton_state, "__file__", str(pkg / "__init__.py"))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()

    def no_symlink(self, *a, **kw):
        raise OSError("symlinks unavailable")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)

    root = Path(_anton_state_pythonpath_dir())
    assert (root / "anton_state" / "__init__.py").read_text() == "VERSION = 1\n"

    (pkg / "__init__.py").write_text("VERSION = 22\n")
    root = Path(_anton_state_pythonpath_dir())
    assert (root / "anton_state" / "__init__.py").read_text() == "VERSION = 22\n"
    assert not [p for p in root.iterdir() if p.name != "anton_state"]


def test_anton_state_root_is_private_per_user():
    if not hasattr(os, "getuid"):
        return
    d = Path(_anton_state_pythonpath_dir())
    assert str(os.getuid()) in d.name
    assert d.stat().st_uid == os.getuid()
    assert d.stat().st_mode & 0o022 == 0


def test_anton_state_root_refuses_group_writable_dir(monkeypatch, tmp_path):
    if not hasattr(os, "getuid"):
        return
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    bad = tmp_path / f"anton_state_pp_{os.getuid()}"
    bad.mkdir()
    bad.chmod(0o777)
    import pytest

    with pytest.raises(OSError):
        _anton_state_pythonpath_dir()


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
