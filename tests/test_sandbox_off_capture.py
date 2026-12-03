"""With no sandbox policy, what each spawn of agent code is called with.

Each test captures one real spawn site's argv, environment, cwd and keyword
arguments under a fixed parent environment, and compares them with literal
expectations. Every spawn is the call it was before the sandbox existed,
except the cell's environment: it is the allowlisted one unless the pad is
built for the CLI, which keeps the server's. The package install with uv
also reads anton's own cache under a umask of 077, since uv's shared cache
may hold a file another account changed.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import anton.core.backends.local as local
from anton.core.artifacts import backend_launcher
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.settings import CoreSettings
from anton.core.tools.generate_artifact import verifiers

# The parent's environment for every test here: server secrets, a package
# mirror's password, an inherited DS_* and a loader variable, all of which
# reach every child but a non-CLI cell.
_PARENT_ENV = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/home/anton",
    "COWORK_AUTH_TOKEN": "tok-secret",
    "DATABASE_URI": "postgresql://cowork:pw-secret@postgres/cowork",
    "MINDS_API_KEY": "minds-secret",
    "ANTON_OPENAI_API_KEY": "anton-openai-key",
    "PIP_INDEX_URL": "https://mirror-user:pip-secret@mirror.internal/simple",
    "DS_OLD__PASSWORD": "server-ds-secret",
    "LD_PRELOAD": "/opt/preload.so",
}


@pytest.fixture
def parent_env(monkeypatch) -> dict[str, str]:
    for key in list(os.environ):
        monkeypatch.delenv(key)
    for key, value in _PARENT_ENV.items():
        monkeypatch.setenv(key, value)
    return dict(_PARENT_ENV)


def _environ() -> dict[str, str]:
    """The parent environment as the spawn saw it (pytest adds its own marker)."""
    return dict(os.environ)


class _Proc:
    """A finished child: what the spawn sites read back from a process."""

    def __init__(self, *, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> None:
        self._out = (stdout, stderr)
        self.returncode = returncode
        self.pid = 4242
        self.stdin = SimpleNamespace(write=lambda _b: None, close=lambda: None, is_closing=lambda: False)
        self.stdout = None
        self.stderr = None

    async def communicate(self):
        return self._out

    async def wait(self):
        return self.returncode

    def kill(self):
        pass


def _pad(tmp_path: Path, **kwargs) -> LocalScratchpadRuntime:
    venv = tmp_path / "project" / ".anton" / "scratchpad-venvs" / "main"
    (venv / "bin").mkdir(parents=True)
    python = venv / "bin" / "python"
    python.write_text("")
    pad = LocalScratchpadRuntime(
        "main",
        coding_provider=kwargs.pop("coding_provider", "anthropic"),
        coding_model=kwargs.pop("coding_model", ""),
        coding_api_key=kwargs.pop("coding_api_key", ""),
        coding_base_url=kwargs.pop("coding_base_url", ""),
        workspace_path=tmp_path / "project",
        **kwargs,
    )
    pad._venv_dir = str(venv)
    pad._venv_python = str(python)
    return pad


async def _capture_cell_spawn(tmp_path, monkeypatch, **pad_kwargs) -> tuple[dict, dict]:
    """Start a pad and return the cell spawn's keyword arguments and the expected host values."""
    monkeypatch.setattr(LocalScratchpadRuntime, "_find_uv", staticmethod(lambda: None))
    pad = _pad(
        tmp_path,
        coding_provider="openai",
        coding_model="gpt-test",
        coding_api_key="coding-key",
        coding_base_url="https://llm.example/v1",
        scratchpad_ds_env={"DS_PG_MAIN__PASSWORD": "pad-ds"},
        workspace_env_overlay={"FOO": "from-dotenv", "PATH": "/evil"},
        **pad_kwargs,
    )
    monkeypatch.setattr(pad, "_verify_venv_python", lambda: True)
    calls: list[tuple[tuple, dict]] = []

    async def capture(*args, **kwargs):
        calls.append((args, kwargs))
        boot = Path(args[1])
        calls.append(((boot.read_text(encoding="utf-8"),), {}))
        return _Proc()

    monkeypatch.setattr(local.asyncio, "create_subprocess_exec", capture)
    await pad.start()

    (args, kwargs), ((boot_text,), _) = calls
    assert args[0] == pad._venv_python
    boot = Path(args[1])
    assert len(args) == 2
    assert boot.parent == Path(tempfile.gettempdir())
    assert boot.name.startswith("anton_scratchpad_") and boot.suffix == ".py"
    assert boot_text == local._read_boot_script()
    anton_root = str(Path(local.__file__).resolve().parent.parent.parent.parent)
    host_values = {
        "PYTHONUTF8": "1",
        "FOO": "from-dotenv",
        "DS_PG_MAIN__PASSWORD": "pad-ds",
        "ANTON_SCRATCHPAD_MODEL": "gpt-test",
        "ANTON_SCRATCHPAD_PROVIDER": "openai",
        "OPENAI_API_KEY": "coding-key",
        "OPENAI_BASE_URL": "https://llm.example/v1",
        "ANTON_OPENAI_BASE_URL": "https://llm.example/v1",
        "ANTON_CELL_INSTALL_TIMEOUT": str(CoreSettings().cell_install_timeout),
        "ANTON_SCRATCHPAD_WORKSPACE_PATH": str((tmp_path / "project").resolve()),
        "PYTHONPATH": anton_root,
    }
    assert {k: v for k, v in kwargs.items() if k != "env"} == {
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "cwd": str(tmp_path / "project"),
        "start_new_session": sys.platform != "win32",
    }
    await pad._stop_process()
    assert not boot.exists()
    return kwargs, host_values


async def test_the_cell_spawn_gets_only_the_allowlisted_environment(tmp_path, monkeypatch, parent_env):
    kwargs, host_values = await _capture_cell_spawn(tmp_path, monkeypatch)

    assert kwargs["env"] == {
        "PATH": "/usr/bin:/bin",
        "HOME": "/home/anton",
        "ANTON_OPENAI_API_KEY": "anton-openai-key",
        "PIP_INDEX_URL": "https://mirror.internal/simple",
        **host_values,
    }


async def test_a_cli_cell_spawn_keeps_the_servers_environment(tmp_path, monkeypatch, parent_env):
    kwargs, host_values = await _capture_cell_spawn(tmp_path, monkeypatch, inherit_server_env=True)

    assert kwargs["env"] == {
        **{k: v for k, v in _environ().items() if k != "DS_OLD__PASSWORD"},
        **host_values,
    }


def test_the_venv_health_check_is_unchanged(tmp_path, monkeypatch, parent_env):
    import subprocess

    pad = _pad(tmp_path)
    calls: list[tuple[tuple, dict]] = []

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args[0], 0, b"ok\n", b"")

    monkeypatch.setattr(subprocess, "run", capture)
    assert pad._verify_venv_python() is True
    assert calls == [(([pad._venv_python, "-c", "print('ok')"],), {"capture_output": True, "timeout": 5})]


_PRIVATE_CACHE = ("--cache-dir", "/home/anton/.local/share/uv/.anton-cache")


@pytest.mark.parametrize(
    ("uv", "expected_argv", "umask"),
    [
        # Popen's default umask: the child keeps the parent's.
        (None, lambda py: (py, "-m", "pip", "install", "--no-input", "pandas"), -1),
        ("/fake/uv", lambda py: ("/fake/uv", "pip", "install", "--python", py, *_PRIVATE_CACHE, "pandas"), 0o077),
    ],
)
async def test_the_package_install_is_unchanged(tmp_path, monkeypatch, parent_env, uv, expected_argv, umask):
    monkeypatch.setattr(LocalScratchpadRuntime, "_find_uv", staticmethod(lambda: uv))
    monkeypatch.setattr("anton.tool_environment.private_cache_args", lambda: list(_PRIVATE_CACHE))
    pad = _pad(tmp_path)
    monkeypatch.setattr(pad, "_verify_venv_python", lambda: True)
    calls: list[tuple[tuple, dict]] = []

    async def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return _Proc(stdout=b"installed")

    monkeypatch.setattr(local.asyncio, "create_subprocess_exec", capture)
    assert await pad.install_packages(["pandas"]) == "installed"
    assert calls == [
        (
            expected_argv(pad._venv_python),
            {
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.STDOUT,
                "env": {**_environ(), "PYTHONUTF8": "1"},
                "umask": umask,
            },
        )
    ]


class _VerifierPool:
    """A pool as the verifier sees one: no sandbox policy attribute."""

    def __init__(self, python: str) -> None:
        self._python = python

    async def get_or_create(self, name):
        return SimpleNamespace(install_packages=None)

    async def venv_python(self, name):
        return self._python


@pytest.fixture
def backend_import_path(tmp_path, monkeypatch):
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        # These tests check the spawn's arguments, not the folder's access list.
        # The native ACL tests in test_workspace_private.py run icacls on a real runner.
        monkeypatch.setattr("anton.utils.private_dir._apply_owner_only_acl", lambda *, path, user_sid: None)
        return str(tmp_path / ".anton" / "anton_state_pp")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # Linux's runtime folder would come before the temp folder.
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    return str(tmp_path.resolve() / f"anton_state_pp-{os.getuid()}")


async def test_the_verifier_checks_are_unchanged(tmp_path, monkeypatch, parent_env, backend_import_path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "backend.py").write_text("app = None\n", encoding="utf-8")
    calls: list[tuple[tuple, dict]] = []
    results = iter([_Proc(), _Proc(stdout=json.dumps({"import_ok": True}).encode())])

    async def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return next(results)

    monkeypatch.setattr(verifiers.asyncio, "create_subprocess_exec", capture)
    await verifiers.verify_backend(
        scratchpad_pool=_VerifierPool("/venv/bin/python"), slug="x", artifact_path=artifact
    )

    assert calls == [
        (
            ("/venv/bin/python", "-I", "-B", "-X", "utf8", "-c", verifiers._SYNTAX_CHECK_SCRIPT),
            {
                "cwd": str(artifact),
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
            },
        ),
        (
            ("/venv/bin/python", "-B", "-c", verifiers._INTROSPECT_SCRIPT),
            {
                "cwd": str(artifact),
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "env": {**_environ(), "PYTHONPATH": backend_import_path, "PYTHONDONTWRITEBYTECODE": "1"},
            },
        ),
    ]


async def test_the_backend_launch_is_unchanged(tmp_path, monkeypatch, parent_env, backend_import_path):
    folder = tmp_path / "artifacts" / "app"
    folder.mkdir(parents=True)
    (folder / "backend.py").write_text("print('hi')\n", encoding="utf-8")
    seen: dict = {}

    async def capture(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        seen["stdout_inode"] = os.fstat(kwargs["stdout"].fileno()).st_ino
        raise OSError("captured")

    monkeypatch.setattr(backend_launcher.asyncio, "create_subprocess_exec", capture)
    result = await backend_launcher.launch_artifact_backend(
        slug="app",
        artifact_folder=folder,
        scratchpad_pool=_VerifierPool("/venv/bin/python"),
        tracked_backends={},
        extra_args=["--flag"],
        extra_env={"FROM_DOTENV": "1"},
        ds_env={"DS_PG_MAIN__PASSWORD": "artifact-ds"},
    )
    assert result == "Error: failed to spawn backend: captured"

    args, kwargs = seen["args"], seen["kwargs"]
    assert args[:3] == ("/venv/bin/python", str((folder / "backend.py").resolve()), "--port")
    assert args[3].isdigit() and args[4:] == ("--flag",)
    env = {k: v for k, v in _environ().items() if not k.startswith("DS_")}
    env.update(
        FROM_DOTENV="1",
        DS_PG_MAIN__PASSWORD="artifact-ds",
        PYTHONPATH=backend_import_path,
        PYTHONDONTWRITEBYTECODE="1",
    )
    assert set(kwargs) == {"cwd", "stdout", "stderr", "stdin", "preexec_fn", "env"}
    assert kwargs["cwd"] == str(folder)
    assert kwargs["stdout"] is kwargs["stderr"]
    assert seen["stdout_inode"] == (folder / "backend.log").stat().st_ino
    assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert (kwargs["preexec_fn"] is None) == (not sys.platform.startswith("linux"))
    assert kwargs["env"] == env
