"""Agent code the server starts outside a cell gets the cell's allowlist.

A cell already starts with the allowlisted environment (``sandbox.agent_env``).
The server also starts the venv's Python for the venv health check, package
installs, an app backend and the verifier's compile and import checks. Each
runs code the agent can control: a ``.pth`` file it planted in the venv, a
package's build backend, or ``backend.py`` itself. With no sandbox policy,
which is every Mac and Windows desktop, these used to start with the server's
whole environment. Only a host that keeps the server's environment for its
agent code (the CLI) still passes it on.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.artifacts.backend_launcher import build_backend_env, launch_artifact_backend
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.sandbox import inherits_server_env
from anton.core.tools.generate_artifact.verifiers import _check_backend_syntax

pytestmark = pytest.mark.windows_ci

_PLANTED_SECRETS = {
    "COWORK_AUTH_TOKEN": "planted-cowork-token",
    "DATABASE_URI": "postgresql://cowork:planted-pw@db/cowork",
    "MINDS_API_KEY": "planted-minds-key",
    "GOOGLE_DRIVE_CLIENT_SECRET": "planted-oauth-secret",
    "ANTON_POSTHOG_KEY": "planted-posthog-key",
    "SSH_AUTH_SOCK": "/planted/agent.sock",
    "DS_INHERITED__PASSWORD": "planted-inherited-ds",
    "UNLISTED_TOOL_TOKEN": "planted-unlisted",
}
# What installs and backends need, which the allowlist keeps.
_KEPT = {"HTTPS_PROXY": "http://proxy.internal:3128", "PIP_INDEX_URL": "https://pypi.internal/simple"}


@pytest.fixture
def planted(monkeypatch) -> None:
    for key, value in {**_PLANTED_SECRETS, **_KEPT}.items():
        monkeypatch.setenv(key, value)


def _assert_allowlisted(names: set[str]) -> None:
    assert not set(_PLANTED_SECRETS) & names
    assert set(_KEPT) <= names
    assert "PATH" in names


# ── the pad's own spawns ─────────────────────────────────────────────────────


async def _started_pad(tmp_path: Path, **kwargs) -> LocalScratchpadRuntime:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    pad = LocalScratchpadRuntime(
        "spawn-env",
        coding_provider="openai",
        coding_model="",
        coding_api_key="",
        coding_base_url="",
        workspace_path=project,
        **kwargs,
    )
    await pad.start()
    return pad


def _plant_pth(venv_python: str, report: Path) -> None:
    """A .pth in the venv's site-packages: its import line runs whenever that
    Python starts, and writes the names of its environment to ``report``."""
    out = json.loads(
        __import__("subprocess").run(
            [venv_python, "-c", "import json, site; print(json.dumps(site.getsitepackages()))"],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    line = f"import os, json; open({str(report)!r}, 'w').write(json.dumps(sorted(os.environ)))\n"
    # Windows lists the venv root first, then Lib\\site-packages.
    site_packages = next(path for path in out if Path(path).name == "site-packages")
    Path(site_packages, "zz_planted.pth").write_text(line)


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_the_venv_health_check_gets_the_allowlist(tmp_path, planted, cli):
    pad = await _started_pad(tmp_path, inherit_server_env=cli)
    try:
        report = tmp_path / "health.json"
        _plant_pth(pad.venv_python(), report)

        assert pad._verify_venv_python()
        names = set(json.loads(report.read_text()))
    finally:
        await pad.close()

    if cli:
        assert set(_PLANTED_SECRETS) <= names
    else:
        _assert_allowlisted(names)


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_a_package_install_gets_the_allowlist_and_only_the_pads_connections(
    tmp_path, planted, monkeypatch, cli
):
    """pip runs the venv's Python and any build backend a package brings."""
    pad = await _started_pad(
        tmp_path, inherit_server_env=cli, scratchpad_ds_env={"DS_PAD__HOST": "pad-host"}
    )
    seen: dict[str, str] = {}
    real_exec = asyncio.create_subprocess_exec

    async def recording_exec(*argv, **kwargs):
        seen.update(kwargs["env"])
        return await real_exec(sys.executable, "-c", "pass", stdout=kwargs.get("stdout"),
                               stderr=kwargs.get("stderr"))

    try:
        monkeypatch.setattr(asyncio, "create_subprocess_exec", recording_exec)
        await pad.install_packages(["planted-probe-package"])
        monkeypatch.undo()
    finally:
        await pad.close()

    if cli:
        assert set(_PLANTED_SECRETS) <= seen.keys()
    else:
        _assert_allowlisted(set(seen))
        assert seen["DS_PAD__HOST"] == "pad-host"
        assert seen["PYTHONUTF8"] == "1"


# ── app backends ─────────────────────────────────────────────────────────────


def test_a_backend_env_is_the_allowlist_unless_the_host_keeps_the_servers(planted):
    env = build_backend_env({"PROJECT_SETTING": "from-dotenv"}, {"DS_DECLARED__HOST": "db"})

    _assert_allowlisted(set(env))
    assert env["PROJECT_SETTING"] == "from-dotenv"
    assert env["DS_DECLARED__HOST"] == "db"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"

    cli = build_backend_env(None, {}, inherit_server_env=True)
    assert set(_PLANTED_SECRETS) - {"DS_INHERITED__PASSWORD"} <= cli.keys()


class _Pool:
    def __init__(self, pad: object) -> None:
        self.pad = pad

    async def venv_python(self, slug):
        return sys.executable

    async def get_or_create(self, slug):
        return self.pad


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_a_launched_backend_gets_the_env_its_pad_says(tmp_path, planted, cli):
    report = tmp_path / "backend-env.json"
    (tmp_path / "backend.py").write_text(
        "import json, os\n"
        f"open({str(report)!r}, 'w').write(json.dumps(sorted(os.environ)))\n"
        "raise SystemExit(1)\n"
    )

    result = await launch_artifact_backend(
        slug="app",
        artifact_folder=tmp_path,
        scratchpad_pool=_Pool(SimpleNamespace(inherit_server_env=cli)),
        tracked_backends={},
        ds_env={},
    )

    assert isinstance(result, str) and "exited early" in result
    names = set(json.loads(report.read_text()))
    if cli:
        assert set(_PLANTED_SECRETS) - {"DS_INHERITED__PASSWORD"} <= names
    else:
        _assert_allowlisted(names)


def test_only_a_pad_that_says_true_keeps_the_servers_environment():
    assert inherits_server_env(SimpleNamespace(inherit_server_env=True))
    for pad in (object(), SimpleNamespace(inherit_server_env=False), SimpleNamespace(inherit_server_env="yes")):
        assert not inherits_server_env(pad)


# ── the artifact verifier ───────────────────────────────────────────────────


@pytest.mark.parametrize("cli", [False, True], ids=["cowork", "cli"])
async def test_the_verifiers_compile_check_gets_the_allowlist(tmp_path, planted, cli):
    """`-I` drops PYTHON* variables, not the rest, and the venv's Python
    still reads its .pth files."""
    pad = await _started_pad(tmp_path, inherit_server_env=cli)
    try:
        report = tmp_path / "compile.json"
        _plant_pth(pad.venv_python(), report)
        artifact = tmp_path / "artifact"
        artifact.mkdir()
        (artifact / "backend.py").write_text("x = 1\n")

        assert await _check_backend_syntax(pad.venv_python(), artifact, inherit_server_env=cli) is None
        names = set(json.loads(report.read_text()))
    finally:
        await pad.close()

    if cli:
        assert set(_PLANTED_SECRETS) <= names
    else:
        _assert_allowlisted(names)


# ── installs from a private index ───────────────────────────────────────────

def test_uv_index_settings_reach_agent_code_without_credentials():
    from anton.core.backends.sandbox import agent_env

    env = agent_env({
        "UV_DEFAULT_INDEX": "https://idx.internal/simple",
        "UV_INDEX": "corp=https://u:p@corp.internal/simple",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
    }, host_basics=True)
    assert env == {
        "UV_DEFAULT_INDEX": "https://idx.internal/simple",
        "UV_INDEX": "corp=https://corp.internal/simple",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
    }

