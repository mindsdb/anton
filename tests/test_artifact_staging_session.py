"""A cloud turn whose shared artifacts root is read-only creates new artifacts in its staging folder."""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pytest

from anton.cloud_turn.session import _ARTIFACTS_ROOT_ENV
from anton.core.tools.tool_handlers import artifact_staging_root_of, handle_create_artifact, resolve_artifact_store
from tests._read_only_helpers import deny_writes
from tests.test_artifact_turn_tracking import FakeSession
from tests.test_cloud_turn_session import _build, _real_session_with_workspace


@pytest.fixture
def shared(tmp_path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "ws" / ".anton" / "artifact-staging"


@pytest.fixture
def session(shared, staging) -> FakeSession:
    built = FakeSession(shared)
    built._workspace.base = staging.parent.parent
    built._artifact_staging_root = staging
    return built


def test_the_sessions_store_has_the_staging_root(session, staging):
    assert resolve_artifact_store(session).staging_root == staging


def test_a_session_without_a_staging_root_has_none(shared):
    plain = FakeSession(shared)
    assert artifact_staging_root_of(plain) is None
    assert resolve_artifact_store(plain).staging_root is None
    plain._artifact_staging_root = "not/a/path"
    assert artifact_staging_root_of(plain) is None


async def test_create_artifact_creates_in_staging_and_names_that_folder(session, shared, staging, monkeypatch):
    deny_writes(monkeypatch, shared)

    outcome = await handle_create_artifact(session, {"name": "New page", "description": "d", "type": "html-app"})

    assert outcome.ok is True
    payload = json.loads(outcome.content)
    slug = payload["details"]["slug"]
    assert payload["details"]["path"] == str(staging / slug)
    assert f"Write output files under: {staging / slug}" in payload["message"]
    assert (staging / slug / "metadata.json").is_file()
    assert list(shared.iterdir()) == []
    assert slug in session._artifacts_touched


async def test_create_artifact_without_staging_creates_in_the_root_as_before(shared):
    plain = FakeSession(shared)

    outcome = await handle_create_artifact(plain, {"name": "New page", "description": "d", "type": "html-app"})

    slug = json.loads(outcome.content)["details"]["slug"]
    assert (shared / slug / "metadata.json").is_file()


def test_the_config_has_no_staging_root_by_default():
    from anton.core.session import ChatSessionConfig

    field = next(f for f in fields(ChatSessionConfig) if f.name == "artifact_staging_root")
    assert field.default is None


def test_the_session_keeps_the_configs_staging_root(tmp_path):
    staging = tmp_path / ".anton" / "artifact-staging"

    session = _real_session_with_workspace(tmp_path, artifact_staging_root=staging)

    assert session._artifact_staging_root == staging


def test_a_cloud_turn_with_a_read_only_root_gets_a_staging_root(tmp_path, monkeypatch):
    root = tmp_path / "project-artifacts"
    root.mkdir()
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))
    deny_writes(monkeypatch, root)

    _, cfg = _build(tmp_path, monkeypatch)

    assert cfg.artifact_staging_root == tmp_path.resolve() / ".anton" / "artifact-staging"


def test_a_cloud_turn_with_a_writable_root_gets_none(tmp_path, monkeypatch):
    root = tmp_path / "project-artifacts"
    root.mkdir()
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))

    _, cfg = _build(tmp_path, monkeypatch)

    assert cfg.artifact_staging_root is None


def test_a_turn_without_the_project_artifacts_mount_gets_none(tmp_path, monkeypatch):
    monkeypatch.delenv(_ARTIFACTS_ROOT_ENV, raising=False)

    _, cfg = _build(tmp_path, monkeypatch)

    assert cfg.artifact_staging_root is None


def _artifact(root: Path, name: str) -> str:
    from anton.core.artifacts import ArtifactStore

    return ArtifactStore(root).create(name=name, description="d", type="html-app").slug


def test_the_rule_is_text_only_when_a_read_only_artifact_is_present():
    from anton.cloud_turn.session import _FOREIGN_ARTIFACTS_RULE, foreign_artifacts_rule

    assert foreign_artifacts_rule(False) == ""
    assert foreign_artifacts_rule(True) == f"\n\n{_FOREIGN_ARTIFACTS_RULE}"
    assert "access: read-only for you" in _FOREIGN_ARTIFACTS_RULE


def test_a_staging_turn_with_another_members_artifact_gets_the_rule(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _FOREIGN_ARTIFACTS_RULE

    root = tmp_path / "project-artifacts"
    theirs = _artifact(root, "Theirs")
    mine = _artifact(root, "Mine")
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))
    deny_writes(monkeypatch, root, allow=(root / mine,))

    _, cfg = _build(tmp_path, monkeypatch)

    assert _FOREIGN_ARTIFACTS_RULE in cfg.system_prompt_context.suffix
    assert theirs not in cfg.system_prompt_context.suffix


def test_a_staging_turn_with_only_its_own_artifacts_has_no_rule(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _FOREIGN_ARTIFACTS_RULE

    root = tmp_path / "project-artifacts"
    mine = _artifact(root, "Mine")
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))
    deny_writes(monkeypatch, root, allow=(root / mine,))

    _, cfg = _build(tmp_path, monkeypatch)

    assert _FOREIGN_ARTIFACTS_RULE not in cfg.system_prompt_context.suffix


def test_a_turn_with_a_writable_root_has_no_rule(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _FOREIGN_ARTIFACTS_RULE

    root = tmp_path / "project-artifacts"
    _artifact(root, "Theirs")
    monkeypatch.setenv(_ARTIFACTS_ROOT_ENV, str(root))

    _, cfg = _build(tmp_path, monkeypatch)

    assert _FOREIGN_ARTIFACTS_RULE not in cfg.system_prompt_context.suffix
