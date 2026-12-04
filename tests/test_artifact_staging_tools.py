"""Artifact tools and cells with a staging area."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from anton.core.artifacts.staging import StagingArea
from anton.core.artifacts.staging_contract import STAGING_ENV
from anton.core.tools.tool_handlers import resolve_artifact_store
from tests.test_artifact_turn_tracking import FakeSession


@pytest.fixture
def root(tmp_path: Path) -> Path:
    shared = tmp_path / "shared"
    shared.mkdir()
    return shared


@pytest.fixture
def staging(tmp_path: Path) -> StagingArea:
    return StagingArea(tmp_path / "ws" / ".anton" / "artifact-staging")


@pytest.fixture
def session(root: Path, staging: StagingArea) -> FakeSession:
    built = FakeSession(root)
    built._artifact_staging = staging
    built._artifact_committer = None
    return built


def test_the_sessions_store_uses_its_staging_area(session, staging):
    store = resolve_artifact_store(session)
    assert store.staging is staging


def test_a_session_without_staging_gets_the_store_as_before(root):
    assert resolve_artifact_store(FakeSession(root)).staging is None


def _cloud_session(tmp_path, monkeypatch, **fields):
    from tests.test_foreign_artifacts import _cloud_session as build

    return build(tmp_path, monkeypatch, **fields)


def _no_staging_env(monkeypatch):
    """`delenv` of an unset variable records nothing, so the builder's own
    `os.environ[...] =` would outlive the test; set it first so monkeypatch restores it."""
    monkeypatch.setenv(STAGING_ENV, "unset")
    monkeypatch.delenv(STAGING_ENV)


async def test_a_cloud_turn_with_staging_stages_in_its_workspace(tmp_path, monkeypatch):
    _no_staging_env(monkeypatch)
    built = _cloud_session(tmp_path, monkeypatch, artifact_staging=True)

    assert built._artifact_staging.root == tmp_path.resolve() / ".anton" / "artifact-staging"
    assert os.environ[STAGING_ENV] == str(built._artifact_staging.root)


async def test_a_cloud_turn_without_staging_has_none(tmp_path, monkeypatch):
    _no_staging_env(monkeypatch)
    built = _cloud_session(tmp_path, monkeypatch)

    assert built._artifact_staging is None
    assert STAGING_ENV not in os.environ


async def test_the_entrypoint_acknowledges_staging_once():
    from anton.cloud_turn import __main__ as entry

    lines: list[dict] = []
    entry.acknowledge_staging(lines.append, staging=True)
    entry.acknowledge_staging(lines.append, staging=False)

    assert lines == [{"kind": "progress", "phase": "artifact_staging", "message": ""}]
