"""Artifact folders this turn may not write: read, marked, never changed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.listing import READ_ONLY_LEGEND, READ_ONLY_MARK
from anton.core.tools.tool_handlers import handle_create_artifact, handle_list_artifacts, resolve_artifact_store
from tests._read_only_helpers import deny_writes
from tests.test_artifact_turn_tracking import FakeSession, _create


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"


@pytest.fixture
def session(root: Path) -> FakeSession:
    return FakeSession(root)


def test_the_mark_is_the_contracts():
    assert READ_ONLY_MARK == "access: read-only for you"


async def test_list_artifacts_marks_a_read_only_artifact(session, root, monkeypatch):
    theirs = await _create(session, "Theirs")
    mine = await _create(session, "Mine")
    deny_writes(monkeypatch, root, allow=(root / mine,))

    lines = (await handle_list_artifacts(session, {})).content.splitlines()

    assert lines[lines.index(f"## {theirs}") + 1] == READ_ONLY_MARK
    assert lines[lines.index(f"## {mine}") + 1] != READ_ONLY_MARK
    assert READ_ONLY_LEGEND in lines


async def test_a_listing_without_read_only_artifacts_has_no_mark_and_no_legend(session):
    await _create(session, "Mine")

    content = (await handle_list_artifacts(session, {})).content

    assert READ_ONLY_MARK not in content
    assert READ_ONLY_LEGEND not in content


async def test_list_artifacts_with_stale_files_in_a_read_only_folder_writes_nothing(session, root, monkeypatch):
    theirs = await _create(session, "Theirs")
    (root / theirs / "index.html").write_text("<p>edited by its owner</p>", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in (root / theirs).iterdir()}
    deny_writes(monkeypatch, root)

    outcome = await handle_list_artifacts(session, {"fields": ["files"]})

    assert outcome.ok is True
    assert "index.html" in outcome.content
    assert {path.name: path.read_bytes() for path in (root / theirs).iterdir()} == before


async def test_list_artifacts_shows_a_new_artifact_under_the_staging_folder(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    staging = tmp_path / "ws" / ".anton" / "artifact-staging"
    old = ArtifactStore(shared).create(name="Old", description="d", type="html-app").slug
    session = FakeSession(shared)
    session._artifact_staging_root = staging
    deny_writes(monkeypatch, shared)
    created = await handle_create_artifact(session, {"name": "New", "description": "d", "type": "html-app"})
    new = json.loads(created.content)["details"]["slug"]

    lines = (await handle_list_artifacts(session, {})).content.splitlines()

    staging_header = f"Artifacts root: {staging.absolute()}"
    shared_header = f"Artifacts root: {shared.absolute()}"
    assert lines.index(staging_header) < lines.index(f"## {new}") < lines.index(shared_header) < lines.index(f"## {old}")
    assert lines[lines.index(f"## {new}") + 1] != READ_ONLY_MARK
    assert lines[lines.index(f"## {old}") + 1] == READ_ONLY_MARK


async def test_the_sessions_store_leaves_read_only_metadata_alone(session, root, monkeypatch):
    theirs = await _create(session, "Theirs")
    (root / theirs / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    before = (root / theirs / "metadata.json").read_bytes()
    deny_writes(monkeypatch, root / theirs)

    assert resolve_artifact_store(session).open(theirs) is not None
    assert (root / theirs / "metadata.json").read_bytes() == before
