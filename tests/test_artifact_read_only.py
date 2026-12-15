"""Artifact folders this turn may not write: read, marked, never changed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.listing import READ_ONLY_LEGEND, READ_ONLY_MARK
from anton.core.artifacts.staging_contract import STAGING_RELPATH
from anton.core.tools.tool_handlers import (
    FOREIGN_ARTIFACT_REASON,
    foreign_artifact_refusal,
    handle_create_artifact,
    handle_list_artifacts,
    resolve_artifact_store,
)
from tests._read_only_helpers import deny_writes, last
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
    staging = tmp_path / "ws" / STAGING_RELPATH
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


def _message(outcome) -> str:
    """An outcome's text: `update_artifact` answers with JSON that carries it as `message`."""
    try:
        return json.loads(outcome.content)["message"]
    except (TypeError, ValueError, KeyError):
        return outcome.content


def _refused(outcome, name: str) -> bool:
    return (
        outcome.ok is False
        and outcome.reason == FOREIGN_ARTIFACT_REASON
        and _message(outcome) == foreign_artifact_refusal(name)
    )


def test_the_refusal_names_the_artifact():
    assert foreign_artifact_refusal("Sales report") == (
        "You can't change 'Sales report' in this turn, so nothing in it changed. You can still read it."
    )
    assert FOREIGN_ARTIFACT_REASON == "artifact_read_only"


def test_the_refusal_is_logged_with_its_tool(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        foreign_artifact_refusal("Sales report", tool="edit_artifact")

    record = next(r for r in caplog.records if getattr(r, "event", "") == "artifact_read_only_refused")
    assert record.levelno == logging.WARNING
    assert record.tool == "edit_artifact"
    assert "Sales report" not in record.getMessage()


def test_the_refusal_reason_is_classified_like_a_refused_write():
    from anton.core.root_cause import classify

    assert classify(FOREIGN_ARTIFACT_REASON) == classify("write_refused_read_only")


async def test_update_artifact_refuses_a_read_only_artifact(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import handle_update_artifact_metadata

    slug = await _create(session, "Theirs")
    before = (root / slug / "metadata.json").read_bytes()
    deny_writes(monkeypatch, root / slug)

    outcome = await handle_update_artifact_metadata(session, {"slug": slug, "primary": "other.html"})

    assert _refused(outcome, "Theirs")
    assert (root / slug / "metadata.json").read_bytes() == before


@pytest.mark.parametrize("spelling", ["{slug}/", "./{slug}", "{slug}/."])
async def test_update_artifact_refuses_any_spelling_of_the_slug(session, root, monkeypatch, spelling):
    """The store resolves these spellings to the same folder, so the check must too."""
    from anton.core.tools.tool_handlers import handle_update_artifact_metadata

    slug = await _create(session, "Theirs")
    deny_writes(monkeypatch, root / slug)

    outcome = await handle_update_artifact_metadata(
        session, {"slug": spelling.format(slug=slug), "primary": "other.html"},
    )

    assert _refused(outcome, "Theirs")


async def test_update_artifact_still_changes_your_own_inside_a_read_only_root(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import handle_update_artifact_metadata

    slug = await _create(session, "Mine")
    deny_writes(monkeypatch, root, allow=(root / slug,))

    outcome = await handle_update_artifact_metadata(session, {"slug": slug, "primary": "other.html"})

    assert outcome.ok is True


async def test_edit_artifact_refuses_a_read_only_artifact(session, root, monkeypatch):
    from anton.core.tools.edit_artifact import handle_edit_artifact

    slug = await _create(session, "Theirs")
    (root / slug / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    deny_writes(monkeypatch, root / slug)

    outcome = await last(handle_edit_artifact(session, {"slug": "Theirs", "task": "change the title"}))

    assert _refused(outcome, "Theirs")
    assert (root / slug / "index.html").read_text(encoding="utf-8") == "<p>hi</p>"


@pytest.mark.parametrize("spelling", ["{slug}", "{slug}/"])
async def test_generate_artifact_refuses_a_read_only_artifact(session, root, monkeypatch, spelling):
    from anton.core.tools.tool_handlers import handle_generate_artifact

    slug = await _create(session, "Theirs")
    before = (root / slug / "metadata.json").read_bytes()
    deny_writes(monkeypatch, root / slug)

    outcome = await last(handle_generate_artifact(session, {
        "slug": spelling.format(slug=slug), "user_request": "rebuild it", "user_language": "English",
        "agent_understanding": "rebuild the page",
    }))

    assert _refused(outcome, "Theirs")
    assert (root / slug / "metadata.json").read_bytes() == before


async def test_generate_image_refuses_to_write_into_a_read_only_artifact(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import handle_generate_image

    slug = await _create(session, "Theirs")
    session._workspace.base = root.parent
    deny_writes(monkeypatch, root / slug)

    outcome = await last(handle_generate_image(
        session, {"prompt": "a cat", "filename": f".anton/artifacts/{slug}/cat.png"},
    ))

    assert _refused(outcome, "Theirs")
    assert sorted(p.name for p in (root / slug).iterdir()) == ["README.md", "metadata.json"]


async def test_generate_image_refuses_a_link_to_a_read_only_artifact(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import handle_generate_image

    slug = await _create(session, "Theirs")
    (root / "alias").symlink_to(root / slug)
    session._workspace.base = root.parent
    deny_writes(monkeypatch, root / slug)

    outcome = await last(handle_generate_image(
        session, {"prompt": "a cat", "filename": ".anton/artifacts/alias/cat.png"},
    ))

    assert outcome.ok is False
    if outcome.reason != "invalid_path":
        assert _refused(outcome, "Theirs")
    assert sorted(p.name for p in (root / slug).iterdir()) == ["README.md", "metadata.json"]


async def test_a_cell_never_attributes_a_read_only_artifact(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import snapshot_existing_artifacts, track_edits_since

    theirs = await _create(session, "Theirs")
    session._artifacts_touched.clear()
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / theirs / "index.html").write_text("<p>its owner's edit</p>", encoding="utf-8")
    after = snapshot_existing_artifacts(store)
    metadata = (root / theirs / "metadata.json").read_bytes()
    deny_writes(monkeypatch, root / theirs)

    track_edits_since(session, store, before, after=after)

    assert theirs not in session._artifacts_touched
    assert (root / theirs / "metadata.json").read_bytes() == metadata


async def test_a_cell_still_attributes_your_own_artifact(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import snapshot_existing_artifacts, track_edits_since

    mine = await _create(session, "Mine")
    session._artifacts_touched.clear()
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / mine / "index.html").write_text("<p>v2</p>", encoding="utf-8")
    after = snapshot_existing_artifacts(store)
    deny_writes(monkeypatch, root, allow=(root / mine,))

    track_edits_since(session, store, before, after=after)

    assert mine in session._artifacts_touched


async def test_a_page_of_a_read_only_artifact_is_not_checked_after_a_cell(session, root, monkeypatch):
    from anton.core.tools.tool_handlers import check_cell_artifacts, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    (root / theirs / "index.html").write_text("<html><body><p>ok</p></body></html>", encoding="utf-8")
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / theirs / "index.html").write_text("<html><body><div>broken", encoding="utf-8")
    deny_writes(monkeypatch, root / theirs)

    lint = await check_cell_artifacts(session, store=store, before=before)

    assert lint.page_checks == {}
    assert lint.messages == []


async def test_launch_backend_refuses_a_read_only_artifact_before_starting_it(session, root, monkeypatch):
    import anton.core.artifacts.backend_launcher as launcher
    from anton.core.tools.tool_handlers import handle_launch_backend

    theirs = await _create(session, "Theirs")
    deny_writes(monkeypatch, root / theirs)
    session._scratchpads = object()
    started = []

    async def fake_launch(**kwargs):
        started.append(kwargs)
        raise AssertionError("backend must not start")

    monkeypatch.setattr(launcher, "launch_artifact_backend", fake_launch)

    outcome = await handle_launch_backend(session, {"slug": theirs})

    assert outcome.ok is False
    assert outcome.reason == FOREIGN_ARTIFACT_REASON
    assert started == []
    assert not getattr(session, "_tracked_backends", None)


async def test_launch_backend_still_launches_a_read_only_artifact_in_a_slot(session, root, monkeypatch, tmp_path_factory):
    import anton.core.artifacts.live_app_slots as las
    from anton.core.backends.sandbox import CellSandbox
    from anton.core.tools.tool_handlers import handle_launch_backend
    from types import SimpleNamespace

    theirs = await _create(session, "Theirs")
    deny_writes(monkeypatch, root / theirs)
    home, tmp = tmp_path_factory.mktemp("home"), tmp_path_factory.mktemp("tmp")
    policy = CellSandbox(project_dir=root.parent, home_dir=home, tmp_dir=tmp, user_name="bob")
    session._scratchpads = SimpleNamespace(cell_sandbox=policy)
    monkeypatch.setenv(las.SLOTS_ENV_VAR, "http://live-app-1:8001")
    launched = []

    async def fake_slot_launch(session_arg, **kwargs):
        launched.append(kwargs["slug"])
        return las.LiveAppLaunchResult(
            slot=1, address="http://app1.view.localhost:8080/", slug=kwargs["slug"],
            probe=(las.ProbeResult(path="/", status=200),),
        )

    monkeypatch.setattr(las, "launch_live_app", fake_slot_launch)

    outcome = await handle_launch_backend(session, {"slug": theirs})

    assert outcome.ok is True
    assert launched == [theirs]
