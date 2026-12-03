"""Other members' artifacts: read, never changed."""
from __future__ import annotations

from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.tools.tool_handlers import (
    FOREIGN_ARTIFACT_REASON,
    foreign_artifact_refusal,
    foreign_artifacts_of,
    resolve_artifact_store,
)
from tests.test_artifact_turn_tracking import FakeSession, _create


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"


@pytest.fixture
def session(root: Path) -> FakeSession:
    return FakeSession(root)


def _with_a_page(root: Path, name: str) -> str:
    slug = ArtifactStore(root).create(name=name, description="d", type="html-app").slug
    (root / slug / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    return slug


def test_reading_another_members_artifact_does_not_rewrite_its_metadata(root):
    slug = _with_a_page(root, "Theirs")
    metadata, readme = root / slug / "metadata.json", root / slug / "README.md"
    before = (metadata.read_bytes(), readme.read_bytes())
    store = ArtifactStore(root, read_only_slugs={slug})

    assert [f.path for f in store.open(slug).files] == ["index.html"]
    assert [f.path for f in store.list()[0].files] == ["index.html"]
    assert [f.path for f in store.find([slug])[0][0].files] == ["index.html"]
    assert (metadata.read_bytes(), readme.read_bytes()) == before


def test_reading_your_own_artifact_still_records_its_files(root):
    slug = _with_a_page(root, "Mine")
    metadata = root / slug / "metadata.json"
    before = metadata.read_bytes()

    assert [f.path for f in ArtifactStore(root).open(slug).files] == ["index.html"]
    assert metadata.read_bytes() != before
    assert "index.html" in metadata.read_text(encoding="utf-8")


def test_a_session_without_a_list_has_no_foreign_artifacts(session):
    assert foreign_artifacts_of(session) == frozenset()
    session._foreign_artifacts = ["not", "a", "frozenset"]
    assert foreign_artifacts_of(session) == frozenset()


def test_the_sessions_store_leaves_foreign_metadata_alone(session, root):
    slug = _with_a_page(root, "Theirs")
    session._foreign_artifacts = frozenset({slug})
    before = (root / slug / "metadata.json").read_bytes()

    assert resolve_artifact_store(session).open(slug) is not None
    assert (root / slug / "metadata.json").read_bytes() == before


def test_the_refusal_names_the_artifact():
    assert foreign_artifact_refusal("Sales report") == "You can't change 'Sales report' here; you can read it."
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


def test_the_session_config_names_no_foreign_artifacts_by_default():
    from dataclasses import fields

    from anton.core.session import ChatSessionConfig

    field = next(f for f in fields(ChatSessionConfig) if f.name == "foreign_artifacts")
    assert field.default == frozenset()


async def _last(stream):
    last = None
    async for item in stream:
        last = item
    return last


def _message(outcome) -> str:
    """An outcome's text: `update_artifact` answers with JSON that carries it as `message`."""
    import json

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


async def test_update_artifact_refuses_another_members_artifact(session, root):
    from anton.core.tools.tool_handlers import handle_update_artifact_metadata

    slug = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({slug})
    before = (root / slug / "metadata.json").read_bytes()

    outcome = await handle_update_artifact_metadata(session, {"slug": slug, "primary": "other.html"})

    assert _refused(outcome, "Theirs")
    assert (root / slug / "metadata.json").read_bytes() == before


@pytest.mark.parametrize("spelling", ["{slug}/", "./{slug}", "{slug}/."])
async def test_update_artifact_refuses_any_spelling_of_the_slug(session, root, spelling):
    """The store resolves these spellings to the same folder, so the check must too."""
    from anton.core.tools.tool_handlers import handle_update_artifact_metadata

    slug = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({slug})
    before = (root / slug / "metadata.json").read_bytes()

    outcome = await handle_update_artifact_metadata(
        session, {"slug": spelling.format(slug=slug), "primary": "other.html"},
    )

    assert _refused(outcome, "Theirs")
    assert (root / slug / "metadata.json").read_bytes() == before


async def test_update_artifact_still_changes_your_own(session):
    from anton.core.tools.tool_handlers import handle_update_artifact_metadata

    slug = await _create(session, "Mine")
    session._foreign_artifacts = frozenset({"someone-elses-1"})

    outcome = await handle_update_artifact_metadata(session, {"slug": slug, "primary": "other.html"})

    assert outcome.ok is True


async def test_edit_artifact_refuses_another_members_artifact(session, root):
    from anton.core.tools.edit_artifact import handle_edit_artifact

    slug = await _create(session, "Theirs")
    (root / slug / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    session._foreign_artifacts = frozenset({slug})

    outcome = await _last(handle_edit_artifact(session, {"slug": "Theirs", "task": "change the title"}))

    assert _refused(outcome, "Theirs")
    assert (root / slug / "index.html").read_text(encoding="utf-8") == "<p>hi</p>"


async def test_generate_artifact_refuses_another_members_artifact(session, root):
    from anton.core.tools.tool_handlers import handle_generate_artifact

    slug = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({slug})
    before = (root / slug / "metadata.json").read_bytes()

    outcome = await _last(handle_generate_artifact(session, {
        "slug": slug, "user_request": "rebuild it", "user_language": "English",
        "agent_understanding": "rebuild the page",
    }))

    assert _refused(outcome, "Theirs")
    assert (root / slug / "metadata.json").read_bytes() == before


async def test_generate_artifact_refuses_any_spelling_of_the_slug(session, root):
    from anton.core.tools.tool_handlers import handle_generate_artifact

    slug = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({slug})

    outcome = await _last(handle_generate_artifact(session, {
        "slug": f"{slug}/", "user_request": "rebuild it", "user_language": "English",
        "agent_understanding": "rebuild the page",
    }))

    assert _refused(outcome, "Theirs")


async def test_generate_image_refuses_to_write_into_another_members_artifact(session, root):
    from anton.core.tools.tool_handlers import handle_generate_image

    slug = await _create(session, "Theirs")
    session._workspace.base = root.parent
    session._foreign_artifacts = frozenset({slug})
    before = (root / slug / "metadata.json").read_bytes()

    outcome = await _last(handle_generate_image(
        session, {"prompt": "a cat", "filename": f".anton/artifacts/{slug}/cat.png"},
    ))

    assert _refused(outcome, "Theirs")
    assert sorted(p.name for p in (root / slug).iterdir()) == ["README.md", "metadata.json"]
    assert (root / slug / "metadata.json").read_bytes() == before
