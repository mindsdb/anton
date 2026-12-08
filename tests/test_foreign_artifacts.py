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


def test_the_refusal_names_the_artifact_and_says_nothing_changed():
    assert foreign_artifact_refusal("Sales report") == (
        "Nothing was changed: 'Sales report' belongs to another member and is read-only for you. You can read it."
    )
    assert "\n" not in foreign_artifact_refusal("a\nfake line")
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
    # ok=True: a refusal must not feed the failure streak that asks for a workaround.
    return (
        outcome.ok is True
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


async def test_list_artifacts_marks_another_members_artifact(session):
    from anton.core.artifacts.listing import READ_ONLY_LEGEND
    from anton.core.tools.tool_handlers import handle_list_artifacts

    theirs = await _create(session, "Theirs")
    mine = await _create(session, "Mine")
    session._foreign_artifacts = frozenset({theirs})

    lines = (await handle_list_artifacts(session, {})).content.splitlines()

    assert lines[lines.index(f"## {theirs}") + 1] == "access: read-only for you"
    assert lines[lines.index(f"## {mine}") + 1] != "access: read-only for you"
    assert READ_ONLY_LEGEND in lines


async def test_a_listing_without_foreign_artifacts_has_no_mark_and_no_legend(session):
    from anton.core.artifacts.listing import READ_ONLY_LEGEND
    from anton.core.tools.tool_handlers import handle_list_artifacts

    await _create(session, "Mine")

    content = (await handle_list_artifacts(session, {})).content

    assert "access: read-only for you" not in content
    assert READ_ONLY_LEGEND not in content


async def test_a_cell_that_changes_another_members_artifact_is_told_so(session, root):
    from anton.core.tools.tool_handlers import foreign_edit_lines, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    mine = await _create(session, "Mine")
    session._foreign_artifacts = frozenset({theirs})
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / theirs / "index.html").write_text("<p>changed</p>", encoding="utf-8")
    (root / mine / "index.html").write_text("<p>changed</p>", encoding="utf-8")
    after = snapshot_existing_artifacts(store)

    lines = foreign_edit_lines(session, before, after)

    assert len(lines) == 1
    assert lines[0].startswith(f"`{theirs}` — index.html changed while this cell ran.")
    assert "read-only for you" in lines[0]


async def test_the_line_names_at_most_five_changed_files(session, root):
    from anton.core.tools.tool_handlers import foreign_edit_lines, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({theirs})
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    for number in range(7):
        (root / theirs / f"file-{number}.txt").write_text("new", encoding="utf-8")
    after = snapshot_existing_artifacts(store)

    (line,) = foreign_edit_lines(session, before, after)

    assert "file-0.txt, file-1.txt, file-2.txt, file-3.txt, file-4.txt and 2 more changed" in line


async def test_a_snapshot_that_lost_the_folder_reports_no_change(session):
    """A snapshot the mount could not read holds no folders; that is not an edit."""
    from anton.core.tools.tool_handlers import foreign_edit_lines, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({theirs})
    before = snapshot_existing_artifacts(resolve_artifact_store(session))

    assert foreign_edit_lines(session, before, {}) == []


async def test_an_untouched_foreign_artifact_gets_no_line(session):
    from anton.core.tools.tool_handlers import foreign_edit_lines, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({theirs})
    store = resolve_artifact_store(session)
    snapshot = snapshot_existing_artifacts(store)

    assert foreign_edit_lines(session, snapshot, snapshot) == []


async def test_the_line_reaches_the_cells_lint_block(session, root):
    from anton.core.tools.tool_handlers import (
        cell_content_with_lint,
        check_cell_artifacts,
        snapshot_existing_artifacts,
    )

    theirs = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({theirs})
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / theirs / "notes.txt").write_text("changed", encoding="utf-8")

    lint = await check_cell_artifacts(session, store=store, before=before)
    text = cell_content_with_lint("[output]\nok", lint, cell_ok=True)

    assert isinstance(text, str)
    assert f"[artifact lint]\n`{theirs}` — " in text


async def test_a_page_of_another_members_artifact_is_not_checked_after_a_cell(session, root):
    from anton.core.tools.tool_handlers import check_cell_artifacts, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    (root / theirs / "index.html").write_text("<html><body><p>ok</p></body></html>", encoding="utf-8")
    session._foreign_artifacts = frozenset({theirs})
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / theirs / "index.html").write_text("<html><body><div>broken", encoding="utf-8")

    lint = await check_cell_artifacts(session, store=store, before=before)

    assert len(lint.messages) == 1
    assert lint.messages[0].startswith(f"`{theirs}` — ")
    assert lint.page_checks == {}


def test_the_prompt_rule_is_added_only_when_there_are_foreign_artifacts():
    from anton.cloud_turn.session import foreign_artifacts_rule

    assert foreign_artifacts_rule(frozenset()) == ""
    rule = foreign_artifacts_rule(frozenset({"theirs-2"}))
    assert rule.startswith("\n\n")
    assert "access: read-only for you" in rule
    assert "theirs-2" not in rule


def _cloud_session(tmp_path, monkeypatch, *, host_tools=None, **fields):
    """A real cloud ChatSession for a request with ``fields``, built the way
    tests/test_cloud_turn_custom_api_prompt.py builds one."""
    from unittest.mock import MagicMock

    import anton.core.llm.client as llm_client_mod
    from anton.cloud_turn import session as cloud_session
    from tests.test_cloud_turn_custom_api_prompt import _request
    from tests.test_cloud_turn_session import _mock_llm

    monkeypatch.setenv(cloud_session._WORKSPACE_PATH_ENV, str(tmp_path))
    monkeypatch.delenv(cloud_session._SKILLS_ROOT_ENV, raising=False)
    for name in ("ANTON_OPENAI_API_KEY", "ANTON_OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings", classmethod(lambda cls, settings: _mock_llm()),
    )
    built = cloud_session.build_cloud_chat_session(_request(**fields), host_tools=host_tools)
    built._scratchpads = MagicMock(available_packages=[])
    return built


async def test_the_cloud_session_gets_the_requests_foreign_artifacts_and_the_rule(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _FOREIGN_ARTIFACTS_RULE

    built = _cloud_session(tmp_path, monkeypatch, foreign_artifacts=["theirs-2"])

    assert built._foreign_artifacts == frozenset({"theirs-2"})
    assert _FOREIGN_ARTIFACTS_RULE in await built._build_system_prompt()


async def test_a_cloud_session_without_foreign_artifacts_has_no_rule(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _FOREIGN_ARTIFACTS_RULE

    built = _cloud_session(tmp_path, monkeypatch)

    assert built._foreign_artifacts == frozenset()
    assert _FOREIGN_ARTIFACTS_RULE not in await built._build_system_prompt()


async def test_file_names_in_the_line_after_a_cell_are_escaped(session, root):
    from anton.core.tools.tool_handlers import foreign_edit_lines, snapshot_existing_artifacts

    theirs = await _create(session, "Theirs")
    session._foreign_artifacts = frozenset({theirs})
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / theirs / "a\nfake line.txt").write_text("new", encoding="utf-8")
    after = snapshot_existing_artifacts(store)

    lines = foreign_edit_lines(session, before, after)

    assert len(lines) == 1
    assert "\n" not in lines[0]
    assert "a\\nfake line.txt" in lines[0]


async def test_generate_image_refuses_a_symlink_to_another_members_artifact(session, root):
    from anton.core.tools.tool_handlers import handle_generate_image

    slug = await _create(session, "Theirs")
    (root / "alias").symlink_to(root / slug)
    session._workspace.base = root.parent
    session._foreign_artifacts = frozenset({slug})

    outcome = await _last(handle_generate_image(
        session, {"prompt": "a cat", "filename": ".anton/artifacts/alias/cat.png"},
    ))

    if outcome.reason == "invalid_path":
        assert outcome.ok is False
    else:
        assert _refused(outcome, "Theirs")
    assert sorted(p.name for p in (root / slug).iterdir()) == ["README.md", "metadata.json"]


# Each guard compares the artifact's slug with the foreign set, not "is the set empty".

async def test_edit_artifact_still_runs_on_your_own_while_another_is_foreign(session):
    from anton.core.tools.edit_artifact import handle_edit_artifact

    mine = await _create(session, "Mine")
    session._foreign_artifacts = frozenset({"someone-elses-1"})

    # Past the guard the tool needs a model, which this session lacks: the
    # error proves it was not refused.
    with pytest.raises(AttributeError, match="_llm"):
        await _last(handle_edit_artifact(session, {"slug": mine, "task": "change the title"}))


async def test_generate_artifact_still_runs_on_your_own_while_another_is_foreign(session):
    from anton.core.tools.tool_handlers import handle_generate_artifact

    mine = await _create(session, "Mine")
    session._foreign_artifacts = frozenset({"someone-elses-1"})

    outcome = await _last(handle_generate_artifact(session, {
        "slug": mine, "user_request": "rebuild it", "user_language": "English",
        "agent_understanding": "rebuild the page",
    }))

    assert getattr(outcome, "reason", "") != FOREIGN_ARTIFACT_REASON


async def test_generate_image_still_writes_into_your_own_while_another_is_foreign(session, root):
    from anton.core.tools.tool_handlers import handle_generate_image

    mine = await _create(session, "Mine")
    session._workspace.base = root.parent
    session._foreign_artifacts = frozenset({"someone-elses-1"})

    with pytest.raises(AttributeError, match="_llm"):
        await _last(handle_generate_image(
            session, {"prompt": "a cat", "filename": f".anton/artifacts/{mine}/cat.png"},
        ))


async def test_edit_artifact_refuses_a_nested_folder_inside_another_members_artifact(session, root):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.edit_artifact import handle_edit_artifact

    theirs = await _create(session, "Theirs")
    (root / theirs / "sub").mkdir()
    (root / theirs / "sub" / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    (root / theirs / "sub" / "metadata.json").write_text(
        (root / theirs / "metadata.json").read_text(encoding="utf-8"), encoding="utf-8",
    )
    session._foreign_artifacts = frozenset({theirs})

    outcome = await _last(handle_edit_artifact(session, {"slug": f"{theirs}/sub", "task": "change the title"}))

    assert outcome.reason in (FOREIGN_ARTIFACT_REASON, "artifact_not_found")
    assert (root / theirs / "sub" / "index.html").read_text(encoding="utf-8") == "<p>hi</p>"
