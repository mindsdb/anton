"""handle_list_artifacts: default fields, match, explicit fields and errors."""
from __future__ import annotations

from pathlib import Path

import pytest

from anton.core.tools.tool_handlers import handle_list_artifacts
from tests.test_artifact_turn_tracking import FakeSession, _create


@pytest.fixture
def session(tmp_path: Path) -> FakeSession:
    return FakeSession(tmp_path / "artifacts")


async def test_summary_by_default(session):
    await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {})
    assert out.ok is True
    assert "primary: " in out.content
    assert "id: " not in out.content
    assert "files:" not in out.content


async def test_the_root_is_shown_as_create_artifact_returns_it(session):
    await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {})
    assert f"Artifacts root: {session._workspace.artifacts_dir}" in out.content.splitlines()


async def test_match_returns_the_full_record(session):
    slug = await _create(session, "Alpha")
    await _create(session, "Beta")
    out = await handle_list_artifacts(session, {"match": [slug]})
    assert out.content.count("\n## ") == 1
    for label in ("id: ", "files:", "service_files:"):
        assert label in out.content


async def test_match_accepts_a_string_and_reports_non_strings_unmatched(session):
    slug = await _create(session, "Alpha")
    assert f"## {slug}" in (await handle_list_artifacts(session, {"match": slug})).content
    out = await handle_list_artifacts(session, {"match": [slug, 123]})
    assert out.content.splitlines()[-1] == "unmatched: 123"


async def test_a_title_match_that_vanished_leaves_the_other_result(session, monkeypatch):
    from anton.core.artifacts import ArtifactStore

    keeps = await _create(session, "Keeps")
    lost = await _create(session, "Lost")
    open_artifact = ArtifactStore.open
    monkeypatch.setattr(ArtifactStore, "open", lambda store, slug: None if slug == lost else open_artifact(store, slug))
    result = await handle_list_artifacts(session, {"match": [keeps, "Lost"]})
    assert result.ok and f"## {keeps}" in result.content
    assert result.content.splitlines()[-1] == "unmatched: Lost"


async def test_blank_match_keys_are_dropped_and_keys_are_stripped(session):
    slug = await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {"match": [f" {slug} ", "", "  ", "nope"]})
    assert f"## {slug}" in out.content
    assert out.content.splitlines()[-1] == "unmatched: nope"


async def test_match_by_the_title_the_agent_was_given(session):
    """A scheduled run told to update "Cowork daily turns" searched with this exact call, got
    "No artifacts matched", and made a second copy."""
    slug = await _create(session, "Cowork daily turns")
    await _create(session, "Beta")
    out = await handle_list_artifacts(session, {"match": ["cowork-daily-turns", "Cowork daily turns"]})
    assert out.content.count("\n## ") == 1
    assert f"## {slug}" in out.content
    assert "unmatched" not in out.content


@pytest.mark.parametrize("key", ["Cowork daily turns", "COWORK DAILY TURNS", "cowork-daily-turns"])
async def test_match_by_title_ignores_case_and_accepts_the_slug_without_its_id(session, key):
    slug = await _create(session, "Cowork daily turns")
    await _create(session, "Beta")
    out = await handle_list_artifacts(session, {"match": [key]})
    assert out.content.count("\n## ") == 1
    assert f"## {slug}" in out.content
    assert "id: " in out.content


@pytest.mark.parametrize(("title", "query", "other_title"), [
    ("月次報告", "月次報告", "週次報告"),
    ("月次報告📈", "月次報告📈", "月次報告📉"),
    ("Report 月次", "report 月次", "Report 週次"),
    ("Отчёт", "ОТЧЕ\u0308Т", "Отчет"),
])
async def test_unicode_title_returns_only_the_existing_artifact(session, title, query, other_title):
    slug = await _create(session, title)
    await _create(session, other_title)

    out = await handle_list_artifacts(session, {"match": [query]})

    assert [line for line in out.content.splitlines() if line.startswith("## ")] == [f"## {slug}"]


async def test_match_by_slug_or_id_is_still_exact(session):
    from anton.core.artifacts import ArtifactStore

    slug = await _create(session, "Alpha")
    await _create(session, "Alpha copy")
    artifact_id = ArtifactStore(session._workspace.artifacts_dir).open(slug).id
    for key in (slug, artifact_id):
        out = await handle_list_artifacts(session, {"match": [key]})
        assert out.content.count("\n## ") == 1
        assert f"## {slug}" in out.content


async def test_a_title_shared_by_several_artifacts_returns_them_all(session):
    first = await _create(session, "Daily report")
    second = await _create(session, "Daily report")
    await _create(session, "Beta")
    out = await handle_list_artifacts(session, {"match": ["daily report"]})
    assert out.content.count("\n## ") == 2
    assert f"## {first}" in out.content and f"## {second}" in out.content


async def test_a_title_that_names_nothing_is_unmatched(session):
    await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {"match": ["Cowork daily turns"]})
    assert out.content.splitlines()[0] == "No artifacts matched."
    assert out.content.splitlines()[-1] == "unmatched: Cowork daily turns"


async def test_empty_match_lists_everything(session):
    await _create(session, "Alpha")
    await _create(session, "Beta")
    assert (await handle_list_artifacts(session, {"match": []})).content.count("\n## ") == 2


async def test_fields_accepts_a_single_string(session):
    slug = await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {"match": [slug], "fields": "files"})
    assert out.content.splitlines()[-1] == "files: none"
    assert "name: " not in out.content


async def test_fields_accepts_a_comma_separated_string(session):
    slug = await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {"match": [slug], "fields": "name, files"})
    assert out.content.splitlines()[-2:] == ["name: Alpha", "files: none"]


async def test_explicit_fields(session):
    slug = await _create(session, "Alpha")
    out = await handle_list_artifacts(session, {"match": [slug], "fields": ["name"]})
    assert out.content.splitlines()[-1] == "name: Alpha"


@pytest.mark.parametrize(
    "fields,needle",
    [([], "fields is empty"), (["path"], 'unknown field "path"'), ([1], 'unknown field "1"')],
)
async def test_invalid_fields(session, fields, needle):
    out = await handle_list_artifacts(session, {"fields": fields})
    assert (out.ok, out.reason) == (False, "invalid_fields")
    assert needle in out.content
    assert "Valid fields: id, name, type, updatedAt, description, primary, display, state, controls, files, service_files." in out.content


async def test_no_artifacts_yet(session):
    assert (await handle_list_artifacts(session, {})).content == "No artifacts yet."


async def test_no_workspace():
    class _Bare:
        _workspace = None

    out = await handle_list_artifacts(_Bare(), {})
    assert (out.ok, out.reason) == (False, "store_unavailable")


async def test_slug_in_fields_is_accepted_and_adds_nothing(session):
    """The schema once said "`slug` is always included", so models asked for
    it and got "unknown field". Every entry is headed by its slug anyway."""
    slug = await _create(session, "Alpha")

    only_slug = await handle_list_artifacts(session, {"fields": ["slug"]})
    assert only_slug.ok is True
    assert f"## {slug}" in only_slug.content.splitlines()
    assert "name: " not in only_slug.content and "primary: " not in only_slug.content

    with_name = await handle_list_artifacts(session, {"match": [slug], "fields": ["slug", "name"]})
    assert with_name.ok is True
    assert with_name.content == (await handle_list_artifacts(session, {"match": [slug], "fields": ["name"]})).content
    assert "name: Alpha" in with_name.content


def test_the_fields_description_does_not_offer_slug_as_a_field():
    from anton.core.tools.tool_defs import LIST_ARTIFACTS_TOOL

    fields = LIST_ARTIFACTS_TOOL.input_schema["properties"]["fields"]
    assert "slug" not in fields["items"]["enum"]
    assert "always included" not in fields["description"]
