"""Code that finds an artifact's folder sees a new artifact in the staging folder."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.artifacts import ArtifactStore

PAGE = "<html><body><p>v1</p></body></html>"


@pytest.fixture
def shared(tmp_path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "ws" / ".anton" / "artifact-staging"


@pytest.fixture
def store(shared, staging) -> ArtifactStore:
    return ArtifactStore(shared, staging_root=staging)


def _new_page(store: ArtifactStore, name: str = "Page") -> str:
    slug = store.create(name=name, description="d", type="html-app", primary="index.html").slug
    (store.folder_for(slug) / "index.html").write_text(PAGE, encoding="utf-8")
    return slug


def test_the_snapshot_reads_a_staged_artifact(store):
    from anton.core.tools.tool_handlers import snapshot_existing_artifacts

    slug = _new_page(store)

    assert "index.html" in snapshot_existing_artifacts(store)[slug].stamps


def test_a_staged_page_has_its_page_key(store):
    from anton.core.tools.tool_handlers import PageKey, _ChangedPage

    slug = _new_page(store)
    page = _ChangedPage(slug=slug, path=store.folder_for(slug) / "index.html", edited=True, size=1)

    assert page.key(store) == PageKey(slug=slug, page="index.html")


def test_lint_checks_a_staged_artifacts_files(store, monkeypatch):
    import anton.core.tools.tool_handlers as th

    slug = _new_page(store)
    monkeypatch.setattr(
        th, "_check_pages",
        lambda store, pages, **_: th.ArtifactLint(messages=[f"{p.slug}/{p.path.name}" for p in pages]),
    )

    assert th.lint_changed_artifact_files(store, {slug: th.ArtifactFiles()}).messages == [f"{slug}/index.html"]


def test_turn_pages_read_and_write_a_staged_page(store):
    from anton.core.artifacts.page_copies import TurnPages
    from anton.core.tools.tool_handlers import PageKey

    slug = _new_page(store)
    key = PageKey(slug=slug, page="index.html")
    pages = TurnPages()

    assert pages.read_current(key, store) == PAGE.encode()
    assert pages._write(key, store, b"<p>back</p>")
    assert (store.folder_for(slug) / "index.html").read_bytes() == b"<p>back</p>"
    assert pages._on_disk_is(key, store, b"<p>back</p>")


async def test_a_staged_map_page_gets_its_geography_check(tmp_path, monkeypatch):
    from anton.core.tools import tool_handlers
    from tests.test_geography_wiring import SKETCH

    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.setattr("anton.core.artifacts.html_lint.lint_html", lambda *a, **kw: [])
    store = ArtifactStore(tmp_path / "shared", staging_root=tmp_path / "staging")
    artifact = store.create(
        name="World map", description="Show sites on a world map", type="html-app", primary="index.html",
    )
    session = SimpleNamespace(
        _artifact_geography_request="Show a world map of sites", _geography_requirements={},
        _page_checks={}, _repair_cells={},
    )
    before = tool_handlers.snapshot_existing_artifacts(store)
    (store.folder_for(artifact.slug) / "index.html").write_text(SKETCH)

    lint = await tool_handlers.check_cell_artifacts(session, store=store, before=before)

    assert lint.page_checks[(artifact.slug, "index.html")] == "failed"
    assert any("geograph" in line.lower() for line in lint.messages)


def test_edit_artifact_finds_a_staged_artifact_by_name(store):
    from anton.core.tools.edit_artifact import _resolve

    slug = _new_page(store, "Quarterly sales")

    artifact, ambiguous, _known = _resolve(store, "Quarterly sales")

    assert artifact is not None and artifact.slug == slug
    assert ambiguous == []


async def test_inspect_artifact_reads_the_staged_folder(shared, staging, store, monkeypatch):
    import anton.core.artifacts.page_state as page_state
    from anton.core.tools.tool_handlers import handle_inspect_artifact
    from tests.test_artifact_turn_tracking import FakeSession

    slug = _new_page(store)
    session = FakeSession(shared)
    session._artifact_staging_root = staging
    seen: list[Path] = []
    monkeypatch.setattr(page_state, "render_inspection", lambda artifact, folder: seen.append(folder) or "ok")

    outcome = await handle_inspect_artifact(session, {"slug": slug})

    assert outcome.ok is True
    assert seen == [(staging / slug).absolute()]
