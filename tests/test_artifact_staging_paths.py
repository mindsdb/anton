"""Code that finds an artifact's folder sees the staged copy."""
from __future__ import annotations

from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.staging import StagingArea


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


@pytest.fixture
def staging(tmp_path: Path) -> StagingArea:
    return StagingArea(tmp_path / "ws" / ".anton" / "artifact-staging")


@pytest.fixture
def store(shared: Path, staging: StagingArea) -> ArtifactStore:
    return ArtifactStore(shared, staging=staging)


def _page(shared: Path, name: str = "Page") -> str:
    slug = ArtifactStore(shared).create(name=name, description="d", type="html-app", primary="index.html").slug
    (shared / slug / "index.html").write_text("<html><body><p>v1</p></body></html>", encoding="utf-8")
    return slug


def test_the_snapshot_reads_the_staged_copy(store, shared):
    from anton.core.tools.tool_handlers import snapshot_existing_artifacts

    slug = _page(shared)
    folder = store.checkout(slug).folder
    (folder / "data.csv").write_text("a,b")

    snapshot = snapshot_existing_artifacts(store)

    assert "data.csv" in snapshot[slug].stamps


def test_a_staged_page_has_its_page_key(store, shared):
    from anton.core.tools.tool_handlers import PageKey, _ChangedPage

    slug = _page(shared)
    folder = store.checkout(slug).folder
    page = _ChangedPage(slug=slug, path=folder / "index.html", edited=True, size=1)

    assert page.key(store) == PageKey(slug=slug, page="index.html")


def test_turn_pages_put_a_staged_page_back_and_leave_the_shared_one(store, shared, monkeypatch):
    from anton.core.artifacts.page_copies import TurnPages
    from anton.core.tools.tool_handlers import PageKey

    # `capture` keeps copies only where the render check is configured.
    monkeypatch.setenv("ANTON_RENDER_CHECK_URL", "http://render-check.invalid")
    slug = _page(shared)
    original = (shared / slug / "index.html").read_bytes()
    pages = TurnPages()
    pages.capture(store, cell_sandbox=None)
    folder = store.checkout(slug).folder
    (folder / "index.html").write_text("<html><body><p>broken</p></body></html>")

    assert pages.restore(PageKey(slug=slug, page="index.html"), store)
    assert (folder / "index.html").read_bytes() == original
    assert (shared / slug / "index.html").read_bytes() == original


def test_turn_pages_read_the_staged_page(store, shared):
    from anton.core.artifacts.page_copies import TurnPages
    from anton.core.tools.tool_handlers import PageKey

    slug = _page(shared)
    folder = store.checkout(slug).folder
    (folder / "index.html").write_bytes(b"<p>staged</p>")

    assert TurnPages().read_current(PageKey(slug=slug, page="index.html"), store) == b"<p>staged</p>"
