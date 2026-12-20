"""Code that finds an artifact's folder sees a new artifact in the staging folder."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.artifacts import ArtifactStore
from tests import _read_only_helpers
from tests._read_only_helpers import last

shared, staging, session = _read_only_helpers.shared, _read_only_helpers.staging, _read_only_helpers.session

PAGE = "<html><body><p>v1</p></body></html>"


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


import json  # noqa: E402


class _Usage:
    input_tokens = image_input_tokens = output_tokens = image_output_tokens = 0


class _Image:
    data = b"\x89PNG\r\n\x1a\n" + b"0" * 16
    extension = "png"
    mime_type = "image/png"
    width = height = 1
    model = "m"
    usage = _Usage()
    revised_prompt = None


class _ImageLLM:
    async def resolve_image_model(self):
        return "m"

    async def generate_image(self, **kwargs):
        return _Image()


async def test_a_new_image_artifact_is_made_in_staging_with_its_final_project_path(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()

    outcome = await last(handle_generate_image(session, {"prompt": "a cat"}))

    assert outcome.ok is True, outcome.content
    payload = json.loads(outcome.content)
    slug = payload["artifact_slug"]
    assert list(shared.iterdir()) == []
    assert (staging / slug).is_dir()
    assert payload["path"].startswith(f".anton/artifacts/{slug}/")
    assert payload["absolute_path"].startswith(str(staging / slug))
    assert slug in session._artifacts_touched


async def test_an_image_into_a_staged_artifact_goes_into_staging(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()
    slug = ArtifactStore(shared, staging_root=staging).create(name="Page", description="d", type="html-app").slug

    outcome = await last(handle_generate_image(
        session, {"prompt": "a hero", "filename": f".anton/artifacts/{slug}/hero.png"},
    ))

    assert outcome.ok is True, outcome.content
    payload = json.loads(outcome.content)
    saved = Path(payload["absolute_path"])
    assert payload["artifact_slug"] == slug
    assert saved.parent == staging / slug
    assert payload["path"] == f".anton/artifacts/{slug}/{saved.name}"
    assert not (shared / slug).exists()


@pytest.mark.parametrize("by_staging_path", [False, True])
async def test_an_image_for_an_artifact_copied_into_staging_goes_into_the_shared_folder(
    session, shared, staging, by_staging_path
):
    import shutil

    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()
    slug = ArtifactStore(shared).create(name="Mine", description="d", type="html-app").slug
    shutil.copytree(shared / slug, staging / slug)
    filename = f"{staging}/{slug}/hero.png" if by_staging_path else f".anton/artifacts/{slug}/hero.png"

    outcome = await last(handle_generate_image(session, {"prompt": "a hero", "filename": filename}))

    assert outcome.ok is True, outcome.content
    saved = Path(json.loads(outcome.content)["absolute_path"])
    assert saved.parent == shared / slug
    assert not (staging / slug / saved.name).exists()


async def test_a_staging_path_whose_artifact_has_moved_writes_into_the_shared_folder(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()
    slug = ArtifactStore(shared).create(name="Moved", description="d", type="html-app").slug

    outcome = await last(handle_generate_image(
        session, {"prompt": "a hero", "filename": str(staging / slug / "hero.png")},
    ))

    assert outcome.ok is True, outcome.content
    assert Path(json.loads(outcome.content)["absolute_path"]).parent == shared / slug


def test_a_staged_file_is_readable_by_the_read_tools(session, staging):
    from anton.core.tools import file_access
    from anton.core.tools.tool_handlers import _read_roots

    store = ArtifactStore(session._workspace.artifacts_dir, staging_root=staging)
    slug = _new_page(store)

    base, owned = _read_roots(session)

    assert staging in owned
    path = (staging / slug / "index.html").resolve()
    assert file_access.read_refusal(path, workspace=base, owned_roots=owned) is None


def test_staging_assets_may_read_the_staging_folder(session, staging, monkeypatch):
    from anton.core.tools.generate_artifact import orchestrator

    seen: dict = {}

    def stage_assets(items, artifact_path, *, static, owned_roots, policy, into_assets=False):
        seen["owned_roots"] = owned_roots
        return []

    monkeypatch.setattr(orchestrator.attachments, "stage_assets", stage_assets)
    state = SimpleNamespace(
        attachments=[SimpleNamespace(name="cat.png", skipped=None)], session=session,
        artifact_path=staging / "page-1", is_fullstack=False, files_written=[], verify_warnings=[],
        record=lambda *args, **kwargs: None,
    )

    orchestrator._stage_attachments(state)

    assert seen["owned_roots"] == (session._workspace.artifacts_dir, staging)


def test_generate_artifact_may_attach_an_image_from_staging(session, staging):
    from anton.core.artifacts.staging import owned_artifact_roots
    from anton.core.tools.generate_artifact.attachments import resolve_attachments
    from tests.test_image_generation import PNG

    image = staging / "cat-1" / "cat.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(PNG)

    kept, dropped = resolve_attachments(
        [str(image)], workspace=session._workspace.base, owned_roots=owned_artifact_roots(session),
    )

    assert [attachment.name for attachment in kept] == ["cat.png"], dropped


async def test_an_absolute_shared_path_of_a_staged_artifact_writes_into_staging(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()
    slug = ArtifactStore(shared, staging_root=staging).create(name="Page", description="d", type="html-app").slug

    outcome = await last(handle_generate_image(
        session, {"prompt": "a hero", "filename": str(shared / slug / "hero.png")},
    ))

    assert outcome.ok is True, outcome.content
    assert Path(json.loads(outcome.content)["absolute_path"]).parent == staging / slug


def test_iter_folders_lets_a_staging_listing_error_through(shared, staging, monkeypatch):
    store = ArtifactStore(shared, staging_root=staging)
    staging.mkdir(parents=True)
    real = os.listdir

    def listdir(path):
        if Path(path) == staging:
            raise OSError(5, "I/O error")
        return real(path)

    monkeypatch.setattr(os, "listdir", listdir)

    with pytest.raises(OSError):
        list(store.iter_folders())


def test_iter_folders_skips_a_missing_staging_folder(shared, staging):
    assert list(ArtifactStore(shared, staging_root=staging).iter_folders()) == []


def test_a_cells_copy_of_a_shared_artifact_does_not_hide_it(store, shared, staging):
    import shutil

    slug = ArtifactStore(shared).create(name="Theirs", description="d", type="html-app").slug
    shutil.copytree(shared / slug, staging / slug)
    (staging / slug / "copy.html").write_text("<p>copy</p>", encoding="utf-8")

    assert not store.is_staged(slug)
    assert store.folder_for(slug) == shared / slug
    assert dict(store.iter_folders()) == {slug: shared / slug}
    assert [artifact.slug for artifact in store.list()] == [slug]

    from anton.core.tools.tool_handlers import read_artifacts_snapshot

    assert "copy.html" not in read_artifacts_snapshot(store=store).folders[slug].stamps
