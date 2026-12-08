"""Code that finds an artifact's folder sees the staged copy."""
from __future__ import annotations

import re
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


import json  # noqa: E402

from tests.test_artifact_turn_tracking import FakeSession  # noqa: E402


@pytest.fixture
def session(shared: Path, staging: StagingArea) -> FakeSession:
    built = FakeSession(shared)
    built._workspace.base = staging.root.parent.parent
    built._artifact_staging = staging
    built._artifact_committer = None
    return built


async def _last(gen):
    last = None
    async for item in gen:
        last = item
    return last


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


async def test_a_new_image_artifact_is_made_in_staging_with_a_project_path(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()

    outcome = await _last(handle_generate_image(session, {"prompt": "a cat"}))

    payload = json.loads(outcome.content)
    slug = payload["artifact_slug"]
    assert list(shared.iterdir()) == []
    assert (staging.root / slug).is_dir()
    assert payload["path"].startswith(f".anton/artifacts/{slug}/")
    assert payload["absolute_path"].startswith(str(staging.root / slug))


async def test_an_image_into_an_existing_artifact_goes_into_its_checkout(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()
    slug = _page(shared)
    before = sorted(p.name for p in (shared / slug).iterdir())

    outcome = await _last(handle_generate_image(
        session, {"prompt": "a cat", "filename": f".anton/artifacts/{slug}/img/cat.png"}))

    payload = json.loads(outcome.content)
    assert sorted(p.name for p in (shared / slug).iterdir()) == before
    assert (staging.root / slug / "img").is_dir()
    assert payload["path"] == f".anton/artifacts/{slug}/img/{Path(payload['absolute_path']).name}"


async def test_list_artifacts_prints_staging_and_a_read_only_shared_block(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_list_artifacts, resolve_artifact_store

    theirs = _page(shared, "Shared one")
    mine = resolve_artifact_store(session).create(name="Staged one", description="d", type="dataset").slug

    text = (await handle_list_artifacts(session, {})).content

    assert f"Artifacts root: {staging.root}\n" in text
    assert f"Artifacts root: {shared} (read-only: call checkout_artifact before changing files here)" in text
    assert text.index(mine) < text.index(f"Artifacts root: {shared}") < text.index(theirs)


async def test_a_listing_without_staging_has_no_read_only_root(shared):
    from anton.core.tools.tool_handlers import handle_list_artifacts

    _page(shared)
    text = (await handle_list_artifacts(FakeSession(shared), {})).content

    assert "read-only: call checkout_artifact" not in text


async def test_inspect_artifact_reads_page_state_from_the_shared_folder(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_inspect_artifact, resolve_artifact_store

    slug = _page(shared)
    (shared / slug / "state.json").write_text(json.dumps({"filter": "live"}))
    folder = resolve_artifact_store(session).checkout(slug).folder
    (folder / "state.json").write_text(json.dumps({"filter": "stale"}))

    text = (await handle_inspect_artifact(session, {"slug": slug})).content

    assert "live" in text and "stale" not in text


async def test_staged_files_can_be_read_with_the_read_tools(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_read_image, handle_read_text_file, resolve_artifact_store

    slug = _page(shared)
    folder = resolve_artifact_store(session).checkout(slug).folder
    (folder / "pic.png").write_bytes(_Image.data)
    session._tool_allowlist = {"read_text_file", "read_image"}

    text = await handle_read_text_file(session, {"path": str(folder / "index.html")})
    image = await handle_read_image(session, {"file_path": str(folder / "pic.png")})

    assert text.ok and "v1" in text.content
    assert image.ok


async def test_an_image_path_into_a_slug_not_checked_out_goes_through_a_checkout(session, shared, staging):
    from anton.core.tools.tool_handlers import handle_generate_image

    session._llm = _ImageLLM()
    slug = _page(shared)
    stale = staging.root / slug / "cat.png"  # a staged path from an earlier turn

    outcome = await _last(handle_generate_image(session, {"prompt": "a cat", "filename": str(stale)}))

    payload = json.loads(outcome.content)
    assert staging.is_marked(slug)
    assert payload["path"].startswith(f".anton/artifacts/{slug}/")


async def test_an_image_into_a_lost_staged_copy_does_not_send_the_shared_files_as_deleted(session, shared, staging):
    import shutil

    from anton.core.tools.tool_handlers import handle_generate_image, resolve_artifact_store

    session._llm = _ImageLLM()
    slug = _page(shared)
    # A cell removed the staged copy and its pad died, so no check after it ran.
    shutil.rmtree(resolve_artifact_store(session).checkout(slug).folder)

    outcome = await _last(handle_generate_image(
        session, {"prompt": "a cat", "filename": f".anton/artifacts/{slug}/cat.png"}))

    assert outcome.ok
    change = staging.changes(slug)
    assert change.deleted == []
    assert any(path.endswith(".png") for path in change.changed)
    assert (staging.root / slug / "index.html").is_file()


def test_edit_artifact_finds_by_name_an_artifact_created_this_turn(store):
    from anton.core.tools.edit_artifact import _resolve

    created = store.create(name="Quarterly revenue", description="d", type="html-app")

    artifact, ambiguous, _known = _resolve(store, "Quarterly revenue")

    assert artifact is not None and artifact.slug == created.slug and ambiguous == []


def test_no_code_in_core_joins_the_store_root_with_a_slug():
    core = Path(__file__).resolve().parent.parent / "anton" / "core"
    pattern = re.compile(r"store\.root\s*/")
    offenders = [
        f"{path.relative_to(core)}:{number}"
        for path in core.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert offenders == [], "use store.folder_for / store.root_for, which know the staged copy"


def test_a_pad_path_into_a_staged_artifact_goes_to_staging(staging, shared):
    from anton.core.artifacts.staging import map_pad_path

    staging.mark("a-1")
    kwargs = dict(artifacts_root=str(shared), staging_root=str(staging.root), workspace="/ws")

    assert map_pad_path(".anton/artifacts/a-1/x.png", **kwargs) == staging.root / "a-1" / "x.png"
    assert map_pad_path(".anton/artifacts/b-2/x.png", **kwargs) == shared / "b-2" / "x.png"
    assert map_pad_path(".anton/artifacts", **kwargs) == shared
    assert map_pad_path("out/x.png", **kwargs) == Path("/ws/out/x.png")
    assert map_pad_path(
        ".anton/artifacts/a-1/x.png", artifacts_root=str(shared), staging_root=None, workspace="/ws"
    ) == shared / "a-1" / "x.png"


def test_an_absolute_pad_path_into_a_checked_out_artifact_goes_to_staging(staging, shared):
    from anton.core.artifacts.staging import map_pad_path, read_only_target_reason

    staging.mark("a-1")
    kwargs = dict(artifacts_root=str(shared), staging_root=str(staging.root), workspace="/ws")

    assert map_pad_path(str(shared / "a-1" / "x.png"), **kwargs) == staging.root / "a-1" / "x.png"
    assert map_pad_path(str(shared / "b-2" / "x.png"), **kwargs) == shared / "b-2" / "x.png"
    assert map_pad_path("/elsewhere/x.png", **kwargs) == Path("/elsewhere/x.png")

    roots = dict(artifacts_root=str(shared), staging_root=str(staging.root))
    assert read_only_target_reason(staging.root / "a-1" / "x.png", **roots) is None
    assert read_only_target_reason(Path("/ws/x.png"), **roots) is None
    assert "checkout_artifact('b-2')" in read_only_target_reason(shared / "b-2" / "x.png", **roots)
    assert read_only_target_reason(shared / "b-2" / "x.png", artifacts_root=str(shared), staging_root=None) is None


def test_the_cell_process_learns_the_staging_folder():
    from anton.core.artifacts.staging_contract import STAGING_ENV
    from anton.core.backends.wire import ARTIFACTS_STAGING_ENV

    assert ARTIFACTS_STAGING_ENV == "ANTON_SCRATCHPAD_ARTIFACTS_STAGING"
    assert STAGING_ENV == "ANTON_CLOUD_ARTIFACTS_STAGING"
