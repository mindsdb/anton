"""S-01: files the user attached to the conversation reach the pipeline.

Data files are read by the gathering step from their absolute path; assets
are copied into the artifact by the orchestrator before generation and the
generators are told the relative name. None of it is a model action.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifacts import render_check
from anton.core.tools.generate_artifact import attachments as att_mod
from anton.core.tools.generate_artifact import engine, orchestrator, prompts
from anton.core.tools.generate_artifact.attachments import (
    ASSET_MAX_BYTES, Attachment, KIND_ASSET, KIND_DATA, render_for_gathering,
    render_for_generation, resolve_attachments, stage_assets,
)
from anton.core.tools.generate_artifact.discovery import checkpoint as cp
from anton.core.tools.generate_artifact.discovery.prompts import build_call_kickoff
from anton.core.tools.generate_artifact.state import GenState



def _unsandboxed_session() -> AsyncMock:
    """A mock session whose scratchpads carry no sandbox policy, as on the desktop."""
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    return session

def _state(tmp_path: Path, **kw) -> GenState:
    base = dict(
        session=_unsandboxed_session(), artifact_type="html-app", artifact_path=tmp_path,
        slug="a", brief="Show sales", is_fullstack=False,
        user_request="show sales", agent_understanding="a sales page",
    )
    base.update(kw)
    return GenState(**base)


def _files(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "uploads"
    src.mkdir()
    csv = src / "sales.csv"
    csv.write_text("day,amount\n1,2\n")
    png = src / "logo.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)
    return csv, png


MIB = 1024 * 1024


def _sparse_upload(path: Path, *, size: int) -> Path:
    """An upload of `size` zero bytes that takes no disk space."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.truncate(size)
    return path


# ── resolve ─────────────────────────────────────────────────────────────────

def test_resolve_keeps_files_and_classifies_them(tmp_path: Path):
    csv, png = _files(tmp_path)
    kept, dropped = resolve_attachments([str(csv), str(png)], workspace=tmp_path)
    assert dropped == []
    assert [(a.name, a.kind) for a in kept] == [("sales.csv", KIND_DATA), ("logo.png", KIND_ASSET)]
    assert kept[1].size == png.stat().st_size


def test_resolve_drops_missing_paths_and_directories_with_a_reason(tmp_path: Path):
    csv, _ = _files(tmp_path)
    kept, dropped = resolve_attachments([str(tmp_path / "nope.png"), str(tmp_path / "uploads"), "", None], workspace=tmp_path)
    assert kept == []
    assert dropped == [f"{tmp_path / 'nope.png'}: not a file", f"{tmp_path / 'uploads'}: not a file"]


def test_resolve_refuses_a_dot_directory_file_inside_the_workspace(tmp_path: Path):
    """`.anton/.env` has no data suffix, so without a fence it was an asset
    and got copied into the published artifact."""
    secret = tmp_path / ".anton" / ".env"
    secret.parent.mkdir()
    secret.write_text("DS_PG_PASSWORD=hunter2\n")
    data_secret = tmp_path / ".anton" / "secrets.json"
    data_secret.write_text("{}")
    kept, dropped = resolve_attachments([str(secret), str(data_secret)], workspace=tmp_path)
    assert kept == []
    assert dropped == [
        f"{secret}: {att_mod.REFUSED_HIDDEN}",
        f"{data_secret}: {att_mod.REFUSED_HIDDEN}",
    ]


def test_resolve_refuses_a_file_outside_the_workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(b"x")
    kept, dropped = resolve_attachments([str(outside)], workspace=ws)
    assert kept == []
    assert dropped == [f"{outside}: {att_mod.REFUSED_OUTSIDE}"]


def test_resolve_refuses_everything_but_cowork_uploads_without_a_workspace(tmp_path: Path):
    csv, _ = _files(tmp_path)
    kept, dropped = resolve_attachments([str(csv)], workspace=None)
    assert kept == [] and dropped == [f"{csv}: {att_mod.REFUSED_OUTSIDE}"]


def test_resolve_accepts_the_upload_roots_each_host_stages_into(tmp_path: Path):
    """CLI paste dir and the cloud turn's shared mount sit inside the
    workspace (the first under a dot-directory); the cowork app's store is
    `<COWORK_HOME>/files/<uuid>/<name>` outside any workspace."""
    cli = tmp_path / ".anton" / "uploads" / "paste.png"
    cloud = tmp_path / "attachments" / "report.csv"
    cowork = tmp_path / "home" / ".cowork-dev" / "files" / "3f2a" / "logo.svg"
    for f in (cli, cloud, cowork):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
    kept, dropped = resolve_attachments([str(cli), str(cloud), str(cowork)], workspace=tmp_path)
    assert dropped == []
    assert [a.name for a in kept] == ["paste.png", "report.csv", "logo.svg"]
    # Without a workspace the cowork layout is still recognised.
    kept, dropped = resolve_attachments([str(cowork)], workspace=None)
    assert [a.name for a in kept] == ["logo.svg"] and dropped == []


def test_resolve_checks_the_resolved_path_not_the_symlink(tmp_path: Path):
    secret = tmp_path / ".anton" / ".env"
    secret.parent.mkdir()
    secret.write_text("x")
    link = tmp_path / "innocent.txt"
    link.symlink_to(secret)
    kept, dropped = resolve_attachments([str(link)], workspace=tmp_path)
    assert kept == [] and dropped == [f"{link}: {att_mod.REFUSED_HIDDEN}"]


def test_the_upload_root_itself_is_not_a_file_to_attach(tmp_path: Path):
    """`len(rel.parts) > len(root)`: a stray file NAMED like a root
    (`<ws>/attachments` as a file) is judged by the plain-file rule."""
    stray = tmp_path / "attachments"
    stray.write_text("x")
    kept, _ = resolve_attachments([str(stray)], workspace=tmp_path)
    assert [a.name for a in kept] == ["attachments"]


def test_resolve_collapses_duplicates(tmp_path: Path):
    csv, _ = _files(tmp_path)
    kept, _ = resolve_attachments([str(csv), str(csv.parent / "." / "sales.csv")], workspace=tmp_path)
    assert len(kept) == 1


# ── stage ───────────────────────────────────────────────────────────────────

def test_stage_copies_assets_to_the_root_for_an_html_app_and_leaves_data_alone(tmp_path: Path):
    csv, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(csv), str(png)], workspace=tmp_path)
    written = stage_assets(kept, art, static=False)
    assert written == ["logo.png"]
    assert (art / "logo.png").read_bytes() == png.read_bytes()
    assert not (art / "sales.csv").exists()
    assert kept[1].staged == "logo.png" and kept[0].staged == ""


def test_stage_copies_assets_into_static_for_a_fullstack_app(tmp_path: Path):
    _, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(png)], workspace=tmp_path)
    assert stage_assets(kept, art, static=True) == ["static/logo.png"]
    assert (art / "static" / "logo.png").is_file()


def test_stage_skips_an_oversized_asset_and_says_why(tmp_path: Path):
    _, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    big = Attachment(path=str(png), name="logo.png", size=ASSET_MAX_BYTES + 1, kind=KIND_ASSET)
    assert stage_assets([big], art, static=False) == []
    assert not (art / "logo.png").exists()
    assert big.staged == "" and "not copied" in big.skipped


def test_stage_is_idempotent(tmp_path: Path):
    _, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(png)], workspace=tmp_path)
    stage_assets(kept, art, static=False)
    assert stage_assets(kept, art, static=False) == ["logo.png"]


def test_stage_skips_an_asset_too_large_to_embed_in_the_single_file_page(tmp_path: Path):
    """The html-app page carries each asset as a base64 `data:` URI, a third
    larger than the file, so a 7 MB photo would take the page past the render
    check's limit. It is not copied, and the generator is told not to use it."""
    photo = _sparse_upload(tmp_path / "uploads" / "photo.jpg", size=7 * MIB)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(photo)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False) == []
    assert not (art / "photo.jpg").exists()
    assert kept[0].staged == "" and "embed" in kept[0].skipped
    text = render_for_generation(kept)
    assert "NOT available" in text and "Do not reference it" in text


def test_stage_still_copies_a_7_mb_asset_for_a_fullstack_app(tmp_path: Path):
    """A fullstack app's backend serves `static/`, so nothing is embedded and
    only the copy limit applies."""
    photo = _sparse_upload(tmp_path / "uploads" / "photo.jpg", size=7 * MIB)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(photo)], workspace=tmp_path)
    assert stage_assets(kept, art, static=True) == ["static/photo.jpg"]


def test_stage_counts_every_asset_of_the_page_against_the_embed_limit(tmp_path: Path):
    first = _sparse_upload(tmp_path / "uploads" / "a.png", size=4 * MIB)
    second = _sparse_upload(tmp_path / "uploads" / "b.png", size=4 * MIB)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(first), str(second)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False) == ["a.png"]
    assert kept[1].staged == "" and "embed" in kept[1].skipped


def test_the_largest_asset_staged_leaves_room_under_the_render_check_limit(tmp_path: Path):
    prefix = len("data:image/png;base64,")
    largest = (att_mod.EMBED_MAX_BYTES - prefix) // 4 * 3
    # One byte more still adds a whole base64 group, so it no longer fits.
    for size, fits in ((largest, True), (largest + 1, False), (largest + 3, False)):
        name = f"logo-{size}.png"
        src = _sparse_upload(tmp_path / "uploads" / name, size=size)
        art = tmp_path / f"art-{size}"
        art.mkdir()
        kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
        assert bool(stage_assets(kept, art, static=False)) is fits
        if fits:
            markup = f'<img src="{name}">'
            page = att_mod.embed_assets(markup, kept, art, cell_sandbox=None)
            uri_bytes = len(page.encode("utf-8")) - len(markup) + len(name)
            assert uri_bytes <= att_mod.EMBED_MAX_BYTES <= render_check.MAX_PAGE_BYTES - 2 * MIB


def test_an_asset_whose_text_lands_exactly_on_the_limit_still_fits(tmp_path: Path, monkeypatch):
    size = 3 * 1024
    monkeypatch.setattr(att_mod, "EMBED_MAX_BYTES", len("data:image/png;base64,") + size // 3 * 4)
    src = _sparse_upload(tmp_path / "uploads" / "logo.png", size=size)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False) == ["logo.png"]


def test_a_skip_names_the_total_with_the_files_before_it(tmp_path: Path):
    first = _sparse_upload(tmp_path / "uploads" / "a.png", size=4 * MIB)
    second = _sparse_upload(tmp_path / "uploads" / "b.png", size=4 * MIB)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(first), str(second)], workspace=tmp_path)
    stage_assets(kept, art, static=False)
    assert "with the files before it" in kept[1].skipped


def test_the_page_with_every_staged_asset_embedded_fits_the_render_check(tmp_path: Path):
    """The page that references every attached asset stays under the render
    check's limit once the staged ones are embedded. A small asset after a
    skipped large one still fits."""
    sizes = {"a.png": 4 * MIB, "b.png": 4 * MIB, "photo.jpg": 7 * MIB, "icon.png": 64 * 1024}
    uploads = [_sparse_upload(tmp_path / "uploads" / name, size=size) for name, size in sizes.items()]
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(p) for p in uploads], workspace=tmp_path)
    staged = stage_assets(kept, art, static=False)
    markup = "<!doctype html><body>" + "".join(f'<img src="{a.name}">' for a in kept) + "</body>"
    page = att_mod.embed_assets(markup, kept, art, cell_sandbox=None)
    assert len(page.encode("utf-8")) <= render_check.MAX_PAGE_BYTES
    assert staged == ["a.png", "icon.png"]
    assert render_for_generation(kept).count("Do not reference it") == 2


# ── rendering ───────────────────────────────────────────────────────────────

def test_gathering_section_lists_absolute_paths_and_roles(tmp_path: Path):
    csv, png = _files(tmp_path)
    kept, _ = resolve_attachments([str(csv), str(png)], workspace=tmp_path)
    text = render_for_gathering(kept)
    assert text.startswith("## Attached files")
    assert f"`{csv.resolve()}`" in text and "read it in the scratchpad" in text
    assert f"`{png.resolve()}`" in text and "copied into the artifact folder" in text


def test_gathering_section_is_empty_without_attachments():
    assert render_for_gathering([]) == ""


def test_generation_section_names_staged_assets_by_relative_name_only(tmp_path: Path):
    csv, png = _files(tmp_path)
    kept, _ = resolve_attachments([str(csv), str(png)], workspace=tmp_path)
    kept[1].staged = "logo.png"
    text = render_for_generation(kept)
    assert '<img src="logo.png">' in text
    assert str(png.resolve()) not in text  # never the absolute source path
    assert "`sales.csv`" in text and "not in the artifact folder" in text


def test_generation_section_forbids_an_asset_that_was_not_copied(tmp_path: Path):
    _, png = _files(tmp_path)
    kept, _ = resolve_attachments([str(png)], workspace=tmp_path)
    kept[0].skipped = "larger than 15 MB, not copied"
    text = render_for_generation(kept)
    assert "NOT available" in text and "Do not reference it" in text


# ── wiring: kickoffs, orchestrator, prompts ─────────────────────────────────

def test_call_kickoff_carries_the_attached_files_only_when_there_are_any(tmp_path: Path):
    csv, _ = _files(tmp_path)
    st = _state(tmp_path, session=SimpleNamespace(question_count=0))
    assert "## Attached files" not in build_call_kickoff(st)
    st.attachments, _ = resolve_attachments([str(csv)], workspace=tmp_path)
    kickoff = build_call_kickoff(st)
    assert "## Attached files" in kickoff and str(csv.resolve()) in kickoff


def test_spec_context_carries_the_generation_section(tmp_path: Path):
    _, png = _files(tmp_path)
    st = _state(tmp_path)
    st.attachments, _ = resolve_attachments([str(png)], workspace=tmp_path)
    st.attachments[0].staged = "logo.png"
    assert '<img src="logo.png">' in orchestrator._spec_context(st)


def test_stage_step_copies_assets_and_records_them_as_artifact_files(tmp_path: Path):
    csv, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    st = _state(tmp_path, artifact_path=art)
    st.attachments, _ = resolve_attachments([str(csv), str(png)], workspace=tmp_path)
    orchestrator._stage_attachments(st)
    assert (art / "logo.png").is_file()
    assert st.files_written == ["logo.png"]
    assert [r for r in st.trace if r.node == "stage_attachments"][0].outcome == "done"


def test_stage_step_uses_static_for_fullstack(tmp_path: Path):
    _, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    st = _state(tmp_path, artifact_path=art, artifact_type="fullstack-stateless-app", is_fullstack=True)
    st.attachments, _ = resolve_attachments([str(png)], workspace=tmp_path)
    orchestrator._stage_attachments(st)
    assert st.files_written == ["static/logo.png"]


def test_stage_step_is_silent_without_attachments(tmp_path: Path):
    st = _state(tmp_path)
    orchestrator._stage_attachments(st)
    assert st.trace == [] and st.files_written == []


def test_stage_step_warns_that_an_attached_file_is_not_on_the_page(tmp_path: Path):
    """The result's `warnings` carry the skip, so the agent tells the user."""
    photo = _sparse_upload(tmp_path / "uploads" / "photo.jpg", size=7 * MIB)
    art = tmp_path / "art"
    art.mkdir()
    st = _state(tmp_path, artifact_path=art)
    st.attachments, _ = resolve_attachments([str(photo)], workspace=tmp_path)
    orchestrator._stage_attachments(st)
    assert len(st.verify_warnings) == 1
    assert st.verify_warnings[0].startswith("attached file not on the page: photo.jpg: too large to embed")


def test_generator_prompts_allow_only_the_attached_assets_as_local_files():
    html = prompts.build_subagent_system_prompt(Path("/x"))
    assert "except the assets\nlisted under `## Attached files`" in html
    assert "`## Attached files`" in html  # the inputs list names the section
    front = prompts.build_frontend_system_prompt(Path("/x"))
    assert "assets listed under `## Attached files`, already in `static/`" in front


def test_gathering_instruction_treats_an_attached_data_file_as_a_source():
    from anton.core.tools.generate_artifact.discovery.prompts import _GATHERING_INSTRUCTION

    assert "A data file under `## Attached files` is an external source too" in _GATHERING_INSTRUCTION


# ── checkpoint round trip and restore ───────────────────────────────────────

def test_checkpoint_persists_attachment_records(tmp_path: Path):
    _, png = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    st = _state(tmp_path, artifact_path=art)
    st.attachments, _ = resolve_attachments([str(png)], workspace=tmp_path)
    st.attachments[0].staged = "logo.png"
    orchestrator._save_checkpoint(st, cp.STAGE_PRD_WRITTEN)
    stored = cp.load(art)
    assert stored.attachments == [st.attachments[0].to_dict()]


def test_restore_inherits_the_stored_records_only_when_the_call_named_none(tmp_path: Path):
    csv, png = _files(tmp_path)
    stored = cp.DiscoveryCheckpoint(
        pipeline_stage=cp.STAGE_PRD_WRITTEN, artifact_type="html-app",
        attachments=[Attachment(path=str(png), name="logo.png", size=1, kind=KIND_ASSET, staged="logo.png").to_dict()],
    )
    st = _state(tmp_path)
    engine._restore(st, stored)
    assert [a.name for a in st.attachments] == ["logo.png"]
    assert st.attachments[0].staged == "logo.png"

    fresh = _state(tmp_path)
    fresh.attachments, _ = resolve_attachments([str(csv)], workspace=tmp_path)
    engine._restore(fresh, stored)
    assert [a.name for a in fresh.attachments] == ["sales.csv"]


def test_restore_drops_malformed_records(tmp_path: Path):
    stored = cp.DiscoveryCheckpoint(attachments=[{"name": "x"}, "junk", None])  # no path / not dicts
    st = _state(tmp_path)
    engine._restore(st, stored)
    assert st.attachments == []


# ── generate(): resolution is recorded in the trace ─────────────────────────

@pytest.mark.parametrize("file_kind,expected_fast", [("csv", True), ("png", False)])
async def test_fast_path_accepts_validated_data_uploads_but_keeps_asset_staging(tmp_path, monkeypatch, file_kind, expected_fast):
    from anton.core.tools.generate_artifact import fast_static

    csv, png = _files(tmp_path)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    result = {"status": "generated", "files_written": [], "internal_files": [], "trace": []}
    prepare = AsyncMock(return_value=True)
    fast = AsyncMock(return_value=result)
    normal = AsyncMock(return_value=result)
    monkeypatch.setattr(fast_static, "prepare", prepare)
    monkeypatch.setattr(fast_static, "run", fast)
    monkeypatch.setattr(orchestrator, "run", normal)
    monkeypatch.setattr(engine, "_scratchpads_context", lambda session: "")
    monkeypatch.setattr(orchestrator, "_datasource_catalog", lambda session: None)
    session = SimpleNamespace(act_first=True, _workspace=SimpleNamespace(base=tmp_path), _scratchpads=None)
    source = csv if file_kind == "csv" else png
    await engine.generate(session=session, slug="report", artifact_path=artifact, artifact_type="html-app",
                          user_request="Show the attached data", agent_understanding="A report", attachments=[str(source)])
    assert bool(fast.call_count) is expected_fast
    assert bool(normal.call_count) is not expected_fast
    if expected_fast:
        assert prepare.call_args.args[0].attachments[0].path == str(csv)

async def test_a_page_the_direct_writer_cannot_finish_goes_through_the_normal_pipeline(tmp_path, monkeypatch):
    from anton.core.tools.generate_artifact import fast_static

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    result = {"status": "generated", "files_written": [], "internal_files": [], "trace": []}
    seen = []

    async def normal(state, **kwargs):
        seen.append((list(state.messages), state.gathering_complete))
        return result

    async def prepare(state):
        state.messages.append({"role": "user", "content": "gathered"})
        state.gathering_complete = True
        return True

    monkeypatch.setattr(fast_static, "prepare", prepare)
    monkeypatch.setattr(fast_static, "run", AsyncMock(return_value=None))
    monkeypatch.setattr(orchestrator, "run", normal)
    monkeypatch.setattr(engine, "_scratchpads_context", lambda session: "")
    monkeypatch.setattr(orchestrator, "_datasource_catalog", lambda session: None)
    session = SimpleNamespace(act_first=True, _workspace=SimpleNamespace(base=tmp_path), _scratchpads=None)
    await engine.generate(session=session, slug="report", artifact_path=artifact, artifact_type="html-app",
                          user_request="Show sales", agent_understanding="A report")
    assert seen == [([], False)]


async def test_generate_records_kept_and_dropped_attachments(tmp_path: Path, monkeypatch, decline_fast_path):
    csv, _ = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    seen = {}

    async def fake_run(state, *, entry):
        seen["attachments"] = list(state.attachments)
        seen["trace"] = list(state.trace)
        return {"status": "generated", "files_written": [], "internal_files": [], "trace": []}

    monkeypatch.setattr(orchestrator, "run", fake_run)
    monkeypatch.setattr(engine, "_scratchpads_context", lambda session: "")
    monkeypatch.setattr(orchestrator, "_datasource_catalog", lambda session: None)
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._workspace = SimpleNamespace(base=tmp_path)
    secret = tmp_path / ".anton" / ".env"
    secret.parent.mkdir()
    secret.write_text("x")
    out = await engine.generate(
        session=session, slug="a", artifact_path=art, artifact_type="html-app",
        user_request="r", agent_understanding="u",
        attachments=[str(csv), str(tmp_path / "missing.png"), str(secret)],
    )
    assert out["status"] == "generated"
    assert [a.name for a in seen["attachments"]] == ["sales.csv"]
    rec = [r for r in seen["trace"] if r.node == "attachments"][0]
    assert rec.outcome == "done" and "sales.csv (data)" in rec.detail and "missing.png: not a file" in rec.detail
    assert f"{secret}: {att_mod.REFUSED_HIDDEN}" in rec.detail


async def test_generate_without_a_workspace_refuses_plain_files(tmp_path: Path, monkeypatch, decline_fast_path):
    """An `AsyncMock` session has a Mock `_workspace.base`, not a Path: that
    must read as "no workspace", i.e. strict, never as a permissive fence."""
    csv, _ = _files(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    seen = {}

    async def fake_run(state, *, entry):
        seen["attachments"] = list(state.attachments)
        return {"status": "generated", "files_written": [], "internal_files": [], "trace": []}

    monkeypatch.setattr(orchestrator, "run", fake_run)
    monkeypatch.setattr(engine, "_scratchpads_context", lambda session: "")
    monkeypatch.setattr(orchestrator, "_datasource_catalog", lambda session: None)
    await engine.generate(
        session=_unsandboxed_session(), slug="a", artifact_path=art, artifact_type="html-app",
        user_request="r", agent_understanding="u", attachments=[str(csv)],
    )
    assert seen["attachments"] == []


async def test_generate_in_a_worktree_chat_takes_attachments_from_its_checkouts_not_the_project(
    tmp_path: Path, monkeypatch, decline_fast_path,
):
    """Attachments follow the read tools: every checkout the host assigned is
    in, the Project checkout is not, and the Project's artifacts still are."""
    project, tree, other = tmp_path / "project", tmp_path / "tree", tmp_path / "other"
    files = {
        "report": tree / "data" / "report.csv",
        "notes": other / "notes.csv",
        "secret": project / "secret.csv",
        "chart": project / ".anton" / "artifacts" / "chart" / "chart.png",
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("a,b\n1,2\n")
    art = tmp_path / "art"
    art.mkdir()
    seen = {}

    async def fake_run(state, *, entry):
        seen["attachments"] = list(state.attachments)
        seen["trace"] = list(state.trace)
        return {"status": "generated", "files_written": [], "internal_files": [], "trace": []}

    monkeypatch.setattr(orchestrator, "run", fake_run)
    monkeypatch.setattr(engine, "_scratchpads_context", lambda session: "")
    monkeypatch.setattr(orchestrator, "_datasource_catalog", lambda session: None)
    session = SimpleNamespace(
        act_first=False,
        _workspace=SimpleNamespace(base=project, artifacts_dir=project / ".anton" / "artifacts"),
        _scratchpads=SimpleNamespace(worktree_dirs=(tree, other), cell_sandbox=None, seatbelt_sandbox=None),
    )
    await engine.generate(
        session=session, slug="a", artifact_path=art, artifact_type="html-app",
        user_request="r", agent_understanding="u", attachments=[str(path) for path in files.values()],
    )
    assert sorted(a.name for a in seen["attachments"]) == ["chart.png", "notes.csv", "report.csv"]
    rec = [r for r in seen["trace"] if r.node == "attachments"][0]
    assert f"{files['secret']}: {att_mod.REFUSED_OUTSIDE}" in rec.detail


async def test_generate_in_an_ordinary_chat_takes_a_skill_draft_the_read_tools_read(
    tmp_path: Path, monkeypatch, decline_fast_path,
):
    """Attachments follow the read tools in an ordinary chat too: a staged skill
    draft's file is in, and the rest of .anton stays out."""
    draft = tmp_path / ".anton" / "skill_drafts" / "sales" / "data.csv"
    memory = tmp_path / ".anton" / "memory" / "notes.csv"
    for path in (draft, memory):
        path.parent.mkdir(parents=True)
        path.write_text("a,b\n1,2\n")
    art = tmp_path / "art"
    art.mkdir()
    seen = {}

    async def fake_run(state, *, entry):
        seen["attachments"] = list(state.attachments)
        seen["trace"] = list(state.trace)
        return {"status": "generated", "files_written": [], "internal_files": [], "trace": []}

    monkeypatch.setattr(orchestrator, "run", fake_run)
    monkeypatch.setattr(engine, "_scratchpads_context", lambda session: "")
    monkeypatch.setattr(orchestrator, "_datasource_catalog", lambda session: None)
    session = SimpleNamespace(
        act_first=False,
        _workspace=SimpleNamespace(base=tmp_path, artifacts_dir=tmp_path / ".anton" / "artifacts"),
        _scratchpads=SimpleNamespace(cell_sandbox=None, seatbelt_sandbox=None),
    )
    await engine.generate(
        session=session, slug="a", artifact_path=art, artifact_type="html-app",
        user_request="r", agent_understanding="u", attachments=[str(draft), str(memory)],
    )
    assert [a.path for a in seen["attachments"]] == [str(draft.resolve())]
    rec = [r for r in seen["trace"] if r.node == "attachments"][0]
    assert f"{memory}: {att_mod.REFUSED_HIDDEN}" in rec.detail


def test_module_constants_are_the_ones_the_docs_quote():
    assert att_mod.ASSET_MAX_BYTES == 15 * 1024 * 1024
    assert ".csv" in att_mod.DATA_SUFFIXES and ".png" not in att_mod.DATA_SUFFIXES
