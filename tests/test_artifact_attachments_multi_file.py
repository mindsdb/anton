"""Attached assets with multi-file artifacts on (ENG-5509): copied into `assets/` and linked, never embedded."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifacts.bundle import bundle_files
from anton.core.backends.sandbox import CellSandbox
from anton.core.tools.generate_artifact import orchestrator
from anton.core.tools.generate_artifact.attachments import (
    Attachment,
    KIND_ASSET,
    render_for_generation,
    resolve_attachments,
    stage_assets,
)
from anton.core.tools.generate_artifact.state import GenState

MIB = 1024 * 1024


def _png(path: Path, payload: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + payload)
    return path


def _session(multi_file: bool) -> AsyncMock:
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._settings = SimpleNamespace(multi_file_artifacts=multi_file)
    return session


def _state(tmp_path: Path, art: Path, *, multi_file: bool) -> GenState:
    return GenState(
        session=_session(multi_file), artifact_type="html-app", artifact_path=art, slug="a", brief="b",
        is_fullstack=False, user_request="r", agent_understanding="u",
    )


def test_assets_go_into_assets_with_unique_names(tmp_path):
    one = _png(tmp_path / "u1" / "logo.png", b"one")
    two = _png(tmp_path / "u2" / "logo.png", b"two")
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(one), str(two)], workspace=tmp_path)
    written = stage_assets(kept, art, static=False, into_assets=True)
    assert written == ["assets/logo.png", "assets/logo-2.png"]
    assert (art / "assets/logo.png").read_bytes().endswith(b"one")
    assert (art / "assets/logo-2.png").read_bytes().endswith(b"two")
    assert not (art / "logo.png").exists()
    (art / "index.html").write_text('<img src="assets/logo.png">')
    assert [f.path for f in bundle_files(art, primary="index.html")] == [
        "index.html", "assets/logo-2.png", "assets/logo.png",
    ]


def test_unsafe_names_are_made_plain(tmp_path):
    src = _png(tmp_path / "u" / "a:b c.PNG")
    art = tmp_path / "art"
    art.mkdir()
    att = Attachment(path=str(src), name="a:b c.PNG", size=src.stat().st_size, kind=KIND_ASSET)
    assert stage_assets([att], art, static=False, into_assets=True) == ["assets/a-b c.png"]


def test_a_type_a_folder_may_not_hold_is_skipped(tmp_path):
    src = tmp_path / "u" / "clip.mp4"
    src.parent.mkdir()
    src.write_bytes(b"\0" * 10)
    art = tmp_path / "art"
    art.mkdir()
    att = Attachment(path=str(src), name="clip.mp4", size=10, kind=KIND_ASSET)
    assert stage_assets([att], art, static=False, into_assets=True) == []
    assert att.staged == "" and "not copied" in att.skipped
    assert not (art / "assets").exists()


def test_no_embed_budget_applies_when_linked(tmp_path):
    """7 MB is over what one page may embed, but a linked file is not embedded."""
    src = tmp_path / "u" / "photo.jpg"
    src.parent.mkdir()
    with open(src, "wb") as handle:
        handle.truncate(7 * MIB)
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False, into_assets=True) == ["assets/photo.jpg"]
    kept2, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept2, tmp_path / "art2", static=False) == []


def test_fullstack_is_unchanged(tmp_path):
    src = _png(tmp_path / "u" / "logo.png")
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept, art, static=True, into_assets=True) == ["static/logo.png"]


@pytest.mark.skipif(sys.platform == "win32", reason="links differ on Windows")
def test_a_linked_assets_folder_is_never_written_through(tmp_path):
    root = (tmp_path / "grants").resolve()
    grants = {key: root / key for key in ("project_dir", "home_dir", "tmp_dir")}
    for grant in grants.values():
        grant.mkdir(parents=True)
    policy = CellSandbox(**grants, user_name="artist")
    src = _png(grants["project_dir"] / "logo.png")
    art = grants["project_dir"] / "art"
    art.mkdir()
    outside = grants["project_dir"] / "elsewhere"
    outside.mkdir()
    (art / "assets").symlink_to(outside, target_is_directory=True)
    kept, _ = resolve_attachments([str(src)], workspace=grants["project_dir"], policy=policy)
    assert stage_assets(kept, art, static=False, policy=policy, into_assets=True) == []
    assert kept[0].skipped.startswith("copy failed")
    assert list(outside.iterdir()) == []


def test_generation_kickoff_names_the_assets_path(tmp_path):
    src = _png(tmp_path / "u" / "logo.png")
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    stage_assets(kept, art, static=False, into_assets=True)
    text = render_for_generation(kept)
    assert '<img src="assets/logo.png">' in text and "not embedded" in text


# ── the orchestrator follows the flag ─────────────────────────────────


@pytest.mark.parametrize("multi_file", [False, True])
def test_stage_step_follows_the_flag(tmp_path, multi_file):
    src = _png(tmp_path / "u" / "logo.png")
    art = tmp_path / "art"
    art.mkdir()
    st = _state(tmp_path, art, multi_file=multi_file)
    st.attachments, _ = resolve_attachments([str(src)], workspace=tmp_path)
    orchestrator._stage_attachments(st)
    assert st.files_written == (["assets/logo.png"] if multi_file else ["logo.png"])


@pytest.mark.parametrize("multi_file", [False, True])
def test_embed_step_follows_the_flag(tmp_path, multi_file):
    src = _png(tmp_path / "u" / "logo.png")
    art = tmp_path / "art"
    art.mkdir()
    st = _state(tmp_path, art, multi_file=multi_file)
    st.attachments, _ = resolve_attachments([str(src)], workspace=tmp_path)
    orchestrator._stage_attachments(st)
    ref = st.attachments[0].staged
    page = art / "index.html"
    page.write_text(f'<html><body><img src="{ref}"></body></html>')
    orchestrator._embed_attachments(st, page)
    html = page.read_text()
    if multi_file:
        assert f'src="{ref}"' in html and "data:" not in html
    else:
        assert 'src="data:image/png;base64,' in html


# ── security review of #964 ───────────────────────────────────────────


def test_staging_never_replaces_a_file_already_in_assets(tmp_path):
    """Review item 11: a model-written file or an earlier attachment keeps its bytes."""
    src = _png(tmp_path / "u" / "logo.png", b"new")
    art = tmp_path / "art"
    (art / "assets").mkdir(parents=True)
    (art / "assets" / "LOGO.png").write_bytes(b"the model's own logo")
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False, into_assets=True) == ["assets/logo-2.png"]
    assert (art / "assets" / "LOGO.png").read_bytes() == b"the model's own logo"


def test_staging_the_same_file_again_reuses_its_name(tmp_path):
    src = _png(tmp_path / "u" / "logo.png", b"same")
    art = tmp_path / "art"
    art.mkdir()
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False, into_assets=True) == ["assets/logo.png"]
    again, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(again, art, static=False, into_assets=True) == ["assets/logo.png"]
    assert sorted(p.name for p in (art / "assets").iterdir()) == ["logo.png"]


@pytest.mark.skipif(sys.platform == "win32", reason="links differ on Windows")
def test_without_a_policy_a_linked_assets_folder_or_name_is_refused(tmp_path):
    src = _png(tmp_path / "u" / "logo.png")
    outside = tmp_path / "outside"
    outside.mkdir()
    art = tmp_path / "art"
    art.mkdir()
    (art / "assets").symlink_to(outside, target_is_directory=True)
    kept, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept, art, static=False, into_assets=True) == []
    assert list(outside.iterdir()) == []

    art2 = tmp_path / "art2"
    (art2 / "assets").mkdir(parents=True)
    victim = tmp_path / "victim.png"
    victim.write_bytes(b"theirs")
    (art2 / "assets" / "logo.png").symlink_to(victim)
    kept2, _ = resolve_attachments([str(src)], workspace=tmp_path)
    assert stage_assets(kept2, art2, static=False, into_assets=True) == ["assets/logo-2.png"]
    assert victim.read_bytes() == b"theirs"
