"""Hints after a cell that could not write under the shared artifacts root."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.tools.artifact_staging import cell_hint_lines
from tests import _read_only_helpers
from tests._read_only_helpers import deny_writes

shared, staging = _read_only_helpers.shared, _read_only_helpers.staging


def _erofs(path: Path) -> str:
    return (
        "Traceback (most recent call last):\n  File \"<cell>\", line 1, in <module>\n"
        f"OSError: [Errno 30] Read-only file system: '{path}'"
    )


def _enoent(path: Path) -> str:
    return f"FileNotFoundError: [Errno 2] No such file or directory: '{path}'"


def _read_only_line(slug: str, *, offer: bool = True) -> str:
    line = f"`{slug}` is read-only for you: you can read its files but not change them."
    if not offer:
        return line
    return f"{line} If the user wants it changed, say so and offer to build a copy as a new artifact."


def _create_line(slug: str) -> str:
    return (
        f"There is no artifact `{slug}`. To read an existing one, check its slug with list_artifacts first; to "
        "make a new one, register it with create_artifact and write its files under the folder it returns."
    )


def test_a_write_into_a_read_only_artifact_gets_the_read_only_hint(shared, monkeypatch):
    slug = ArtifactStore(shared).create(name="Theirs", description="d", type="html-app").slug
    deny_writes(monkeypatch, shared / slug)

    assert cell_hint_lines(ArtifactStore(shared), _erofs(shared / slug / "index.html")) == [
        _read_only_line(slug, offer=False)
    ]


def test_a_new_folder_under_the_read_only_root_gets_the_create_hint(shared, staging):
    store = ArtifactStore(shared, staging_root=staging)

    assert cell_hint_lines(store, _erofs(shared / "my-report")) == [_create_line("my-report")]


def test_a_write_into_a_missing_folder_gets_the_create_hint(shared, staging):
    store = ArtifactStore(shared, staging_root=staging)

    assert cell_hint_lines(store, _enoent(shared / "my-report" / "index.html")) == [_create_line("my-report")]


def test_without_staging_a_missing_folder_gets_no_hint(shared):
    store = ArtifactStore(shared)

    assert cell_hint_lines(store, _enoent(shared / "my-report" / "index.html")) == []
    assert cell_hint_lines(store, _erofs(shared / "my-report")) == []


def test_a_missing_file_inside_an_existing_artifact_gets_no_hint(shared, staging):
    slug = ArtifactStore(shared).create(name="Mine", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)

    assert cell_hint_lines(store, _enoent(shared / slug / "data" / "x.csv")) == []


def _moved_line(shared: Path, slug: str) -> str:
    return (
        f"`{slug}` was already saved to the project, and writes to its staging folder are not saved; "
        f"write under {shared}/{slug}"
    )


def test_a_write_by_a_moved_artifacts_staging_path_gets_the_moved_hint(shared, staging):
    slug = ArtifactStore(shared).create(name="Sales", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)
    stamps: dict[str, int] = {}
    (staging / slug).mkdir(parents=True)
    (staging / slug / "index.html").write_text("<p>v2</p>", encoding="utf-8")

    assert cell_hint_lines(store, "", stamps) == [_moved_line(shared, slug)]
    # The next cell leaves the folder as it is: the hint is not repeated.
    assert cell_hint_lines(store, "", stamps) == []


def test_a_cells_copy_of_a_shared_artifact_gets_the_moved_hint(shared, staging):
    import shutil

    slug = ArtifactStore(shared).create(name="Sales", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)
    shutil.copytree(shared / slug, staging / slug)
    (staging / slug / "index.html").write_text("<p>v2</p>", encoding="utf-8")

    assert cell_hint_lines(store, "", {}) == [_moved_line(shared, slug)]


def test_a_failed_write_by_a_moved_artifacts_staging_path_gets_the_moved_hint(shared, staging):
    slug = ArtifactStore(shared).create(name="Sales", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)

    assert cell_hint_lines(store, _enoent(staging / slug / "index.html")) == [_moved_line(shared, slug)]


def test_a_staged_artifacts_own_folder_gets_no_moved_hint(shared, staging):
    store = ArtifactStore(shared, staging_root=staging)
    slug = store.create(name="New", description="d", type="html-app").slug
    (staging / slug / "index.html").write_text("<p>v1</p>", encoding="utf-8")

    assert cell_hint_lines(store, "", {}) == []


def test_a_staging_folder_of_a_slug_the_project_does_not_have_gets_no_moved_hint(shared, staging):
    store = ArtifactStore(shared, staging_root=staging)
    (staging / "stray-1").mkdir(parents=True)

    assert cell_hint_lines(store, "", {}) == []


def test_other_errors_and_other_paths_get_no_hint(shared, staging, tmp_path):
    store = ArtifactStore(shared, staging_root=staging)

    assert cell_hint_lines(store, "ValueError: bad value") == []
    assert cell_hint_lines(store, _erofs(tmp_path / "elsewhere" / "x")) == []
    assert cell_hint_lines(store, "") == []
    assert cell_hint_lines(None, _erofs(shared / "x")) == []


async def test_the_hint_reaches_the_cells_lint_block(shared, staging):
    from anton.core.tools.tool_handlers import (
        cell_content_with_lint,
        check_cell_artifacts,
        resolve_artifact_store,
        snapshot_existing_artifacts,
    )
    from tests.test_artifact_turn_tracking import FakeSession

    session = FakeSession(shared)
    session._artifact_staging_root = staging
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)

    lint = await check_cell_artifacts(session, store=store, before=before, cell_error=_erofs(shared / "my-report"))
    text = cell_content_with_lint("[error]\nOSError", lint, cell_ok=False)

    assert f"[artifact lint]\n{_create_line('my-report')}" in text


async def test_the_moved_hint_is_given_once_per_change_in_a_session(shared, staging):
    from anton.core.tools.tool_handlers import check_cell_artifacts, resolve_artifact_store, snapshot_existing_artifacts
    from tests.test_artifact_turn_tracking import FakeSession

    slug = ArtifactStore(shared).create(name="Sales", description="d", type="html-app").slug
    session = FakeSession(shared)
    session._artifact_staging_root = staging
    store = resolve_artifact_store(session)
    (staging / slug).mkdir(parents=True)
    (staging / slug / "index.html").write_text("<p>v2</p>", encoding="utf-8")

    first = await check_cell_artifacts(session, store=store, before=snapshot_existing_artifacts(store))
    second = await check_cell_artifacts(session, store=store, before=snapshot_existing_artifacts(store))

    assert first.messages[0] == _moved_line(shared, slug)
    assert _moved_line(shared, slug) not in second.messages


async def test_the_inline_exec_path_passes_the_cells_error(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from anton.core.backends.base import Cell
    from anton.core.llm.provider import StreamComplete
    from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict
    from tests.conftest import make_mock_llm
    from tests.test_streaming_exec_artifact_lint import _FakeAsyncIter, _scratchpad_exec_response, _text_response

    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    slug = ArtifactStore(workspace.artifacts_dir).create(name="Theirs", description="d", type="html-app").slug
    target = workspace.artifacts_dir / slug / "index.html"
    deny_writes(monkeypatch, workspace.artifacts_dir / slug)

    class _ReadOnlyPad:
        async def install_packages(self, packages):  # pragma: no cover - unused here
            return "nothing to install"

        async def execute_streaming(self, code, **kwargs):
            yield Cell(code=code, stdout="", stderr="", error=_erofs(target), description="write the page")

    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    calls = 0

    def plan_stream(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeAsyncIter([StreamComplete(response=_scratchpad_exec_response("Writing the page."))])
        return _FakeAsyncIter([StreamComplete(response=_text_response("Done."))])

    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))
    session._scratchpads.get_or_create = AsyncMock(return_value=_ReadOnlyPad())
    try:
        async for _ in session.turn_stream("update their page"):
            pass
        results = [m for m in session.history if m["role"] == "user" and isinstance(m["content"], list)]
        content = results[0]["content"][0]["content"]
    finally:
        await session.close()

    assert _read_only_line(slug, offer=False) in content


def _staged_line(staging: Path, slug: str) -> str:
    return f"`{slug}` is a new artifact: write its files under {staging}/{slug}"


@pytest.mark.parametrize("make_error", [_erofs, _enoent])
def test_a_write_into_a_staged_artifacts_shared_path_names_the_staging_folder(shared, staging, make_error):
    store = ArtifactStore(shared, staging_root=staging)
    slug = store.create(name="New", description="d", type="html-app").slug

    assert cell_hint_lines(store, make_error(shared / slug / "index.html")) == [_staged_line(staging, slug)]


def test_one_unreadable_staging_folder_keeps_the_other_hints(shared, staging, monkeypatch):
    from anton.core.tools import artifact_staging

    slug = ArtifactStore(shared).create(name="Sales", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)
    (staging / slug).mkdir(parents=True)

    real = os.lstat

    def lstat(path, *args, **kwargs):
        if Path(path) == staging / slug:
            raise OSError(5, "I/O error")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(artifact_staging.os, "lstat", lstat)
    mine = ArtifactStore(shared).create(name="Theirs", description="d", type="html-app").slug
    deny_writes(monkeypatch, shared / mine)

    assert cell_hint_lines(store, _erofs(shared / mine / "index.html"), {}) == [_read_only_line(mine)]


def _too_large_line(slug: str, reason: str) -> str:
    return (
        f"`{slug}` has {reason} and will not be saved to the project at the end of this turn. "
        "Remove files it does not need before you report it built."
    )


def test_a_staged_artifact_past_the_file_limit_is_reported_once_while_too_large(shared, staging, monkeypatch):
    from anton.core.tools import artifact_staging

    monkeypatch.setattr(artifact_staging, "COMMIT_MAX_FILES", 3)
    store = ArtifactStore(shared, staging_root=staging)
    slug = store.create(name="Big", description="d", type="html-app").slug
    stamps: dict[str, int] = {}
    # create() writes metadata.json and README.md; a protected name is not counted.
    (staging / slug / "index.html").write_text("<p>v1</p>", encoding="utf-8")
    (staging / slug / ".revisions").mkdir()
    (staging / slug / ".revisions" / "r1").write_text("x", encoding="utf-8")
    assert cell_hint_lines(store, "", stamps) == []

    (staging / slug / "data.csv").write_text("a,b", encoding="utf-8")
    line = _too_large_line(slug, "more than 3 files")
    assert cell_hint_lines(store, "", stamps) == [line]
    assert cell_hint_lines(store, "", stamps) == []

    (staging / slug / "data.csv").unlink()
    assert cell_hint_lines(store, "", stamps) == []
    (staging / slug / "data.csv").write_text("a,b", encoding="utf-8")
    assert cell_hint_lines(store, "", stamps) == [line]


def test_a_staged_artifact_past_the_byte_limit_is_reported(shared, staging, monkeypatch):
    from anton.core.tools import artifact_staging

    monkeypatch.setattr(artifact_staging, "COMMIT_MAX_BYTES", 3 << 20)
    store = ArtifactStore(shared, staging_root=staging)
    slug = store.create(name="Big", description="d", type="html-app").slug
    with open(staging / slug / "data.bin", "wb") as handle:
        handle.truncate((3 << 20) + 1)

    assert cell_hint_lines(store, "", {}) == [_too_large_line(slug, "more than 3 MiB of files")]


def test_without_staging_no_size_is_checked(shared):
    store = ArtifactStore(shared)
    slug = store.create(name="Big", description="d", type="html-app").slug
    with open(shared / slug / "data.bin", "wb") as handle:
        handle.truncate(4 << 20)

    assert cell_hint_lines(store, "", {}) == []


def test_a_cells_copy_of_a_read_only_artifact_gets_the_read_only_moved_hint(shared, staging, monkeypatch):
    import shutil

    slug = ArtifactStore(shared).create(name="Theirs", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)
    shutil.copytree(shared / slug, staging / slug)
    deny_writes(monkeypatch, shared / slug)

    assert cell_hint_lines(store, "", {}) == [
        f"`{slug}` is read-only for you, and writes to its staging folder are not saved. If the user "
        "wants it changed, say so and offer to build a copy as a new artifact."
    ]


def test_a_chained_error_naming_a_writable_artifact_first_gets_no_read_only_hint(shared, staging, monkeypatch):
    store = ArtifactStore(shared, staging_root=staging)
    mine = ArtifactStore(shared).create(name="Mine", description="d", type="html-app").slug
    theirs = ArtifactStore(shared).create(name="Theirs", description="d", type="html-app").slug
    deny_writes(monkeypatch, shared / theirs)
    error = (
        f"OSError: [Errno 18] Invalid cross-device link: '{shared / mine / 'a.png'}' -> '{shared / theirs}'\n"
        "During handling of the above exception, another exception occurred:\n"
        f"{_erofs(shared / theirs / 'a.png')}"
    )

    assert _read_only_line(mine) not in cell_hint_lines(store, error, {})
