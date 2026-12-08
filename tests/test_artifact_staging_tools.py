"""Artifact tools and cells with a staging area."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from anton.core.artifacts.staging import StagingArea
from anton.core.artifacts.staging_contract import STAGING_ENV
from anton.core.tools.tool_handlers import resolve_artifact_store
from tests.test_artifact_turn_tracking import FakeSession


@pytest.fixture
def root(tmp_path: Path) -> Path:
    shared = tmp_path / "shared"
    shared.mkdir()
    return shared


@pytest.fixture
def staging(tmp_path: Path) -> StagingArea:
    return StagingArea(tmp_path / "ws" / ".anton" / "artifact-staging")


@pytest.fixture
def session(root: Path, staging: StagingArea) -> FakeSession:
    built = FakeSession(root)
    built._artifact_staging = staging
    built._artifact_committer = None
    return built


def test_the_sessions_store_uses_its_staging_area(session, staging):
    store = resolve_artifact_store(session)
    assert store.staging is staging


def test_a_session_without_staging_gets_the_store_as_before(root):
    assert resolve_artifact_store(FakeSession(root)).staging is None


def _cloud_session(tmp_path, monkeypatch, **fields):
    from tests.test_foreign_artifacts import _cloud_session as build

    return build(tmp_path, monkeypatch, **fields)


def _no_staging_env(monkeypatch):
    """`delenv` of an unset variable records nothing, so the builder's own
    `os.environ[...] =` would outlive the test; set it first so monkeypatch restores it."""
    monkeypatch.setenv(STAGING_ENV, "unset")
    monkeypatch.delenv(STAGING_ENV)


async def test_a_cloud_turn_with_staging_stages_in_its_workspace(tmp_path, monkeypatch):
    _no_staging_env(monkeypatch)
    built = _cloud_session(tmp_path, monkeypatch, artifact_staging=True)

    assert built._artifact_staging.root == tmp_path.resolve() / ".anton" / "artifact-staging"
    assert os.environ[STAGING_ENV] == str(built._artifact_staging.root)


async def test_a_cloud_turn_without_staging_has_none(tmp_path, monkeypatch):
    _no_staging_env(monkeypatch)
    built = _cloud_session(tmp_path, monkeypatch)

    assert built._artifact_staging is None
    assert STAGING_ENV not in os.environ


async def test_the_entrypoint_acknowledges_staging_once():
    from anton.cloud_turn import __main__ as entry

    lines: list[dict] = []
    entry.acknowledge_staging(lines.append, staging=True)
    entry.acknowledge_staging(lines.append, staging=False)

    assert lines == [{"kind": "progress", "phase": "artifact_staging", "message": ""}]


import json

from anton.core.tools.progress import ToolProgress
from anton.core.tools.registry import ToolOutcome


class RecordingCommitter:
    def __init__(self, lines=(), status="saved"):
        self.lines = list(lines)
        self.status = status
        self.calls: list[list[str]] = []

    async def commit(self, store, slugs):
        from anton.core.artifacts.staging import CommitReport

        self.calls.append(list(slugs))
        return CommitReport(list(self.lines), {slug: self.status for slug in slugs})


async def _collect(result):
    items = []
    if hasattr(result, "__aiter__"):
        async for item in result:
            items.append(item)
    else:
        items.append(await result)
    return items


async def test_committing_sends_after_the_last_result_and_appends_its_lines(session, staging):
    from anton.core.tools.artifact_staging import committing

    session._artifact_committer = RecordingCommitter(["Not saved: 'X' has no owner, so it can't be changed here."])
    order = []

    async def handler(sess, tc_input):
        yield ToolProgress(text="working")
        order.append("handler done")
        yield ToolOutcome(content="Done.", ok=True)

    items = await _collect(committing(handler)(session, {}))

    assert isinstance(items[0], ToolProgress)
    assert items[-1].content == "Done.\n\nNot saved: 'X' has no owner, so it can't be changed here."
    assert session._artifact_committer.calls == [[]]


async def test_committing_wraps_a_coroutine_handler_and_a_text_result(session):
    from anton.core.tools.artifact_staging import committing

    session._artifact_committer = RecordingCommitter(["line"])

    async def handler(sess, tc_input):
        return "Updated."

    assert await _collect(committing(handler)(session, {})) == ["Updated.\n\nline"]


async def test_committing_leaves_the_result_alone_without_lines(session):
    from anton.core.tools.artifact_staging import committing

    session._artifact_committer = None

    async def handler(sess, tc_input):
        return ToolOutcome(content=[{"type": "text", "text": "a"}], ok=True)

    (result,) = await _collect(committing(handler)(session, {}))
    assert result.content == [{"type": "text", "text": "a"}]


def test_lines_go_into_a_json_result_as_a_field():
    from anton.core.tools.artifact_staging import with_lines

    result = with_lines(ToolOutcome(content=json.dumps({"status": "generated"}), ok=True), ["Not saved: x"])

    assert json.loads(result.content) == {"status": "generated", "not_saved": ["Not saved: x"]}


async def test_update_artifact_reports_a_document_it_cannot_check_out(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.tool_defs import UPDATE_ARTIFACT_METADATA_TOOL

    slug = ArtifactStore(root).create(name="Doc", description="d", type="document").slug
    (root / slug / "doc.cdoc.json").write_text("{}")

    (outcome,) = await _collect(UPDATE_ARTIFACT_METADATA_TOOL.handler(session, {"slug": slug, "primary": "x"}))

    assert outcome.ok is False and outcome.reason == "checkout_document"


@pytest.mark.parametrize("tool", ["update", "generate", "edit", "checkout"])
async def test_early_refusal_with_staging_copies_nothing(session, root, staging, tool):
    import importlib

    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.edit_artifact import handle_edit_artifact
    from anton.core.tools.tool_handlers import handle_generate_artifact, handle_update_artifact_metadata

    slug = ArtifactStore(root).create(name="Theirs", description="d", type="html-app", primary="index.html").slug
    session._foreign_artifacts = frozenset({slug})
    staging_tools = importlib.import_module("anton.core.tools.artifact_staging")
    calls = {
        "update": lambda: handle_update_artifact_metadata(session, {"slug": slug, "primary": "x"}),
        "generate": lambda: handle_generate_artifact(session, {
            "slug": slug, "user_request": "r", "agent_understanding": "u", "user_language": "English"}),
        "edit": lambda: handle_edit_artifact(session, {"slug": slug, "task": "t"}),
        "checkout": lambda: staging_tools.handle_checkout_artifact(session, {"slug": slug}),
    }

    items = await _collect(calls[tool]())

    assert any("Nothing was changed: 'Theirs' belongs to another member" in str(getattr(i, "content", i)) for i in items)
    assert not staging.is_marked(slug) and not (staging.root / slug).exists()


async def test_update_artifact_writes_the_staged_copy_and_commits(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.tool_defs import UPDATE_ARTIFACT_METADATA_TOOL

    slug = ArtifactStore(root).create(name="Mine", description="d", type="dataset").slug
    before = (root / slug / "metadata.json").read_bytes()
    session._artifact_committer = RecordingCommitter()

    await _collect(UPDATE_ARTIFACT_METADATA_TOOL.handler(session, {"slug": slug, "primary": "data.csv"}))

    assert (root / slug / "metadata.json").read_bytes() == before
    assert json.loads((staging.root / slug / "metadata.json").read_text())["primary"] == "data.csv"
    assert session._artifact_committer.calls == [[slug]]


async def test_generate_artifact_checks_out_an_existing_slug_before_it_runs(session, root, staging, monkeypatch):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools import tool_handlers

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>v1</p>")
    seen = {}

    async def fake_generate(*args, **kwargs):
        seen["folder"] = Path(kwargs["artifact_path"])
        return {"status": "generated"}

    monkeypatch.setattr("anton.core.tools.generate_artifact.generate", fake_generate)
    await _collect(tool_handlers.handle_generate_artifact(session, {
        "slug": slug, "user_request": "r", "agent_understanding": "u", "user_language": "English",
    }))

    assert staging.is_marked(slug)
    assert seen["folder"] == staging.root / slug


async def test_checkout_artifact_returns_the_writable_folder_and_its_files(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import handle_checkout_artifact

    slug = ArtifactStore(root).create(name="Sales", description="d", type="dataset", primary="data.csv").slug
    (root / slug / "data.csv").write_text("a,b")
    os.symlink(root / slug / "data.csv", root / slug / "latest.csv")

    outcome = await handle_checkout_artifact(session, {"slug": slug})

    assert outcome.ok
    assert str(staging.root / slug) in outcome.content
    assert "primary: data.csv" in outcome.content and "data.csv" in outcome.content
    assert "latest.csv" in outcome.content and "links and special files" in outcome.content
    assert staging.is_marked(slug)


async def test_checkout_artifact_refuses_another_members_artifact_before_copying(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import handle_checkout_artifact

    slug = ArtifactStore(root).create(name="Theirs", description="d", type="dataset").slug
    session._foreign_artifacts = frozenset({slug})

    outcome = await handle_checkout_artifact(session, {"slug": f"./{slug}"})

    assert not outcome.ok and outcome.reason == "artifact_read_only"
    assert outcome.content == "Nothing was changed: 'Theirs' belongs to another member and is read-only for you. You can read it."
    assert not staging.is_marked(slug)


@pytest.mark.parametrize("prepare, reason", [
    (lambda root, slug: (root / slug / "doc.cdoc.json").write_text("{}"), "checkout_document"),
    (None, "artifact_not_found"),
])
async def test_checkout_artifact_refusals(session, root, prepare, reason):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import handle_checkout_artifact

    slug = ArtifactStore(root).create(name="Doc", description="d", type="document").slug
    if prepare is not None:
        prepare(root, slug)
    else:
        slug = "missing-00000000"

    outcome = await handle_checkout_artifact(session, {"slug": slug})

    assert not outcome.ok and outcome.reason == reason


async def test_checkout_artifact_needs_a_staging_area(root):
    from anton.core.tools.artifact_staging import handle_checkout_artifact

    outcome = await handle_checkout_artifact(FakeSession(root), {"slug": "x"})

    assert not outcome.ok and outcome.reason == "store_unavailable"


async def test_a_staging_turn_offers_checkout_and_the_rule(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _STAGING_RULE

    _no_staging_env(monkeypatch)
    built = _cloud_session(tmp_path, monkeypatch, artifact_staging=True)

    names = {tool["name"] for tool in built._build_tools()}
    assert "checkout_artifact" in names
    assert _STAGING_RULE in await built._build_system_prompt()


async def test_a_turn_without_staging_has_neither(tmp_path, monkeypatch):
    from anton.cloud_turn.session import _STAGING_RULE

    built = _cloud_session(tmp_path, monkeypatch)

    assert "checkout_artifact" not in {tool["name"] for tool in built._build_tools()}
    assert _STAGING_RULE not in await built._build_system_prompt()


async def test_a_new_turn_keeps_what_an_earlier_turn_left_in_staging(tmp_path, monkeypatch):
    _no_staging_env(monkeypatch)
    leftover = tmp_path / ".anton" / "artifact-staging"
    (leftover / "old-1").mkdir(parents=True)
    (leftover / ".manifest").mkdir()
    (leftover / ".manifest" / "old-1").write_text("")

    built = _cloud_session(tmp_path, monkeypatch, artifact_staging=True)

    assert built._artifact_staging.marked_slugs() == ["old-1"]
    assert (leftover / "old-1").is_dir()


@pytest.mark.parametrize("status, opens", [("saved", True), ("unchanged", True), ("failed", False), ("refused", False)])
async def test_the_gate_opens_only_when_the_edit_reached_the_shared_folder(session, root, staging, status, opens):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import commit_gate
    from anton.core.tools.tool_handlers import resolve_artifact_store

    slug = ArtifactStore(root).create(name="P", description="d", type="html-app").slug
    store = resolve_artifact_store(session)
    store.checkout(slug)
    session._artifact_committer = RecordingCommitter(["Not saved: x"], status=status)
    lines: list[str] = []
    gate = commit_gate(session, store, lines)

    assert await gate(slug) is opens
    assert await gate(slug) is opens
    assert lines == ["Not saved: x"]


async def test_a_gate_without_a_committer_stays_closed(session, root, staging):
    from anton.core.tools.artifact_staging import commit_gate
    from anton.core.tools.tool_handlers import resolve_artifact_store

    session._artifact_committer = None

    assert await commit_gate(session, resolve_artifact_store(session), [])("p-1") is False


async def test_a_closed_gate_makes_the_preview_check_unverified_without_asking():
    from anton.core.artifact_editor.checkers import PreviewChecker

    asked = []

    async def ask(slug, timeout_s):
        asked.append(slug)
        return {"status": "passed"}

    async def closed(slug):
        return False

    result = await PreviewChecker(ask, slug="p-1", before_ask=closed).check(None, ["index.html"])

    assert result.status == "unverified" and asked == []
    assert "did not reach the shared folder" in result.note


async def test_the_commit_runs_before_the_checks_timeout_starts(monkeypatch):
    from anton.core.artifact_editor import checkers

    order: list[str] = []
    real_wait_for = checkers.asyncio.wait_for

    async def recording_wait_for(aw, timeout):
        order.append("wait_for")
        return await real_wait_for(aw, timeout)

    async def gate(slug):
        order.append("commit")
        return True

    async def ask(slug, timeout_s):
        return {"status": "passed"}

    monkeypatch.setattr(checkers.asyncio, "wait_for", recording_wait_for)
    result = await checkers.PreviewChecker(ask, slug="p-1", before_ask=gate).check(None, [])

    assert order == ["commit", "wait_for"] and result.status == "passed"


async def test_edit_artifact_commits_after_it_restores_the_files(session, root, staging, monkeypatch):
    from anton.core.artifact_editor import editor as editor_mod
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.edit_artifact import _tool

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<html><body><p>v1</p></body></html>")
    commits: list[str] = []

    class Committer:
        async def commit(self, store, slugs):
            from anton.core.artifacts.staging import CommitReport

            assert slug in slugs and store.folder_for(slug) == staging.root / slug
            commits.append((store.folder_for(slug) / "index.html").read_text())
            return CommitReport([], {s: "saved" for s in slugs})

    class FakeEditor:
        def __init__(self, ws, *args, **kwargs):
            self.ws = ws

        async def edit(self, task):
            page = Path(self.ws.folder) / "index.html"
            original = page.read_text()
            page.write_text("<html><body><p>broken</p></body></html>")
            page.write_text(original)
            return editor_mod.Outcome("restored", reply="", check=None, error="could not apply")

    session._artifact_committer = Committer()
    monkeypatch.setattr(editor_mod, "ArtifactEditor", FakeEditor)
    session._llm = object()

    items = await _collect(_tool().handler(session, {"slug": slug, "task": "make it blue"}))

    assert items[-1].ok is False
    assert commits and commits[-1] == "<html><body><p>v1</p></body></html>"
    assert (root / slug / "index.html").read_text() == "<html><body><p>v1</p></body></html>"


async def test_edit_artifact_edits_the_checked_out_copy(session, root, staging, monkeypatch):
    from anton.core.artifacts import ArtifactStore
    from anton.core.artifact_editor import workspace as editor_workspace
    from anton.core.tools.edit_artifact import handle_edit_artifact

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>v1</p>")
    seen = {}

    class Stop(ValueError):
        pass

    def fake_workspace(folder, **kwargs):
        seen["folder"] = Path(folder)
        raise Stop("stop here")

    monkeypatch.setattr(editor_workspace, "ArtifactWorkspace", fake_workspace)
    outcome = await _collect(handle_edit_artifact(session, {"slug": slug, "task": "make it blue"}))

    assert seen["folder"] == staging.root / slug
    assert staging.is_marked(slug)
    assert outcome[-1].ok is False


async def test_edit_artifact_gives_the_preview_check_a_commit_gate(session, root, staging, monkeypatch):
    from anton.core.artifact_editor import checkers
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.edit_artifact import handle_edit_artifact

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>v1</p>")
    seen = {}

    class Stop(Exception):
        pass

    def capturing(kind, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(checkers, "select_checker", capturing)
    with pytest.raises(Stop):
        await _collect(handle_edit_artifact(session, {"slug": slug, "task": "t"}))

    assert callable(seen.get("preview_gate"))


async def test_edit_artifact_refuses_a_document_before_editing(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.edit_artifact import handle_edit_artifact

    slug = ArtifactStore(root).create(name="Doc", description="d", type="html-app", primary="index.html").slug
    (root / slug / "doc.cdoc.json").write_text("{}")

    (outcome,) = await _collect(handle_edit_artifact(session, {"slug": slug, "task": "t"}))

    assert outcome.ok is False and outcome.reason == "checkout_document"
    assert not staging.is_marked(slug)


async def test_a_read_only_write_gets_a_checkout_hint(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    slug = ArtifactStore(root).create(name="Sales", description="d", type="dataset").slug
    error = f"OSError: [Errno 30] Read-only file system: '{root / slug / 'data.csv'}'"

    lines = await after_cell_lines(session, resolve_artifact_store(session), cell_error=error)

    assert lines == [f"`{slug}` is read-only here: call checkout_artifact(\"{slug}\") and write to the folder "
                     "it returns."]


async def test_a_missing_staged_path_gets_a_checkout_hint(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    slug = ArtifactStore(root).create(name="Sales", description="d", type="dataset").slug
    error = f"FileNotFoundError: [Errno 2] No such file or directory: '{staging.root / slug / 'data.csv'}'"

    lines = await after_cell_lines(session, resolve_artifact_store(session), cell_error=error)

    assert lines == [f"`{slug}` is not checked out in this turn: call checkout_artifact(\"{slug}\") and write "
                     "to the folder it returns."]


async def test_a_write_to_an_unknown_artifact_points_at_create(session, root, staging):
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    error = f"OSError: [Errno 30] Read-only file system: '{root / 'nope-1' / 'x'}'"

    lines = await after_cell_lines(session, resolve_artifact_store(session), cell_error=error)

    assert lines == ["There is no artifact `nope-1`: register a new one with create_artifact and write to the "
                     "folder it returns."]


async def test_a_folder_a_cell_made_in_staging_is_removed(session, root, staging):
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    (staging.root / "stray-1").mkdir(parents=True)
    (staging.root / "stray-1" / "x.csv").write_text("a")
    (staging.root / ".manifest").mkdir()

    lines = await after_cell_lines(session, resolve_artifact_store(session), cell_error="")

    assert not (staging.root / "stray-1").exists()
    assert (staging.root / ".manifest").is_dir()
    assert lines == ["`stray-1` in the staging folder was not checked out, so anton removed it. Call "
                     "checkout_artifact(\"stray-1\") (or create_artifact for a new artifact) and write to the "
                     "folder it returns."]


async def test_after_a_cell_the_commit_comes_last(session, root, staging, monkeypatch):
    from anton.core.tools import tool_handlers

    order: list[str] = []

    class Committer:
        async def commit(self, store, slugs):
            order.append("commit")
            from anton.core.artifacts.staging import CommitReport

            return CommitReport()

    def fake_lint(store, before, **kwargs):
        order.append("lint")
        return tool_handlers.ArtifactLint()

    session._artifact_committer = Committer()
    monkeypatch.setattr(tool_handlers, "lint_changed_artifact_files", fake_lint)
    store = tool_handlers.resolve_artifact_store(session)

    await tool_handlers.check_cell_artifacts(session, store=store, before={}, cell_error="")

    assert order == ["lint", "commit"]


async def test_a_staged_copy_a_cell_deleted_is_dropped_not_sent_as_deletions(session, root, staging):
    import shutil

    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    slug = ArtifactStore(root).create(name="Sales", description="d", type="dataset").slug
    (root / slug / "data.csv").write_text("a,b")
    store = resolve_artifact_store(session)
    shutil.rmtree(store.checkout(slug).folder)
    committer = RecordingCommitter()
    session._artifact_committer = committer

    lines = await after_cell_lines(session, store, cell_error="")

    assert not staging.is_marked(slug)
    assert committer.calls == [[]]
    assert lines == [f"`{slug}` lost its checked-out folder in this cell, so nothing in it was saved. Call "
                     f"checkout_artifact(\"{slug}\") to start again from the saved version."]
    assert (root / slug / "data.csv").read_text() == "a,b"


async def test_a_cell_that_removed_only_metadata_keeps_its_work(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    slug = ArtifactStore(root).create(name="Sales", description="d", type="dataset").slug
    store = resolve_artifact_store(session)
    folder = store.checkout(slug).folder
    (folder / "data.csv").write_text("new")
    (folder / "metadata.json").unlink()

    lines = await after_cell_lines(session, store, cell_error="")

    assert lines == [] and staging.is_marked(slug)
    assert (folder / "metadata.json").is_file() and (folder / "data.csv").read_text() == "new"


async def test_a_shared_artifact_changed_during_a_cell_is_not_checked_out(session, root, staging):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.tool_handlers import resolve_artifact_store, snapshot_existing_artifacts, track_edits_since

    slug = ArtifactStore(root).create(name="Theirs", description="d", type="html-app").slug
    store = resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / slug / "state.json").write_text("{}")  # the preview writes it during the cell
    after = snapshot_existing_artifacts(store)

    track_edits_since(session, store, before, after=after)

    assert not staging.is_marked(slug) and slug not in session._artifacts_touched


async def test_a_stray_file_or_bad_name_in_staging_does_not_stop_the_commit(session, root, staging):
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    staging.root.mkdir(parents=True)
    (staging.root / "notes.txt").write_text("x")
    (staging.root / "a\\b").mkdir()
    committer = RecordingCommitter()
    session._artifact_committer = committer

    await after_cell_lines(session, resolve_artifact_store(session), cell_error="")

    assert committer.calls == [[]]
    assert (staging.root / "notes.txt").exists()


async def test_a_page_held_back_is_what_the_commit_sends(session, root, staging, monkeypatch):
    from anton.core.artifacts import ArtifactStore, page_copies
    from anton.core.tools import tool_handlers
    from anton.core.tools.tool_handlers import PageKey

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>held</p>")
    store = tool_handlers.resolve_artifact_store(session)
    folder = store.checkout(slug).folder
    (folder / "index.html").write_text("<p>broken by this cell</p>")
    seen = []

    class HeldPages:
        captured = True

        def put_held_back(self, keys, store):
            (folder / "index.html").write_text("<p>held</p>")
            return frozenset(keys)

        def record(self, *args, **kwargs):
            pass

        def hold(self, *args, **kwargs):
            pass

    class Committer:
        async def commit(self, store, slugs):
            from anton.core.artifacts.staging import CommitReport

            seen.append((folder / "index.html").read_text())
            return CommitReport()

    monkeypatch.setattr(page_copies, "turn_pages_of", lambda session: HeldPages())
    session._out_of_repairs = {PageKey(slug=slug, page="index.html")}
    session._artifact_committer = Committer()

    await tool_handlers.check_cell_artifacts(session, store=store, before={}, cell_error="")

    assert seen == ["<p>held</p>"]


async def test_a_shared_page_changed_during_a_cell_is_not_checked_or_put_back(session, root, staging, monkeypatch):
    from anton.core.artifacts import ArtifactStore, page_copies
    from anton.core.tools import tool_handlers
    from anton.core.tools.tool_handlers import PageKey, snapshot_existing_artifacts

    slug = ArtifactStore(root).create(name="Theirs", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>old</p>")
    store = tool_handlers.resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / slug / "index.html").write_text("<p>edited by the owner</p>")
    seen: list[set[str]] = []
    held: list[object] = []
    relaunched: list[list[str]] = []

    def fake_lint(store, before, **kwargs):
        seen.append(set(before))
        return tool_handlers.ArtifactLint()

    class Pages:
        captured = True

        def put_held_back(self, keys, store):
            held.append(keys)
            return frozenset()

        def record(self, *args, **kwargs):
            pass

        def hold(self, *args, **kwargs):
            held.append("hold")

    from anton.core.artifacts import live_app_slots

    async def fake_relaunch(session, store, slugs):
        relaunched.append(list(slugs))
        return []

    monkeypatch.setattr(tool_handlers, "lint_changed_artifact_files", fake_lint)
    monkeypatch.setattr(page_copies, "turn_pages_of", lambda session: Pages())
    monkeypatch.setattr(live_app_slots, "live_apps_enabled", lambda: True)
    monkeypatch.setattr(live_app_slots, "relaunch_changed_apps", fake_relaunch)
    monkeypatch.setattr(tool_handlers, "cell_sandbox_of", lambda scratchpads: object())
    session._out_of_repairs = {PageKey(slug=slug, page="index.html")}

    lint = await tool_handlers.check_cell_artifacts(session, store=store, before=before, cell_error="")

    assert seen == [set()]
    assert held == [] or all(k != "hold" for k in held)
    assert relaunched in ([], [[]])
    assert lint.messages == []
    assert not staging.is_marked(slug)
    assert (root / slug / "index.html").read_text() == "<p>edited by the owner</p>"


async def test_without_staging_a_changed_page_is_still_checked(root, monkeypatch):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools import tool_handlers
    from anton.core.tools.tool_handlers import snapshot_existing_artifacts

    session = FakeSession(root)
    slug = ArtifactStore(root).create(name="Mine", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>old</p>")
    store = tool_handlers.resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    (root / slug / "index.html").write_text("<p>new</p>")
    seen: list[set[str]] = []

    def fake_lint(store, before, **kwargs):
        seen.append(set(before))
        return tool_handlers.ArtifactLint()

    monkeypatch.setattr(tool_handlers, "lint_changed_artifact_files", fake_lint)

    await tool_handlers.check_cell_artifacts(session, store=store, before=before, cell_error="")

    assert seen == [{slug}]


async def test_without_staging_a_cell_gets_no_staging_lines(root):
    from anton.core.tools.artifact_staging import after_cell_lines
    from anton.core.tools.tool_handlers import resolve_artifact_store

    session = FakeSession(root)
    error = f"OSError: [Errno 30] Read-only file system: '{root / 'x-1' / 'a'}'"

    assert await after_cell_lines(session, resolve_artifact_store(session), cell_error=error) == []


def test_a_checkout_after_a_lost_metadata_file_keeps_the_turns_edits(session, root, staging):
    from anton.core.artifacts import ArtifactStore

    slug = ArtifactStore(root).create(name="Sales", description="d", type="dataset").slug
    store = resolve_artifact_store(session)
    folder = store.checkout(slug).folder
    (folder / "data.csv").write_text("new")
    (folder / "metadata.json").unlink()

    assert store.checkout(slug).folder == folder  # e.g. TurnPages putting a page back

    assert (folder / "metadata.json").is_file() and (folder / "data.csv").read_text() == "new"


def _commit_metadata_change(session, root, staging, *, committed_base: str | None = None, committed: bytes | None = None):
    """Check out an artifact, change `primary`, and record the commit state the
    server writes after it saves that change. Returns the store, slug and folder."""
    import hashlib

    from anton.core.artifacts import ArtifactStore
    from anton.core.artifacts.staging_contract import BASE_DIRNAME, COMMITTED_DIRNAME, STATE_FORMAT_VERSION

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    store = resolve_artifact_store(session)
    folder = store.checkout(slug).folder
    store.update(slug, primary="other.html")
    staging.accept(slug, staging.changes(slug).stamps)
    if committed is None:
        base = (staging.root / BASE_DIRNAME / f"{slug}.json").read_bytes()
        committed = json.dumps({
            "version": STATE_FORMAT_VERSION,
            "base_sha256": committed_base or hashlib.sha256(base).hexdigest(),
            "files": {},
            "metadata": json.loads((folder / "metadata.json").read_text()),
        }).encode("ascii")
    (staging.root / COMMITTED_DIRNAME).mkdir(parents=True, exist_ok=True)
    (staging.root / COMMITTED_DIRNAME / f"{slug}.json").write_bytes(committed)
    (folder / "metadata.json").unlink()
    return store, slug, folder


def test_a_lost_metadata_file_comes_back_as_this_turn_committed_it(session, root, staging):
    from anton.core.tools.artifact_staging import _drop_lost_copies

    store, slug, folder = _commit_metadata_change(session, root, staging)

    assert _drop_lost_copies(store) == []

    assert json.loads((folder / "metadata.json").read_text())["primary"] == "other.html"


def test_a_checkout_after_a_lost_metadata_file_keeps_the_committed_metadata(session, root, staging):
    store, slug, folder = _commit_metadata_change(session, root, staging)

    assert store.checkout(slug).folder == folder

    assert json.loads((folder / "metadata.json").read_text())["primary"] == "other.html"


@pytest.mark.parametrize("committed_base, committed", [
    ("0" * 64, None),  # built on a copy the turn dropped
    (None, b"{not json"),
    (None, b"[]"),
    (None, json.dumps({"version": 99, "metadata": {}}).encode()),
])
def test_a_commit_state_for_another_base_or_unreadable_is_ignored(session, root, staging, committed_base, committed):
    from anton.core.tools.artifact_staging import _drop_lost_copies

    store, slug, folder = _commit_metadata_change(
        session, root, staging, committed_base=committed_base, committed=committed)

    _drop_lost_copies(store)

    assert json.loads((folder / "metadata.json").read_text())["primary"] == "index.html"


class _PadWithNoResult:
    """A non-streaming pad whose cell removes the staged copy and ends with no result."""

    def __init__(self, folder: Path, result) -> None:
        self.folder = folder
        self.result = result

    async def execute(self, code, **kwargs):
        import shutil

        shutil.rmtree(self.folder)
        return self.result


@pytest.mark.parametrize("result", [
    None,
    # What a pad that died returns from `execute`.
    "error-cell",
])
async def test_a_cell_with_no_result_outside_the_stream_drops_a_lost_staged_copy(tmp_path, root, staging, result):
    from unittest.mock import AsyncMock, MagicMock

    from anton.core.artifacts import ArtifactStore
    from anton.core.session import ChatSession, ChatSessionConfig
    from anton.core.tools.tool_handlers import handle_scratchpad
    from tests.conftest import make_mock_llm

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = root
    chat = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), workspace=workspace,
                                         artifact_staging_root=staging.root))
    if result == "error-cell":
        from anton.core.backends.base import Cell

        result = Cell(code="pass", stdout="", stderr="", error="No result produced.")
    chat._scratchpads.get_or_create = AsyncMock(
        return_value=_PadWithNoResult(resolve_artifact_store(chat).checkout(slug).folder, result))
    try:
        result = await handle_scratchpad(
            chat, {"action": "exec", "name": "main", "code": "pass"}, origin="page_builder")
    finally:
        await chat.close()

    assert not staging.is_marked(slug)
    assert "lost its checked-out folder" in str(result.content)


class _PadThatLosesTheCopy:
    """A pad whose cell removes the staged copy and ends with no result (a crash or a stop)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    async def execute_streaming(self, code, **kwargs):
        import shutil

        shutil.rmtree(self.folder)
        return
        yield


async def test_a_streamed_cell_with_no_result_still_drops_a_lost_staged_copy(tmp_path, root, staging):
    from unittest.mock import AsyncMock, MagicMock

    from anton.core.artifacts import ArtifactStore
    from anton.core.llm.provider import StreamComplete
    from anton.core.session import ChatSession, ChatSessionConfig
    from tests.conftest import make_mock_llm
    from tests.test_streaming_exec_artifact_lint import _FakeAsyncIter, _scratchpad_exec_response, _text_response

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>v1</p>")
    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = root
    llm = make_mock_llm()
    responses = iter([_scratchpad_exec_response("Edit"), _text_response("Done")])
    llm.plan_stream = lambda **kw: _FakeAsyncIter([StreamComplete(response=next(responses, _text_response("Done")))])
    chat = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace, artifact_staging_root=staging.root))
    pad = _PadThatLosesTheCopy(resolve_artifact_store(chat).checkout(slug).folder)
    chat._scratchpads.get_or_create = AsyncMock(return_value=pad)
    try:
        async for _ in chat.turn_stream("Edit the page"):
            pass
        results = [
            block["content"] for message in chat.history
            if message["role"] == "user" and isinstance(message["content"], list)
            for block in message["content"] if block.get("type") == "tool_result"
        ]
    finally:
        await chat.close()

    assert not staging.is_marked(slug)
    assert any("lost its checked-out folder" in str(content) for content in results)


async def test_without_staging_a_linked_artifact_folder_does_not_stop_the_other_pages_checks(tmp_path, root, monkeypatch):
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools import tool_handlers
    from anton.core.tools.tool_handlers import snapshot_existing_artifacts

    session = FakeSession(root)
    slug = ArtifactStore(root).create(name="Mine", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>old</p>")
    other = tmp_path / "other"
    outside = other / ArtifactStore(other).create(name="Linked", description="d", type="html-app").slug
    (outside / "index.html").write_text("<p>old</p>")
    (root / "linked").symlink_to(outside, target_is_directory=True)
    store = tool_handlers.resolve_artifact_store(session)
    before = snapshot_existing_artifacts(store)
    assert "linked" in before
    (root / slug / "index.html").write_text("<p>new</p>")
    (outside / "index.html").write_text("<p>new</p>")
    checked: list[str] = []

    def fake_check_pages(store, pages, **kwargs):
        checked.extend(page.slug for page in pages)
        return tool_handlers.ArtifactLint()

    monkeypatch.setattr(tool_handlers, "_check_pages", fake_check_pages)

    await tool_handlers.check_cell_artifacts(session, store=store, before=before, cell_error="")

    assert checked == [slug]


async def test_edit_artifact_does_not_check_out_again_after_a_refusal_dropped_the_copy(
    session, root, staging, monkeypatch,
):
    from anton.core.artifact_editor import checkers
    from anton.core.artifact_editor import editor as editor_mod
    from anton.core.artifacts import ArtifactStore
    from anton.core.tools.edit_artifact import handle_edit_artifact

    slug = ArtifactStore(root).create(name="Page", description="d", type="html-app", primary="index.html").slug
    (root / slug / "index.html").write_text("<p>v1</p>")
    calls: list[list[str]] = []

    class Refusing:
        async def commit(self, store, slugs):
            from anton.cloud_turn.artifact_commit import ArtifactCommitClient

            calls.append(list(slugs))
            lines = ArtifactCommitClient(None)._apply(
                store, slug, {"status": "refused", "reason": "not_owner", "owner": "Ann"}, None)
            from anton.core.artifacts.staging import CommitReport

            return CommitReport(lines, {slug: "refused"})

    class GateChecker:
        def __init__(self, gate):
            self.gate = gate

    class FakeEditor:
        def __init__(self, ws, llm, checker, *args, **kwargs):
            self.ws, self.checker = ws, checker

        async def edit(self, task):
            (Path(self.ws.folder) / "index.html").write_text("<p>v2</p>")
            await self.checker.gate(slug)
            return editor_mod.Outcome("applied", reply="", files=["index.html"])

    monkeypatch.setattr(checkers, "select_checker", lambda kind, **kwargs: GateChecker(kwargs["preview_gate"]))
    monkeypatch.setattr(editor_mod, "ArtifactEditor", FakeEditor)
    session._artifact_committer = Refusing()
    session._llm = object()

    items = await _collect(handle_edit_artifact(session, {"slug": slug, "task": "make it blue"}))

    assert "Not saved: 'Page' belongs to Ann. Nothing in it was changed." in items[-1].content
    assert items[-1].ok is False and items[-1].reason == "artifact_read_only"
    assert "Edited" not in items[-1].content
    assert not staging.is_marked(slug) and not (staging.root / slug).exists()
    assert calls == [[slug]]
    assert slug not in session._artifacts_touched
    assert (root / slug / "index.html").read_text() == "<p>v1</p>"
