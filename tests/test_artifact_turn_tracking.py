"""Per-turn artifact attribution recorded by the tool handlers.

A host (cowork-server) surfaces the artifacts a turn produced as cards on that
turn's reply. It used to work that out by snapshotting the artifacts directory
before the turn and diffing it after — which breaks as soon as two turns share
one artifacts directory, because a concurrent turn's brand-new artifact lands
in the other turn's diff and gets attributed to the wrong conversation
(ENG-1933).

These tests pin the replacement: the artifact tools record what they touched as
they run, so attribution comes from the turn that actually did the work rather
than from whatever else changed on disk meanwhile. Two records, two readers —
an in-memory per-turn set for the host, and durable `provenance` in the
artifact's own metadata for everyone after that.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.tools.tool_handlers import (
    ArtifactFiles,
    lint_changed_artifact_files,
    read_artifacts_snapshot,
    snapshot_cell_artifacts,
    snapshot_existing_artifacts,
    track_edits_since,
    handle_create_artifact,
    handle_update_artifact_metadata,
)


class FakeWorkspace:
    def __init__(self, root: Path) -> None:
        self.artifacts_dir = root


class FakeSession:
    """The handful of ChatSession attributes the artifact handlers read."""

    def __init__(self, root: Path, *, session_id: str | None = "conv-1", turn_count: int = 0) -> None:
        self._workspace = FakeWorkspace(root)
        self._session_id = session_id
        self._turn_count = turn_count
        self._artifacts_touched: set[str] = set()
        self._data_vault = None
        self._staging_leftover_stamps: dict = {}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "artifacts"


@pytest.fixture
def session(root: Path) -> FakeSession:
    return FakeSession(root)


def _provenance(root: Path, slug: str) -> list[dict]:
    return json.loads((root / slug / "metadata.json").read_text())["provenance"]


async def _create(session: FakeSession, name: str = "Dash") -> str:
    """Create an artifact and return its slug.

    Read back off the store rather than parsed out of the tool's own result,
    so these tests don't depend on the outcome payload's shape.
    """
    await handle_create_artifact(
        session, {"name": name, "description": "d", "type": "html-app"}
    )
    root = session._workspace.artifacts_dir
    match = [a for a in ArtifactStore(root).list() if a.name == name]
    assert match, f"create_artifact did not write an artifact named {name!r}"
    return match[0].slug


# ─── the in-memory per-turn set ─────────────────────────────────────────────


async def test_create_tracks_the_slug_for_this_turn(session, root):
    slug = await _create(session)

    assert session._artifacts_touched == {slug}


async def test_update_metadata_tracks_the_slug(session, root):
    slug = await _create(session)
    session._artifacts_touched.clear()

    await handle_update_artifact_metadata(session, {"slug": slug, "primary": "index.html"})

    assert session._artifacts_touched == {slug}


async def test_untouched_artifact_is_not_tracked(session, root):
    """The whole point: an artifact sitting in the same directory that this
    turn never touched must not be attributed to it. This is the case a
    directory diff gets wrong when two turns share one artifacts folder."""
    sibling = FakeSession(root, session_id="conv-2")
    sibling_slug = await _create(sibling, name="Someone Elses Work")

    slug = await _create(session, name="My Work")

    assert session._artifacts_touched == {slug}
    assert sibling_slug not in session._artifacts_touched


# ─── durable provenance ─────────────────────────────────────────────────────


async def test_create_stamps_provenance_with_the_conversation(session, root):
    slug = await _create(session)

    entries = _provenance(root, slug)
    assert [e["conversation"] for e in entries] == ["conv-1"]
    assert len(entries[0]["turns"]) == 1


async def test_turn_index_follows_the_session(root):
    session = FakeSession(root, turn_count=4)

    slug = await _create(session)

    # _turn_count is turns COMPLETED, so the turn in flight is the next one.
    assert _provenance(root, slug)[0]["turns"][0]["index"] == 5


async def test_two_conversations_accumulate_separate_provenance(session, root):
    """The same artifact worked on by two conversations keeps one entry each —
    that is the record of who has ever touched it, and the seed for any later
    version history."""
    slug = await _create(session)

    other = FakeSession(root, session_id="conv-2")
    await handle_update_artifact_metadata(other, {"slug": slug, "primary": "index.html"})

    assert [e["conversation"] for e in _provenance(root, slug)] == ["conv-1", "conv-2"]


async def test_no_conversation_id_skips_provenance_but_still_tracks(root):
    """A bare CLI session has no host conversation to attribute to. Provenance
    keyed by nothing is worse than none, but the in-memory set is still useful
    to whatever is driving the session."""
    session = FakeSession(root, session_id=None)

    slug = await _create(session)

    assert session._artifacts_touched == {slug}
    assert _provenance(root, slug) == []


async def test_tracking_failure_never_fails_the_tool_call(session, root, monkeypatch):
    """Attribution is bookkeeping. If it breaks, the agent's actual work must
    still succeed — a lost card is recoverable, a failed create is not."""
    def boom(*_a, **_k):
        raise OSError("disk gone")

    monkeypatch.setattr(ArtifactStore, "record_turn", boom)

    slug = await _create(session)

    assert slug
    assert (root / slug / "metadata.json").is_file()


# ─── edits made from the scratchpad (mtime diff) ───────────────────────────
#
# The agent edits artifact files from scratchpad cells, which the tool layer
# never sees. `track_edits_since` attributes those edits: a before/after mtime
# diff scoped to one scratchpad cell's own execution window.


def _bump_mtime(path: Path, delta_s: int = 2) -> None:
    st = path.stat()
    os.utime(path, (st.st_atime, st.st_mtime + delta_s))


def _track_cell_edits(session: FakeSession, root: Path, before: dict[str, ArtifactFiles]) -> None:
    """What `check_cell_artifacts` does once a cell returns: snapshot the
    folder again, then attribute what changed since `before`."""
    store = ArtifactStore(root)
    track_edits_since(session, store, before, after=snapshot_existing_artifacts(store))


async def test_edit_without_reopening_is_tracked_via_mtime(session, root):
    slug = await _create(session)
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    # The scratchpad writing straight into the folder.
    index = root / slug / "index.html"
    index.write_text("<html>v2</html>")
    _bump_mtime(index)

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {slug}


async def test_a_rename_of_an_older_draft_into_place_is_tracked(session, root):
    """`os.replace` keeps the draft's older mtime, so the folder's newest
    mtime does not move; the file under `index.html` changed all the same."""
    slug = await _create(session)
    (root / slug / "index.html").write_text("<html>v1</html>")
    draft = root / slug / "draft.html"
    draft.write_text("<html>v2</html>")
    os.utime(draft, (1, 1))
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    os.replace(draft, root / slug / "index.html")

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {slug}


async def test_a_cell_that_only_deletes_a_file_is_tracked(session, root):
    slug = await _create(session)
    (root / slug / "index.html").write_text("<html>v1</html>")
    (root / slug / "data.js").write_text("window.DATA = [];")
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    (root / slug / "data.js").unlink()

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {slug}


async def test_housekeeping_only_mtime_bump_is_not_an_edit(session, root):
    """metadata.json/README.md are the store's own bookkeeping, not artifact
    content — touching only those must not read as the agent having edited
    the artifact."""
    slug = await _create(session)
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    _bump_mtime(root / slug / "README.md")

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == set()


@pytest.mark.parametrize(
    "rel",
    [
        ".anton_state.db-wal",
        "backend.log",
        "prd.md",
        ".revisions/r1.json",
        "__pycache__/backend.cpython-313.pyc",
        "routes/__pycache__/x.cpython-313.pyc",
        "stray.pyc",
    ],
)
async def test_non_content_write_is_not_an_edit(session, root, rel):
    """A running backend writes its SQLite store and log into the artifact
    folder during a cell; none of that is the agent editing the artifact."""
    slug = await _create(session)
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    target = root / slug / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x")
    _bump_mtime(target)

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == set()


async def test_content_write_next_to_state_files_is_an_edit(session, root):
    slug = await _create(session)
    (root / slug / ".anton_state.db").write_text("x")
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    index = root / slug / "index.html"
    index.write_text("<html>v2</html>")
    _bump_mtime(index)

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {slug}


async def test_nested_name_matching_a_non_content_name_is_an_edit(session, root):
    """Only the first path component decides: `static/prd.md` is content."""
    slug = await _create(session)
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    target = root / slug / "static" / "prd.md"
    target.parent.mkdir()
    target.write_text("x")
    _bump_mtime(target)

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {slug}


def test_lint_walk_skips_revision_blobs(tmp_path, monkeypatch):
    import anton.core.tools.tool_handlers as th

    folder = tmp_path / "art"
    (folder / ".revisions").mkdir(parents=True)
    (folder / "metadata.json").write_text("{}")
    (folder / ".revisions" / "x.html").write_text("<broken")
    index = folder / "index.html"
    index.write_text("<html></html>")
    monkeypatch.setattr(
        th, "_check_pages",
        lambda store, pages, *, cell_sandbox, screenshot, findings_listed_earlier, **_: th.ArtifactLint(
            messages=[f"{p.slug}/{p.path.name} — bad {p.path.name}" for p in pages]
        ),
    )

    messages = lint_changed_artifact_files(ArtifactStore(tmp_path), {"art": ArtifactFiles()}).messages

    assert messages == ["art/index.html — bad index.html"]


async def test_edit_without_reopening_stamps_provenance_too(session, root):
    slug = await _create(session)
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    index = root / slug / "index.html"
    index.write_text("<html>v2</html>")
    _bump_mtime(index)

    _track_cell_edits(session, root, before)

    assert [e["conversation"] for e in _provenance(root, slug)] == ["conv-1"]


async def test_untouched_artifact_is_not_tracked_by_mtime_fallback(session, root):
    slug = await _create(session)
    session._artifacts_touched.clear()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    # Nothing written this cell — the folder is exactly as it was.

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == set()


async def test_a_slug_that_did_not_exist_before_is_not_claimed_as_an_edit(session, root):
    """A folder the scratchpad creates from scratch (bypassing create_artifact
    too) isn't in `before` at all, so the mtime fallback correctly leaves it
    alone — this path only ever claims EDITS to already-existing artifacts."""
    before: dict[str, ArtifactFiles] = {}
    (root / "brand-new").mkdir(parents=True)
    (root / "brand-new" / "metadata.json").write_text("{}")
    (root / "brand-new" / "index.html").write_text("<html></html>")

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == set()


async def test_a_slug_already_tracked_is_not_tracked_again(session, root):
    """When a tool already tracked the slug this turn, the mtime diff adds
    nothing for it."""
    slug = await _create(session)
    await handle_update_artifact_metadata(session, {"slug": slug, "primary": "index.html"})
    assert session._artifacts_touched == {slug}

    before = snapshot_existing_artifacts(ArtifactStore(root))
    index = root / slug / "index.html"
    index.write_text("<html>v2</html>")
    _bump_mtime(index)

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {slug}


# ─── a folder the pod cannot read ──────────────────────────────────────────


def _unreadable(monkeypatch, folder: Path) -> None:
    """Fail every stat inside `folder` the way a folder at mode 0 does on a
    pod that does not run as root (a chmod would not hold under root)."""
    real_is_file = Path.is_file

    def is_file(self, *args, **kwargs):
        if self.parent == folder:
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_file(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", is_file)


async def test_a_folder_the_snapshot_cannot_stat_is_skipped_and_named(session, root, monkeypatch):
    """One such folder used to raise out of the snapshot every exec cell takes
    first, so no cell in the project could run, not even one to repair it."""
    readable = await _create(session, name="Readable")
    locked = await _create(session, name="Locked")
    _unreadable(monkeypatch, root / locked)

    snapshot = read_artifacts_snapshot(store=ArtifactStore(root))

    assert set(snapshot.folders) == {readable}
    assert snapshot.unreadable == frozenset({locked})
    assert set(snapshot_existing_artifacts(ArtifactStore(root))) == {readable}


async def test_a_cell_snapshot_that_skipped_a_folder_marks_the_record_incomplete(session, root, monkeypatch):
    """An edit in the skipped folder would go unseen, so the record the cloud
    turn sends must not claim to be whole."""
    readable = await _create(session, name="Readable")
    locked = await _create(session, name="Locked")
    session._artifacts_touched_complete = True
    _unreadable(monkeypatch, root / locked)

    folders = await snapshot_cell_artifacts(session=session, store=ArtifactStore(root))

    assert set(folders) == {readable}
    assert session._artifacts_touched_complete is False


async def test_a_cell_snapshot_that_cannot_read_the_folder_reads_as_empty(session, root, monkeypatch):
    """The cell still runs; the record says it may be missing edits."""
    import anton.core.tools.tool_handlers as th

    await _create(session)
    session._artifacts_touched_complete = True

    def broken(*, store):
        raise OSError(5, "Input/output error", str(store.root))

    monkeypatch.setattr(th, "read_artifacts_snapshot", broken)

    assert await snapshot_cell_artifacts(session=session, store=ArtifactStore(root)) == {}
    assert session._artifacts_touched_complete is False


async def test_a_cell_snapshot_that_reads_everything_keeps_the_record_complete(session, root):
    slug = await _create(session)
    session._artifacts_touched_complete = True

    assert set(await snapshot_cell_artifacts(session=session, store=ArtifactStore(root))) == {slug}
    assert session._artifacts_touched_complete is True


# ─── a folder a task move renamed ──────────────────────────────────────────
#
# A host that moves a task into a project already holding a folder of the
# same name renames the moved folder to `<conversation8>-<slug>` and leaves
# its metadata's `slug` as it was, so the stored slug names the OTHER folder.


async def _moved_into_a_collision(session: FakeSession, root: Path) -> tuple[str, str]:
    """(the renamed folder, the folder its stored slug names)."""
    other = await _create(session, name="Other")
    moved = await _create(session, name="Moved")
    renamed = f"abcd1234-{other}"
    (root / moved).rename(root / renamed)
    metadata = json.loads((root / renamed / "metadata.json").read_text())
    metadata["slug"] = other
    (root / renamed / "metadata.json").write_text(json.dumps(metadata))
    session._artifacts_touched.clear()
    return renamed, other


async def test_an_update_after_a_rename_names_and_writes_the_renamed_folder(session, root):
    renamed, other = await _moved_into_a_collision(session, root)
    other_metadata = (root / other / "metadata.json").read_text()
    other_readme = (root / other / "README.md").read_text()

    await handle_update_artifact_metadata(session, {"slug": renamed, "primary": "index.html"})

    assert session._artifacts_touched == {renamed}
    written = json.loads((root / renamed / "metadata.json").read_text())
    assert written["primary"] == "index.html"
    assert written["slug"] == renamed
    assert [e["conversation"] for e in written["provenance"]] == ["conv-1"]
    assert (root / other / "metadata.json").read_text() == other_metadata
    assert (root / other / "README.md").read_text() == other_readme


async def test_a_cell_edit_after_a_rename_stamps_the_renamed_folder(session, root):
    renamed, other = await _moved_into_a_collision(session, root)
    other_metadata = (root / other / "metadata.json").read_text()

    before = snapshot_existing_artifacts(ArtifactStore(root))
    index = root / renamed / "index.html"
    index.write_text("<html>v2</html>")
    _bump_mtime(index)

    _track_cell_edits(session, root, before)

    assert session._artifacts_touched == {renamed}
    assert [e["conversation"] for e in _provenance(root, renamed)] == ["conv-1"]
    assert (root / other / "metadata.json").read_text() == other_metadata


# ─── a slug that names its folder through another path form ────────────────
#
# `folder_for` checks containment on resolved paths, so a slug may reach a
# folder through a form the root is not spelled in: the real path of a root
# reached by a link, or an absolute path under a relative root. The folder
# name `read_metadata` gives back comes from the same resolved form.


def _assert_names_and_writes_its_folder(store: ArtifactStore, *, real_root: Path, slug: str) -> None:
    other_form = str((real_root / slug).resolve())
    assert other_form != str(store.root / slug)

    updated = store.update(other_form, primary="index.html")

    assert updated is not None
    assert updated.slug == slug
    written = json.loads((real_root / slug / "metadata.json").read_text())
    assert written["primary"] == "index.html"
    assert written["slug"] == slug
    opened = store.open(other_form)
    assert opened is not None
    assert opened.slug == slug


def test_a_store_rooted_at_a_link_names_the_folder_of_its_real_path(tmp_path):
    real_root = tmp_path / "real"
    real_root.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real_root, target_is_directory=True)
    store = ArtifactStore(link)
    slug = store.create(name="Deck", description="d", type="html-app").slug

    _assert_names_and_writes_its_folder(store, real_root=real_root, slug=slug)


def test_a_relative_store_root_names_the_folder_of_an_absolute_slug(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = ArtifactStore("artifacts")
    slug = store.create(name="Deck", description="d", type="html-app").slug

    _assert_names_and_writes_its_folder(store, real_root=tmp_path / "artifacts", slug=slug)
