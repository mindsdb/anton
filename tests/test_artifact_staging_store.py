"""ArtifactStore with a staging folder, and artifact folders it may not write."""
from __future__ import annotations

import errno
from pathlib import Path

import pytest

from anton.core.artifacts import ArtifactStore
from tests._read_only_helpers import deny_writes


@pytest.fixture
def shared(tmp_path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


@pytest.fixture
def staging(tmp_path) -> Path:
    return tmp_path / "ws" / ".anton" / "artifact-staging"


def _existing(shared: Path, name: str = "Theirs") -> str:
    slug = ArtifactStore(shared).create(name=name, description="d", type="html-app", primary="index.html").slug
    (shared / slug / "index.html").write_text("<p>v1</p>", encoding="utf-8")
    return slug


def _bytes(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


# ── staging ──────────────────────────────────────────────────────────


def test_a_new_artifact_is_created_in_staging(shared, staging):
    store = ArtifactStore(shared, staging_root=staging)

    artifact = store.create(name="New page", description="d", type="html-app")

    assert list(shared.iterdir()) == []
    assert (staging / artifact.slug / "metadata.json").is_file()
    assert store.staging_root == staging
    assert store.is_staged(artifact.slug)
    assert store.folder_for(artifact.slug) == staging / artifact.slug
    assert store.root_for(artifact.slug) == (staging, staging / artifact.slug)
    assert store.read_metadata(artifact.slug).slug == artifact.slug


def test_without_staging_a_new_artifact_is_created_in_the_root_as_before(shared):
    store = ArtifactStore(shared)

    artifact = store.create(name="New page", description="d", type="html-app")

    assert (shared / artifact.slug / "metadata.json").is_file()
    assert store.staging_root is None
    assert not store.is_staged(artifact.slug)
    assert store.root_for(artifact.slug) == (shared, shared / artifact.slug)


def test_without_staging_a_create_in_a_read_only_root_fails_with_erofs(shared, monkeypatch):
    """An ephemeral or local turn keeps today's behaviour: the write is refused."""
    deny_writes(monkeypatch, shared)

    with pytest.raises(OSError) as raised:
        ArtifactStore(shared).create(name="New page", description="d", type="html-app")

    assert raised.value.errno == errno.EROFS


def test_list_find_and_iter_folders_see_both_roots(shared, staging):
    old = _existing(shared, "Old")
    store = ArtifactStore(shared, staging_root=staging)
    new = store.create(name="New", description="d", type="html-app")

    assert {artifact.slug for artifact in store.list()} == {old, new.slug}
    found, unmatched = store.find([new.id, old])
    assert {artifact.slug for artifact in found} == {old, new.slug}
    assert unmatched == []
    assert dict(store.iter_folders()) == {new.slug: staging / new.slug, old: shared / old}


def test_a_staged_artifacts_files_are_read_and_recorded_in_staging(shared, staging):
    store = ArtifactStore(shared, staging_root=staging)
    slug = store.create(name="New", description="d", type="html-app").slug
    (staging / slug / "index.html").write_text("<p>new</p>", encoding="utf-8")

    assert [entry.path for entry in store.open(slug).files] == ["index.html"]
    assert "index.html" in (staging / slug / "metadata.json").read_text(encoding="utf-8")


def test_a_slug_taken_in_either_root_is_not_reused(shared, staging, monkeypatch):
    import anton.core.artifacts.store as store_module

    monkeypatch.setattr(store_module, "_new_id", lambda: "a" * 32)
    first = ArtifactStore(shared).create(name="Page", description="d", type="html-app").slug
    store = ArtifactStore(shared, staging_root=staging)
    second = store.create(name="Page", description="d", type="html-app").slug
    third = store.create(name="Page", description="d", type="html-app").slug

    assert len({first, second, third}) == 3


def test_dot_folders_and_folders_without_metadata_are_not_listed(shared, staging):
    moved = _existing(shared, "Being moved")
    (shared / moved).rename(shared / ".commit-new-ab12")
    (shared / "made-by-kubelet").mkdir()
    staging.mkdir(parents=True)
    (staging / ".adopt.lock").write_text("", encoding="utf-8")

    assert ArtifactStore(shared, staging_root=staging).list() == []


def test_a_staging_folder_without_metadata_does_not_hide_the_shared_artifact(shared, staging):
    """A cell can write by an earlier turn's staging path after the artifact was moved."""
    slug = _existing(shared, "Moved")
    (staging / slug).mkdir(parents=True)
    (staging / slug / "index.html").write_text("<p>late</p>", encoding="utf-8")
    store = ArtifactStore(shared, staging_root=staging)

    assert not store.is_staged(slug)
    assert store.folder_for(slug) == shared / slug
    assert store.root_for(slug) == (shared, shared / slug)
    assert dict(store.iter_folders()) == {slug: shared / slug}
    assert [artifact.slug for artifact in store.list()] == [slug]
    assert store.read_metadata(slug).name == "Moved"
    assert (shared / slug / "index.html").read_text(encoding="utf-8") == "<p>v1</p>"


@pytest.mark.parametrize("kind", ["folder", "link"])
def test_a_metadata_json_that_is_not_a_regular_file_does_not_stage_a_folder(shared, staging, kind):
    slug = _existing(shared, "Moved")
    (staging / slug).mkdir(parents=True)
    if kind == "folder":
        (staging / slug / "metadata.json").mkdir()
    else:
        (staging / slug / "metadata.json").symlink_to(shared / slug / "metadata.json")
    store = ArtifactStore(shared, staging_root=staging)

    assert not store.is_staged(slug)
    assert store.folder_for(slug) == shared / slug
    assert dict(store.iter_folders()) == {slug: shared / slug}


def test_a_new_artifact_is_staged_from_its_first_save(shared, staging, monkeypatch):
    """`create` writes `metadata.json` into staging itself: `_save` finds the folder by it."""
    deny_writes(monkeypatch, shared)
    store = ArtifactStore(shared, staging_root=staging)

    artifact = store.create(name="New", description="d", type="html-app")

    assert store.is_staged(artifact.slug)
    assert (staging / artifact.slug / "README.md").is_file()
    assert list(shared.iterdir()) == []


# ── read-only folders ────────────────────────────────────────────────


def test_is_read_only_follows_the_folder(shared, monkeypatch):
    theirs = _existing(shared, "Theirs")
    mine = _existing(shared, "Mine")
    deny_writes(monkeypatch, shared, allow=(shared / mine,))
    store = ArtifactStore(shared)

    assert store.is_read_only(theirs)
    assert store.is_read_only(f"{theirs}/")
    assert not store.is_read_only(mine)
    assert not store.is_read_only("missing-1")
    assert not store.is_read_only("../escape")


def test_reads_never_write_into_a_read_only_folder(shared, monkeypatch):
    slug = _existing(shared)
    ArtifactStore(shared).open(slug)
    (shared / slug / "extra.csv").write_text("a,b", encoding="utf-8")
    before = _bytes(shared / slug)
    deny_writes(monkeypatch, shared / slug)
    store = ArtifactStore(shared)

    assert sorted(entry.path for entry in store.open(slug).files) == ["extra.csv", "index.html"]
    assert sorted(entry.path for entry in store.list()[0].files) == ["extra.csv", "index.html"]
    assert sorted(entry.path for entry in store.find([slug])[0][0].files) == ["extra.csv", "index.html"]
    assert sorted(entry.path for entry in store.rescan_files(slug).files) == ["extra.csv", "index.html"]
    assert store.render_readme(slug).startswith("# Theirs")
    assert _bytes(shared / slug) == before


def test_turn_info_is_not_written_into_a_read_only_folder(shared, monkeypatch):
    slug = _existing(shared)
    before = _bytes(shared / slug)
    deny_writes(monkeypatch, shared / slug)

    artifact = ArtifactStore(shared).record_turn(
        slug, conversation_id="conv-1", conversation_title=None, turn_index=1, summary="x", files_touched=[],
    )

    assert artifact is not None and artifact.slug == slug
    assert _bytes(shared / slug) == before


def test_turn_info_is_written_into_your_own_folder_inside_a_read_only_root(shared, monkeypatch):
    mine = _existing(shared, "Mine")
    deny_writes(monkeypatch, shared, allow=(shared / mine,))

    ArtifactStore(shared).record_turn(
        mine, conversation_id="conv-1", conversation_title=None, turn_index=1, summary="x", files_touched=[],
    )

    assert "conv-1" in (shared / mine / "metadata.json").read_text(encoding="utf-8")


def test_a_read_that_meets_erofs_on_a_folder_that_looked_writable_does_not_fail(shared, monkeypatch):
    """`os.access` can say yes on a mount that refuses the write."""
    import anton.core.artifacts.store as store_module

    slug = _existing(shared)

    def refuse(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(store_module, "replace_text_nofollow", refuse)

    assert [entry.path for entry in ArtifactStore(shared).open(slug).files] == ["index.html"]


def test_any_other_write_error_still_fails_the_read(shared, monkeypatch):
    import anton.core.artifacts.store as store_module

    slug = _existing(shared)

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store_module, "replace_text_nofollow", full)

    with pytest.raises(OSError):
        ArtifactStore(shared).open(slug)
