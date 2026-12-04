"""The conversation's artifact staging area: names, layout, checkout and change lists."""
from __future__ import annotations

import pytest

from anton.core.artifacts import staging_contract as contract


@pytest.mark.parametrize("parts", [
    (".revisions",), (".revisions", "journal.jsonl"), (".published.json",),
    (".state_manifest.published.json",), ("draft-review.json",), (".anton_state.db",),
    (".anton_state.db-wal",), (".anton_state.db-shm",), ("backend.log",),
    ("__pycache__", "x.pyc"), ("pkg", "__pycache__", "m.cpython-313.pyc"), ("pkg", "m.pyc"),
])
def test_protected_names_are_never_carried(parts):
    assert contract.is_commit_protected(parts)


@pytest.mark.parametrize("parts", [
    ("index.html",), ("metadata.json",), ("README.md",), ("data", "backend.log"),
    ("static", ".revisions"), ("state.json",),
])
def test_content_and_store_files_are_carried(parts):
    assert not contract.is_commit_protected(parts)


def test_the_contract_values_match_the_server_side():
    assert contract.STAGING_RELPATH == ".anton/artifact-staging"
    assert (contract.MANIFEST_DIRNAME, contract.BASE_DIRNAME, contract.COMMITTED_DIRNAME) == (
        ".manifest", ".base", ".committed")
    assert contract.CHECKOUT_TMP_PREFIX == ".checkout-"
    assert contract.MARKER_SAVED == "saved"
    assert (contract.BASE_KIND_CREATE, contract.BASE_KIND_CHECKOUT) == ("create", "checkout")
    assert contract.STATE_FORMAT_VERSION == 1
    assert (contract.COMMIT_MAX_FILES, contract.COMMIT_MAX_BYTES, contract.COMMIT_MAX_DEPTH) == (5000, 1 << 30, 32)
    assert contract.STATE_FILE_MAX_BYTES == 4 * 1024 * 1024
    assert contract.COMMIT_TOOL_NAME == "commit_artifacts"
    assert (contract.COMMIT_MAX_SLUGS, contract.COMMIT_MAX_CALL_BYTES, contract.COMMIT_TIMEOUT_S) == (
        50, 256 * 1024, 60.0)
    assert contract.STAGING_ACK_PHASE == "artifact_staging"
    assert contract.DOC_FILENAME == "doc.cdoc.json"
    assert contract.STAGING_ENV == "ANTON_CLOUD_ARTIFACTS_STAGING"
    assert contract.MAX_RELPATH_BYTES == 4096


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\\b", "a\x00b", "bad\udcff"])
def test_names_the_server_refuses_are_not_transportable(name):
    assert not contract.is_transportable_name(name)


@pytest.mark.parametrize("name", ["index.html", ".hidden", "Отчёт.csv", "a b"])
def test_ordinary_names_are_transportable(name):
    assert contract.is_transportable_name(name)


def test_a_path_too_long_for_the_server_is_not_transportable():
    assert contract.is_transportable_path(("data", "x.csv"))
    assert not contract.is_transportable_path(("d" * 250,) * 17)


import json
import os
from pathlib import Path

from anton.core.artifacts.staging import StagingArea, iter_staged_files


@pytest.fixture
def staging(tmp_path: Path) -> StagingArea:
    return StagingArea(tmp_path / "ws" / ".anton" / "artifact-staging")


@pytest.mark.parametrize("slug", ["", ".", "..", "a/b", "../x", ".manifest", ".checkout-1", "/abs", "a\x00b"])
def test_a_key_is_one_plain_path_segment(staging, slug):
    with pytest.raises(ValueError):
        staging.key(slug)


@pytest.mark.parametrize("spelling", ["sales-a1b2c3d4", "sales-a1b2c3d4/", "./sales-a1b2c3d4"])
def test_spellings_of_one_slug_share_a_key(staging, spelling):
    assert staging.key(spelling) == "sales-a1b2c3d4"


def test_a_marker_is_a_file_per_slug(staging):
    assert staging.marked_slugs() == []
    staging.mark("b-2")
    staging.mark("a-1")
    staging.mark("a-1")

    assert staging.marked_slugs() == ["a-1", "b-2"]
    assert staging.is_marked("a-1") and not staging.is_marked("c-3")
    assert (staging.root / ".manifest" / "a-1").read_text() == ""


def test_marked_slugs_ignore_what_is_not_a_plain_marker(staging):
    staging.mark("a-1")
    (staging.root / ".manifest" / "sub").mkdir()
    (staging.root / ".manifest" / ".hidden").write_text("")
    os.symlink(staging.root / ".manifest" / "a-1", staging.root / ".manifest" / "link-1")

    assert staging.marked_slugs() == ["a-1"]
    assert not staging.is_marked("link-1")


def test_a_saved_marker_says_saved(staging):
    staging.mark("a-1")
    staging.mark_saved("a-1")
    staging.mark("a-1")

    assert (staging.root / ".manifest" / "a-1").read_text() == "saved"


def test_the_base_is_written_once(staging):
    staging.write_base("a-1", kind="checkout", files={"index.html": "ab" * 32}, metadata={"name": "A"})
    staging.write_base("a-1", kind="create", files={}, metadata={})

    base = json.loads((staging.root / ".base" / "a-1.json").read_text())
    assert base == {"version": 1, "kind": "checkout", "files": {"index.html": "ab" * 32}, "metadata": {"name": "A"}}
    assert staging.base_kind("a-1") == "checkout"
    assert staging.base_kind("b-2") is None


def test_discard_removes_the_folder_base_and_marker(staging):
    (staging.root / "a-1").mkdir(parents=True)
    (staging.root / "a-1" / "index.html").write_text("x")
    staging.write_base("a-1", kind="create", files={}, metadata={})
    staging.mark("a-1")

    staging.discard("a-1")

    assert not (staging.root / "a-1").exists()
    assert not (staging.root / ".base" / "a-1.json").exists()
    assert not staging.is_marked("a-1")
    staging.discard("a-1")


def test_discard_does_not_follow_a_link_out_of_staging(staging, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    staging.root.mkdir(parents=True)
    os.symlink(outside, staging.root / "a-1")
    staging.mark("a-1")

    staging.discard("a-1")

    assert (outside / "keep.txt").read_text() == "keep"


def test_staged_files_skip_protected_names_links_and_special_files(tmp_path):
    folder = tmp_path / "a-1"
    (folder / "static").mkdir(parents=True)
    (folder / ".revisions").mkdir()
    (folder / "__pycache__").mkdir()
    for rel in ("index.html", "metadata.json", "README.md", "static/app.js", ".revisions/j.jsonl",
                "__pycache__/m.pyc", "backend.log"):
        (folder / rel).write_text("x")
    os.symlink(folder / "index.html", folder / "latest.html")
    os.mkfifo(folder / "pipe")

    assert sorted(rel for rel, _ in iter_staged_files(folder)) == [
        "README.md", "index.html", "metadata.json", "static/app.js"]


def test_staged_files_skip_names_the_server_refuses(tmp_path):
    folder = tmp_path / "a-1"
    folder.mkdir()
    (folder / "ok.csv").write_text("x")
    (folder / "a\\b.txt").write_text("x")

    assert [rel for rel, _ in iter_staged_files(folder)] == ["ok.csv"]


def test_staged_files_deeper_than_the_commit_depth_are_left_out_and_named(tmp_path):
    folder = tmp_path / "a-1"
    deepest = folder.joinpath(*[f"d{i}" for i in range(contract.COMMIT_MAX_DEPTH - 1)])
    deepest.mkdir(parents=True)
    (deepest / "last.txt").write_text("x")  # at the depth limit
    (deepest / "more").mkdir()
    (deepest / "more" / "too-deep.txt").write_text("x")
    (deepest / "far.txt").write_text("x")
    too_deep: list[str] = []

    files = [rel for rel, _ in iter_staged_files(folder, too_deep=too_deep)]

    prefix = "/".join(f"d{i}" for i in range(contract.COMMIT_MAX_DEPTH - 1))
    assert sorted(files) == [f"{prefix}/far.txt", f"{prefix}/last.txt"]
    assert too_deep == [f"{prefix}/more/too-deep.txt"]


def test_mark_does_not_hang_on_a_fifo_planted_as_a_marker(staging):
    (staging.root / ".manifest").mkdir(parents=True)
    os.mkfifo(staging.root / ".manifest" / "a-1")

    with pytest.raises(OSError):
        staging.mark("a-1")
    assert not staging.is_marked("a-1")


def test_mark_saved_does_not_bring_back_a_discarded_marker(staging):
    staging.mark("a-1")
    staging.discard("a-1")

    staging.mark_saved("a-1")

    assert not staging.is_marked("a-1")


def test_discard_removes_the_marker_first(staging, monkeypatch):
    from anton.utils import nofollow

    (staging.root / "a-1").mkdir(parents=True)
    staging.write_base("a-1", kind="create", files={}, metadata={})
    staging.mark("a-1")
    seen = {}

    def interrupted(root, path):
        seen["marked"] = staging.is_marked("a-1")
        seen["base"] = (staging.root / ".base" / "a-1.json").exists()
        raise OSError("pod killed")

    monkeypatch.setattr(nofollow, "rmtree_nofollow", interrupted)
    staging.discard("a-1")

    assert seen == {"marked": False, "base": False}


import hashlib

from anton.core.artifacts.staging import CheckoutRefused


def _shared_artifact(shared: Path, slug: str = "sales-a1b2c3d4") -> Path:
    folder = shared / slug
    (folder / "static").mkdir(parents=True)
    (folder / ".revisions").mkdir()
    (folder / "metadata.json").write_text(json.dumps({"name": "Sales", "slug": slug}), encoding="utf-8")
    (folder / "README.md").write_text("# Sales", encoding="utf-8")
    (folder / "index.html").write_text("<p>v1</p>", encoding="utf-8")
    (folder / "static" / "app.js").write_text("x()", encoding="utf-8")
    (folder / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (folder / "run.sh").chmod(0o755)
    for rel in (".revisions/journal.jsonl", ".published.json", "backend.log", ".anton_state.db", "draft-review.json"):
        (folder / rel).write_text("private", encoding="utf-8")
    return folder


def test_checkout_copies_content_and_records_the_base(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")

    result = staging.checkout(source, "sales-a1b2c3d4")

    folder = staging.root / "sales-a1b2c3d4"
    assert result.folder == folder and result.skipped == ()
    assert sorted(rel for rel, _ in iter_staged_files(folder)) == [
        "README.md", "index.html", "metadata.json", "run.sh", "static/app.js"]
    assert not (folder / ".revisions").exists() and not (folder / "backend.log").exists()
    assert os.stat(folder / "run.sh").st_mode & 0o777 == 0o755
    base = json.loads((staging.root / ".base" / "sales-a1b2c3d4.json").read_text())
    assert base["kind"] == "checkout"
    assert base["files"]["index.html"] == hashlib.sha256(b"<p>v1</p>").hexdigest()
    assert set(base["files"]) == {"README.md", "index.html", "metadata.json", "run.sh", "static/app.js"}
    assert base["metadata"] == {"name": "Sales", "slug": "sales-a1b2c3d4"}
    assert staging.is_marked("sales-a1b2c3d4")
    assert not [p for p in staging.root.iterdir() if p.name.startswith(".checkout-")]


def test_a_second_checkout_returns_the_staged_copy(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    staging.checkout(source, "sales-a1b2c3d4")
    (staging.root / "sales-a1b2c3d4" / "index.html").write_text("<p>mine</p>")
    (source / "index.html").write_text("<p>theirs</p>")

    staging.checkout(source, "sales-a1b2c3d4")

    assert (staging.root / "sales-a1b2c3d4" / "index.html").read_text() == "<p>mine</p>"


def test_checkout_names_links_and_special_files_and_leaves_them_in_place(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    os.symlink(source / "index.html", source / "latest.html")
    os.mkfifo(source / "pipe")

    result = staging.checkout(source, "sales-a1b2c3d4")

    assert result.skipped == ("latest.html", "pipe")
    assert not (staging.root / "sales-a1b2c3d4" / "latest.html").exists()
    assert (source / "latest.html").is_symlink()


def test_checkout_replaces_a_folder_nobody_checked_out(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    stray = staging.root / "sales-a1b2c3d4"
    stray.mkdir(parents=True)
    (stray / "old.txt").write_text("from an earlier turn's path")

    staging.checkout(source, "sales-a1b2c3d4")

    assert not (stray / "old.txt").exists()
    assert (stray / "index.html").read_text() == "<p>v1</p>"


@pytest.mark.parametrize("limit, value, word", [
    ("COMMIT_MAX_FILES", 3, "files"), ("COMMIT_MAX_BYTES", 10, "bytes"), ("COMMIT_MAX_DEPTH", 1, "depth"),
])
def test_checkout_refuses_a_folder_over_a_limit_and_leaves_nothing(staging, tmp_path, monkeypatch, limit, value, word):
    from anton.core.artifacts import staging as staging_mod

    monkeypatch.setattr(staging_mod, limit, value)
    source = _shared_artifact(tmp_path / "shared")

    with pytest.raises(CheckoutRefused) as refused:
        staging.checkout(source, "sales-a1b2c3d4")

    assert refused.value.reason == "artifact_too_large"
    assert word in str(refused.value)
    assert not staging.is_marked("sales-a1b2c3d4")
    assert [p.name for p in staging.root.iterdir() if not p.name.startswith(".manifest")] == []


def test_checkout_refuses_a_base_over_the_state_file_limit_and_leaves_nothing(staging, tmp_path, monkeypatch):
    from anton.core.artifacts import staging as staging_mod

    monkeypatch.setattr(staging_mod, "STATE_FILE_MAX_BYTES", 20)
    source = _shared_artifact(tmp_path / "shared")

    with pytest.raises(CheckoutRefused) as refused:
        staging.checkout(source, "sales-a1b2c3d4")

    assert refused.value.reason == "artifact_too_large"
    assert not staging.is_marked("sales-a1b2c3d4")
    assert not (staging.root / "sales-a1b2c3d4").exists()
    assert [p.name for p in staging.root.iterdir() if not p.name.startswith(".manifest")] == []
    assert not any(p.is_file() for p in (staging.root / ".manifest").rglob("*"))


def test_checkout_refuses_a_document(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    (source / "doc.cdoc.json").write_text("{}")

    with pytest.raises(CheckoutRefused) as refused:
        staging.checkout(source, "sales-a1b2c3d4")

    assert refused.value.reason == "checkout_document"
    assert "doc tools" in str(refused.value)


def test_checkout_refuses_a_missing_or_linked_folder(staging, tmp_path):
    shared = tmp_path / "shared"
    real = _shared_artifact(shared, "real-1")
    os.symlink(real, shared / "link-1")

    with pytest.raises(CheckoutRefused) as missing:
        staging.checkout(shared / "gone-1", "gone-1")
    with pytest.raises(CheckoutRefused) as linked:
        staging.checkout(shared / "link-1", "link-1")

    assert missing.value.reason == "artifact_not_found"
    assert linked.value.reason == "invalid_target"


def test_checkout_leaves_out_names_the_server_refuses(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    (source / "a\\b.txt").write_text("x")

    result = staging.checkout(source, "sales-a1b2c3d4")

    assert result.skipped == ("a\\b.txt",)
    base = json.loads((staging.root / ".base" / "sales-a1b2c3d4.json").read_text())
    assert "a\\b.txt" not in base["files"]


def test_a_staged_folder_a_cell_removed_is_checked_out_again(staging, tmp_path):
    import shutil

    source = _shared_artifact(tmp_path / "shared")
    folder = staging.checkout(source, "sales-a1b2c3d4").folder
    shutil.rmtree(folder)

    again = staging.checkout(source, "sales-a1b2c3d4")

    assert (again.folder / "static" / "app.js").read_text() == "x()"
    assert staging.is_marked("sales-a1b2c3d4") and staging.base_kind("sales-a1b2c3d4") == "checkout"


def test_a_checked_out_folder_is_readable_like_a_created_one(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")

    folder = staging.checkout(source, "sales-a1b2c3d4").folder

    assert os.stat(folder).st_mode & 0o777 == 0o755


def test_a_file_that_vanishes_during_checkout_is_skipped(staging, tmp_path, monkeypatch):
    from anton.core.artifacts import staging as staging_mod

    source = _shared_artifact(tmp_path / "shared")
    real = staging_mod._copy_file

    def vanishing(src, dst):
        if src.name == "run.sh":
            raise FileNotFoundError(src)
        return real(src, dst)

    monkeypatch.setattr(staging_mod, "_copy_file", vanishing)
    folder = staging.checkout(source, "sales-a1b2c3d4").folder

    assert not (folder / "run.sh").exists() and (folder / "index.html").exists()


def test_an_unreadable_file_refuses_the_checkout_cleanly(staging, tmp_path, monkeypatch):
    from anton.core.artifacts import staging as staging_mod

    source = _shared_artifact(tmp_path / "shared")

    def broken(src, dst):
        raise PermissionError(src)

    monkeypatch.setattr(staging_mod, "_copy_file", broken)
    with pytest.raises(CheckoutRefused) as refused:
        staging.checkout(source, "sales-a1b2c3d4")

    assert refused.value.reason == "checkout_failed"
    assert not staging.is_marked("sales-a1b2c3d4")


def test_begin_create_records_an_empty_base_and_an_empty_snapshot(staging):
    (staging.root / "new-1").mkdir(parents=True)
    staging.begin_create("new-1", {"name": "New"})

    base = json.loads((staging.root / ".base" / "new-1.json").read_text())
    assert base == {"version": 1, "kind": "create", "files": {}, "metadata": {"name": "New"}}
    assert staging.is_marked("new-1")
    assert staging.snapshot("new-1") == {}


from anton.core.artifacts import ArtifactStore


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    return tmp_path / "shared"


def _snapshot_bytes(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _existing(shared: Path, name: str = "Sales") -> str:
    slug = ArtifactStore(shared).create(name=name, description="d", type="html-app", primary="index.html").slug
    (shared / slug / "index.html").write_text("<p>v1</p>", encoding="utf-8")
    ArtifactStore(shared).open(slug)
    return slug


def test_create_with_staging_writes_only_into_staging(shared, staging):
    shared.mkdir()
    store = ArtifactStore(shared, staging=staging)

    artifact = store.create(name="New", description="d", type="dataset")

    assert list(shared.iterdir()) == []
    assert (staging.root / artifact.slug / "metadata.json").is_file()
    assert staging.is_marked(artifact.slug) and staging.base_kind(artifact.slug) == "create"
    assert store.folder_for(artifact.slug) == staging.root / artifact.slug
    assert store.read_metadata(artifact.slug).slug == artifact.slug
    assert store.root_for(artifact.slug) == (staging.root, staging.root / artifact.slug)


def test_reads_without_a_staged_copy_never_write_the_shared_folder(shared, staging):
    slug = _existing(shared)
    (shared / slug / "extra.csv").write_text("a,b")
    before = _snapshot_bytes(shared)
    store = ArtifactStore(shared, staging=staging)

    assert [a.slug for a in store.list()] == [slug]
    assert "extra.csv" in [f.path for f in store.open(slug).files]
    assert store.find([slug])[0][0].slug == slug
    assert _snapshot_bytes(shared) == before
    assert not staging.is_marked(slug)
    assert store.root_for(slug) == (shared, shared / slug)


def test_a_write_checks_the_artifact_out_first(shared, staging):
    slug = _existing(shared)
    before = _snapshot_bytes(shared)
    store = ArtifactStore(shared, staging=staging)

    store.update(slug, primary="main.html")
    store.record_turn(slug, conversation_id="c-1", conversation_title=None, turn_index=1,
                      summary="s", files_touched=[])

    assert _snapshot_bytes(shared) == before
    staged = json.loads((staging.root / slug / "metadata.json").read_text())
    assert staged["primary"] == "main.html" and staged["provenance"][-1]["conversation"] == "c-1"
    assert staging.base_kind(slug) == "checkout"


def test_the_staged_copy_wins_in_every_read(shared, staging):
    slug = _existing(shared)
    store = ArtifactStore(shared, staging=staging)
    store.checkout(slug)
    (staging.root / slug / "index.html").write_text("<p>staged</p>")
    store.update(slug, primary="index.html")

    assert [a.slug for a in store.list()] == [slug]
    assert dict(store.iter_folders()) == {slug: staging.root / slug}
    assert store.open(slug).files[0].bytes == len("<p>staged</p>")


def test_new_slugs_are_unique_across_both_roots(shared, staging, monkeypatch):
    from anton.core.artifacts import store as store_mod

    slug = _existing(shared, "Same")
    monkeypatch.setattr(store_mod, "_new_id", lambda: slug.rsplit("-", 1)[1] + "0" * 24)

    created = ArtifactStore(shared, staging=staging).create(name="Same", description="d", type="dataset")

    assert created.slug == f"{slug}-2"


def test_a_slug_taken_only_in_staging_is_not_reused(shared, staging, monkeypatch):
    from anton.core.artifacts import store as store_mod

    shared.mkdir()
    (staging.root / "same-abcdef12").mkdir(parents=True)
    monkeypatch.setattr(store_mod, "_new_id", lambda: "abcdef12" + "0" * 24)

    created = ArtifactStore(shared, staging=staging).create(name="Same", description="d", type="dataset")

    assert created.slug == "same-abcdef12-2"


def test_discard_drops_the_staged_copy(shared, staging):
    slug = _existing(shared)
    store = ArtifactStore(shared, staging=staging)
    store.checkout(slug)

    store.discard(slug)

    assert store.folder_for(slug) == shared / slug
    assert not (staging.root / slug).exists()


def test_without_staging_the_store_is_unchanged(shared):
    slug = _existing(shared)
    store = ArtifactStore(shared)

    assert store.staging is None
    assert store.checkout(slug).folder == shared / slug
    assert store.root_for(slug) == (shared, shared / slug)
    assert dict(store.iter_folders()) == {slug: shared / slug}
    store.discard(slug)
    assert not (shared / slug).exists()


def test_folders_skip_dot_names_in_the_shared_root(shared, staging):
    slug = _existing(shared)
    temporary = shared / ".commit-new-1234"  # the server's folder while a commit runs
    temporary.mkdir()
    (temporary / "metadata.json").write_text((shared / slug / "metadata.json").read_text())

    assert dict(ArtifactStore(shared, staging=staging).iter_folders()) == {slug: shared / slug}
    assert dict(ArtifactStore(shared).iter_folders()) == {slug: shared / slug}


def test_changes_after_checkout_name_written_new_and_deleted_files(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    folder = staging.checkout(source, "sales-a1b2c3d4").folder
    (folder / "index.html").write_text("<p>v2</p>")
    (folder / "data.csv").write_text("a,b")
    (folder / "static" / "app.js").unlink()

    lists = staging.changes("sales-a1b2c3d4")

    assert lists.known
    assert lists.changed == ["data.csv", "index.html"]
    assert lists.deleted == ["static/app.js"]


def test_changes_name_paths_too_deep_to_send(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    folder = staging.checkout(source, "sales-a1b2c3d4").folder
    deep = folder.joinpath(*[f"d{i}" for i in range(contract.COMMIT_MAX_DEPTH)])
    deep.mkdir(parents=True)
    (deep / "x.txt").write_text("x")

    lists = staging.changes("sales-a1b2c3d4")

    assert lists.changed == [] and lists.deleted == []
    assert lists.too_deep == ["/".join([*(f"d{i}" for i in range(contract.COMMIT_MAX_DEPTH)), "x.txt"])]


def test_the_snapshot_moves_only_when_accepted(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    folder = staging.checkout(source, "sales-a1b2c3d4").folder
    (folder / "index.html").write_text("<p>v2</p>")
    first = staging.changes("sales-a1b2c3d4")

    assert staging.changes("sales-a1b2c3d4").changed == ["index.html"]
    staging.accept("sales-a1b2c3d4", first.stamps)
    assert staging.changes("sales-a1b2c3d4").changed == []


def test_a_slug_without_a_snapshot_sends_every_file(staging):
    folder = staging.root / "img-1"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text("{}")
    (folder / "cat.png").write_bytes(b"png")
    staging.mark("img-1")

    lists = staging.changes("img-1")

    assert not lists.known
    assert lists.changed == ["cat.png", "metadata.json"] and lists.deleted == []


def test_a_created_artifact_sends_every_file_first(staging):
    (staging.root / "new-1").mkdir(parents=True)
    (staging.root / "new-1" / "metadata.json").write_text("{}")
    staging.begin_create("new-1", {})
    (staging.root / "new-1" / "index.html").write_text("<p>x</p>")

    assert staging.changes("new-1").changed == ["index.html", "metadata.json"]


def test_a_rewrite_with_the_same_size_and_a_new_mtime_is_a_change(staging, tmp_path):
    source = _shared_artifact(tmp_path / "shared")
    folder = staging.checkout(source, "sales-a1b2c3d4").folder
    st = os.stat(folder / "index.html")
    (folder / "index.html").write_text("<p>v9</p>")
    os.utime(folder / "index.html", ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    assert staging.changes("sales-a1b2c3d4").changed == ["index.html"]


def test_a_checkout_without_an_edit_has_nothing_to_send(staging, tmp_path):
    from anton.core.artifacts import ArtifactStore

    shared = tmp_path / "shared"
    slug = ArtifactStore(shared).create(name="Sales", description="d", type="dataset").slug
    (shared / slug / "data.csv").write_text("a,b")
    ArtifactStore(shared).open(slug)
    store = ArtifactStore(shared, staging=staging)
    store.checkout(slug)

    store.open(slug)

    assert staging.changes(slug).changed == []
