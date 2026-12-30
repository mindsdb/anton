"""The staging folder: when a cloud turn creates new artifacts there, and which folders anton may write."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.artifacts.staging import (
    any_read_only_artifact,
    cloud_staging_root,
    folder_is_read_only,
    map_pad_path,
    owned_artifact_roots,
    staged_folder,
    staged_key,
)
from tests._read_only_helpers import deny_writes


@pytest.fixture
def cloud(tmp_path) -> dict[str, str]:
    shared = tmp_path / "project-artifacts"
    workspace = tmp_path / "workspace"
    shared.mkdir()
    workspace.mkdir()
    return {"ANTON_CLOUD_ARTIFACTS_ROOT": str(shared), "ANTON_CLOUD_WORKSPACE_PATH": str(workspace)}


def _staging_of(cloud: dict[str, str]) -> Path:
    return Path(os.path.realpath(cloud["ANTON_CLOUD_WORKSPACE_PATH"])) / ".anton" / "artifact-staging"


def test_a_read_only_shared_root_in_a_persistent_workspace_uses_staging(cloud, monkeypatch):
    deny_writes(monkeypatch, Path(cloud["ANTON_CLOUD_ARTIFACTS_ROOT"]))

    assert cloud_staging_root(cloud) == _staging_of(cloud)


def test_a_writable_shared_root_uses_no_staging(cloud):
    assert cloud_staging_root(cloud) is None


@pytest.mark.parametrize("ephemeral", ["/workspace-ephemeral", "/workspace-ephemeral/"])
def test_an_ephemeral_workspace_uses_no_staging(cloud, monkeypatch, ephemeral):
    deny_writes(monkeypatch, Path(cloud["ANTON_CLOUD_ARTIFACTS_ROOT"]))

    assert cloud_staging_root({**cloud, "ANTON_CLOUD_WORKSPACE_PATH": ephemeral}) is None


@pytest.mark.parametrize("name", ["ANTON_CLOUD_ARTIFACTS_ROOT", "ANTON_CLOUD_WORKSPACE_PATH"])
def test_without_either_cloud_path_there_is_no_staging(cloud, monkeypatch, name):
    deny_writes(monkeypatch, Path(cloud["ANTON_CLOUD_ARTIFACTS_ROOT"]))

    assert cloud_staging_root({key: value for key, value in cloud.items() if key != name}) is None
    assert cloud_staging_root({**cloud, name: "  "}) is None
    assert cloud_staging_root({**cloud, name: "relative/path"}) is None


def test_a_missing_shared_root_uses_no_staging(cloud, tmp_path):
    assert cloud_staging_root({**cloud, "ANTON_CLOUD_ARTIFACTS_ROOT": str(tmp_path / "nowhere")}) is None


def test_the_process_environment_is_the_default(cloud, monkeypatch):
    for name, value in cloud.items():
        monkeypatch.setenv(name, value)
    deny_writes(monkeypatch, Path(cloud["ANTON_CLOUD_ARTIFACTS_ROOT"]))

    assert cloud_staging_root() == _staging_of(cloud)


def test_a_folder_is_read_only_when_it_cannot_be_written(tmp_path, monkeypatch):
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    mine.mkdir()
    theirs.mkdir()
    deny_writes(monkeypatch, theirs)

    assert folder_is_read_only(theirs)
    assert not folder_is_read_only(mine)
    assert not folder_is_read_only(tmp_path / "missing")


def test_a_writable_mount_inside_a_read_only_root_is_writable(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    (root / "mine").mkdir(parents=True)
    (root / "theirs").mkdir()
    deny_writes(monkeypatch, root, allow=(root / "mine",))

    assert folder_is_read_only(root)
    assert folder_is_read_only(root / "theirs")
    assert not folder_is_read_only(root / "mine")


def _artifact_folder(root: Path, slug: str) -> Path:
    folder = root / slug
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text("{}", encoding="utf-8")
    return folder


def test_a_root_with_a_read_only_artifact_has_one(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    _artifact_folder(root, "mine-1")
    _artifact_folder(root, "theirs-2")
    assert not any_read_only_artifact(root)

    deny_writes(monkeypatch, root, allow=(root / "mine-1",))

    assert any_read_only_artifact(root)


def test_folders_that_are_not_artifacts_do_not_count(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    _artifact_folder(root, "mine-1")
    (root / "made-by-kubelet").mkdir()
    _artifact_folder(root, ".commit-new-ab12")
    _artifact_folder(tmp_path / "elsewhere", "theirs-2")
    (root / "alias").symlink_to(tmp_path / "elsewhere" / "theirs-2")
    deny_writes(monkeypatch, root, tmp_path / "elsewhere", allow=(root / "mine-1",))

    assert not any_read_only_artifact(root)


def test_a_missing_root_has_no_read_only_artifact(tmp_path):
    assert not any_read_only_artifact(tmp_path / "nowhere")


@pytest.mark.parametrize("spelling", ["sales-1", "sales-1/", "./sales-1", "sales-1/."])
def test_a_slug_spelling_names_one_folder(spelling):
    assert staged_key(spelling) == "sales-1"


@pytest.mark.parametrize("bad", ["", ".", "..", ".hidden", "a/b", "/abs", "a\x00b", "../x"])
def test_a_name_that_is_not_one_folder_is_no_slug(bad):
    assert staged_key(bad) is None


def test_only_a_real_folder_is_a_staged_artifact(tmp_path):
    staging = tmp_path / "staging"
    _artifact_folder(staging, "new-1")
    (staging / "file").write_text("x", encoding="utf-8")
    (staging / "link").symlink_to(staging / "new-1")

    assert staged_folder(staging, "new-1") == staging / "new-1"
    assert staged_folder(staging, "new-1/") == staging / "new-1"
    for name in ("file", "link", "missing", "../staging"):
        assert staged_folder(staging, name) is None
    assert staged_folder(tmp_path / "no-staging", "new-1") is None


def test_a_staging_folder_without_its_own_metadata_file_is_no_staged_artifact(tmp_path):
    """A cell can recreate the staging path of an artifact already moved into the shared folder."""
    staging = tmp_path / "staging"
    (staging / "bare-1").mkdir(parents=True)
    (staging / "bare-1" / "index.html").write_text("<p>late</p>", encoding="utf-8")
    (staging / "dir-1" / "metadata.json").mkdir(parents=True)
    _artifact_folder(tmp_path / "elsewhere", "real-1")
    (staging / "link-1").mkdir()
    (staging / "link-1" / "metadata.json").symlink_to(tmp_path / "elsewhere" / "real-1" / "metadata.json")

    for name in ("bare-1", "dir-1", "link-1"):
        assert staged_folder(staging, name) is None


def test_a_cell_path_into_a_staged_artifact_maps_into_staging(tmp_path):
    staging = tmp_path / "staging"
    _artifact_folder(staging, "new-1")

    mapped = map_pad_path(
        ".anton/artifacts/new-1/hero.png",
        artifacts_root=str(tmp_path / "shared"), staging_root=str(staging), workspace=str(tmp_path / "ws"),
    )

    assert mapped == staging / "new-1" / "hero.png"


def test_a_cell_path_into_an_existing_artifact_maps_into_the_shared_root(tmp_path):
    staging = tmp_path / "staging"
    (staging / "new-1").mkdir(parents=True)

    mapped = map_pad_path(
        ".anton/artifacts/old-1/hero.png",
        artifacts_root=str(tmp_path / "shared"), staging_root=str(staging), workspace=str(tmp_path / "ws"),
    )

    assert mapped == tmp_path / "shared" / "old-1" / "hero.png"


def test_a_cell_path_into_a_moved_artifact_maps_into_the_shared_root(tmp_path):
    staging = tmp_path / "staging"
    (staging / "moved-1").mkdir(parents=True)

    mapped = map_pad_path(
        ".anton/artifacts/moved-1/hero.png",
        artifacts_root=str(tmp_path / "shared"), staging_root=str(staging), workspace=str(tmp_path / "ws"),
    )

    assert mapped == tmp_path / "shared" / "moved-1" / "hero.png"


def test_without_staging_cell_paths_map_as_before(tmp_path):
    ws = str(tmp_path / "ws")
    shared = str(tmp_path / "shared")

    assert map_pad_path(".anton/artifacts/new-1/a.png", artifacts_root=shared, staging_root=None, workspace=ws) \
        == tmp_path / "shared" / "new-1" / "a.png"
    assert map_pad_path(".anton/artifacts", artifacts_root=shared, staging_root=None, workspace=ws) \
        == tmp_path / "shared"
    assert map_pad_path(".anton/artifacts/new-1/a.png", artifacts_root=None, staging_root=None, workspace=ws) \
        == tmp_path / "ws" / ".anton" / "artifacts" / "new-1" / "a.png"
    assert map_pad_path("data/x.csv", artifacts_root=shared, staging_root=None, workspace=ws) \
        == tmp_path / "ws" / "data" / "x.csv"
    assert map_pad_path(str(tmp_path / "abs.png"), artifacts_root=shared, staging_root=None, workspace=ws) \
        == tmp_path / "abs.png"


def test_the_owned_roots_are_the_artifacts_root_and_the_staging_folder(tmp_path):
    workspace = SimpleNamespace(artifacts_dir=tmp_path / "shared")

    assert owned_artifact_roots(SimpleNamespace(_workspace=workspace, _artifact_staging_root=tmp_path / "staging")) \
        == (tmp_path / "shared", tmp_path / "staging")
    assert owned_artifact_roots(SimpleNamespace(_workspace=workspace)) == (tmp_path / "shared",)
    assert owned_artifact_roots(SimpleNamespace()) == ()
    assert owned_artifact_roots(SimpleNamespace(
        _workspace=SimpleNamespace(artifacts_dir="not-a-path"), _artifact_staging_root="not-a-path",
    )) == ()


def test_the_pads_image_artifact_is_created_in_staging(tmp_path):
    from anton.core.artifacts.staging import pad_artifact_store

    shared = tmp_path / "shared"
    shared.mkdir()
    staging = tmp_path / "ws" / ".anton" / "artifact-staging"
    store = pad_artifact_store(
        {"ANTON_SCRATCHPAD_ARTIFACTS_ROOT": str(shared), "ANTON_SCRATCHPAD_ARTIFACTS_STAGING": str(staging)},
        workspace=str(tmp_path / "ws"),
    )

    artifact = store.create(name="Cat", description="d", type="image")

    assert store.root == shared
    assert store.root_for(artifact.slug) == (staging, staging / artifact.slug)
    assert list(shared.iterdir()) == []


def test_without_staging_the_pads_store_is_the_one_it_was(tmp_path):
    from anton.core.artifacts.staging import pad_artifact_store

    cloud = pad_artifact_store({"ANTON_SCRATCHPAD_ARTIFACTS_ROOT": str(tmp_path / "shared")}, workspace=str(tmp_path))
    desktop = pad_artifact_store({}, workspace=str(tmp_path / "ws"))

    assert (cloud.root, cloud.staging_root) == (tmp_path / "shared", None)
    assert (desktop.root, desktop.staging_root) == (tmp_path / "ws" / ".anton" / "artifacts", None)


def test_a_cell_path_into_an_artifact_copied_into_staging_maps_into_the_shared_root(tmp_path):
    staging, shared = tmp_path / "staging", tmp_path / "shared"
    _artifact_folder(staging, "mine-1")
    _artifact_folder(shared, "mine-1")

    mapped = map_pad_path(
        ".anton/artifacts/mine-1/hero.png",
        artifacts_root=str(shared), staging_root=str(staging), workspace=str(tmp_path / "ws"),
    )

    assert mapped == shared / "mine-1" / "hero.png"
