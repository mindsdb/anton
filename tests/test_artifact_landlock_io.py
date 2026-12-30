from types import SimpleNamespace

import pytest

from anton.core.artifacts.file_io import write_artifact_text
from anton.core.backends.sandbox import CellSandbox


@pytest.fixture
def pool(tmp_path):
    root = tmp_path.resolve()
    grants = {key: root / key for key in ("project_dir", "shared_dir", "home_dir", "tmp_dir")}
    for grant in grants.values():
        grant.mkdir()
    policy = CellSandbox(**grants, read_only_dirs=(root / "resources",), user_name="artist")
    return SimpleNamespace(cell_sandbox=policy)


@pytest.mark.parametrize("grant_name", ["project_dir", "shared_dir", "home_dir", "tmp_dir"])
def test_documents_in_writable_landlock_grants(pool, grant_name):
    folder = getattr(pool.cell_sandbox, grant_name) / "artifact"
    folder.mkdir()
    write_artifact_text(folder, "prd.md", "# Brief", pool)
    assert (folder / "prd.md").read_text() == "# Brief"


def test_document_store_can_spell_a_granted_shared_folder_through_an_alias(tmp_path, pool):
    alias = tmp_path / "shared-alias"
    try:
        alias.symlink_to(pool.cell_sandbox.shared_dir, target_is_directory=True)
    except OSError:
        pytest.skip("directory links are unavailable")
    (pool.cell_sandbox.shared_dir / "artifact").mkdir()
    write_artifact_text(alias / "artifact", "spec.md", "# Spec", pool)
    assert (pool.cell_sandbox.shared_dir / "artifact/spec.md").read_text() == "# Spec"


def test_landlock_read_only_grant_is_not_an_artifact_write_root(pool):
    folder, = pool.cell_sandbox.read_only_dirs
    folder.mkdir()
    with pytest.raises(PermissionError):
        write_artifact_text(folder, "spec.md", "# Spec", pool)
    assert not (folder / "spec.md").exists()
