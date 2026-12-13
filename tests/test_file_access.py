"""read_refusal: which files read_text_file may read."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from types import SimpleNamespace

from anton.core.tools.file_access import (
    REFUSED_CHECKOUT,
    REFUSED_HIDDEN,
    REFUSED_OUTSIDE,
    REFUSED_OUTSIDE_CHECKOUTS,
    ReadRoots,
    checkout_instead,
    project_refusal,
    read_refusal,
    read_roots,
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    return root


def _file(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path.resolve()


def _refusal(path: Path, project: Path, owned=()):
    return read_refusal(path, workspace=project, owned_roots=owned)


def test_a_project_file_is_readable(project):
    assert _refusal(_file(project / "data" / "sales.csv"), project) is None


@pytest.mark.parametrize("rel", [".anton/.env", ".git/config", ".env"])
def test_dot_paths_in_the_project_are_hidden(project, rel):
    assert _refusal(_file(project / rel), project) == REFUSED_HIDDEN


@pytest.mark.parametrize("rel", ["attachments/brief.md", ".anton/uploads/paste.txt"])
def test_uploads_in_the_workspace_are_readable(project, rel):
    assert _refusal(_file(project / rel), project) is None


def test_a_cowork_upload_outside_the_project_is_readable(tmp_path, project):
    upload = _file(tmp_path / ".cowork" / "files" / "1234" / "notes.txt")
    assert _refusal(upload, project) is None


def test_a_file_outside_every_root_is_refused(tmp_path, project):
    assert _refusal(_file(tmp_path / "elsewhere" / "secret.txt"), project) == REFUSED_OUTSIDE


def test_an_artifact_under_dot_anton_is_readable_through_its_owned_root(project):
    artifacts = project / ".anton" / "artifacts"
    path = _file(artifacts / "dash" / "index.html")
    assert _refusal(path, project) == REFUSED_HIDDEN
    assert _refusal(path, project, owned=(artifacts,)) is None


def test_a_dot_file_inside_an_artifact_is_hidden(project):
    artifacts = project / ".anton" / "artifacts"
    path = _file(artifacts / "dash" / "static" / ".published.json")
    assert _refusal(path, project, owned=(artifacts,)) == REFUSED_HIDDEN


def test_an_artifacts_root_outside_the_workspace(tmp_path, project):
    shared = tmp_path / "shared-artifacts"
    path = _file(shared / "dash" / "index.html")
    assert _refusal(path, project) == REFUSED_OUTSIDE
    assert _refusal(path, project, owned=(shared,)) is None


def test_an_owned_root_given_through_a_symlink(tmp_path, project):
    real = tmp_path / "real-artifacts"
    path = _file(real / "dash" / "index.html")
    link = tmp_path / "link-artifacts"
    os.symlink(real, link)
    assert _refusal(path, project, owned=(link,)) is None


def test_skill_drafts_are_readable(project):
    drafts = project / ".anton" / "skill_drafts"
    path = _file(drafts / "my-skill" / "SKILL.md")
    assert _refusal(path, project, owned=(drafts,)) is None


# ── a chat the host gave checkouts of its own ──────────────────────────────


def _worktree_session(project: Path, *trees: Path) -> SimpleNamespace:
    workspace = SimpleNamespace(base=project, artifacts_dir=project / ".anton" / "artifacts")
    return SimpleNamespace(_workspace=workspace, _scratchpads=SimpleNamespace(worktree_dirs=trees))


def test_an_ordinary_chat_reads_from_the_project(project):
    roots = read_roots(session=SimpleNamespace(_workspace=SimpleNamespace(base=project, artifacts_dir=project / ".anton" / "artifacts")))
    assert roots == ReadRoots(
        base=project, owned=(project / ".anton" / "artifacts", project / ".anton" / "skill_drafts"), project=None,
    )


def test_a_worktree_chat_reads_from_its_checkouts_and_the_projects_own_folders(tmp_path, project):
    first, second = tmp_path / "first", tmp_path / "second"
    roots = read_roots(session=_worktree_session(project, first, second))
    assert roots.base == first and roots.project == project
    assert roots.owned == (
        project / ".anton" / "artifacts", project / ".anton" / "skill_drafts", project / ".anton" / "uploads",
        first, second,
    )


def test_a_project_file_in_a_worktree_chat_names_the_checkouts_copy(tmp_path, project):
    tree = tmp_path / "tree"
    tree.mkdir()
    roots = read_roots(session=_worktree_session(project, tree))
    path = _file(project / "src" / "login.py")
    reason = read_refusal(path, workspace=roots.base, owned_roots=roots.owned, project=roots.project)
    assert reason == REFUSED_CHECKOUT
    assert checkout_instead(resolved=path, roots=roots) == f"This chat works in {tree}; read {tree / 'src' / 'login.py'} instead."


def test_a_project_dot_path_in_a_worktree_chat_stays_hidden(tmp_path, project):
    roots = read_roots(session=_worktree_session(project, tmp_path / "tree"))
    for rel in (".anton/anton.md", ".env", ".git/config"):
        path = _file(project / rel)
        assert read_refusal(path, workspace=roots.base, owned_roots=roots.owned, project=roots.project) == REFUSED_HIDDEN


def test_the_projects_artifacts_drafts_and_uploads_stay_readable_in_a_worktree_chat(tmp_path, project):
    roots = read_roots(session=_worktree_session(project, tmp_path / "tree"))
    for rel in (".anton/artifacts/dash/index.html", ".anton/skill_drafts/s/SKILL.md", ".anton/uploads/paste.txt"):
        path = _file(project / rel)
        assert read_refusal(path, workspace=roots.base, owned_roots=roots.owned, project=roots.project) is None


@pytest.mark.parametrize(("output_dir", "readable"), [
    (".anton/output", ".anton/output"),
    ("exports/anton", "exports/anton"),
    (".", None),
    ("..", None),
    ("/elsewhere/output", None),
])
def test_a_worktree_chat_reads_the_cells_output_folder_only_inside_the_project(
    tmp_path, project, output_dir, readable,
):
    """The output folder is one of anton's folders in the Project; a host
    setting that names the Project itself, or a folder outside it, grants nothing."""
    without = read_roots(session=_worktree_session(project, tmp_path / "tree"))
    session = _worktree_session(project, tmp_path / "tree")
    session._output_dir = output_dir
    roots = read_roots(session=session)
    added = [root for root in roots.owned if root not in without.owned]
    assert added == ([] if readable is None else [project / readable])
    if readable is not None:
        path = _file(project / readable / "extracted_text" / "page_0001.txt")
        assert read_refusal(path, workspace=roots.base, owned_roots=roots.owned, project=roots.project) is None
    assert read_refusal(
        _file(project / "src" / "login.py"), workspace=roots.base, owned_roots=roots.owned, project=roots.project,
    ) == REFUSED_CHECKOUT


def test_a_file_outside_every_root_in_a_worktree_chat_is_outside_its_checkouts(tmp_path, project):
    roots = read_roots(session=_worktree_session(project, tmp_path / "tree"))
    path = _file(tmp_path / "elsewhere" / "notes.md")
    assert read_refusal(path, workspace=roots.base, owned_roots=roots.owned, project=roots.project) == (
        REFUSED_OUTSIDE_CHECKOUTS
    )
    assert roots.outside == REFUSED_OUTSIDE_CHECKOUTS
    assert read_roots(session=SimpleNamespace(_workspace=SimpleNamespace(base=project))).outside == REFUSED_OUTSIDE


def test_a_tool_reading_anywhere_refuses_only_the_project_checkouts_files(tmp_path, project):
    """`project_refusal` keeps the Project cases of `read_refusal` and nothing else."""
    tree = tmp_path / "tree"
    roots = read_roots(session=_worktree_session(project, tree))
    assert project_refusal(_file(project / "docs" / "arch.png"), roots=roots) == REFUSED_CHECKOUT
    assert project_refusal(_file(project / ".github" / "logo.png"), roots=roots) == REFUSED_HIDDEN
    for path in (tmp_path / "tmp" / "chart.png", tmp_path / "tmp" / ".cache" / "chart.png",
                 tree / ".github" / "logo.png", project / ".anton" / "artifacts" / "dash" / "chart.png"):
        assert project_refusal(_file(path), roots=roots) is None, path
    ordinary = read_roots(session=SimpleNamespace(_workspace=SimpleNamespace(base=project)))
    assert project_refusal(_file(project / ".env"), roots=ordinary) is None


def test_a_tool_reading_anywhere_reads_its_own_checkouts_even_inside_the_project(tmp_path, project):
    """An agent that works in the Project folder has it as its checkout, and
    one whose checkout lies in the Project reads that checkout's dot-paths."""
    in_project = read_roots(session=_worktree_session(project, project))
    assert in_project.checkouts == (project,)
    for rel in (".github/logo.png", "docs/arch.png"):
        assert project_refusal(_file(project / rel), roots=in_project) is None, rel
    nested = project / "trees" / "tree"
    roots = read_roots(session=_worktree_session(project, nested))
    assert project_refusal(_file(nested / ".github" / "logo.png"), roots=roots) is None
    assert project_refusal(_file(project / ".github" / "logo.png"), roots=roots) == REFUSED_HIDDEN


def test_without_a_project_a_project_file_is_only_outside(tmp_path, project):
    tree = tmp_path / "tree"
    tree.mkdir()
    assert _refusal(_file(project / "src" / "login.py"), tree) == REFUSED_OUTSIDE
