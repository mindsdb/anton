"""read_refusal: which files read_text_file may read."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from types import SimpleNamespace

from anton.core.tools.file_access import (
    REFUSED_CHECKOUT,
    REFUSED_HIDDEN,
    REFUSED_OUTSIDE,
    REFUSED_OUTSIDE_CHECKOUTS,
    GIT_FILE_MAX_BYTES,
    CheckoutCopy,
    ReadRoots,
    checkout_copy,
    checkout_instead,
    git_common_folder,
    project_refusal,
    read_refusal,
    read_roots,
    repository_top,
)
from tests.conftest import link_worktree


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
    tree = link_worktree(project, tmp_path / "tree")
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


# ── the repository each checkout was made from ─────────────────────────────


def _linked(tmp_path: Path, *, gitfile: str, commondir: str | None, git_folder: str = "repo/.git") -> Path:
    """A checkout whose `.git` file holds `gitfile` and whose Git folder's
    `commondir` holds `commondir`; `{gitdir}` and `{common}` name those folders."""
    common = tmp_path / git_folder
    gitdir = common / "worktrees" / "t"
    gitdir.mkdir(parents=True)
    if commondir is not None:
        (gitdir / "commondir").write_bytes(commondir.format(common=common).encode())
    checkout = tmp_path / "t"
    checkout.mkdir()
    (checkout / ".git").write_bytes(gitfile.format(gitdir=gitdir).encode())
    return checkout


@pytest.mark.parametrize(("gitfile", "commondir", "found"), [
    pytest.param("gitdir: {gitdir}\n", "../..\n", "repo/.git", id="absolute-gitdir-relative-commondir"),
    pytest.param("gitdir: ../repo/.git/worktrees/t\n", "../..\n", "repo/.git", id="gitdir-relative-to-the-checkout"),
    pytest.param("gitdir: {gitdir}", "{common}", "repo/.git", id="no-line-end-absolute-commondir"),
    pytest.param("gitdir: {gitdir}\r\n", "../..\r\n", "repo/.git", id="crlf-line-ends-dropped"),
    pytest.param("gitdir: {gitdir}\n", None, "repo/.git/worktrees/t", id="no-commondir-the-git-folder-is-common"),
    pytest.param("{gitdir}\n", "../..\n", None, id="no-gitdir-prefix"),
    pytest.param("gitdir:{gitdir}\n", "../..\n", None, id="prefix-without-its-space"),
    pytest.param("gitdir: \n", "../..\n", None, id="prefix-without-a-path"),
    pytest.param("gitdir: {gitdir}\n", "", None, id="empty-commondir"),
    pytest.param("gitdir: {gitdir}\n", "../../missing\n", None, id="commondir-that-does-not-exist"),
    pytest.param("", "../..\n", None, id="empty-git-file"),
])
def test_git_common_folder_reads_a_checkouts_git_files_as_git_does(tmp_path, gitfile, commondir, found):
    checkout = _linked(tmp_path, gitfile=gitfile, commondir=commondir)
    assert git_common_folder(checkout) == (None if found is None else (tmp_path / found).resolve())


def test_the_common_git_folder_of_a_repository_a_bare_ones_checkout_and_no_repository(tmp_path):
    bare = _linked(tmp_path, gitfile="gitdir: {gitdir}\n", commondir="../..\n", git_folder="repo.git")
    assert git_common_folder(bare) == (tmp_path / "repo.git").resolve()
    own = tmp_path / "own"
    (own / ".git").mkdir(parents=True)
    assert git_common_folder(own) == (own / ".git").resolve()
    assert git_common_folder(tmp_path / "missing") is None


def test_a_git_file_git_would_not_read_names_no_repository(tmp_path):
    """Git reads a `.git` file only when it is a regular file of at most
    1 MiB. A larger one, or a folder or link in its place, names none."""
    large = _linked(tmp_path, gitfile="gitdir: {gitdir}\n", commondir="../..\n")
    with (large / ".git").open("ab") as gitfile:
        gitfile.write(b"\n" * GIT_FILE_MAX_BYTES)
    assert git_common_folder(large) is None
    (large / ".git").write_text("gitdir: ../repo/.git/worktrees/t\n")
    assert git_common_folder(large) == (tmp_path / "repo" / ".git").resolve()
    commondir = tmp_path / "repo" / ".git" / "worktrees" / "t" / "commondir"
    commondir.unlink()
    commondir.mkdir()
    assert git_common_folder(large) is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
@pytest.mark.parametrize("where", ["checkout", "commondir"])
def test_a_fifo_in_place_of_a_git_file_names_no_repository_without_waiting_for_a_writer(tmp_path, where):
    """A cell can put a FIFO where Git keeps a path. Reading it waits for a
    writer that never comes, so the tool thread would stall on every later
    Project path; it is refused unread."""
    checkout = _linked(tmp_path, gitfile="gitdir: {gitdir}\n", commondir="../..\n")
    fifo = checkout / ".git" if where == "checkout" else tmp_path / "repo" / ".git" / "worktrees" / "t" / "commondir"
    fifo.unlink()
    os.mkfifo(fifo)
    found: list[Path | None] = []
    reader = threading.Thread(target=lambda: found.append(git_common_folder(checkout)), daemon=True)
    reader.start()
    reader.join(5)
    stalled = reader.is_alive()
    if stalled:
        # Let the stalled read end, so the test run itself does not hang.
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        reader.join(5)
    assert not stalled
    assert found == [None]
    if where == "checkout":
        # As Git does, the walk for a Project file's repository steps over it.
        (tmp_path / ".git").mkdir()
        assert repository_top(checkout / "x.py") == tmp_path


def _git(cwd: Path, *args: str) -> str:
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "protocol.file.allow=always", *args],
        cwd=cwd, env=env, check=True, capture_output=True, text=True,
    ).stdout


def _repository(folder: Path, *init: str) -> Path:
    """A Git repository at `folder` with one commit of `README.md`."""
    folder.mkdir(parents=True, exist_ok=True)
    _git(folder, "init", "-q", *init)
    (folder / "README.md").write_text(folder.name)
    _git(folder, "add", "README.md")
    _git(folder, "commit", "-qm", folder.name)
    return folder


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@needs_git
@pytest.mark.parametrize("relative", [False, True], ids=["absolute-paths", "relative-paths"])
def test_git_common_folder_reads_a_worktree_that_git_made(tmp_path, relative):
    repository = _repository(tmp_path / "project" / "alpha")
    checkout = tmp_path / "trees" / "alpha"
    _git(repository, "-c", f"worktree.useRelativePaths={str(relative).lower()}",
         "worktree", "add", "-q", "-b", "work", str(checkout))
    named = (checkout / ".git").read_text().removeprefix("gitdir: ").strip()
    if relative and Path(named).is_absolute():
        pytest.skip("this git writes absolute worktree paths")
    assert git_common_folder(checkout) == (repository / ".git").resolve()


@needs_git
def test_a_project_that_is_a_linked_worktree_maps_through_its_repository(tmp_path):
    """A developer opens a linked worktree of their clone as the Project. Git
    adds the chat's checkout from it as another worktree of the clone, whose
    common Git folder both share."""
    main = _repository(tmp_path / "main")
    project = tmp_path / "project"
    _git(main, "worktree", "add", "-q", "-b", "project", str(project))
    tree = tmp_path / "tree"
    _git(project, "worktree", "add", "-q", "-b", "tree", str(tree))
    roots = read_roots(session=_worktree_session(project, tree))
    source = _file(project / "src" / "x.py")
    assert read_refusal(source, workspace=roots.base, owned_roots=roots.owned, project=roots.project) == REFUSED_CHECKOUT
    assert checkout_instead(resolved=source, roots=roots) == f"This chat works in {tree}; read {tree / 'src' / 'x.py'} instead."


@needs_git
def test_a_project_cloned_with_a_separate_git_folder_maps_through_it(tmp_path):
    project = _repository(tmp_path / "project", "--separate-git-dir", str(tmp_path / "storage.git"))
    tree = tmp_path / "tree"
    _git(project, "worktree", "add", "-q", "-b", "tree", str(tree))
    roots = read_roots(session=_worktree_session(project, tree))
    assert checkout_copy(_file(project / "src" / "x.py"), roots=roots) == CheckoutCopy(tree, tree / "src" / "x.py")


@needs_git
def test_a_submodules_files_map_only_through_a_checkout_of_the_submodule(tmp_path):
    """A submodule is a repository of its own, with its own common Git
    folder: a checkout of the Project's repository does not hold its files."""
    project = _repository(tmp_path / "project")
    _repository(tmp_path / "upstream-lib")
    _git(project, "submodule", "add", "-q", str(tmp_path / "upstream-lib"), "lib")
    _git(project, "commit", "-qm", "lib")
    tree, library = tmp_path / "tree", tmp_path / "library"
    _git(project, "worktree", "add", "-q", "-b", "tree", str(tree))
    roots = read_roots(session=_worktree_session(project, tree))
    source = _file(project / "lib" / "src" / "x.py")
    assert checkout_copy(source, roots=roots) is None
    _git(project / "lib", "worktree", "add", "-q", "-b", "library", str(library))
    roots = read_roots(session=_worktree_session(project, tree, library))
    assert checkout_copy(source, roots=roots) == CheckoutCopy(library, library / "src" / "x.py")
    assert checkout_copy(_file(project / "src" / "y.py"), roots=roots) == CheckoutCopy(tree, tree / "src" / "y.py")


def test_a_project_holding_its_repositories_maps_each_file_through_its_repository(tmp_path, project):
    alpha, beta = project / "alpha", project / "beta"
    first = link_worktree(alpha, tmp_path / "first")
    second = link_worktree(beta, tmp_path / "second")
    roots = read_roots(session=_worktree_session(project, first, second))
    login, config = _file(alpha / "src" / "login.py"), _file(beta / "src" / "config.py")
    assert checkout_copy(login, roots=roots) == CheckoutCopy(first, first / "src" / "login.py")
    assert checkout_copy(config, roots=roots) == CheckoutCopy(second, second / "src" / "config.py")
    assert checkout_instead(resolved=config, roots=roots) == (
        f"This chat works in {second}; read {second / 'src' / 'config.py'} instead."
    )
    # A Project file that no checkout's repository holds has no copy to name.
    notes = _file(project / "notes.md")
    assert read_refusal(notes, workspace=roots.base, owned_roots=roots.owned, project=roots.project) == REFUSED_CHECKOUT
    assert checkout_copy(notes, roots=roots) is None
    assert checkout_instead(resolved=notes, roots=roots) is None


def test_the_innermost_repository_maps_a_file_and_the_first_checkout_of_one_wins(tmp_path, project):
    nested = project / "vendor" / "lib"
    first = link_worktree(project, tmp_path / "first")
    vendored = link_worktree(nested, tmp_path / "vendored")
    again = link_worktree(project, tmp_path / "again")
    roots = read_roots(session=_worktree_session(project, first, vendored, again))
    assert checkout_copy(_file(nested / "x.py"), roots=roots) == CheckoutCopy(vendored, vendored / "x.py")
    assert checkout_copy(_file(project / "src" / "y.py"), roots=roots) == CheckoutCopy(first, first / "src" / "y.py")
    # The outer repository does not track a nested one's files, so a checkout
    # of it holds no copy of them.
    roots = read_roots(session=_worktree_session(project, first))
    assert checkout_copy(_file(nested / "x.py"), roots=roots) is None


def test_a_project_path_typed_in_another_case_maps_on_a_case_insensitive_volume(tmp_path, project):
    """macOS's default volume ignores case, and `resolve()` keeps the case the
    caller typed, so the repositories match by file identity."""
    if not (tmp_path / "PROJECT").exists():
        pytest.skip("this volume tells case apart")
    tree = link_worktree(project, tmp_path / "tree")
    roots = read_roots(session=_worktree_session(project, tree))
    _file(project / "src" / "login.py")
    typed = (tmp_path / "PROJECT" / "src" / "login.py").resolve()
    assert checkout_copy(typed, roots=roots) == CheckoutCopy(tree, tree / "src" / "login.py")


def test_a_project_inside_its_repository_maps_through_the_repositorys_top(tmp_path):
    repository = tmp_path / "repo"
    project = repository / "app"
    tree = link_worktree(repository, tmp_path / "tree")
    roots = read_roots(session=_worktree_session(project, tree))
    assert checkout_copy(_file(project / "main.py"), roots=roots) == CheckoutCopy(tree, tree / "app" / "main.py")


def test_a_checkout_with_no_repository_names_no_copy(tmp_path, project):
    private = tmp_path / "private"
    private.mkdir()
    roots = read_roots(session=_worktree_session(project, private))
    login = _file(project / "src" / "login.py")
    assert read_refusal(login, workspace=roots.base, owned_roots=roots.owned, project=roots.project) == REFUSED_CHECKOUT
    assert checkout_instead(resolved=login, roots=roots) is None
