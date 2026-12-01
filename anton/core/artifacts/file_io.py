"""Host file operations in an artifact folder that a cell can change."""

from __future__ import annotations

import errno
from pathlib import Path

from anton.core.backends.sandbox import ReadPolicy, read_policy_of
from anton.utils.nofollow import write_text_nofollow


def artifact_io_paths(folder: Path, policy: ReadPolicy | None) -> tuple[Path, Path]:
    """The root and folder for descriptor-relative access to this artifact."""
    if policy is None:
        return folder, folder

    project = policy.project_dir
    folder = folder.absolute()
    if ".." not in folder.parts:
        if folder.is_relative_to(project):
            return Path(project.anchor), folder
        # The caller can spell an ancestor of the granted project through a
        # system alias such as macOS /var. Canonicalize only up to the project.
        # Every component below it is opened without following links.
        for parent in (*reversed(folder.parents), folder):
            if parent.resolve() == project:
                return Path(project.anchor), project / folder.relative_to(parent)
    raise PermissionError(errno.EACCES, "artifact folder outside the granted project", str(folder))


def write_artifact_text(folder: Path, name: str, text: str, pool: object) -> None:
    if not name or Path(name).name != name or name == "..":
        raise ValueError("expected an artifact filename")
    policy = read_policy_of(pool)
    if policy is None:
        folder = folder.resolve()
        root = Path(folder.anchor)
    else:
        root, folder = artifact_io_paths(folder, policy)
    write_text_nofollow(root, folder / name, text)
