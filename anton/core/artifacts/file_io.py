"""Host file operations in an artifact folder that a cell can change."""

from __future__ import annotations

import errno
import os
from pathlib import Path

from anton.core.backends.sandbox import CellSandbox, ReadPolicy, read_policy_of
from anton.utils.nofollow import write_text_nofollow


def artifact_io_paths(folder: Path, policy: ReadPolicy | None) -> tuple[Path, Path]:
    """The root and folder for descriptor-relative access to this artifact."""
    if policy is None:
        return folder, folder

    if isinstance(policy, CellSandbox):
        # The launcher refuses linked grants and skips missing optional ones.
        # In particular, a read-only grant must never become a write root.
        grants = {p for p in policy._writable_dirs() if p.is_dir() and os.path.realpath(p) == str(p)}
    else:
        # Seatbelt also grants private cache space; artifacts belong in the project.
        grants = {policy.project_dir}

    folder = folder.absolute()
    if ".." not in folder.parts:
        for grant in grants:
            if folder.is_relative_to(grant):
                return Path(grant.anchor), folder
        # A caller may spell a granted directory through an alias. Once the
        # walk reaches that grant, keep all descendants as written for nofollow.
        for parent in (*reversed(folder.parents), folder):
            grant = Path(os.path.realpath(parent))
            if grant in grants:
                return Path(grant.anchor), grant / folder.relative_to(parent)
    raise PermissionError(errno.EACCES, "artifact folder outside the writable grants", str(folder))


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
