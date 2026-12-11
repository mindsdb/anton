"""Where a cloud turn creates new artifacts, and which artifact folders it may write.

When the project's shared artifacts folder is mounted read-only (with a
writable mount for each artifact the turn's user owns), a new artifact is
created in the conversation's staging folder, and cowork-server moves it into
the shared folder at the end of the turn. Whether an artifact may be changed
is read from its folder: the mounts decide, not a list from the server.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from anton.core.artifacts.internal_files import METADATA_FILENAME
from anton.core.artifacts.staging_contract import STAGING_RELPATH

CLOUD_ARTIFACTS_ROOT_ENV = "ANTON_CLOUD_ARTIFACTS_ROOT"
CLOUD_WORKSPACE_PATH_ENV = "ANTON_CLOUD_WORKSPACE_PATH"
# An execution-only turn: its workspace dies with the pod, so nothing staged
# there would ever reach the project.
EPHEMERAL_WORKSPACE_PATH = "/workspace-ephemeral"


def folder_is_read_only(folder: Path | str) -> bool:
    """Whether FOLDER exists and this process may not write into it."""
    try:
        return os.path.isdir(folder) and not os.access(folder, os.W_OK)
    except (OSError, ValueError):
        return False


def any_read_only_artifact(root: Path | str) -> bool:
    """Whether ROOT holds an artifact folder (a real folder with `metadata.json`) this process may not write."""
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                try:
                    if not entry.is_dir(follow_symlinks=False) or os.access(entry.path, os.W_OK):
                        continue
                except OSError:
                    continue
                if os.path.isfile(os.path.join(entry.path, METADATA_FILENAME)):
                    return True
    except OSError:
        return False
    return False


def cloud_staging_root(environ: Mapping[str, str] | None = None) -> Path | None:
    """The conversation's staging folder when this cloud turn creates new
    artifacts there, else None: the project's artifacts root is set, exists
    and is not writable, and the workspace is a conversation's persistent one.
    Reads the process environment unless ENVIRON is given."""
    env = os.environ if environ is None else environ
    artifacts = (env.get(CLOUD_ARTIFACTS_ROOT_ENV) or "").strip()
    workspace = (env.get(CLOUD_WORKSPACE_PATH_ENV) or "").strip()
    if not (os.path.isabs(artifacts) and os.path.isabs(workspace)):
        return None
    if os.path.normpath(workspace) == EPHEMERAL_WORKSPACE_PATH:
        return None
    if not folder_is_read_only(artifacts):
        return None
    return Path(os.path.realpath(workspace)) / STAGING_RELPATH


def staged_key(slug: str) -> str | None:
    """SLUG as one folder name (`<slug>/` and `./<slug>` included); None for anything else."""
    text = str(slug).replace("\\", "/")
    if not text or "\x00" in text or text.startswith("/"):
        return None
    parts = [part for part in PurePosixPath(text).parts if part != "."]
    if len(parts) != 1 or parts[0] == ".." or parts[0].startswith("."):
        return None
    return parts[0]


def staged_folder(staging_root: Path | str, slug: str) -> Path | None:
    """SLUG's folder in the staging folder when it is a real folder there
    with a regular `metadata.json` of its own, else None.

    A cell can recreate the staging path of an artifact already moved into
    the shared folder (a path from an earlier turn); such a folder has no
    `metadata.json` and must not hide the shared folder of the same slug."""
    key = staged_key(slug)
    if key is None:
        return None
    folder = Path(staging_root) / key
    try:
        if not stat.S_ISDIR(os.lstat(folder).st_mode):
            return None
        if not stat.S_ISREG(os.lstat(folder / METADATA_FILENAME).st_mode):
            return None
    except OSError:
        return None
    return folder


def map_pad_path(
    text: str, *, artifacts_root: Path | str | None, staging_root: Path | str | None, workspace: Path | str,
) -> Path:
    """A cell's path argument as an absolute path: `.anton/artifacts/<slug>/...`
    goes into the staging folder for a new artifact staged there, else under
    the artifacts root when one is set; any other relative path is under the workspace."""
    path = Path(text).expanduser()
    if path.is_absolute():
        return path
    parts = Path(text.replace("\\", "/")).parts
    if artifacts_root and parts[:2] == (".anton", "artifacts"):
        rest = parts[2:]
        # A cell's copy of a shared artifact in staging is not a new artifact.
        if (
            staging_root and rest and staged_folder(staging_root, rest[0]) is not None
            and not os.path.lexists(Path(artifacts_root) / rest[0])
        ):
            return Path(staging_root).joinpath(*rest)
        return Path(artifacts_root).joinpath(*rest)
    return Path(workspace) / path


def artifact_staging_root_of(session) -> Path | None:
    """The session's staging folder for new artifacts; None without one, and
    for the partial sessions hosts and tests pass."""
    root = getattr(session, "_artifact_staging_root", None)
    return root if isinstance(root, Path) else None


def owned_artifact_roots(session) -> tuple[Path, ...]:
    """The artifact folders anton manages for SESSION: the artifacts root and,
    in a staging turn, the staging folder. Values that are not paths (test
    doubles, partial sessions) are left out."""
    roots = (
        getattr(getattr(session, "_workspace", None), "artifacts_dir", None),
        artifact_staging_root_of(session),
    )
    return tuple(root for root in roots if isinstance(root, Path))


def pad_artifact_store(environ: Mapping[str, str], *, workspace: str):
    """The store a cell's `generate_image()` makes its image artifact in: the
    artifacts root the runtime passed, with its staging folder when there is one."""
    from anton.core.artifacts.store import ArtifactStore
    from anton.core.backends.wire import ARTIFACTS_ROOT_ENV, ARTIFACTS_STAGING_ENV

    root = map_pad_path(
        ".anton/artifacts", artifacts_root=environ.get(ARTIFACTS_ROOT_ENV), staging_root=None, workspace=workspace,
    )
    staging = (environ.get(ARTIFACTS_STAGING_ENV) or "").strip()
    return ArtifactStore(root, staging_root=staging or None)
