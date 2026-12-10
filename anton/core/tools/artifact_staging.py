"""Hints after a cell whose write under an artifacts folder went wrong."""

from __future__ import annotations

import logging
import os
import re
import stat
from pathlib import Path

from anton.core.artifacts.internal_files import METADATA_FILENAME
from anton.core.artifacts.listing import _escape
from anton.core.artifacts.staging import staged_folder, staged_key

_log = logging.getLogger(__name__)

READ_ONLY_ERROR = "Read-only file system"
MISSING_ERROR = "No such file or directory"


def _slug_after(root: Path, text: str) -> str | None:
    match = re.search(re.escape(str(root).rstrip("/")) + r"/([^/\s'\"]+)", text)
    return match.group(1) if match else None


def _named_slug(root: Path, cell_error: str) -> str | None:
    """The folder under ROOT that CELL_ERROR names as read-only or missing."""
    if READ_ONLY_ERROR not in cell_error and MISSING_ERROR not in cell_error:
        return None
    return _slug_after(root, cell_error) or _slug_after(root.resolve(), cell_error)


def cell_hint_lines(store, cell_error: str, stamps: dict[str, int] | None = None) -> list[str]:
    """What the model must read after a cell: a write under the shared
    artifacts root failed because the artifact is read-only for it or, in a
    staging turn, does not exist yet; or the cell wrote by the staging path
    of an artifact already moved into the shared root. STAMPS keeps, across
    a session's cells, the newest mtime of each such staging folder already
    hinted, so a folder no cell changed since is not hinted again. Never raises."""
    if store is None:
        return []
    try:
        lines = _hint_lines(store, cell_error) if cell_error else []
        for line in _moved_lines(store, cell_error, {} if stamps is None else stamps):
            if line not in lines:
                lines.append(line)
        return lines
    except Exception:
        _log.warning("could not read the cell's error for artifact hints", exc_info=True)
        return []


def _hint_lines(store, cell_error: str) -> list[str]:
    slug = _named_slug(Path(store.root), cell_error)
    if slug is None:
        return []
    shown = _escape(slug)
    if store.is_staged(slug):
        return [f"`{shown}` is a new artifact: write its files under {store.staging_root}/{shown}"]
    if store.read_metadata(slug) is not None:
        if READ_ONLY_ERROR not in cell_error:
            return []
        if store.staging_root is None:
            return [f"`{shown}` is read-only for you: you can read its files but not change them."]
        return [
            f"`{shown}` is read-only for you: you can read its files but not change them. If the user wants it "
            "changed, say so and offer to build a copy as a new artifact."
        ]
    if store.staging_root is None:
        return []
    return [
        f"There is no artifact `{shown}`. To read an existing one, check its slug with list_artifacts first; to "
        "make a new one, register it with create_artifact and write its files under the folder it returns."
    ]


def _moved_lines(store, cell_error: str, stamps: dict[str, int]) -> list[str]:
    """Hints for a write by the staging path of an artifact already in the
    shared root: cowork-server drops that staging folder after the turn, so
    the write would be lost."""
    if store.staging_root is None:
        return []
    staging = Path(store.staging_root)
    slugs: list[str] = []
    named = _named_slug(staging, cell_error)
    key = staged_key(named) if named is not None else None
    if key is not None and staged_folder(staging, key) is None and _in_shared_root(store, key):
        slugs.append(key)
    # `_leftover_slugs` yields only folder names that are not staged artifacts.
    for slug in _leftover_slugs(staging):
        if not _in_shared_root(store, slug):
            continue
        try:
            newest = _newest_mtime_ns(staging / slug)
        except OSError:
            continue
        if stamps.get(slug) == newest:
            continue
        stamps[slug] = newest
        slugs.append(slug)
    return [
        f"`{shown}` was already saved to the project, and writes to its staging folder are not saved; "
        f"write under {store.root}/{shown}"
        for shown in map(_escape, slugs)
    ]


def _leftover_slugs(staging: Path) -> list[str]:
    """Real folders in STAGING that are not staged artifacts: no `metadata.json` of their own."""
    try:
        with os.scandir(staging) as entries:
            names = sorted(
                entry.name for entry in entries
                if staged_key(entry.name) == entry.name and entry.is_dir(follow_symlinks=False)
            )
    except OSError:
        return []
    return [name for name in names if staged_folder(staging, name) is None]


def _in_shared_root(store, slug: str) -> bool:
    try:
        return stat.S_ISREG(os.lstat(Path(store.root) / slug / METADATA_FILENAME).st_mode)
    except OSError:
        return False


def _newest_mtime_ns(folder: Path) -> int:
    """The newest mtime in FOLDER, the folder itself included; links are not followed."""
    newest = os.lstat(folder).st_mtime_ns
    for parent, dirs, files in os.walk(folder):
        for name in (*dirs, *files):
            try:
                newest = max(newest, os.lstat(os.path.join(parent, name)).st_mtime_ns)
            except OSError:
                continue
    return newest
