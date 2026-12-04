"""A conversation's artifact staging area: where a cloud turn writes artifacts.

The project's shared artifacts folder is read-only in the pod. A new artifact,
or a copy of an existing one taken by `checkout`, lives here until
cowork-server moves it into the shared folder (`commit_artifacts`). The
server treats everything in this folder as hostile input: the manifest and
base only tell it which slugs to look at and which files the turn left alone.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import secrets
import stat
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from anton.core.artifacts.staging_contract import (
    BASE_DIRNAME,
    MANIFEST_DIRNAME,
    MARKER_SAVED,
    STATE_FORMAT_VERSION,
    is_commit_protected,
    is_transportable_path,
)

_log = logging.getLogger(__name__)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# Opening a FIFO planted at the name returns at once instead of waiting for
# the other end; the regular-file check then refuses it.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def iter_staged_files(folder: Path) -> Iterator[tuple[str, os.stat_result]]:
    """(relative path, lstat) of each regular file a commit carries: never a
    protected name, a link or a special file. Directories are not followed
    through links. A missing folder yields nothing."""
    stack: list[tuple[str, tuple[str, ...]]] = [(os.fspath(folder), ())]
    while stack:
        current, prefix = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            parts = (*prefix, entry.name)
            if is_commit_protected(parts) or not is_transportable_path(parts):
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                stack.append((entry.path, parts))
            elif stat.S_ISREG(st.st_mode):
                yield "/".join(parts), st


def _replace_file(path: Path, data: bytes) -> None:
    """Write `path` through a fresh temporary name that a cell cannot have
    planted (exclusive create, no link followed), then rename over it."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o644)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


class StagingArea:
    """The staging folder of one conversation, shared by every store of a turn."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    # ── names ───────────────────────────────────────────────────

    @staticmethod
    def key(slug: str) -> str:
        """`slug` as one folder name; ValueError for anything that is not one."""
        text = str(slug).replace("\\", "/")
        if "\x00" in text or text.startswith("/"):
            raise ValueError(f"not an artifact slug: {slug!r}")
        parts = [part for part in PurePosixPath(text).parts if part != "."]
        if len(parts) != 1 or parts[0] == ".." or parts[0].startswith("."):
            raise ValueError(f"not an artifact slug: {slug!r}")
        return parts[0]

    def _marker(self, slug: str) -> Path:
        return self._root / MANIFEST_DIRNAME / self.key(slug)

    def _base_path(self, slug: str) -> Path:
        return self._root / BASE_DIRNAME / f"{self.key(slug)}.json"

    # ── manifest ────────────────────────────────────────────────

    def is_marked(self, slug: str) -> bool:
        try:
            st = os.lstat(self._marker(slug))
        except (OSError, ValueError):
            return False
        return stat.S_ISREG(st.st_mode)

    def marked_slugs(self) -> list[str]:
        try:
            with os.scandir(self._root / MANIFEST_DIRNAME) as it:
                names = [entry.name for entry in it]
        except OSError:
            return []
        return sorted(name for name in names if not name.startswith(".") and self.is_marked(name))

    def mark(self, slug: str) -> None:
        """Add `slug` to the manifest. A cell's process marks slugs too, so
        each marker is its own file: creating one is atomic, a shared list is not."""
        marker = self._marker(slug)
        marker.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(marker, os.O_RDONLY | os.O_CREAT | _O_NOFOLLOW | _O_NONBLOCK, 0o644)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError(f"not a regular file: {marker}")
        finally:
            os.close(fd)

    def mark_saved(self, slug: str) -> None:
        """Record that a slug this turn created was saved once, so the server
        reads a missing shared folder as deleted, not as new. Nothing when the
        slug was discarded meanwhile: a new marker would bring it back."""
        if not self.is_marked(slug):
            return
        _replace_file(self._marker(slug), MARKER_SAVED.encode("ascii"))

    # ── base ────────────────────────────────────────────────────

    def write_base(self, slug: str, *, kind: str, files: dict[str, str], metadata: dict) -> None:
        """The artifact as checkout or create found it. Written once: a later
        call keeps the first base, which is what the server compares against."""
        path = self._base_path(slug)
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": STATE_FORMAT_VERSION, "kind": kind, "files": files, "metadata": metadata}
        # ASCII JSON: a lone surrogate from an undecodable name cannot be written as UTF-8.
        _replace_file(path, json.dumps(payload).encode("ascii"))

    def base_kind(self, slug: str) -> str | None:
        try:
            data = json.loads(self._base_path(slug).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        kind = data.get("kind") if isinstance(data, dict) else None
        return kind if isinstance(kind, str) else None

    # ── removal ─────────────────────────────────────────────────

    def discard(self, slug: str) -> None:
        """Remove the staged folder, base and marker of `slug`; reads then see the shared folder."""
        key = self.key(slug)
        # Marker, then base, then folder: a process killed half way leaves a
        # folder nobody marked, which the next checkout replaces and the server
        # never reads, never a marker that points at half a folder.
        for path in (self._marker(key), self._base_path(key)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                _log.warning("could not remove a staging record", exc_info=True)
        folder = self._root / key
        try:
            if stat.S_ISLNK(os.lstat(folder).st_mode):
                folder.unlink()
            else:
                from anton.utils import nofollow

                nofollow.rmtree_nofollow(self._root, folder)
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            _log.warning("could not remove the staged copy of an artifact", exc_info=True)
