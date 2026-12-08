"""A conversation's artifact staging area: where a cloud turn writes artifacts.

The project's shared artifacts folder is read-only in the pod. A new artifact,
or a copy of an existing one taken by `checkout`, lives here until
cowork-server moves it into the shared folder (`commit_artifacts`). The
server treats everything in this folder as hostile input: the manifest and
base only tell it which slugs to look at and which files the turn left alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import stat
import hashlib
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Protocol

from anton.core.artifacts.internal_files import METADATA_FILENAME
from anton.core.artifacts.staging_contract import (
    BASE_DIRNAME,
    BASE_KIND_CHECKOUT,
    BASE_KIND_CREATE,
    CHECKOUT_TMP_PREFIX,
    COMMIT_MAX_BYTES,
    COMMIT_MAX_DEPTH,
    COMMIT_MAX_FILES,
    COMMITTED_DIRNAME,
    DOC_FILENAME,
    MANIFEST_DIRNAME,
    MARKER_SAVED,
    STATE_FILE_MAX_BYTES,
    STATE_FORMAT_VERSION,
    is_commit_protected,
    is_transportable_path,
)

_log = logging.getLogger(__name__)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# Opening a FIFO planted at the name returns at once instead of waiting for
# the other end; the regular-file check then refuses it.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def iter_staged_files(
    folder: Path, *, too_deep: list[str] | None = None,
) -> Iterator[tuple[str, os.stat_result]]:
    """(relative path, lstat) of each regular file a commit carries: never a
    protected name, a link or a special file. Directories are not followed
    through links. A missing folder yields nothing. An entry deeper than
    COMMIT_MAX_DEPTH is left out and added to `too_deep`: the server takes
    no such path."""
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
            if len(parts) > COMMIT_MAX_DEPTH:
                if too_deep is not None:
                    too_deep.append("/".join(parts))
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                stack.append((entry.path, parts))
            elif stat.S_ISREG(st.st_mode):
                yield "/".join(parts), st


_CHUNK = 1024 * 1024


class CheckoutRefused(Exception):
    """A checkout that did not happen; `str()` is the text for the model."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class CheckoutResult:
    """The writable folder, and the paths a checkout left out (links and special files)."""

    folder: Path
    skipped: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChangeLists:
    """What changed in a staged folder since the shared folder last received it.

    `stamps` is the state the lists were taken from: after a `saved` or
    `unchanged` commit it becomes the new snapshot, so a write during the
    commit is sent next time.
    Without a snapshot (`known` false) every file counts as changed.
    """

    changed: list[str]
    deleted: list[str]
    stamps: dict[str, tuple[int, int]]
    known: bool
    # Paths no commit carries (`iter_staged_files`).
    too_deep: list[str] = field(default_factory=list)


def _stamps(folder: Path) -> dict[str, tuple[int, int]]:
    return {rel: (st.st_mtime_ns, st.st_size) for rel, st in iter_staged_files(folder)}


def _copy_file(source: Path, target: Path) -> str:
    """Copy one regular file through a descriptor that refuses a link; its sha256."""
    digest = hashlib.sha256()
    fd = os.open(source, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"not a regular file: {source}")
        with os.fdopen(os.dup(fd), "rb") as src, open(target, "xb") as dst:
            while chunk := src.read(_CHUNK):
                digest.update(chunk)
                dst.write(chunk)
        os.chmod(target, st.st_mode & 0o777)
        # The source's times: `_reconcile_files` compares them, and a new mtime
        # would rewrite metadata.json and send it with no edit made.
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
    finally:
        os.close(fd)
    return digest.hexdigest()


def _copy_tree(source: Path, target: Path, slug: str) -> tuple[dict[str, str], list[str]]:
    """Copy `source` into the empty `target`: content files only, within the
    commit limits. Returns path -> sha256 and the links and special files left out."""
    files: dict[str, str] = {}
    skipped: list[str] = []
    total = 0
    stack: list[tuple[Path, tuple[str, ...]]] = [(source, ())]
    while stack:
        current, prefix = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda entry: entry.name)
        except FileNotFoundError:
            continue  # the owner removed the folder meanwhile
        except OSError as exc:
            raise CheckoutRefused(
                "checkout_failed", f"`{slug}` could not be read for editing ({exc.strerror or exc})."
            ) from exc
        for entry in entries:
            parts = (*prefix, entry.name)
            if is_commit_protected(parts):
                continue
            rel = "/".join(parts)
            if not is_transportable_path(parts):
                skipped.append(rel)
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue  # the owner removed it meanwhile
            if len(parts) > COMMIT_MAX_DEPTH:
                raise CheckoutRefused(
                    "artifact_too_large",
                    f"`{slug}` is too deep to change here (depth over {COMMIT_MAX_DEPTH}).")
            if stat.S_ISDIR(st.st_mode):
                (target / rel).mkdir(mode=0o755)
                stack.append((Path(entry.path), parts))
                continue
            if not stat.S_ISREG(st.st_mode):
                skipped.append(rel)
                continue
            total += st.st_size
            if len(files) + 1 > COMMIT_MAX_FILES:
                raise CheckoutRefused(
                    "artifact_too_large",
                    f"`{slug}` has too many files to change here (more than {COMMIT_MAX_FILES} files).")
            if total > COMMIT_MAX_BYTES:
                raise CheckoutRefused(
                    "artifact_too_large",
                    f"`{slug}` is too large to change here (more than {COMMIT_MAX_BYTES} bytes).")
            try:
                files[rel] = _copy_file(Path(entry.path), target / rel)
            except FileNotFoundError:
                continue  # the owner removed it meanwhile
            except OSError as exc:
                raise CheckoutRefused(
                    "checkout_failed", f"`{slug}` could not be copied for editing ({rel}: {exc.strerror or exc})."
                ) from exc
    return files, sorted(skipped)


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


def map_pad_path(text: str, *, artifacts_root: str | None, staging_root: str | None, workspace: str) -> Path:
    """A cell's path argument as an absolute path: `.anton/artifacts/<slug>/...`
    goes to the staged copy when this turn has one, else to the artifacts root.
    An absolute path into the artifacts root of a checked-out slug goes there too."""
    path = Path(text).expanduser()
    if path.is_absolute():
        if artifacts_root and staging_root:
            try:
                rest = Path(os.path.normpath(path)).relative_to(os.path.normpath(artifacts_root)).parts
            except ValueError:
                return path
            if rest and StagingArea(staging_root).is_marked(rest[0]):
                return Path(staging_root).joinpath(*rest)
        return path
    parts = Path(text.replace("\\", "/")).parts
    if artifacts_root and parts[:2] == (".anton", "artifacts"):
        rest = parts[2:]
        if staging_root and rest and StagingArea(staging_root).is_marked(rest[0]):
            return Path(staging_root).joinpath(*rest)
        return Path(artifacts_root).joinpath(*rest)
    return Path(workspace) / path


def read_only_target_reason(target: Path, *, artifacts_root: str | None, staging_root: str | None) -> str | None:
    """Why a write to `target` cannot succeed in a staging turn: it is inside the
    shared artifacts folder, which is read-only there. None when it can."""
    if not (artifacts_root and staging_root):
        return None
    try:
        rest = Path(os.path.normpath(target)).relative_to(os.path.normpath(artifacts_root)).parts
    except ValueError:
        return None
    slug = rest[0] if rest else None
    if slug is None:
        return "the shared artifacts folder is read-only in this turn"
    return (
        f"`{slug}` is read-only in this turn: call `checkout_artifact('{slug}')` and write under the folder "
        "it returns"
    )


def _read_record(path: Path) -> bytes | None:
    """A staging record's bytes; None when it is missing, unreadable, not a
    regular file or over STATE_FILE_MAX_BYTES."""
    try:
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(os.dup(fd), "rb") as src:
            data = src.read(STATE_FILE_MAX_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    return data if len(data) <= STATE_FILE_MAX_BYTES else None


def _record_metadata(data: bytes | None, *, base_sha256: str | None = None) -> dict | None:
    """The `metadata` of a base or commit state record; with `base_sha256`,
    only from a commit state built on that base, as the server reads it."""
    if data is None:
        return None
    try:
        document = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(document, dict):
        return None
    if base_sha256 is not None and (
        document.get("version") != STATE_FORMAT_VERSION or document.get("base_sha256") != base_sha256
    ):
        return None
    metadata = document.get("metadata")
    return metadata if isinstance(metadata, dict) else None


def _base_bytes(kind: str, files: dict[str, str], metadata: dict) -> bytes:
    payload = {"version": STATE_FORMAT_VERSION, "kind": kind, "files": files, "metadata": metadata}
    # ASCII JSON: a lone surrogate from an undecodable name cannot be written as UTF-8.
    return json.dumps(payload).encode("ascii")


class StagingArea:
    """The staging folder of one conversation, shared by every store of a turn."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)
        # slug -> {path: (mtime_ns, size)} as the shared folder last received it.
        self._snapshots: dict[str, dict[str, tuple[int, int]]] = {}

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
        _replace_file(path, _base_bytes(kind, files, metadata))

    def restore_metadata(self, slug: str) -> None:
        """Write metadata.json back when a cell removed only that file: as the
        turn's last commit on this base left it, else as the base has it. The
        base alone would undo metadata already committed in this turn."""
        key = self.key(slug)
        base = _read_record(self._base_path(key))
        if base is None:
            return
        committed = _read_record(self._root / COMMITTED_DIRNAME / f"{key}.json")
        metadata = _record_metadata(committed, base_sha256=hashlib.sha256(base).hexdigest())
        if metadata is None:
            metadata = _record_metadata(base)
        if metadata is not None:
            _replace_file(self._root / key / METADATA_FILENAME, json.dumps(metadata, indent=2).encode("ascii"))

    def base_kind(self, slug: str) -> str | None:
        try:
            data = json.loads(self._base_path(slug).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        kind = data.get("kind") if isinstance(data, dict) else None
        return kind if isinstance(kind, str) else None

    # ── checkout and create ─────────────────────────────────────

    def snapshot(self, slug: str) -> dict[str, tuple[int, int]] | None:
        return self._snapshots.get(self.key(slug))

    def changes(self, slug: str) -> ChangeLists:
        key = self.key(slug)
        too_deep: list[str] = []
        current = {rel: (st.st_mtime_ns, st.st_size)
                   for rel, st in iter_staged_files(self._root / key, too_deep=too_deep)}
        too_deep.sort()
        before = self._snapshots.get(key)
        if before is None:
            return ChangeLists(sorted(current), [], current, known=False, too_deep=too_deep)
        changed = sorted(rel for rel, stamp in current.items() if before.get(rel) != stamp)
        deleted = sorted(rel for rel in before if rel not in current)
        return ChangeLists(changed, deleted, current, known=True, too_deep=too_deep)

    def accept(self, slug: str, stamps: dict[str, tuple[int, int]]) -> None:
        self._snapshots[self.key(slug)] = dict(stamps)

    def begin_create(self, slug: str, metadata: dict) -> None:
        """Record a new artifact whose folder the store just made in staging.
        Its snapshot is empty, so the first commit carries every file."""
        key = self.key(slug)
        self.write_base(key, kind=BASE_KIND_CREATE, files={}, metadata=metadata)
        self.mark(key)
        self._snapshots[key] = {}

    def checkout(self, source: Path, slug: str) -> CheckoutResult:
        """Copy the shared folder `source` into staging, or return the copy this turn already made."""
        from anton.utils.nofollow import rmtree_nofollow

        key = self.key(slug)
        folder = self._root / key
        if self.is_marked(key):
            if folder.is_dir() and not folder.is_symlink():
                if not (folder / METADATA_FILENAME).is_file():
                    # A cell removed only the store's file: put it back from
                    # the base so the turn's edits survive this checkout.
                    self.restore_metadata(key)
                if (folder / METADATA_FILENAME).is_file():
                    return CheckoutResult(folder)
            # A cell removed the staged copy. A `_save` into an empty folder
            # would send every other file as deleted, so start over from the
            # shared folder.
            self.discard(key)
        try:
            st = os.lstat(source)
        except FileNotFoundError:
            raise CheckoutRefused("artifact_not_found", f"There is no artifact `{key}`.") from None
        if not stat.S_ISDIR(st.st_mode):
            raise CheckoutRefused("invalid_target", f"`{key}` is not an artifact folder, so it can't be changed here.")
        if (source / DOC_FILENAME).exists():
            raise CheckoutRefused(
                "checkout_document",
                f"`{key}` is a document: change it with the doc tools, not in a scratchpad cell.")
        self._root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=CHECKOUT_TMP_PREFIX, dir=self._root))
        try:
            os.chmod(tmp, 0o755)  # mkdtemp makes 0700; a created artifact's folder is 0755
            files, skipped = _copy_tree(source, tmp, key)
            try:
                metadata = json.loads((tmp / METADATA_FILENAME).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                metadata = {}
            if os.path.lexists(folder):
                # A folder a cell made from an earlier turn's path; nobody checked it out.
                if stat.S_ISLNK(os.lstat(folder).st_mode):
                    folder.unlink()
                else:
                    rmtree_nofollow(self._root, folder)
            metadata = metadata if isinstance(metadata, dict) else {}
            if len(_base_bytes(BASE_KIND_CHECKOUT, files, metadata)) > STATE_FILE_MAX_BYTES:
                raise CheckoutRefused(
                    "artifact_too_large",
                    f"`{key}` is too large to change here (its file list is over {STATE_FILE_MAX_BYTES} bytes).")
            os.rename(tmp, folder)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self.write_base(key, kind=BASE_KIND_CHECKOUT, files=files, metadata=metadata)
        self.mark(key)
        self._snapshots[key] = _stamps(folder)
        return CheckoutResult(folder, tuple(skipped))

    # ── removal ─────────────────────────────────────────────────

    def discard(self, slug: str) -> None:
        """Remove the staged folder, base and marker of `slug`; reads then see the shared folder."""
        key = self.key(slug)
        self._snapshots.pop(key, None)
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


@dataclass(frozen=True)
class CommitReport:
    """The lines the model must read, and how each manifest slug fared."""

    lines: list[str] = field(default_factory=list)
    statuses: dict[str, str] = field(default_factory=dict)


class ArtifactCommitter(Protocol):
    async def commit(self, store, slugs: Sequence[str]) -> CommitReport: ...


async def commit_staged(session, store) -> CommitReport:
    """Send every slug in the manifest that changed since its last commit.

    Nothing without a staging area or without a committer (scheduled turns
    commit only at the end, on the host). Never raises: a change that did not
    reach the host is saved by the commit at the end of the turn.
    """
    committer = getattr(session, "_artifact_committer", None)
    staging = getattr(store, "staging", None)
    if committer is None or staging is None:
        return CommitReport()
    try:
        slugs = await asyncio.to_thread(staging.marked_slugs)
        return await committer.commit(store, slugs)
    except Exception:
        _log.warning("could not send staged artifacts to the host", exc_info=True,
                     extra={"event": "artifact_commit_call_failed"})
        return CommitReport()
