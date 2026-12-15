"""An HTML artifact's bundle: its page plus the files next to it (ENG-5509).

An HTML artifact is its folder. Its bundle is the primary page and every file
in the folder that passes the rules below. Everything that moves an artifact
somewhere else (the render check, the publisher, a zip download, a version)
asks this module which files those are, so the answer is the same everywhere.
cowork-server imports it; the hosting service mirrors the limits.

The rules:

- A bundle path is relative, posix, made of plain names: no ``..``, no ``.``
  or empty component, no absolute path, no backslash, NUL, colon or control
  character, and no component that starts with a dot (``.env``, ``.git/``).
- Its suffix is in ``ALLOWED_SUFFIXES`` (pages, styles, scripts, data, images,
  fonts, text). Anything else is never part of a bundle.
- Anton's own files are never part of it: the store's housekeeping
  (``metadata.json``, ``README.md``, ``.published.json``...), the generation
  inputs (``prd.md``, ``discovery.json``, ``observed-data.json``...) and the
  preview's saved page state (``state.json``, ``snapshot.json``), matched at
  the top of the folder, ignoring case.
- Only regular files with one link are listed. A symlink (to a file or a
  folder) is never followed and never listed; a FIFO, a device or a file with
  another hard link is skipped.
- Every read is descriptor-relative and opens each component with
  ``O_NOFOLLOW`` (`anton.utils.nofollow`), so a link swapped in after the
  listing makes the read fail instead of leading it out of the folder. Under
  a sandbox ``policy`` the folder must be one the person's own cells may read.
- Over ``MAX_FILE_BYTES`` for one file, ``MAX_TOTAL_BYTES`` for all of them or
  ``MAX_FILES`` files, listing raises `BundleTooLarge`: a caller never gets a
  partial bundle it could mistake for the whole artifact.
"""

from __future__ import annotations

import errno
import hashlib
import os
import posixpath
import re
import stat
import sys
import unicodedata
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from anton.core.artifacts.internal_files import (
    INLINE_SNAPSHOT_FILENAME,
    INLINE_STATE_FILENAME,
    NON_CONTENT_NAMES,
    is_bytecode_name,
)
from anton.utils.nofollow import opened_dir_nofollow

if TYPE_CHECKING:
    from anton.core.backends.sandbox import ReadPolicy

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_FILES = 500
# A bundle file nested deeper than this refuses the listing (`BundleTooLarge`):
# no artifact needs one. Deeper folders holding no bundle file are fine, up to
# HARD_MAX_DEPTH and MAX_DIRS folders in all, past which the walk stops (a
# planted folder chain must not cost it unbounded descriptors or time).
MAX_DEPTH = 16
# The longest bundle path, in characters: cowork-server caps a version's
# record of its files at this length too (ENG-5509).
MAX_PATH_CHARS = 1024
HARD_MAX_DEPTH = 64
MAX_DIRS = 5000
# Dependency folders a page's folder may hold (an npm install next to it) but
# never ships: not walked, never a bundle path. Dot-folders (.git, .venv,
# .cache...) are already out by the dot rule; `dist/` and `build/` may hold
# what the page loads, so they stay.
DEPENDENCY_DIRS = frozenset({"node_modules", "venv", "bower_components", "jspm_packages"})
# Names Windows reserves for devices, with or without an extension.
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)

_MEDIA_TYPES: dict[str, str] = {
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".md": "text/markdown",
}
ALLOWED_SUFFIXES = frozenset(_MEDIA_TYPES)
# The allowed suffixes whose files are UTF-8 text: what the artifact editor
# may write and what the publisher scrubs for secrets.
TEXT_SUFFIXES = frozenset({".html", ".htm", ".css", ".js", ".mjs", ".json", ".svg", ".txt", ".csv", ".md"})
# Text a browser runs or renders as code. Scrubbing reads these by shape only
# (`datasources.scrub_outgoing_file`): a key-named value in code is an expression.
CODE_SUFFIXES = frozenset({
    ".html", ".htm", ".js", ".mjs", ".cjs", ".css", ".svg", ".ts", ".tsx", ".jsx", ".vue", ".py",
})
# Media a published page may already reference that a bundle does not carry
# (the publisher's reference scan, flag off): documents, audio, video, more
# fonts and geodata. Never part of a bundle.
REFERENCE_ONLY_SUFFIXES = frozenset({
    ".pdf", ".mp4", ".webm", ".mp3", ".m4a", ".wav", ".ogg", ".ttf", ".otf", ".geojson", ".topojson", ".tsv",
})
REFERENCE_SUFFIXES = ALLOWED_SUFFIXES | REFERENCE_ONLY_SUFFIXES

# Names that hold keys, credentials or databases, refused everywhere a file
# could leave the folder (bundle, publisher references, editor), whatever the
# allowlist says: a scrubber reads text for known secret shapes, and a key
# file, a keystore or a SQLite file is none it can read.
_SECRET_SUFFIXES = frozenset({
    ".pem", ".key", ".p12", ".pfx", ".crt", ".cer", ".der", ".p8", ".jks", ".keystore",
    ".sqlite", ".sqlite3", ".db", ".env", ".kdbx", ".ppk", ".gpg", ".asc", ".dump", ".bak", ".sql",
})
_SECRET_PREFIXES = (
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".env", "credentials", "service-account", "service_account",
)
_SECRET_NAMES = frozenset({
    ".npmrc", ".pypirc", ".netrc", "_netrc", ".htpasswd", "htpasswd", ".pgpass", "pgpass", "keys.json", "auth.json",
})
# `secret`, `token` and `password` files: the word as the whole stem or
# followed by a separator (`secrets.json`, `token-cache.txt`,
# `passwords.csv`), with a data or config suffix. Code, styles and pages keep
# their names (`secret-santa.html`, `secrets.js`, `password-strength.js`,
# `tokenizer.js`); a scrubber reads those.
_SENSITIVE_STEM = re.compile(r"(?:secrets?|tokens?|passwords?)(?:[-_.].*)?")
_SENSITIVE_DATA_SUFFIXES = frozenset({
    ".json", ".env", ".txt", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".csv", ".tsv", ".bin", ".dat",
    ".properties", ".xml",
})

# Top-level names that are anton's, never the artifact's: housekeeping,
# generation inputs, and the preview's saved state of the page (the person's
# selections and captured form values, which a published copy must not carry).
EXCLUDED_TOP_LEVEL = frozenset(
    name.casefold() for name in (*NON_CONTENT_NAMES, INLINE_STATE_FILENAME, INLINE_SNAPSHOT_FILENAME)
)

_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_IS_WINDOWS = sys.platform == "win32"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class BundleFile:
    path: str  # posix, relative to the artifact folder; the primary page comes first
    size: int
    sha256: str  # hex
    media_type: str


class BundleError(Exception):
    """A bundle could not be listed or read."""


class BundleTooLarge(BundleError):
    """The folder holds more than a bundle may carry (one file, all files, or file count)."""


class BundleRefused(BundleError):
    """A path that breaks the bundle rules, or a folder the policy does not let us read."""


def media_type_for(path: str) -> str:
    """The media type to serve ``path`` with; ``application/octet-stream`` off the allowlist."""
    return _MEDIA_TYPES.get(posixpath.splitext(path)[1].lower(), "application/octet-stream")


def is_text_path(path: str) -> bool:
    """Whether ``path`` has one of the allowed text suffixes."""
    return posixpath.splitext(path)[1].lower() in TEXT_SUFFIXES


def _bad_char(name: str) -> bool:
    """A backslash, colon, control character or invisible format character
    (bidi overrides, zero-width), which can make a name read as another."""
    return any(
        ch in "\\:\x00" or ord(ch) < 0x20 or ord(ch) == 0x7F or unicodedata.category(ch) == "Cf"
        for ch in name
    )


def is_secret_name(path: str) -> bool:
    """Whether ``path``'s file name is one that holds keys, credentials or a
    database (see `_SECRET_SUFFIXES` and friends), or has no suffix at all
    (`id_rsa`, `credentials`, `htpasswd`). Ignores case."""
    name = posixpath.basename(path).casefold()
    stem, suffix = posixpath.splitext(name)
    if not suffix or name in _SECRET_NAMES or name.startswith(_SECRET_PREFIXES):
        return True
    if suffix in _SECRET_SUFFIXES or stem.endswith(".key") or ".sqlite" in stem:
        return True
    if suffix == ".json" and ("adminsdk" in stem or "tokens" in stem):
        return True
    return suffix in _SENSITIVE_DATA_SUFFIXES and _SENSITIVE_STEM.fullmatch(stem) is not None


def _path_rules(path: str, suffixes: frozenset[str]) -> bool:
    if not isinstance(path, str) or not path or path.startswith("/") or _bad_char(path):
        return False
    if len(path) > MAX_PATH_CHARS:
        return False
    parts = path.split("/")
    for part in parts:
        if not part or part in (".", "..") or part.startswith(".") or is_bytecode_name(part):
            return False
        if part.casefold() in DEPENDENCY_DIRS:
            return False
        # Windows drops trailing dots and spaces, which would make two names one file.
        if part != part.rstrip(". "):
            return False
        if part.split(".", 1)[0].rstrip(" ").casefold() in _WINDOWS_RESERVED:
            return False
    if parts[0].casefold() in EXCLUDED_TOP_LEVEL or is_secret_name(parts[-1]):
        return False
    return posixpath.splitext(parts[-1])[1].lower() in suffixes


def is_bundle_path(path: str) -> bool:
    """Whether ``path`` may name a file of a bundle, by the path rules alone (no disk)."""
    return _path_rules(path, ALLOWED_SUFFIXES)


def is_reference_path(path: str) -> bool:
    """Whether a page's reference to ``path`` may be published by the
    reference scan (flag off): the bundle's path rules with
    `REFERENCE_SUFFIXES`, the media pages already link."""
    return _path_rules(path, REFERENCE_SUFFIXES)


def _folder_parts(folder: Path, policy: ReadPolicy | None) -> tuple[str, tuple[str, ...]]:
    """The root and components to open ``folder`` by, after the policy approves it.

    The folders above the artifact folder are resolved (they are the host's:
    the workspace, a user's home spelled through an alias); the artifact
    folder itself is not, and is opened with O_NOFOLLOW, so an artifact folder
    that is a link to somewhere else is refused rather than read.
    """
    folder = Path(os.path.abspath(folder))
    if folder.name in ("", ".", ".."):
        raise BundleRefused("not an artifact folder")
    real = Path(os.path.realpath(folder.parent)) / folder.name
    if policy is not None and not policy.allows_read(real):
        raise BundleRefused("the artifact folder is outside the files this conversation may read")
    return real.anchor, real.parts[1:]


def _open_child_dir(name: str, dir_fd: int) -> int:
    return os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=dir_fd)


def _open_file_at(name: str, dir_fd: int | None, path: Path | None) -> int:
    """A read descriptor for a lone regular file, never through a link."""
    if dir_fd is None:
        assert path is not None
        if path.is_symlink():
            raise OSError(errno.ELOOP, "refused to follow a symlink", str(path))
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    else:
        fd = os.open(name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", name)
        if not _IS_WINDOWS and st.st_nlink != 1:
            raise OSError(errno.EMLINK, "refused a file with another hard link", name)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _walk(folder: Path, policy: ReadPolicy | None) -> list[str]:
    """Every candidate bundle path below ``folder``: regular, unlinked, passing the rules.

    Prunes dot-folders, anton's top-level folders and links without descending.
    Stops with `BundleTooLarge` as soon as there are more than ``MAX_FILES``
    or a folder is nested deeper than ``MAX_DEPTH``.
    """
    root, parts = _folder_parts(folder, policy)
    found: list[str] = []
    dirs = [0]
    with opened_dir_nofollow(root, parts, list_entries=True) as top_fd:
        walker = (
            _walk_paths(Path(root, *parts), "", 0, dirs) if top_fd is None
            else _walk_fd(os.dup(top_fd), "", 0, dirs)
        )
        for rel in walker:
            if rel.count("/") > MAX_DEPTH:
                walker.close()
                raise BundleTooLarge(f"{rel} is nested deeper than the {MAX_DEPTH} folder levels a bundle may hold")
            found.append(rel)
            if len(found) > MAX_FILES:
                walker.close()
                raise BundleTooLarge(f"the folder holds more than the {MAX_FILES} files a bundle may carry")
    return found


def _keep_dir(name: str, prefix: str, depth: int, dirs: list[int]) -> bool:
    if name.startswith(".") or is_bytecode_name(name) or _bad_char(name) or name.casefold() in DEPENDENCY_DIRS:
        return False
    if not prefix and name.casefold() in EXCLUDED_TOP_LEVEL:
        return False
    dirs[0] += 1
    if depth >= HARD_MAX_DEPTH or dirs[0] > MAX_DIRS:
        raise BundleTooLarge(
            f"the folder holds more than {MAX_DIRS} folders or nests them deeper than {HARD_MAX_DEPTH} levels"
        )
    return True


def _walk_fd(dir_fd: int, prefix: str, depth: int, dirs: list[int]) -> Iterator[str]:
    """Walk an open directory; owns and closes ``dir_fd``."""
    try:
        with os.scandir(dir_fd) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = f"{prefix}{entry.name}"
            try:
                st = os.lstat(entry.name, dir_fd=dir_fd)
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                if not _keep_dir(entry.name, prefix, depth, dirs):
                    continue
                try:
                    child = _open_child_dir(entry.name, dir_fd)
                except OSError:
                    continue
                yield from _walk_fd(child, f"{rel}/", depth + 1, dirs)
            elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and is_bundle_path(rel):
                yield rel
    finally:
        os.close(dir_fd)


def _walk_paths(directory: Path, prefix: str, depth: int, dirs: list[int]) -> Iterator[str]:
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return
    for entry in entries:
        rel = f"{prefix}{entry.name}"
        try:
            st = entry.lstat()
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            continue
        if stat.S_ISDIR(st.st_mode):
            if _keep_dir(entry.name, prefix, depth, dirs):
                yield from _walk_paths(entry, f"{rel}/", depth + 1, dirs)
        elif stat.S_ISREG(st.st_mode) and is_bundle_path(rel):
            yield rel


class _OpenFolder:
    """The artifact folder opened once, for reading bundle files below it without following links."""

    def __init__(self, folder: Path, policy: ReadPolicy | None) -> None:
        self._root, self._parts = _folder_parts(folder, policy)

    def open(self, rel: str) -> int:
        if not is_bundle_path(rel):
            raise BundleRefused(f"{rel!r} is not a bundle path")
        *dirs, name = rel.split("/")
        with opened_dir_nofollow(self._root, (*self._parts, *dirs)) as dir_fd:
            return _open_file_at(name, dir_fd, Path(self._root, *self._parts, *dirs, name))


def _read_fd(fd: int, *, limit: int, shown: str) -> bytes:
    with os.fdopen(fd, "rb") as handle:
        if os.fstat(handle.fileno()).st_size > limit:
            raise BundleTooLarge(f"{shown} is over {limit} bytes")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise BundleTooLarge(f"{shown} is over {limit} bytes")
    return data


def bundle_files(folder: Path, *, primary: str, policy: ReadPolicy | None = None) -> list[BundleFile]:
    """The bundle of the artifact in ``folder`` whose page is ``primary``, primary first.

    Raises `BundleRefused` when ``primary`` is not a bundle path or not a
    regular file in the folder (or the policy refuses the folder), and
    `BundleTooLarge` over any cap. Files that change or vanish while listed
    are skipped; a file that grows past a cap still raises.
    """
    if not is_bundle_path(primary):
        raise BundleRefused(f"{primary!r} is not a bundle path")
    opened = _OpenFolder(folder, policy)
    try:
        paths = _walk(folder, policy)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise BundleRefused("the artifact folder is a link or not a folder; links are never followed") from exc
        raise BundleError(f"could not list the artifact folder: {exc.strerror or type(exc).__name__}") from exc
    if primary not in paths:
        raise BundleRefused(f"{primary} is not a regular file in the artifact folder")
    if len(paths) > MAX_FILES:
        raise BundleTooLarge(f"the folder holds {len(paths)} files, over the {MAX_FILES} a bundle may carry")
    ordered = [primary, *(p for p in paths if p != primary)]
    out: list[BundleFile] = []
    total = 0
    for rel in ordered:
        try:
            fd = opened.open(rel)
        except OSError:
            if rel == primary:
                raise BundleRefused(f"{primary} could not be opened") from None
            continue
        with os.fdopen(fd, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size > MAX_FILE_BYTES:
                raise BundleTooLarge(f"{rel} is {size} bytes, over the {MAX_FILE_BYTES} one file may hold")
            total += size
            if total > MAX_TOTAL_BYTES:
                raise BundleTooLarge(f"the bundle is over the {MAX_TOTAL_BYTES} bytes it may hold")
            digest = hashlib.sha256()
            read = 0
            while chunk := handle.read(_CHUNK):
                read += len(chunk)
                if read > MAX_FILE_BYTES:
                    raise BundleTooLarge(f"{rel} is over the {MAX_FILE_BYTES} one file may hold")
                digest.update(chunk)
        total += read - size
        if total > MAX_TOTAL_BYTES:
            raise BundleTooLarge(f"the bundle is over the {MAX_TOTAL_BYTES} bytes it may hold")
        out.append(BundleFile(path=rel, size=read, sha256=digest.hexdigest(), media_type=media_type_for(rel)))
    return out


def read_bundle_file(
    folder: Path, rel: str, *, policy: ReadPolicy | None = None, limit: int = MAX_FILE_BYTES
) -> bytes:
    """The bytes of the bundle file ``rel`` in ``folder``.

    Raises `BundleRefused` for a path off the rules, `BundleTooLarge` over
    ``limit``, OSError when it is not a lone regular file reachable without a
    link (FileNotFoundError when it is missing).
    """
    fd = _OpenFolder(folder, policy).open(rel)
    return _read_fd(fd, limit=limit, shown=rel)


def iter_bundle(
    folder: Path, files: list[BundleFile], *, policy: ReadPolicy | None = None
) -> Iterator[tuple[BundleFile, bytes]]:
    """Each listed file with its bytes, one file in memory at a time.

    Every file is read once, no-follow, and must still hold what the listing
    hashed: one that changed (or grew) since raises `BundleError`, so a
    consumer never ships bytes the caps were not checked on.
    """
    opened = _OpenFolder(folder, policy)
    total = 0
    for entry in files:
        try:
            data = _read_fd(opened.open(entry.path), limit=min(entry.size, MAX_FILE_BYTES), shown=entry.path)
        except BundleTooLarge as exc:
            raise BundleError(f"{entry.path} changed after the bundle was listed") from exc
        except OSError as exc:
            raise BundleError(f"{entry.path} could not be read ({exc.strerror or type(exc).__name__})") from exc
        if hashlib.sha256(data).hexdigest() != entry.sha256:
            raise BundleError(f"{entry.path} changed after the bundle was listed")
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise BundleTooLarge(f"the bundle is over the {MAX_TOTAL_BYTES} bytes it may hold")
        yield entry, data


def write_bundle_zip(
    folder: Path, out: BinaryIO, *, primary: str, policy: ReadPolicy | None = None
) -> list[BundleFile]:
    """Write the bundle to ``out`` as a zip and return what went in.

    Deterministic: entries sorted by path, a fixed 1980-01-01 timestamp, mode
    0644, names taken only from `BundleFile.path`. Nothing is written until
    the listing has passed every cap; a file that changes between the listing
    and the zip raises `BundleError`, so the zip never disagrees with the list.
    """
    files = bundle_files(folder, primary=primary, policy=policy)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for entry, data in iter_bundle(folder, sorted(files, key=lambda f: f.path), policy=policy):
            info = zipfile.ZipInfo(entry.path, date_time=_ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(info, data)
    return files


def multi_file_artifacts_enabled(session_or_settings: object) -> bool:
    """The `multi_file_artifacts` setting, read from a session's settings or settings themselves.

    False when neither carries it, so a host that never heard of the flag
    keeps single-file behaviour.
    """
    settings = getattr(session_or_settings, "_settings", session_or_settings)
    return getattr(settings, "multi_file_artifacts", False) is True


__all__ = [
    "ALLOWED_SUFFIXES",
    "CODE_SUFFIXES",
    "EXCLUDED_TOP_LEVEL",
    "MAX_FILES",
    "MAX_FILE_BYTES",
    "MAX_TOTAL_BYTES",
    "TEXT_SUFFIXES",
    "BundleError",
    "BundleFile",
    "BundleRefused",
    "BundleTooLarge",
    "bundle_files",
    "is_bundle_path",
    "is_reference_path",
    "is_secret_name",
    "is_text_path",
    "iter_bundle",
    "media_type_for",
    "multi_file_artifacts_enabled",
    "read_bundle_file",
    "write_bundle_zip",
]
