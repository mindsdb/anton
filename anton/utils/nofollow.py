"""Host-side writes inside a workspace that refuse a symlink below its root.

Agent code can write anywhere in its project folder, and agent code that runs
unlocked can plant symlinks there that stay on the volume. The host runs
unlocked, so a bookkeeping write that followed such a link would land in
someone else's files. Each helper
opens the trusted ``root`` normally and every component below it with
``O_NOFOLLOW`` relative to its parent's descriptor, so a link at any level
raises ``OSError`` instead of being traversed, and nothing can be swapped
between the check and the write. A file the host reads, or writes in place,
must also be a regular file with no other hard link: a hard link planted
earlier is another name for someone else's file, and truncating it would
empty theirs.

Windows has no ``dir_fd`` or ``O_NOFOLLOW``. There the helpers act on the
joined path and follow links; only the single local user could have
planted one.
"""

from __future__ import annotations

import errno
import fnmatch
import os
import shutil
import stat
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_IS_WINDOWS = sys.platform == "win32"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_DIR_SEARCH = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
# Opening a FIFO planted at the name returns at once instead of waiting for
# the other end; the regular-file check then refuses it.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
# Read once, from the real rmtree: whether it can delete relative to a dir_fd.
_RMTREE_TAKES_DIR_FD = bool(getattr(shutil.rmtree, "avoids_symlink_attacks", False))


def relative_parts(root: Path | str, path: Path | str) -> tuple[str, ...]:
    """The components of ``path`` below ``root``; ValueError when it is not below it."""
    rel = Path(os.path.normpath(path)).relative_to(os.path.normpath(root))
    if not rel.parts or ".." in rel.parts:
        raise ValueError(f"{path} is not inside {root}")
    return rel.parts


def _is_link_at(name: str, dir_fd: int) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
    except OSError:
        return False


def _open_at(name: str, flags: int, mode: int, *, dir_fd: int, shown: Path) -> int:
    """``os.open(name, flags, mode, dir_fd=dir_fd)``, naming ``shown`` when a symlink refused it.

    The kernel reports a refused link as ENOTDIR or ELOOP with only the bare
    component name, which tells nobody what to remove.
    """
    try:
        return os.open(name, flags, mode, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno in (errno.ENOTDIR, errno.ELOOP) and _is_link_at(name, dir_fd):
            raise OSError(errno.ELOOP, "refused to follow a symlink", str(shown)) from exc
        raise


@contextmanager
def opened_dir_nofollow(
    root: Path | str, parts: tuple[str, ...], *, create: bool = False, list_entries: bool = False, create_after: int = 0
) -> Iterator[int | None]:
    """A descriptor for ``root/<parts...>``, each part opened with ``O_NOFOLLOW``.

    With ``create``, missing parts after the existing prefix of length
    ``create_after`` are made first; a link already at that
    name is still refused. Yields None on Windows, where callers use paths.
    """
    if _IS_WINDOWS:
        if create:
            directory = Path(root, *parts[:create_after])
            if not create_after:
                directory.mkdir(parents=True, exist_ok=True)
            for part in parts[create_after:]:
                directory /= part
                directory.mkdir(exist_ok=True)
        yield None
        return
    # Traversing ancestors needs only search permission. Listing the target
    # directory additionally needs a readable descriptor.
    final_mode = os.O_RDONLY if list_entries else _DIR_SEARCH
    fd = os.open(root, (_DIR_SEARCH if parts else final_mode) | _O_DIRECTORY | _O_CLOEXEC)
    try:
        for i, name in enumerate(parts):
            if create and i >= create_after:
                try:
                    os.mkdir(name, dir_fd=fd)
                except FileExistsError:
                    pass
            child = _open_at(
                name,
                (final_mode if i == len(parts) - 1 else _DIR_SEARCH) | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                0o777,
                dir_fd=fd,
                shown=Path(root, *parts[: i + 1]),
            )
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def make_dirs_nofollow(root: Path | str, path: Path | str) -> None:
    """``mkdir -p`` for ``path`` below ``root``, refusing a symlink at any level."""
    with opened_dir_nofollow(root, relative_parts(root, path), create=True):
        pass


def open_nofollow(
    root: Path | str, path: Path | str, flags: int, mode: int = 0o666, *, create_parents: bool = False
) -> int:
    """``os.open(path, flags)`` refusing a symlink at ``path`` or any folder above it below ``root``."""
    parts = relative_parts(root, path)
    if _IS_WINDOWS:
        if create_parents:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        return os.open(path, flags | getattr(os, "O_BINARY", 0), mode)
    with opened_dir_nofollow(root, parts[:-1], create=create_parents) as dir_fd:
        return _open_at(parts[-1], flags | _O_NOFOLLOW | _O_CLOEXEC, mode, dir_fd=dir_fd, shown=Path(path))


def _require_lone_regular_file(fd: int, *, shown: Path | str) -> None:
    """Raise OSError unless ``fd`` is a regular file with no other hard link."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "refused a file that is not a regular file", str(shown))
    if st.st_nlink != 1:
        raise OSError(errno.EMLINK, "refused a file with another hard link", str(shown))


def open_append_nofollow(root: Path | str, path: Path | str, *, mode: int = 0o644) -> int:
    """A descriptor for appending to and reading ``path`` below ``root``, created if missing.

    Refuses a symlink at ``path`` or any folder above it below ``root``, and
    anything but a regular file with no other hard link, so a link agent code
    planted can't send the write outside ``root``. Opened nonblocking, so a
    FIFO at the name can't stall the caller before that check refuses it; the
    flag has no effect on a regular file. Readable, so the caller can read
    back what it wrote from this same file instead of reopening the name.
    """
    fd = open_nofollow(root, path, os.O_RDWR | os.O_APPEND | os.O_CREAT | _O_NONBLOCK, mode)
    try:
        _require_lone_regular_file(fd, shown=path)
    except BaseException:
        os.close(fd)
        raise
    return fd


def open_read_nofollow(root: Path | str, path: Path | str) -> int:
    """Open a regular file for reading, enforcing the same link rules as host writes."""
    fd = open_nofollow(root, path, os.O_RDONLY | _O_NONBLOCK)
    try:
        if not _IS_WINDOWS:
            _require_lone_regular_file(fd, shown=path)
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_text_nofollow(root: Path | str, path: Path | str) -> str:
    """Read ``path`` as UTF-8, refusing a symlink at it or any folder above it below ``root``.

    On Linux and macOS the file must also be a regular file with no other
    hard link.
    """
    fd = open_read_nofollow(root, path)
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        return handle.read()


def read_bytes_nofollow(root: Path | str, path: Path | str, *, limit: int, tail: bool = False) -> bytes:
    """Read ``path``, refusing a symlink at it or any folder above it below ``root``.

    On Linux and macOS the file must also be a regular file with no other
    hard link, so a FIFO or a device at the name is refused before anything
    is read. Raises OSError(EFBIG) when the file holds more than ``limit``
    bytes, or reads the last ``limit`` bytes when ``tail`` is set.
    """
    fd = open_read_nofollow(root, path)
    with os.fdopen(fd, "rb") as handle:
        if tail:
            handle.seek(max(0, os.fstat(fd).st_size - limit))
            return handle.read(limit)
        too_large = OSError(errno.EFBIG, f"holds more than {limit} bytes", str(path))
        if os.fstat(fd).st_size > limit:
            raise too_large
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise too_large
    return data


def write_text_nofollow(
    root: Path | str, path: Path | str, text: str, *, create_parents: bool = False
) -> None:
    """Create or truncate ``path`` and write ``text`` as UTF-8, refusing symlinks.

    On Linux and macOS an existing file must be a regular file with no other
    hard link; it is checked before anything is truncated.
    """
    if _IS_WINDOWS:
        fd = open_nofollow(root, path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, create_parents=create_parents)
    else:
        fd = open_nofollow(root, path, os.O_WRONLY | os.O_CREAT | _O_NONBLOCK, create_parents=create_parents)
        try:
            _require_lone_regular_file(fd, shown=path)
            os.ftruncate(fd, 0)
        except BaseException:
            os.close(fd)
            raise
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def create_text_nofollow(root: Path | str, path: Path | str, text: str, *, mode: int = 0o666) -> bool:
    """Write ``text`` to ``path`` only when nothing (file, folder or link) holds the name.

    Returns whether it wrote. ``O_EXCL`` never follows a link at the name.
    """
    try:
        fd = open_nofollow(root, path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    return True


def replace_text_nofollow(
    root: Path | str, path: Path | str, text: str, *, create_parents: bool = False, mode: int = 0o666
) -> None:
    """Atomically replace a name in its pinned parent with a fresh UTF-8 file.

    Each writer creates its own temporary file exclusively. Concurrent writers
    cannot unlink each other's staged bytes. Mode is applied before umask.
    """
    _replace_nofollow(root, path, text, create_parents=create_parents, regular_only=False, mode=mode)


def replace_bytes_nofollow(root: Path | str, path: Path | str, data: bytes) -> None:
    """Write ``data`` to a temporary file and rename it over ``path`` in the
    pinned parent, byte for byte, as `replace_text_nofollow` writes text.

    Refuses a ``path`` that holds anything but a regular file (a link, a
    folder): the rename would replace the link rather than what it points
    to, and a caller putting a file back means the file it read.
    """
    _replace_nofollow(root, path, data, create_parents=False, regular_only=True)


def _replace_nofollow(
    root: Path | str,
    path: Path | str,
    data: str | bytes,
    *,
    create_parents: bool,
    regular_only: bool,
    mode: int = 0o666,
) -> None:
    """The write behind `replace_text_nofollow` (``str``, as UTF-8) and
    `replace_bytes_nofollow` (``bytes``); ``regular_only`` refuses a
    ``path`` that holds anything but a regular file, and ``mode`` is the
    new file's permission bits (before umask)."""
    parts = relative_parts(root, path)
    tmp_name = f".anton-{uuid.uuid4().hex}.tmp"
    if _IS_WINDOWS:
        target = Path(path)
        if regular_only and (target.is_symlink() or (target.exists() and not target.is_file())):
            raise OSError(errno.EINVAL, "not a regular file", os.fspath(path))
        if create_parents:
            target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(tmp_name)
        handle = tmp.open("x", encoding="utf-8") if isinstance(data, str) else tmp.open("xb")
        try:
            with handle:
                handle.write(data)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        return
    with opened_dir_nofollow(root, parts[:-1], create=create_parents) as dir_fd:
        if regular_only:
            try:
                held = os.stat(parts[-1], dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(held.st_mode):
                    raise OSError(errno.EINVAL, "not a regular file", os.fspath(path))
        fd = _open_at(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            mode,
            dir_fd=dir_fd,
            shown=Path(path).with_name(tmp_name),
        )
        handle = os.fdopen(fd, "w", encoding="utf-8") if isinstance(data, str) else os.fdopen(fd, "wb")
        try:
            with handle:
                handle.write(data)
            os.replace(tmp_name, parts[-1], src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        finally:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass


def unlink_matching_nofollow(
    root: Path | str, folder: Path | str, *, patterns: tuple[str, ...]
) -> None:
    """Unlink each file in ``folder`` whose name matches a glob in ``patterns``.

    Refuses a symlink at ``folder`` or any folder above it below ``root``. A
    matching name that is itself a link is unlinked, never followed. Best
    effort per name: one that cannot be unlinked (a folder planted at it) is
    left and the rest still go.
    """
    parts = relative_parts(root, folder)
    if _IS_WINDOWS:
        for pattern in patterns:
            for path in Path(folder).glob(pattern):
                try:
                    path.unlink()
                except OSError:
                    continue
        return
    with opened_dir_nofollow(root, parts, list_entries=True) as dir_fd:
        for name in sorted(os.listdir(dir_fd)):
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                try:
                    os.unlink(name, dir_fd=dir_fd)
                except OSError:
                    continue


def rmtree_nofollow(root: Path | str, path: Path | str) -> None:
    """Delete the folder ``path``, refusing a symlink at it or at any folder above it below ``root``."""
    parts = relative_parts(root, path)
    if _IS_WINDOWS or not _RMTREE_TAKES_DIR_FD:
        with opened_dir_nofollow(root, parts):
            pass
        shutil.rmtree(path)
        return
    with opened_dir_nofollow(root, parts[:-1]) as dir_fd:
        shutil.rmtree(parts[-1], dir_fd=dir_fd)
