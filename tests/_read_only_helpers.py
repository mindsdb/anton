"""Read-only artifact folders for tests.

A read-only mount cannot be made in a test, and `chmod` does not stop a test
that runs as root, so this fakes what anton checks: `os.access(..., W_OK)`
says no, and a write the artifact store makes there fails with EROFS.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest


def deny_writes(monkeypatch: pytest.MonkeyPatch, *folders: Path, allow: tuple[Path, ...] = ()) -> None:
    """FOLDERS and everything below them read-only, except ALLOW and below
    (a writable mount inside a read-only one)."""
    import anton.core.artifacts.store as store_module

    denied = tuple(os.path.realpath(folder) for folder in folders)
    allowed = tuple(os.path.realpath(folder) for folder in allow)
    real_access = os.access
    real_replace = store_module.replace_text_nofollow

    def under(path, roots) -> bool:
        real = os.path.realpath(path)
        return any(real == root or real.startswith(root + os.sep) for root in roots)

    def read_only(path) -> bool:
        return under(path, denied) and not under(path, allowed)

    def access(path, mode, *args, **kwargs):
        if not isinstance(path, int) and mode & os.W_OK and read_only(path):
            return False
        return real_access(path, mode, *args, **kwargs)

    def replace(root, path, *args, **kwargs):
        if read_only(path):
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(path))
        return real_replace(root, path, *args, **kwargs)

    monkeypatch.setattr(os, "access", access)
    monkeypatch.setattr(store_module, "replace_text_nofollow", replace)
