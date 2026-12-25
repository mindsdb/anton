"""Read-only artifact folders and the staging layout for tests.

A read-only mount cannot be made in a test, and `chmod` does not stop a test
that runs as root, so this fakes what anton checks: `os.access(..., W_OK)`
says no, and a write the artifact store makes there fails with EROFS.

A test module uses the fixtures by assigning them to module names, which
pytest collects and ruff does not report as shadowed imports:
`shared, staging = _read_only_helpers.shared, _read_only_helpers.staging`.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from anton.core.artifacts.staging_contract import STAGING_RELPATH


@pytest.fixture
def shared(tmp_path) -> Path:
    """The project's shared artifacts root."""
    path = tmp_path / "shared"
    path.mkdir()
    return path


@pytest.fixture
def staging(tmp_path) -> Path:
    """The conversation's staging folder under workspace `tmp_path/ws`; not created."""
    return tmp_path / "ws" / STAGING_RELPATH


@pytest.fixture
def session(tmp_path, shared, staging):
    """A partial session whose new artifacts go to `staging`."""
    from tests.test_artifact_turn_tracking import FakeSession

    built = FakeSession(shared)
    built._workspace.base = tmp_path / "ws"
    built._artifact_staging_root = staging
    return built


async def last(stream):
    """The last item a tool's stream yields."""
    item = None
    async for item in stream:
        pass
    return item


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
