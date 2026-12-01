from __future__ import annotations

import threading

from anton.utils.filelock import exclusive_lock


def test_exclusive_lock_serializes_threads(tmp_path):
    lock_path = tmp_path / "sub" / ".x.lock"
    state = {"inside": 0, "max": 0}

    def worker():
        for _ in range(20):
            with exclusive_lock(lock_path):
                state["inside"] += 1
                state["max"] = max(state["max"], state["inside"])
                state["inside"] -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert state["max"] == 1
    assert lock_path.exists()


def _fake_msvcrt(monkeypatch, errno_value):
    import sys
    import types

    calls = {"n": 0}

    def locking(fd, mode, nbytes):
        if mode == 1:  # LK_NBLCK
            calls["n"] += 1
            raise OSError(errno_value, "lock failed")

    fake = types.SimpleNamespace(LK_NBLCK=1, LK_UNLCK=0, locking=locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    return calls


def test_windows_lock_raises_immediately_on_non_contention_error(tmp_path, monkeypatch):
    import errno

    import pytest

    calls = _fake_msvcrt(monkeypatch, errno.EINVAL)
    with pytest.raises(OSError):
        with exclusive_lock(tmp_path / ".x.lock"):
            pass
    assert calls["n"] == 1


def test_windows_lock_times_out_on_persistent_contention(tmp_path, monkeypatch):
    import errno

    import pytest

    from anton.utils import filelock

    calls = _fake_msvcrt(monkeypatch, errno.EACCES)
    monkeypatch.setattr(filelock, "_WIN_LOCK_TIMEOUT_S", 0.05)
    with pytest.raises(TimeoutError):
        with exclusive_lock(tmp_path / ".x.lock"):
            pass
    assert calls["n"] > 1
