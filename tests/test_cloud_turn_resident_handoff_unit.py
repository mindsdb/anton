"""Cross-platform (POSIX) unit regression tests for cloud_turn resident/launcher handoff."""
from __future__ import annotations

import errno
import os
import selectors
import signal
import socket
import sys
import time
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="resident handoff uses POSIX signals and sockets")


def test_resident_should_exit_waits_for_pending_handoffs() -> None:
    from anton.cloud_turn.resident import _Resident

    res = _Resident.__new__(_Resident)
    res._stopping_since = time.monotonic()
    res._turns = {}
    res._pending = {object(): time.monotonic() + 5.0}
    assert res._should_exit() is False
    res._pending.clear()
    assert res._should_exit() is True


def test_resident_check_turn_launcher_signals_orphaned_turn_on_eof(monkeypatch) -> None:
    from anton.cloud_turn import resident as mod
    from anton.cloud_turn.resident import _Resident

    class _FakeSelector:
        def __init__(self) -> None:
            self.unregistered: list[object] = []

        def unregister(self, fileobj: object) -> None:
            self.unregistered.append(fileobj)

    class _ClosedConn:
        def recv(self, n: int) -> bytes:
            return b""

    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(mod.os, "kill", lambda pid, sig: killed.append((pid, sig)))

    conn = _ClosedConn()
    res = _Resident.__new__(_Resident)
    res._selector = _FakeSelector()  # type: ignore[assignment]
    res._turns = {4242: conn}  # type: ignore[dict-item]

    res._check_turn_launcher(conn, 4242)  # type: ignore[arg-type]
    assert res._selector.unregistered == [conn]
    assert killed == [(4242, signal.SIGTERM)]


def test_resident_become_turn_process_avoids_fd_dup2_collision(monkeypatch) -> None:
    """When received FDs collide with {0, 1, 2} (e.g. [1, 2, 0]), _become_turn_process
    must move them to >= 3 before calling dup2(_, 0/1/2) so no FD clobbers another."""
    from anton.cloud_turn import resident as mod
    from anton.cloud_turn.resident import _Resident

    # Track virtual open FDs mapping fd -> logical stream name ("in", "out", "err").
    fd_table: dict[int, str] = {1: "in", 2: "out", 0: "err", 10: "wakeup_r", 11: "wakeup_w"}
    next_fd = [3]

    def fake_dup(fd: int) -> int:
        assert fd in fd_table, f"dup of closed fd {fd}"
        new_fd = next_fd[0]
        next_fd[0] += 1
        fd_table[new_fd] = fd_table[fd]
        return new_fd

    def fake_dup2(src: int, dst: int) -> int:
        assert src in fd_table, f"dup2 from closed fd {src}"
        fd_table[dst] = fd_table[src]
        return dst

    def fake_close(fd: int) -> None:
        fd_table.pop(fd, None)

    import unittest.mock as mock

    closed_objs: list[str] = []

    class _Closable:
        def __init__(self, label: str) -> None:
            self.label = label

        def close(self) -> None:
            closed_objs.append(self.label)

    res = _Resident.__new__(_Resident)
    res._selector = _Closable("selector")  # type: ignore[assignment]
    res._listener = _Closable("listener")  # type: ignore[assignment]
    res._wakeup_read = 10
    res._wakeup_write = 11
    res._pending = {}
    res._turns = {}

    with (
        mock.patch.object(mod.signal, "set_wakeup_fd", lambda fd: None),
        mock.patch.object(mod.signal, "signal", lambda s, h: None),
        mock.patch.object(mod.signal, "pthread_sigmask", lambda how, mask: None),
        mock.patch.object(mod.os, "dup", fake_dup),
        mock.patch.object(mod.os, "dup2", fake_dup2),
        mock.patch.object(mod.os, "close", fake_close),
    ):
        res._become_turn_process(_Closable("conn"), [1, 2, 0])  # type: ignore[arg-type]
    assert fd_table == {0: "in", 1: "out", 2: "err"}
    assert set(closed_objs) == {"selector", "listener", "conn"}


def test_launcher_hand_off_catches_oserror_and_returns_exit_code_1(monkeypatch, capsys) -> None:
    from anton.cloud_turn import launcher

    def fail_send_fds(*a, **kw):
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    monkeypatch.setattr(launcher.socket, "send_fds", fail_send_fds)
    code = launcher.hand_off(SimpleNamespace())  # type: ignore[arg-type]
    assert code == 1
    assert "hand-off to resident failed" in capsys.readouterr().err


def test_launcher_connect_to_resident_rejects_expired_deadline_before_recv(monkeypatch) -> None:
    from anton.cloud_turn import launcher

    class _FakeSock:
        def __init__(self) -> None:
            self.closed = False
            self.recv_called = False
            self.timeouts: list[float | None] = []

        def settimeout(self, t: float | None) -> None:
            self.timeouts.append(t)

        def connect(self, addr) -> None:
            pass

        def getsockopt(self, level, optname, buflen):
            return launcher._PEERCRED.pack(100, launcher.os.getuid(), 0)

        def recv(self, n: int) -> bytes:
            self.recv_called = True
            return launcher.READY

        def close(self) -> None:
            self.closed = True

    fake_sock = _FakeSock()
    ticks = iter([10.0, 15.0])  # deadline = 11.0; second monotonic() call is past deadline
    monkeypatch.setattr(launcher.socket, "socket", lambda *a, **kw: fake_sock)
    monkeypatch.setattr(launcher.socket, "SO_PEERCRED", 17, raising=False)
    monkeypatch.setattr(launcher.time, "monotonic", lambda: next(ticks))

    sock, reason = launcher.connect_to_resident("test-sock", resident_pid=100, timeout=1.0)
    assert sock is None
    assert "not ready" in reason
    assert fake_sock.closed is True
    assert fake_sock.recv_called is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_descendants_finds_children_in_other_sessions_and_kills_them_on_eof(monkeypatch) -> None:
    import subprocess

    from anton.cloud_turn import resident as mod
    from anton.cloud_turn.resident import _descendants, _Resident

    shell = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
                " start_new_session=True)\n"
                "time.sleep(60)"
            ),
        ],
    )
    try:
        deadline = time.monotonic() + 10
        found: list[int] = []
        while not found and time.monotonic() < deadline:
            found = _descendants(shell.pid)
            time.sleep(0.05)
        assert len(found) == 1
        grandchild = found[0]

        class _Sel:
            def unregister(self, fileobj: object) -> None:
                pass

        class _Closed:
            def recv(self, n: int) -> bytes:
                return b""

        real_kill = os.kill
        sent: list[tuple[int, int]] = []

        def spy(pid: int, sig: int) -> None:
            sent.append((pid, sig))
            real_kill(pid, sig)

        monkeypatch.setattr(mod.os, "kill", spy)
        conn = _Closed()
        res = _Resident.__new__(_Resident)
        res._selector = _Sel()  # type: ignore[assignment]
        res._turns = {shell.pid: conn}  # type: ignore[dict-item]
        res._check_turn_launcher(conn, shell.pid)  # type: ignore[arg-type]
        assert (grandchild, signal.SIGKILL) in sent
        assert (shell.pid, signal.SIGTERM) in sent
        shell.wait(timeout=10)
    finally:
        shell.kill()
        shell.wait()
