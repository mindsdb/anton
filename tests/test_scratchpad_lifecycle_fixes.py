"""Regression tests for scratchpad lifecycle and concurrency fixes."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest


async def test_scratchpad_manager_get_or_create_serializes_concurrent_callers() -> None:
    from anton.core.backends.manager import ScratchpadManager

    started = 0
    release = asyncio.Event()
    first_entered = asyncio.Event()

    class _FakePad:
        def __init__(self, name: str, **kw) -> None:
            self.name = name
            self.closed = False

        async def start(self) -> None:
            nonlocal started
            started += 1
            first_entered.set()
            await release.wait()

        async def close(self) -> None:
            self.closed = True

    mgr = ScratchpadManager(
        runtime_factory=_FakePad,  # type: ignore[arg-type]
        coding_provider="anthropic",
        coding_model="m",
        coding_api_key="k",
        coding_base_url="https://example.invalid",
    )
    t1 = asyncio.create_task(mgr.get_or_create("default"))
    await first_entered.wait()
    t2 = asyncio.create_task(mgr.get_or_create("default"))
    await asyncio.sleep(0)
    release.set()
    p1, p2 = await asyncio.gather(t1, t2)
    assert p1 is p2
    assert started == 1
    await mgr.close_all()
    assert p1.closed is True


async def test_scratchpad_manager_close_all_closes_remaining_pads_after_error() -> None:
    from anton.core.backends.manager import ScratchpadManager

    closed: list[str] = []

    class _FakePad:
        def __init__(self, name: str, **kw) -> None:
            self.name = name

        async def start(self) -> None:
            pass

        async def close(self) -> None:
            closed.append(self.name)
            if self.name == "first":
                raise RuntimeError("boom during close")

    mgr = ScratchpadManager(
        runtime_factory=_FakePad,  # type: ignore[arg-type]
        coding_provider="anthropic",
        coding_model="m",
        coding_api_key="k",
        coding_base_url="https://example.invalid",
    )
    await mgr.get_or_create("first")
    await mgr.get_or_create("second")
    with pytest.raises(RuntimeError, match="boom during close"):
        await mgr.close_all()
    assert set(closed) == {"first", "second"}
    assert mgr.pads == {}


async def test_scratchpad_auto_resume_boot_crash_loop_falls_back_to_reset(tmp_path: Path, monkeypatch) -> None:
    """A child that starts alive (`returncode is None`) then immediately crashes
    on boot/unpickle must NOT reset `_consecutive_deaths` in `_auto_resume()` —
    it must hit `_MAX_CONSECUTIVE_AUTO_RESUMES` and fall back to `reset()`."""
    from anton.core.backends.local import LocalScratchpadRuntime

    pad = LocalScratchpadRuntime(
        name="boot-crash",
        coding_provider="anthropic",
        coding_model="",
        coding_api_key="",
        coding_base_url="",
        _venvs_base=tmp_path / "venvs",
    )
    resumes = 0
    resets = 0

    class _DoomedStdin:
        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _DoomedProc:
        def __init__(self) -> None:
            self.pid = 999999
            self.returncode: int | None = None
            self.stdin = _DoomedStdin()

        async def wait(self) -> int:
            self.returncode = 1
            return 1

    async def fake_resume() -> None:
        nonlocal resumes
        resumes += 1
        pad._proc = _DoomedProc()  # type: ignore[assignment]

    async def fake_reset() -> None:
        nonlocal resets
        resets += 1
        pad._proc = _DoomedProc()  # type: ignore[assignment]

    async def fake_read_result(*a, **kw):
        if pad._proc is not None:
            pad._proc.returncode = 1
        if False:
            yield ""

    monkeypatch.setattr(pad, "resume", fake_resume)
    monkeypatch.setattr(pad, "reset", fake_reset)
    monkeypatch.setattr(pad, "_read_result", fake_read_result)

    for _ in range(pad._MAX_CONSECUTIVE_AUTO_RESUMES):
        cell = await pad.execute("print(1)")
        assert "exited unexpectedly" in (cell.error or "").lower()
    assert resumes == pad._MAX_CONSECUTIVE_AUTO_RESUMES
    assert resets == 0

    await pad.execute("print(1)")
    assert resets == 1


async def test_scratchpad_execute_streaming_generator_exit_kills_proc(tmp_path: Path, monkeypatch) -> None:
    from anton.core.backends.local import LocalScratchpadRuntime

    pad = LocalScratchpadRuntime(
        name="gen-exit",
        coding_provider="anthropic",
        coding_model="",
        coding_api_key="",
        coding_base_url="",
        _venvs_base=tmp_path / "venvs",
    )
    killed = False

    class _FakeStdin:
        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _FakeProc:
        pid = 12345
        returncode: int | None = None
        stdin = _FakeStdin()

        async def wait(self) -> int:
            self.returncode = -9
            return -9

    pad._proc = _FakeProc()  # type: ignore[assignment]

    def fake_kill_tree() -> None:
        nonlocal killed
        killed = True

    async def slow_read(*a, **kw):
        yield "progress-1"
        await asyncio.Event().wait()

    monkeypatch.setattr(pad, "_kill_tree", fake_kill_tree)
    monkeypatch.setattr(pad, "_read_result", slow_read)

    gen = pad.execute_streaming("print(1)")
    first = await gen.__anext__()
    assert first == "progress-1"
    await gen.aclose()
    assert killed is True
    assert pad._running_code is None


async def _timeout_pad(tmp_path: Path, monkeypatch, *, signalled: bool):
    """A pad whose resumed child stays alive but whose cell read times out."""
    from anton.core.backends.local import LocalScratchpadRuntime

    pad = LocalScratchpadRuntime(
        name="boot-hang",
        coding_provider="anthropic",
        coding_model="",
        coding_api_key="",
        coding_base_url="",
        _venvs_base=tmp_path / "venvs",
    )

    class _Stdin:
        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    class _Proc:
        def __init__(self) -> None:
            self.pid = 999999
            self.returncode: int | None = None
            self.stdin = _Stdin()

        async def wait(self) -> int:
            self.returncode = -9
            return -9

    async def fake_resume() -> None:
        pad._proc = _Proc()  # type: ignore[assignment]

    async def fake_read_result(*a, **kw):
        if signalled:
            pad._worker_signalled = True
        raise asyncio.TimeoutError("Cell killed without a liveness signal")
        yield ""  # pragma: no cover

    monkeypatch.setattr(pad, "resume", fake_resume)
    monkeypatch.setattr(pad, "_read_result", fake_read_result)
    monkeypatch.setattr(pad, "_kill_tree", lambda: None)
    return pad


@pytest.mark.asyncio
async def test_scratchpad_unsignalled_timeout_keeps_death_streak(tmp_path: Path, monkeypatch) -> None:
    """A resumed child that hangs loading its snapshot never heartbeats; its
    cell timeout must not clear the streak, or the reset fallback never fires."""
    pad = await _timeout_pad(tmp_path, monkeypatch, signalled=False)
    resets = 0

    async def fake_reset() -> None:
        nonlocal resets
        resets += 1
        pad._proc = None

    monkeypatch.setattr(pad, "reset", fake_reset)

    for expected in range(1, pad._MAX_CONSECUTIVE_AUTO_RESUMES + 1):
        await pad.execute("print(1)")
        assert pad._consecutive_deaths == expected
        pad._proc = None
    assert resets == 0

    await pad.execute("print(1)")
    assert resets == 1


@pytest.mark.asyncio
async def test_scratchpad_signalled_timeout_clears_death_streak(tmp_path: Path, monkeypatch) -> None:
    """A child that heartbeated before the cell timed out proved it booted."""
    pad = await _timeout_pad(tmp_path, monkeypatch, signalled=True)
    pad._consecutive_deaths = 1
    pad._proc = None

    await pad.execute("print(1)")
    assert pad._consecutive_deaths == 0
