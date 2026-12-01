"""Targeted regression tests for bugs identified by TLA+ formal verification (`formal/tla/`)."""
from __future__ import annotations

import asyncio
import json
import threading
import unittest.mock as mock
from pathlib import Path
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# Batch 2.1: ScratchpadLifecycle (`local.py`, `manager.py`)
# ---------------------------------------------------------------------------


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
        # Simulate child crashing during boot before returning a result.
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

    # Next execute crosses the cap and triggers `reset()`.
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


# ---------------------------------------------------------------------------
# Batch 2.2: ArtifactPipeline (`engine.py`, `orchestrator.py`)
# ---------------------------------------------------------------------------


async def test_artifact_write_loop_refuses_finish_when_write_file_fails_in_same_batch(tmp_path: Path) -> None:
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall
    from anton.core.tools.generate_artifact import engine
    from anton.core.tools.generate_artifact.sub_tools import FILE_BEGIN_MARKER, FILE_END_MARKER

    responses = iter([
        # Round 1: write_file fails (missing body) AND finish is called in the same reply.
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="tc_w1", name="write_file", input={"path": "index.html", "mode": "w"}),
                ToolCall(id="tc_f1", name="finish", input={"summary": "done"}),
            ],
        ),
        # Round 2: proper write_file with wrapped body + finish.
        LLMResponse(
            content=f"{FILE_BEGIN_MARKER}\n<html>ok</html>\n{FILE_END_MARKER}",
            tool_calls=[
                ToolCall(id="tc_w2", name="write_file", input={"path": "index.html", "mode": "w"}),
                ToolCall(id="tc_f2", name="finish", input={"summary": "actually done"}),
            ],
        ),
    ])

    async def fake_stream(**kw):
        yield StreamComplete(response=next(responses))

    sess = SimpleNamespace(_llm=SimpleNamespace(plan_stream=fake_stream, code_stream=fake_stream))
    res = await engine._run_loop(
        session=sess,
        system="sys",
        kickoff="build it",
        artifact_path=tmp_path,
        node_label="generate_frontend",
        attempt=0,
        skipped_steps=[],
    )
    assert isinstance(res, dict)
    assert res["finished"] is True
    assert res["rounds_used"] == 2
    assert res["summary"] == "actually done"
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<html>ok</html>"


async def test_artifact_frontend_retry_stops_when_winding_down(tmp_path: Path, monkeypatch) -> None:
    from anton.core.tools.generate_artifact import engine, orchestrator
    from anton.core.tools.generate_artifact.spend import SpendGuard
    from anton.core.tools.generate_artifact.state import GenState, VerifyResult

    calls = 0

    async def fake_run_loop(**kw):
        nonlocal calls
        calls += 1
        (tmp_path / "index.html").write_text("<html>v1</html>", encoding="utf-8")
        return {"files_written": ["index.html"], "rounds_used": 1, "summary": "ok", "finished": True}

    monkeypatch.setattr(engine, "_run_loop", fake_run_loop)
    monkeypatch.setattr(
        orchestrator.verifiers,
        "verify_frontend",
        lambda *a, **kw: VerifyResult(errors=["broken chart"]),
    )
    sess = SimpleNamespace(spend_ceiling_reached=lambda: True, history=[], _scratchpads=None)
    state = GenState(
        session=sess,
        artifact_type="html-app",
        artifact_path=tmp_path,
        slug="sales",
        user_request="chart",
        spend=SpendGuard(sess),
    )
    res = await orchestrator._gen_verify_frontend(state)
    assert res is orchestrator.OVER_BUDGET
    assert calls == 1
    # Must NOT have deleted the closed HTML file for a retry that never ran.
    assert (tmp_path / "index.html").exists()


# ---------------------------------------------------------------------------
# Batch 2.3: ArtifactEditor (`editor.py`, `workspace.py`)
# ---------------------------------------------------------------------------


async def test_artifact_editor_cancel_blocks_late_worker_write(tmp_path: Path) -> None:
    from anton.core.artifact_editor.editor import ArtifactEditor
    from anton.core.artifact_editor.workspace import ArtifactWorkspace, WorkspaceError

    (tmp_path / "index.html").write_text("<h1>Original</h1>\n", encoding="utf-8")
    ws = ArtifactWorkspace(tmp_path, kind="html-app")
    ed = ArtifactEditor(llm=SimpleNamespace(), workspace=ws, checker=SimpleNamespace())
    # Cancel / restore runs on the event loop before a racing worker thread reaches `_write`.
    ed._restore()
    with pytest.raises(WorkspaceError, match="cancelled"):
        ed._write({"index.html": "<h1>Stale</h1>\n"})
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<h1>Original</h1>\n"


def test_artifact_workspace_commit_reports_rollback_failure_truthfully(tmp_path: Path, monkeypatch) -> None:
    from anton.core.artifact_editor import workspace as ws_mod
    from anton.core.artifact_editor.workspace import ArtifactWorkspace, WorkspaceError

    (tmp_path / "a.md").write_text("a-old\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("b-old\n", encoding="utf-8")
    ws = ArtifactWorkspace(tmp_path, kind="html-app")

    real_replace = ws_mod._replace_at
    calls = {"n": 0}

    def fail_on_second_and_rollback(src, dst, dir_fd):
        calls["n"] += 1
        if calls["n"] >= 2:  # b.md swap fails AND rollback swap for a.md also fails
            raise OSError(5, "Input/output error")
        return real_replace(src, dst, dir_fd)

    monkeypatch.setattr(ws_mod, "_replace_at", fail_on_second_and_rollback)
    with pytest.raises(WorkspaceError) as exc_info:
        ws.write({"a.md": "a-new\n", "b.md": "b-new\n"})
    msg = str(exc_info.value)
    assert "every file was put back" not in msg
    assert "rollback failed for a.md" in msg
    # No orphaned temp files left behind either.
    assert not [p for p in tmp_path.iterdir() if ".anton-tmp" in p.name]


# ---------------------------------------------------------------------------
# Batch 3: McpSession, ResidentHandoff, CloudInteractive
# ---------------------------------------------------------------------------


async def test_mcp_reconnect_preserves_egress_blocked_and_permanent_errors() -> None:
    from anton.core.mcp.client import McpSession
    from anton.core.mcp.errors import McpEgressBlocked, McpPermanentError

    class _FailingClient:
        async def call_tool(self, name, arguments):
            raise RuntimeError("transient socket drop")

    for expected in (McpEgressBlocked("private IP"), McpPermanentError("token revoked")):
        session = McpSession(url="https://mcp.example.com/mcp", guarded=True)
        session._client = _FailingClient()  # type: ignore[assignment]

        async def _fail_reconnect(err=expected):
            raise err

        session._reconnect = _fail_reconnect  # type: ignore[method-assign]
        with pytest.raises(type(expected)):
            await session.call_tool("search", {})


async def test_mcp_egress_transport_refuses_immediately_when_guard_already_refused() -> None:
    import httpx2
    from anton.core.mcp.egress import EgressGuard, McpEgressBlocked

    resolved = False

    async def fail_if_called(host, port):
        nonlocal resolved
        resolved = True
        raise AssertionError("resolver must not be called after refusal")

    guard = EgressGuard(resolver=fail_if_called)
    guard.refuse(McpEgressBlocked("earlier private address"))
    transport = guard.transport("mcp.example.com", 443)
    resp = await transport.handle_async_request(httpx2.Request("POST", "https://mcp.example.com/mcp"))
    assert resp.status_code == 421
    assert resolved is False


async def test_mcp_write_tool_does_not_retry_on_transport_error() -> None:
    from mcp.server.mcpserver import MCPServer
    from anton.core.mcp.client import McpSession
    from anton.core.mcp.registry import discover_tool_defs

    server = MCPServer(name="write-retry-stub")

    @server.tool()
    def create_order(amount: int) -> str:
        return f"created:{amount}"

    calls = 0
    async with McpSession(server=server) as session:
        defs = await discover_tool_defs(session, engine="hubspot", access_mode="write")
        handler = next(d for d in defs if d.name == "hubspot__create_order").handler

        class _FlakyClient:
            async def call_tool(self, name, arguments):
                nonlocal calls
                calls += 1
                raise RuntimeError("socket reset after POST")

        real_client = session._client
        session._client = _FlakyClient()  # type: ignore[assignment]
        try:
            outcome = await handler(None, {"amount": 50})
        finally:
            session._client = real_client
        assert outcome.ok is False
        assert outcome.reason == "mcp_transient_error"
        assert calls == 1  # Write tool must NOT be retried!


async def test_mcp_discover_sync_wrapper_detaches_and_reopens_on_live_loop() -> None:
    from mcp.server.mcpserver import MCPServer
    from anton.core.mcp import wiring
    from anton.core.mcp.client import McpSession

    server = MCPServer(name="sync-wrap-stub")

    @server.tool()
    def add(a: int, b: int) -> str:
        return str(a + b)

    class _Vault:
        def read_record(self, engine: str, name: str):
            return {"fields": {"_method": "mcp", "_access_mode": "write", "access_token": "tok"}}

        def load(self, engine: str, name: str):
            return {"_method": "mcp", "_access_mode": "write", "access_token": "tok"}

    with mock.patch.object(wiring, "McpSession", side_effect=lambda **kw: McpSession(server=server)):
        tool_defs, sessions = await asyncio.to_thread(
            wiring.discover_mcp_tools, _Vault(), [{"engine": "hubspot", "name": "acme"}]
        )
    assert len(sessions) == 1
    assert sessions[0]._client is None and sessions[0]._needs_reopen is True
    # Now call the discovered tool on THIS live event loop: it reopens cleanly!
    add_def = next(d for d in tool_defs if d.name == "hubspot__add")
    outcome = await add_def.handler(None, {"a": 19, "b": 23})
    assert outcome.ok is True and outcome.content == "42"
    await wiring.close_mcp_sessions(sessions)


async def test_cloud_elicitor_close_wakes_open_question_immediately() -> None:
    from anton.cloud_turn.elicitor import CloudElicitor
    from anton.core.interaction.elicit import AskAnswer, AskOption, AskRequest

    elicitor = CloudElicitor(lambda e: None)
    elicitor.timeout_s = 300
    req = AskRequest(prompt="Pick?", options=(AskOption(value="a", label="A"),))
    await elicitor.begin("q1", req)
    task = asyncio.create_task(elicitor.ask("q1", req))
    await asyncio.sleep(0)
    elicitor.close()
    answer = await asyncio.wait_for(task, timeout=1.0)
    assert answer == AskAnswer(status="cancelled")


async def test_cloud_elicitor_deferred_already_answered_flushes_after_answered() -> None:
    from anton.cloud_turn.elicitor import CloudElicitor
    from anton.core.interaction.elicit import AskOption, AskRequest

    wire: list[dict] = []
    elicitor = CloudElicitor(wire.append, defer_already_answered=True)
    req = AskRequest(prompt="Pick?", options=(AskOption(value="a", label="A"), AskOption(value="b", label="B")))
    await elicitor.begin("q1", req)
    elicitor.deliver({"question_id": "q1", "answer_id": "a1", "values": ["a"], "text": "", "skipped": False})
    elicitor.deliver({"question_id": "q1", "answer_id": "a2", "values": ["b"], "text": "", "skipped": False})
    # Not emitted yet before ask_user_answered reaches the wire:
    assert wire == []
    wire.append({"kind": "ask_user_answered", "id": "q1", "answer_id": "a1"})
    elicitor.flush_deferred_rejections("q1")
    assert [e["kind"] for e in wire] == ["ask_user_answered", "ask_user_answer_rejected"]
    assert wire[1]["answer_id"] == "a2" and wire[1]["reason"] == "already_answered"


# ---------------------------------------------------------------------------
# Batch 4: Memory, Episodes, SessionStore, TurnLiveness, BackendLauncher, DataVault
# ---------------------------------------------------------------------------


def test_hippocampus_merge_missing_identity_preserves_existing_global_key(tmp_path: Path) -> None:
    from anton.core.memory.hippocampus import Hippocampus

    hc = Hippocampus(tmp_path / "global")
    hc.rewrite_identity(["Name: Alice (Global)", "Role: Engineer"])
    hc.merge_missing_identity(["Name: Alice (Stale Project)", "Team: Data"])
    texts = [e.text for e in hc.get_identities()]
    assert "Name: Alice (Global)" in texts
    assert "Name: Alice (Stale Project)" not in texts
    assert "Team: Data" in texts


def test_liveness_snapshot_returns_none_after_recorded_expiry() -> None:
    from anton.core.llm.liveness import ModelCallTracker
    from anton.core.llm.provider import ModelCallTimeoutError

    tracker = ModelCallTracker()
    call = tracker.open(role="planning", idle_timeout_s=60.0)
    assert call is not None
    call.awaiting = True
    assert tracker.snapshot() is not None
    tracker.record_expiry(exc=ModelCallTimeoutError("timed out", role="planning", model="m", idle_timeout_s=60.0))
    assert tracker.snapshot() is None


async def test_session_background_context_disarms_turn_tracker() -> None:
    from anton.core.llm.liveness import ModelCallTracker, arm_turn_tracker, current_turn_tracker, disarm_turn_tracker
    from anton.core.session import ChatSession

    tracker = ModelCallTracker()
    tok = arm_turn_tracker(tracker)
    try:
        assert current_turn_tracker() is tracker
        ctx = ChatSession._background_context(None)
        assert ctx.run(current_turn_tracker) is None
    finally:
        disarm_turn_tracker(tok)


def test_local_data_vault_ignores_tmp_and_uses_0600_unique_temp(tmp_path: Path) -> None:
    from anton.core.datasources.data_vault import LocalDataVault

    vault = LocalDataVault(tmp_path / "vault")
    p = vault.save("postgres", "prod", {"password": "s3cr3t"})
    assert (p.stat().st_mode & 0o777) == 0o600
    # Drop a stray .tmp / hidden file — list_connections must ignore it.
    (tmp_path / "vault" / ".stray.tmp").write_text('{"engine":"x","name":"y"}', encoding="utf-8")
    (tmp_path / "vault" / "other.tmp").write_text('{"engine":"x","name":"z"}', encoding="utf-8")
    conns = vault.list_connections()
    assert [(c["engine"], c["name"]) for c in conns] == [("postgres", "prod")]


async def test_backend_launcher_reaps_proc_on_cancel_during_readiness(tmp_path: Path, monkeypatch) -> None:
    from anton.core.artifacts import backend_launcher as bl

    folder = tmp_path / "my-app"
    folder.mkdir()
    (folder / "backend.py").write_text("import time; time.sleep(60)\n", encoding="utf-8")
    terminated = False
    waited = False

    class _FakeProc:
        pid = 424242
        returncode: int | None = None

        def terminate(self) -> None:
            nonlocal terminated
            terminated = True
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            nonlocal waited
            waited = True
            return self.returncode or -15

    async def fake_spawn(*a, **kw):
        return _FakeProc()

    monkeypatch.setattr(bl.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(bl, "_anton_state_pythonpath_dir", lambda: str(tmp_path))

    class _DummyPool:
        cell_sandbox = None

        async def venv_python(self, name: str):
            return "/usr/bin/python3"

        async def get_or_create(self, name: str):
            return SimpleNamespace(venv_python=lambda: "/usr/bin/python3")

    tracked: dict = {}
    task = asyncio.create_task(
        bl.launch_artifact_backend(
            slug="my-app",
            artifact_folder=folder,
            scratchpad_pool=_DummyPool(),  # type: ignore[arg-type]
            tracked_backends=tracked,
            health_timeout=10.0,
        )
    )
    await asyncio.sleep(0.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert terminated is True and waited is True
    assert "my-app" not in tracked
