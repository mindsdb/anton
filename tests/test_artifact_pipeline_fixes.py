"""Regression tests for artifact generation write-loop and spend-guard retry fixes."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


async def test_artifact_write_loop_refuses_finish_when_write_file_fails_in_same_batch(tmp_path: Path) -> None:
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall
    from anton.core.tools.generate_artifact import engine

    responses = iter([
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="tc_w1", name="write_file", input={"path": "index.html", "mode": "w"}),
                ToolCall(id="tc_f1", name="finish", input={"summary": "done"}),
            ],
        ),
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="tc_w2",
                    name="write_file",
                    input={"path": "index.html", "mode": "w", "content": "<html>ok</html>"},
                ),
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


async def test_artifact_write_loop_refuses_finish_listed_before_failing_write(tmp_path: Path) -> None:
    """A finish ahead of a write that fails at write time is refused as well."""
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall
    from anton.core.tools.generate_artifact import engine

    responses = iter([
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="tc_f1", name="finish", input={"summary": "done"}),
                ToolCall(
                    id="tc_w1",
                    name="write_file",
                    input={"path": "../escape.html", "mode": "w", "content": "<html>x</html>"},
                ),
            ],
        ),
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="tc_w2",
                    name="write_file",
                    input={"path": "index.html", "mode": "w", "content": "<html>ok</html>"},
                ),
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
    assert not (tmp_path.parent / "escape.html").exists()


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
    assert (tmp_path / "index.html").exists()


async def test_artifact_backend_retry_stops_when_winding_down(tmp_path: Path, monkeypatch) -> None:
    from anton.core.tools.generate_artifact import engine, orchestrator
    from anton.core.tools.generate_artifact.spend import SpendGuard
    from anton.core.tools.generate_artifact.state import GenState, VerifyResult

    calls = 0

    async def fake_run_loop(**kw):
        nonlocal calls
        calls += 1
        (tmp_path / "backend.py").write_text("print('v1')\n", encoding="utf-8")
        return {"files_written": ["backend.py"], "rounds_used": 1, "summary": "ok", "finished": True}

    async def fake_verify_backend(*a, **kw):
        return VerifyResult(errors=["syntax error"]), []

    monkeypatch.setattr(engine, "_run_loop", fake_run_loop)
    monkeypatch.setattr(orchestrator.verifiers, "verify_backend", fake_verify_backend)
    sess = SimpleNamespace(spend_ceiling_reached=lambda: True, history=[], _scratchpads=None)
    state = GenState(
        session=sess,
        artifact_type="html-app",
        artifact_path=tmp_path,
        slug="sales",
        user_request="chart",
        spend=SpendGuard(sess),
    )
    res = await orchestrator._gen_verify_backend(state)
    assert res is orchestrator.OVER_BUDGET
    assert calls == 1


async def test_artifact_frontend_over_budget_adopts_failed_browser_page(tmp_path: Path, monkeypatch) -> None:
    from anton.core.tools.generate_artifact import engine, orchestrator
    from anton.core.tools.generate_artifact.spend import SpendGuard
    from anton.core.tools.generate_artifact.state import BrowserCheck, GenState, VerifyResult

    async def fake_run_loop(**kw):
        (tmp_path / "report.html").write_text("<html>v1</html>", encoding="utf-8")
        return {"files_written": ["report.html"], "rounds_used": 1, "summary": "ok", "finished": True}

    monkeypatch.setattr(engine, "_run_loop", fake_run_loop)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend", lambda *a, **kw: VerifyResult())
    monkeypatch.setattr(orchestrator.verifiers, "browser_can_load", lambda **kw: True)
    monkeypatch.setattr(
        orchestrator.verifiers,
        "verify_frontend_live",
        lambda *a, **kw: BrowserCheck(status="failed", verdict=VerifyResult(errors=["blank page"])),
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
    assert (tmp_path / "report.html").exists()
    assert state.primary == "report.html"
    assert state.browser_page == "report.html"


async def _entry_routing(tmp_path: Path, monkeypatch, entry: str) -> tuple[bool, bool]:
    from unittest.mock import AsyncMock, Mock

    from anton.core.tools.generate_artifact import engine, fast_static, orchestrator
    from anton.core.tools.generate_artifact.discovery import checkpoint as cp

    fast_run = AsyncMock(return_value={"status": "generated", "files_written": [], "trace": []})
    full_run = AsyncMock(return_value={"status": "generated", "files_written": [], "trace": []})
    monkeypatch.setattr(cp, "decide_entry", lambda *a, **kw: entry)
    monkeypatch.setattr(fast_static, "fits", lambda state: True)
    monkeypatch.setattr(fast_static, "prepare", AsyncMock(return_value=True))
    monkeypatch.setattr(fast_static, "run", fast_run)
    monkeypatch.setattr(orchestrator, "run", full_run)
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.agent_pads = Mock(return_value=set())
    session.act_first = True
    await engine.generate(
        session=session, artifact_type="html-app", artifact_path=tmp_path, slug="a",
        user_request="map the sites", agent_understanding="a map",
    )
    return fast_run.await_count == 1, full_run.await_count == 1


async def test_fast_static_runs_on_full_and_new_iteration_entries(tmp_path: Path, monkeypatch) -> None:
    from anton.core.tools.generate_artifact.discovery import checkpoint as cp

    for entry in (cp.ENTRY_FULL, cp.ENTRY_NEW_ITERATION):
        assert await _entry_routing(tmp_path, monkeypatch, entry) == (True, False), entry


async def test_fast_static_is_skipped_on_resume_entries(tmp_path: Path, monkeypatch) -> None:
    from anton.core.tools.generate_artifact.discovery import checkpoint as cp

    for entry in (cp.ENTRY_CONFIRM, cp.ENTRY_SPEC, cp.ENTRY_GENERATE):
        assert await _entry_routing(tmp_path, monkeypatch, entry) == (False, True), entry
