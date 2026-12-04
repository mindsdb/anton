"""Regression tests for turn liveness, background tracker disarm, handback, and verifier latch fixes."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace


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


async def test_maybe_consolidate_scratchpads_disarms_tracker_but_keeps_trace(monkeypatch) -> None:
    from anton.core.llm.liveness import ModelCallTracker, arm_turn_tracker, current_turn_tracker, disarm_turn_tracker
    from anton.core.llm.tracing import TraceContext, get_trace_context, reset_trace_context, set_trace_context
    from anton.core.memory.consolidator import Consolidator
    from anton.core.session import ChatSession

    observed: dict = {}
    done = asyncio.Event()

    async def fake_consolidate(self, cells, **kwargs):
        observed["tracker"] = current_turn_tracker()
        observed["trace"] = get_trace_context()
        done.set()

    monkeypatch.setattr(Consolidator, "should_replay", lambda self, cells: True)
    monkeypatch.setattr(ChatSession, "_consolidate", fake_consolidate)

    session = ChatSession.__new__(ChatSession)
    session._scratchpads = SimpleNamespace(pads={"main": SimpleNamespace(cells=[SimpleNamespace()])})

    tracker = ModelCallTracker()
    trace = TraceContext(session_id="s-1", turn_id=1)
    tok_tracker = arm_turn_tracker(tracker)
    tok_trace = set_trace_context(trace)
    try:
        session._maybe_consolidate_scratchpads()
        await asyncio.wait_for(done.wait(), timeout=2.0)
    finally:
        reset_trace_context(tok_trace)
        disarm_turn_tracker(tok_tracker)

    assert observed["tracker"] is None
    assert observed["trace"] is not None
    assert observed["trace"].session_id == "s-1"
