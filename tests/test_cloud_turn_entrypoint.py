"""Entrypoint wire contract: request parsing + streaming event emission.

Offline: a fake session (scripted stream events) replaces ChatSession, so no LLM
key or scratchpad is needed. Mirrors the controller/cowork contract:
`delta` -> ... -> `turn_completed` | `turn_failed`.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from anton.cloud_turn.contract import ARTIFACTS_TOUCHED_KEY, MAX_ARTIFACTS_TOUCHED, TurnRequestV1
from anton.cloud_turn.__main__ import _clip_result_content, stream_turn
from anton.core.tools.connector_draft import ConnectorDraftBox, parse_connector_draft
from anton.core.llm.provider import (
    AllowanceExhaustedError,
    BudgetExceededError,
    FreeServingPausedError,
    LLMResponse,
    StreamComplete,
    StreamContextCompacted,
    StreamTaskProgress,
    StreamServedModels,
    StreamTextDelta,
    StreamToolResult,
    StreamToolUseDelta,
    StreamToolUseEnd,
    StreamToolUseStart,
    StreamTurnEnded,
    WalletEmptyError,
    WindowAllowanceExhaustedError,
    ModelNotInTierError,
)


# ── contract parsing ─────────────────────────────────────────────────────────

def test_from_json_parses_full_request():
    req = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "c", "input": "hi",
        "workspace_path": "/workspace", "model": "m",
        "history": [{"role": "user", "content": "prev"}],
    }))
    assert req.conversation_id == "c"
    assert req.input == "hi"
    assert req.history == [{"role": "user", "content": "prev"}]


def test_from_json_history_defaults_empty():
    req = TurnRequestV1.from_json('{"protocol_version":1,"conversation_id":"c","input":"hi"}')
    assert req.history == []
    assert req.workspace_path is None and req.model is None


def test_from_json_passes_through_llm_block():
    """The per-turn MindsHub credential block survives the wire round-trip."""
    req = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "c", "input": "hi",
        "llm": {"provider": "minds-cloud", "api_key": "mdb_turnkey",
                "base_url": "https://api.mindshub.ai/v1"},
    }))
    assert req.llm == {
        "provider": "minds-cloud", "api_key": "mdb_turnkey",
        "base_url": "https://api.mindshub.ai/v1",
    }


def test_from_json_llm_defaults_none():
    req = TurnRequestV1.from_json('{"protocol_version":1,"conversation_id":"c","input":"hi"}')
    assert req.llm is None


def test_from_json_keeps_the_conversation_start_time_as_sent():
    """Kept as the wire string. The contract mirrors the JSON line; turning it
    into a datetime belongs where the value is used and where the fallback is."""
    req = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "c", "input": "hi",
        "started_at": "2026-09-01T08:15:00+00:00",
    }))
    assert req.started_at == "2026-09-01T08:15:00+00:00"


@pytest.mark.parametrize("sent", [None, 1757000000, {"iso": "2026-09-01"}])
def test_from_json_drops_a_non_string_conversation_start_time(sent):
    """The controller always sends the key, and sends null when the server
    could not resolve it, so this guard is on the live path rather than
    defensive decoration."""
    req = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "c", "input": "hi",
        "started_at": sent,
    }))
    assert req.started_at is None


# ── streaming event emission ─────────────────────────────────────────────────

class _FakeSession:
    """Stands in for ChatSession, including its memory-write tracking contract."""

    def __init__(self, deltas=(), raise_on_stream=None):
        self._deltas = list(deltas)
        self._raise = raise_on_stream
        self.closed = False
        self._memory_writes = set()

    async def turn_stream(self, user_input, **kwargs):
        if self._raise:
            raise self._raise
        for d in self._deltas:
            yield StreamTextDelta(text=d)

    def _track_memory_write(self, task):
        self._memory_writes.add(task)
        task.add_done_callback(self._memory_writes.discard)

    async def settle_memory_writes(self):
        if self._memory_writes:
            await asyncio.gather(*tuple(self._memory_writes), return_exceptions=True)

    def close(self):
        self.closed = True


def _drive(session, req_json='{"protocol_version":1,"conversation_id":"c","input":"hi"}'):
    events = []
    asyncio.run(stream_turn(req_json, events.append, session_builder=lambda r: session))
    return events


def test_emits_deltas_then_completed():
    session = _FakeSession(deltas=["he", "llo"])
    events = _drive(session)
    assert events == [
        {"kind": "delta", "text": "he"},
        {"kind": "delta", "text": "llo"},
        {"kind": "turn_completed"},
    ]
    assert session.closed is True  # session closed on success


def test_text_only_no_deltas_still_completes():
    events = _drive(_FakeSession(deltas=[]))
    assert events == [{"kind": "turn_completed"}]


class _TouchingSession(_FakeSession):
    """A session whose turn touched artifacts through its tools."""

    def __init__(self, touched, *, complete=True, **kwargs):
        super().__init__(**kwargs)
        self._touched = set(touched)
        self.artifacts_touched_complete = complete

    @property
    def artifacts_touched(self):
        # Reverse-sorted, so a list that goes out in the order it came fails
        # on every hash seed.
        return sorted(self._touched, reverse=True)


def test_completed_names_the_artifacts_the_turn_touched_sorted():
    events = _drive(_TouchingSession({"report-b2", "deck-a1", "chart-c3"}, deltas=["ok"]))
    assert events[-1] == {"kind": "turn_completed", "artifacts_touched": ["chart-c3", "deck-a1", "report-b2"]}


def test_completed_says_so_when_the_turn_touched_no_artifact():
    """An empty list, not a missing key: the host stats nothing, rather than
    diffing the whole folder as it does for a session without the record."""
    events = _drive(_TouchingSession(set(), deltas=["ok"]))
    assert events[-1] == {"kind": "turn_completed", "artifacts_touched": []}


def test_completed_leaves_the_list_out_when_a_snapshot_missed_part_of_the_folder():
    """A cell whose snapshot could not read the artifacts folder may have an
    edit the record lacks, so the host must diff the whole folder."""
    events = _drive(_TouchingSession({"deck-a1"}, complete=False, deltas=["ok"]))
    assert events[-1] == {"kind": "turn_completed"}


def test_completed_carries_a_list_of_up_to_the_cap():
    names = {f"a{i:04d}" for i in range(MAX_ARTIFACTS_TOUCHED)}
    events = _drive(_TouchingSession(names, deltas=["ok"]))
    assert events[-1] == {"kind": "turn_completed", ARTIFACTS_TOUCHED_KEY: sorted(names)}


def test_completed_leaves_out_a_list_longer_than_the_host_reads():
    """The host reads a longer list as absent, so it is never sent through
    the controller and the reply stream at all."""
    names = {f"a{i:04d}" for i in range(MAX_ARTIFACTS_TOUCHED + 1)}
    events = _drive(_TouchingSession(names, deltas=["ok"]))
    assert events[-1] == {"kind": "turn_completed"}


def test_step_events_go_on_the_wire():
    """Tool/progress/round events are emitted as structured wire events so the
    cowork step UI can render them; tool args accumulate pod-side and ship once
    on tool_end."""
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamToolUseStart(id="t1", name="scratchpad")
            yield StreamToolUseDelta(id="t1", json_delta='{"code":')
            yield StreamToolUseDelta(id="t1", json_delta='"1+1"}')
            yield StreamToolUseEnd(id="t1")
            yield StreamTaskProgress(phase="scratchpad_done", message="ran",
                                     eta_seconds=1.5, id="t1", ok=True)
            yield StreamToolResult(name="scratchpad", content="2", action="exec", id="t1")
            yield StreamContextCompacted(message="squeezed")
            yield StreamComplete(response=LLMResponse(content="", stop_reason="end_turn"))
            yield StreamTextDelta(text="done")

    events = _drive(_S())
    assert {"kind": "tool_start", "id": "t1", "name": "scratchpad"} in events
    assert {"kind": "tool_end", "id": "t1", "args": '{"code":"1+1"}'} in events
    assert {"kind": "progress", "phase": "scratchpad_done", "message": "ran",
            "eta_seconds": 1.5, "id": "t1", "ok": True} in events
    assert {"kind": "tool_result", "id": "t1", "name": "scratchpad",
            "action": "exec", "content": "2"} in events
    assert {"kind": "compacted", "message": "squeezed"} in events
    assert {"kind": "round_end", "stop_reason": "end_turn",
            "had_tool_calls": False} in events
    assert events[-1] == {"kind": "turn_completed"}


def test_the_models_that_answered_go_on_the_wire():
    """ENG-5543: cowork names the model behind a router from this line."""
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamTextDelta(text="done")
            yield StreamServedModels(calls=(("planning", "auto", "opus-5-5"),))

    events = _drive(_S())
    assert {"kind": "served_models", "calls": [["planning", "auto", "opus-5-5"]]} in events
    assert events[-1] == {"kind": "turn_completed"}


def test_the_browser_line_carries_the_session_only_through_the_wire_clock(monkeypatch):
    """The line is what cowork stores, so it carries no link or key, and it
    counts as activity on the wire like every line but the heartbeat."""
    from anton.cloud_turn import __main__ as entrypoint
    from anton.core.llm.provider import StreamBrowserSession

    clocked: list[dict] = []
    original = entrypoint._WireClock.__call__

    def record(self, event):
        clocked.append(event)
        return original(self, event)

    monkeypatch.setattr(entrypoint._WireClock, "__call__", record)

    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamBrowserSession(session_id="t-1")

    events = _drive(_S())
    assert [e for e in events if e.get("kind") == "browser"] == [{"kind": "browser", "session_id": "t-1"}]
    assert {"kind": "browser", "session_id": "t-1"} in clocked


def test_the_browser_line_carries_show_only_when_the_tool_asks_for_it():
    from anton.core.llm.provider import StreamBrowserSession

    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamBrowserSession(session_id="t-1")
            yield StreamBrowserSession(session_id="t-1", show=True)

    events = _drive(_S())
    assert [e for e in events if e.get("kind") == "browser"] == [
        {"kind": "browser", "session_id": "t-1"},
        {"kind": "browser", "session_id": "t-1", "show": True},
    ]


def test_web_sources_go_on_the_wire_in_order_with_the_steps():
    """ENG-6076: cowork shows them under the step whose id they carry."""
    from anton.core.llm.provider import StreamWebSources

    source = {"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "Sample 30.",
              "published_date": None}

    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamToolUseStart(id="t1", name="scratchpad")
            yield StreamWebSources(tool_use_id="t1", query="mars rover", sources=[source],
                                   cited_urls=["https://nasa.gov/rover"])
            yield StreamTextDelta(text="done")

    events = _drive(_S())
    kinds = [e["kind"] for e in events]
    assert kinds[:3] == ["tool_start", "web_sources", "delta"]
    assert events[1] == {"kind": "web_sources", "tool_use_id": "t1", "query": "mars rover",
                         "sources": [source], "cited_urls": ["https://nasa.gov/rover"]}
    assert json.loads(json.dumps(events[1])) == events[1]
    assert events[-1] == {"kind": "turn_completed"}


def test_handback_reason_goes_on_the_wire_before_the_terminal():
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamTextDelta(text="stopped at a limit")
            yield StreamTurnEnded(ended_by="spend_ceiling")

    events = _drive(_S())
    assert events[-2:] == [
        {"kind": "turn_ended", "ended_by": "spend_ceiling"},
        {"kind": "turn_completed"},
    ]


def test_result_clip_preserves_error_verdict():
    """A long failed cell must still classify as failed downstream: the clip
    shrinks bulky fields but keeps the JSON and its error field intact."""
    cell = {"code": "x", "stdout": "s" * 70_000, "error": "boom"}
    clipped = _clip_result_content(json.dumps(cell))
    assert len(clipped) <= 65536
    parsed = json.loads(clipped)
    assert parsed["error"] == "boom"
    assert "truncated" in parsed["stdout"]


def test_result_clip_non_json_keeps_tail():
    text = "a" * 70_000 + "TAIL-ERROR"
    clipped = _clip_result_content(text)
    assert len(clipped) <= 65536
    assert clipped.endswith("TAIL-ERROR")


def test_progress_flood_is_rate_limited_but_step_phases_pass():
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamTaskProgress(phase="scratchpad_start", message="s", id="t1")
            for i in range(50):
                yield StreamTaskProgress(phase="progress", message=f"m{i}")
            yield StreamTaskProgress(phase="scratchpad_done", message="d", id="t1")

    events = _drive(_S())
    progress = [e for e in events if e.get("kind") == "progress"]
    phases = [e["phase"] for e in progress]
    assert "scratchpad_start" in phases and "scratchpad_done" in phases
    assert len(progress) < 10  # the 50-call flood collapses on the wire


def test_the_continuation_boundary_outlives_a_progress_flood():
    """The boundary tells cowork the following text supersedes what came before.

    Rate-limiting it away restores the duplicated-answer bug silently, since the
    replacement text still arrives — it just appends. One event per continuation,
    so exempting it cannot flood the wire.
    """
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            for i in range(50):
                yield StreamTaskProgress(phase="progress", message=f"m{i}")
            yield StreamTaskProgress(
                phase="continuation", message="Task incomplete — continuing (1/3)..."
            )

    events = _drive(_S())
    phases = [e["phase"] for e in events if e.get("kind") == "progress"]
    assert phases.count("continuation") == 1, (
        f"the boundary was dropped by the rate limiter; phases on the wire: {phases}"
    )


def test_every_tool_progress_line_reaches_the_wire():
    """ENG-2981: generate_artifact announces each pipeline step as a
    tool_progress line, and its own LLM calls emit reasoning_start right next
    to it. The rate limiter used to let reasoning_start take the window and
    drop the step line, so cowork never showed that step. A tool emits a
    handful of these lines per run, so exempting them cannot flood the wire.
    """
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamTaskProgress(phase="tool_progress", message="Gathering", id="t1")
            for step in ("step 1", "step 2", "step 3"):
                yield StreamTaskProgress(phase="reasoning_start", message="Thinking...")
                yield StreamTaskProgress(phase="tool_progress", message=step, id="t1")
            yield StreamTaskProgress(
                phase="tool_done", message="generate_artifact", id="t1", ok=True,
            )

    events = _drive(_S())
    lines = [
        e["message"] for e in events
        if e.get("kind") == "progress" and e["phase"] == "tool_progress"
    ]
    assert lines == ["Gathering", "step 1", "step 2", "step 3"]
    # tool_progress does not take the window from other phases either: the
    # first reasoning_start still gets through right after "Gathering".
    phases = [e["phase"] for e in events if e.get("kind") == "progress"]
    assert phases.count("reasoning_start") >= 1


def test_tool_progress_without_an_id_is_still_rate_limited():
    """Only step lines WITH an id are exempt (ENG-2981): an id-less line cannot
    open or advance a renderer step, so a flood of them must still collapse."""
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            for i in range(50):
                yield StreamTaskProgress(phase="tool_progress", message=f"m{i}")

    events = _drive(_S())
    progress = [e for e in events if e.get("kind") == "progress"]
    assert 0 < len(progress) < 10


def test_tool_args_accumulation_is_bounded():
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamToolUseStart(id="t1", name="scratchpad")
            for _ in range(20):
                yield StreamToolUseDelta(id="t1", json_delta="x" * 10_000)
            yield StreamToolUseEnd(id="t1")

    events = _drive(_S())
    end = next(e for e in events if e.get("kind") == "tool_end")
    assert len(end["args"]) <= 65536


def test_action_events_are_logged(caplog):
    """Discrete turn actions (tool calls, progress, results) are narrated to the
    logs so the pod's activity is observable in the controller, in addition to
    the structured wire events; text deltas are NOT logged (emitted only)."""
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            yield StreamToolUseStart(id="t1", name="scratchpad")
            yield StreamTaskProgress(phase="scratchpad_start", message="running cell")
            yield StreamToolResult(name="scratchpad", content="x" * 20, action="exec", id="t1")
            yield StreamTextDelta(text="hi")

    with caplog.at_level(logging.INFO):
        events = _drive(_S())

    assert {"kind": "delta", "text": "hi"} in events
    assert {"kind": "turn_completed"} in events
    assert "tool call: scratchpad" in caplog.text
    assert "running cell" not in caplog.text
    assert any(record.name == "anton.cloud_turn.__main__" and record.getMessage() == "Turn progress" for record in caplog.records)
    assert "tool result: scratchpad action=exec (20 chars)" in caplog.text
    assert "cloud turn completed" in caplog.text
    # the answer text is emitted, never narrated into the logs
    assert "hi" not in caplog.text


def test_turn_failure_is_terminal_and_scrubbed():
    session = _FakeSession(raise_on_stream=RuntimeError("boom sk-ant-" + "A" * 80))
    events = _drive(session)
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    assert "boom" in events[0]["error"]
    assert "sk-ant-" + "A" * 80 not in events[0]["error"]  # credential scrubbed
    assert session.closed is True  # closed even on failure


class _GateDenial(Exception):
    """Stands in for the SDK error the mapper reads: status and body only, no
    response, so the origin is unknown and trusted."""

    def __init__(self, status_code, body):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body = body


def _mapped_denial(*, status, body):
    from anton.core.llm.openai import _raise_for_status_error

    try:
        _raise_for_status_error(_GateDenial(status, body), "latest:sonnet")
    except Exception as exc:
        return exc
    raise AssertionError("the mapper did not raise")


def _mapped_gate_denial(status, code):
    return _mapped_denial(status=status, body={"code": code})


@pytest.mark.parametrize("status,code,type_name", [
    (402, "wallet_empty", "WalletEmptyError"),
    (429, "included_allowance_exhausted", "AllowanceExhaustedError"),
    (429, "free_air_daily_spend_fuse_exceeded", "FreeServingPausedError"),
    (402, "budget_exceeded", "BudgetExceededError"),
    # cowork-server's _REMOTE_TYPE_MAPPINGS keys on these exact names.
    (429, "window_allowance_exhausted", "WindowAllowanceExhaustedError"),
    (403, "model_not_in_tier", "ModelNotInTierError"),
])
def test_a_billing_stop_names_its_limit_on_the_wire(status, code, type_name):
    """A hosted turn's host reads the failure's kind from the `TypeName:`
    prefix of the `turn_failed` string. The string's format is unchanged; the
    subclass name is what tells the host which limit fired."""
    events = _drive(_FakeSession(raise_on_stream=_mapped_gate_denial(status, code)))
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    error = events[0]["error"]
    assert error.startswith(f"{type_name}: ")
    # The whole curated message fits under the wire cap, billing link included.
    assert not error.endswith("…")
    assert error.endswith({
        "budget_exceeded": "https://console.mindshub.ai/settings/organization/billing?tab=budgets&from=budget_denial.",
        "window_allowance_exhausted": "to continue now, or wait for it to reset.",
    }.get(code, "https://console.mindshub.ai/settings/organization/billing to continue."))


def test_an_admin_model_restriction_names_itself_on_the_wire():
    """A hosted turn's host reads the failure's kind from the `TypeName:`
    prefix of the `turn_failed` string, so the restriction must arrive as
    `ModelRestrictedError:`. Without its own type the 403 reached the wire as a
    generic ConnectionError, which reads as an outage."""
    body = {  # SDK-unwrapped: the OpenAI SDK peels the `error` envelope
        "message": "An administrator in your organization has restricted the model "
                   "'latest:sonnet'. Choose another model.",
        "type": "permission_error",
        "code": "permission_denied",
        "deny_detail": "model_restricted",
    }
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(status=403, body=body)))
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["error"] == (
        "ModelRestrictedError: An admin in your organization restricted the model "
        "'latest:sonnet'. Choose another model in Settings."
    )


def test_a_zdr_restriction_names_itself_on_the_wire():
    """As the admin rule: the host keys the ZDR card on the `TypeName:` prefix."""
    body = {
        "message": "Zero data retention is on, so the model 'latest:sonnet' is unavailable.",
        "type": "permission_error",
        "code": "permission_denied",
        "deny_detail": "zdr_restricted",
    }
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(status=403, body=body)))
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["error"] == (
        "ZdrRestrictedError: Zero data retention is on for your organization, so the model "
        "'latest:sonnet' isn't available. Choose another model in Settings."
    )


def test_a_view_only_workspace_names_itself_on_the_wire():
    """The host keys its copy on the `TypeName:` prefix, as for the model rules."""
    body = {
        "message": "You can only view the workspace this API key belongs to.",
        "type": "permission_error",
        "code": "permission_denied",
        "deny_detail": "workspace_read_only",
    }
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(status=403, body=body)))
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["error"].startswith("WorkspaceReadOnlyError: You can no longer use the MindsHub workspace")


_RESET_AT = "2026-09-26T00:00:00Z"
_RESET_AT_NORMALIZED = "2026-09-26T00:00:00+00:00"


@pytest.mark.parametrize("error_type,reason", [
    (FreeServingPausedError, "free_air_daily_spend_fuse_exceeded"),
    (AllowanceExhaustedError, "included_allowance_exhausted"),
    (WindowAllowanceExhaustedError, "window_allowance_exhausted"),
])
def test_a_billing_stop_carries_its_reset_instant_on_the_wire(error_type, reason):
    """The `error` string has no room for when the limit lifts, so the reset
    instant rides the frame as its own `reset_at` key, in the normalized form
    the stop already holds."""
    stop = error_type("denied", reason=reason, status_code=429, reset_at=_RESET_AT)
    events = _drive(_FakeSession(raise_on_stream=stop))
    assert events == [{
        "kind": "turn_failed",
        "error": f"{error_type.__name__}: denied",
        "reset_at": _RESET_AT_NORMALIZED,
    }]


def test_a_budget_stop_carries_its_scope_on_the_wire():
    """The host words the card by whose budget is spent, so the scope rides the frame as `budget_scope`."""
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=402, body={"code": "budget_exceeded", "budget_scope": "workspace"},
    )))
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["budget_scope"] == "workspace"
    assert events[0]["error"].startswith("BudgetExceededError: Server returned 402: this workspace's")


def test_a_budget_stop_carries_its_period_on_the_wire():
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=402, body={"code": "budget_exceeded", "budget_scope": "team", "budget_period": "year"},
    )))
    assert events[0]["budget_scope"] == "team"
    assert events[0]["budget_period"] == "year"
    assert "your team's yearly MindsHub spending budget" in events[0]["error"]


def test_a_per_model_budget_stop_carries_its_model_on_the_wire():
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=402,
        body={"code": "budget_exceeded", "budget_scope": "team", "budget_period": "day", "budget_model": "haiku-4-5"},
    )))
    assert events[0]["budget_model"] == "haiku-4-5"
    assert "your team's daily MindsHub spending budget for haiku-4-5" in events[0]["error"]


def test_an_all_models_budget_stop_leaves_the_model_off():
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=402, body={"code": "budget_exceeded", "budget_scope": "team", "budget_period": "year"},
    )))
    assert "budget_model" not in events[0]


@pytest.mark.parametrize("window", ["5h", "7d"])
def test_a_plan_window_stop_carries_its_window_on_the_wire(window):
    """The host names the spent window on the card, so it rides the
    frame as `window` beside `reset_at`, the keys cowork-server's producer reads."""
    stop = WindowAllowanceExhaustedError(
        "denied", reason="window_allowance_exhausted", status_code=429,
        reset_at=_RESET_AT, window=window,
    )
    events = _drive(_FakeSession(raise_on_stream=stop))
    assert events == [{
        "kind": "turn_failed",
        "error": "WindowAllowanceExhaustedError: denied",
        "reset_at": _RESET_AT_NORMALIZED,
        "window": window,
    }]


def test_a_mapped_plan_window_stop_carries_its_window_on_the_wire():
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=429, body={"code": "window_allowance_exhausted", "window": "7d"},
    )))
    assert events[0]["window"] == "7d"
    assert events[0]["error"].startswith(
        "WindowAllowanceExhaustedError: Server returned 429: your MindsHub plan's weekly allowance"
    )


def test_a_model_tier_stop_carries_its_required_tier_on_the_wire():
    """The host names the tier that covers the model, so it rides the frame as `required_tier`."""
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=403, body={"code": "model_not_in_tier", "required_tier": "pro"},
    )))
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["required_tier"] == "pro"
    assert "reset_at" not in events[0]
    assert events[0]["error"].startswith(
        "ModelNotInTierError: Server returned 403: your MindsHub plan does not cover this model; it needs Pro."
    )


@pytest.mark.parametrize("status,body", [
    pytest.param(429, {"code": "window_allowance_exhausted", "window": "5h"}, id="window"),
    pytest.param(403, {"code": "model_not_in_tier", "required_tier": "pro"}, id="tier"),
])
def test_a_plan_stop_with_balance_use_off_carries_it_on_the_wire(status, body):
    """cowork-server reads `balance_use` beside `error` to point the card at the setting."""
    events = _drive(_FakeSession(raise_on_stream=_mapped_denial(
        status=status, body={**body, "balance_use": "off"},
    )))
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["balance_use"] == "off"
    assert "turn on balance use at" in events[0]["error"].lower()


def test_a_constructed_plan_stop_with_balance_use_off_carries_it_on_the_wire():
    stop = ModelNotInTierError(
        "denied", reason="model_not_in_tier", status_code=403,
        required_tier="pro", balance_use="off",
    )
    events = _drive(_FakeSession(raise_on_stream=stop))
    assert events == [{
        "kind": "turn_failed",
        "error": "ModelNotInTierError: denied",
        "required_tier": "pro",
        "balance_use": "off",
    }]


@pytest.mark.parametrize("stop", [
    pytest.param(WindowAllowanceExhaustedError(
        "denied", reason="window_allowance_exhausted", status_code=429), id="window"),
    pytest.param(ModelNotInTierError(
        "denied", reason="model_not_in_tier", status_code=403), id="tier"),
])
def test_a_plan_stop_without_its_field_leaves_the_key_off(stop):
    events = _drive(_FakeSession(raise_on_stream=stop))
    assert events == [{"kind": "turn_failed", "error": f"{type(stop).__name__}: denied"}]


def test_a_budget_stop_without_a_scope_leaves_the_key_off():
    stop = BudgetExceededError("denied", reason="budget_exceeded", status_code=402)
    events = _drive(_FakeSession(raise_on_stream=stop))
    assert events == [{"kind": "turn_failed", "error": "BudgetExceededError: denied"}]


class _ResetLookalike(RuntimeError):
    """Not a billing stop, but carries a `reset_at` attribute anyway."""

    reset_at = _RESET_AT_NORMALIZED


@pytest.mark.parametrize("exc", [
    pytest.param(
        AllowanceExhaustedError("denied", reason="included_allowance_exhausted",
                                status_code=429),
        id="allowance-without-reset"),
    pytest.param(
        FreeServingPausedError("denied", reason="free_air_daily_spend_fuse_exceeded",
                               status_code=429, reset_at="tomorrow"),
        id="unparseable-reset"),
    pytest.param(
        WalletEmptyError("denied", reason="wallet_empty", status_code=402),
        id="wallet-empty"),
    pytest.param(RuntimeError("boom"), id="plain"),
    pytest.param(_ResetLookalike("boom"), id="not-a-billing-stop"),
])
def test_a_failure_without_a_reset_instant_sends_no_reset_key(exc):
    """The key is present only when there is an instant to show: a consumer
    must never meet `reset_at: null`, or a reset from an error anton did not
    classify."""
    events = _drive(_FakeSession(raise_on_stream=exc))
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    assert set(events[0]) == {"kind", "error"}


class _BaseBoom(BaseException):
    """A non-Exception failure, like the httpcore GeneratorExit->RuntimeError
    teardown or a CancelledError, that escapes `except Exception`."""


def test_baseexception_teardown_still_emits_a_terminal_event():
    """Regression: a teardown crash after the turn body must not close the
    stream with no terminal event (controller reports 'stream ended without a
    terminal event' -> cowork shows a bare 'unexpected error'). The finally
    guarantee emits turn_failed, then the BaseException re-propagates."""
    session = _FakeSession(raise_on_stream=_BaseBoom("teardown"))
    events = []
    try:
        asyncio.run(stream_turn(
            '{"protocol_version":1,"conversation_id":"c","input":"hi"}',
            events.append, session_builder=lambda r: session,
        ))
    except _BaseBoom:
        pass  # re-propagates after finally emitted the terminal event
    assert events and events[-1]["kind"] == "turn_failed"
    assert session.closed is True


def test_bad_request_is_a_single_turn_failed():
    events = []
    asyncio.run(stream_turn("{not valid json", events.append))
    assert len(events) == 1
    assert events[0]["kind"] == "turn_failed"
    assert events[0]["error"]  # non-empty, scrubbed


# ── memory events (pod reports what to remember) ─────────────────────────────

def test_from_json_passes_through_memory_block():
    req = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "c", "input": "hi",
        "memory": {"global": {"rules": "## Always\n- be terse"}},
    }))
    assert req.memory == {"global": {"rules": "## Always\n- be terse"}}


def test_from_json_memory_defaults_none():
    req = TurnRequestV1.from_json('{"protocol_version":1,"conversation_id":"c","input":"hi"}')
    assert req.memory is None


def test_from_json_passes_through_skills_block():
    skills = {"csv-summary": {"files": {"SKILL.md": "---\nname: csv-summary\n---\nbody"}}}
    req = TurnRequestV1.from_json(json.dumps({
        "protocol_version": 1, "conversation_id": "c", "input": "hi",
        "skills": skills,
    }))
    assert req.skills == skills


def test_from_json_skills_defaults_none():
    req = TurnRequestV1.from_json('{"protocol_version":1,"conversation_id":"c","input":"hi"}')
    assert req.skills is None


# ── memory write-back events ─────────────────────────────────────────────────

class _MemorySession(_FakeSession):
    """Session whose cortex has captured engrams, as `memorize` would leave it."""

    def __init__(self, pending, deltas=(), encode_late=False, track=True):
        super().__init__(deltas=deltas)
        self._cortex = type("_C", (), {"pending_memory": list(pending)})()
        self._encode_late = encode_late
        self._track = track

    async def turn_stream(self, user_input, **kwargs):
        if self._raise:
            raise self._raise
        for d in self._deltas:
            yield StreamTextDelta(text=d)
        if self._encode_late:
            # Mirror handle_memorize: fired as a task, registered, never awaited.
            async def _encode():
                for _ in range(5):        # several passes: settling must be awaited,
                    await asyncio.sleep(0)  # not land by scheduling luck
                self._cortex.pending_memory.append(_ENTRY)
            task = asyncio.get_running_loop().create_task(_encode())
            if self._track:
                self._track_memory_write(task)


_ENTRY = {"text": "Reply in Spanish", "kind": "always", "scope": "global",
          "topic": "", "confidence": "high", "source": "user"}


def test_memory_emitted_before_the_terminal_event():
    """cowork stops reading at the terminal reply, so memory must precede it."""
    events = _drive(_MemorySession([_ENTRY], deltas=["ok"]))
    assert events == [
        {"kind": "delta", "text": "ok"},
        {"kind": "memory", "entries": [_ENTRY]},
        {"kind": "turn_completed"},
    ]


def test_no_memory_event_when_nothing_was_remembered():
    events = _drive(_MemorySession([], deltas=["ok"]))
    assert events == [{"kind": "delta", "text": "ok"}, {"kind": "turn_completed"}]


def test_memory_from_a_late_encode_task_is_not_lost():
    """A memorize on the final round encodes via create_task; the process exits
    right after, so the entrypoint must let it settle first."""
    events = _drive(_MemorySession([], deltas=["ok"], encode_late=True))
    assert {"kind": "memory", "entries": [_ENTRY]} in events


def test_failed_turn_emits_no_memory():
    """A turn that raised has no trustworthy result; nothing is persisted."""
    session = _MemorySession([_ENTRY])
    session._raise = RuntimeError("boom")
    kinds = [e["kind"] for e in _drive(session)]
    assert kinds == ["turn_failed"]


# ── memory removal events ────────────────────────────────────────────────────

class _ForgetSession(_FakeSession):
    """A session whose turn asks a real cloud cortex to forget saved lines, as
    the forget tool does, then fails if told to."""

    def __init__(self, cortex, texts, deltas=(), fail_after=None, save_after=None):
        super().__init__(deltas=deltas)
        self._cortex = cortex
        self._texts = texts
        self._fail_after = fail_after
        self._save_after = save_after

    async def turn_stream(self, user_input, **kwargs):
        from anton.core.memory.base import Engram
        from anton.core.memory.cortex import ForgetRequest

        self._cortex.forget([ForgetRequest(text=t, scope="any") for t in self._texts])
        if self._save_after is not None:
            await self._cortex.encode([Engram(**self._save_after)])
        if self._fail_after:
            raise self._fail_after
        for d in self._deltas:
            yield StreamTextDelta(text=d)


def _cloud_cortex(tmp_path):
    from anton.cloud_turn.session import _cloud_cortex_class
    from anton.core.memory.hippocampus import Hippocampus

    global_dir, project_dir = tmp_path / "global", tmp_path / "project"
    global_dir.mkdir()
    project_dir.mkdir()
    (global_dir / "rules.md").write_text("# Rules\n\n## Always\n- Reply in Spanish\n")
    return _cloud_cortex_class()(
        global_hc=Hippocampus(global_dir), project_hc=Hippocampus(project_dir), mode="autopilot",
    )


def test_memory_forget_precedes_memory_and_the_terminal_event(tmp_path):
    """cowork removes the entries on this event and stops reading at the
    terminal one; the pod itself deletes nothing. cowork applies memory_forget
    and memory in order, so the removal comes first: a line the turn saves
    again stays saved."""
    cortex = _cloud_cortex(tmp_path)
    events = _drive(_ForgetSession(cortex, ["- REPLY in  spanish"], deltas=["ok"], save_after=_ENTRY))
    assert events == [
        {"kind": "delta", "text": "ok"},
        {"kind": "memory_forget", "entries": [{"text": "reply in spanish", "scope": "global"}]},
        {"kind": "memory", "entries": [_ENTRY]},
        {"kind": "turn_completed"},
    ]
    assert "- Reply in Spanish" in (tmp_path / "global" / "rules.md").read_text()


def test_large_forget_is_batched_by_wire_bytes_before_replacement_and_completion(tmp_path):
    cortex = _cloud_cortex(tmp_path)
    texts = [f"{number} " + '茶🎨"' * 120 for number in range(80)]
    (tmp_path / "global" / "rules.md").write_text("## Always\n" + "".join(f"- {t}\n" for t in texts))
    saved = {**_ENTRY, "text": texts[0]}
    events = _drive(_ForgetSession(cortex, texts, save_after=saved))
    assert events[-2:] == [{"kind": "memory", "entries": [saved]}, {"kind": "turn_completed"}]
    batches = events[:-2]
    assert len(batches) > 1
    assert all(e["kind"] == "memory_forget" and len((json.dumps(e) + "\n").encode()) < 65536 for e in batches)
    assert [item["text"] for event in batches for item in event["entries"]] == texts


def test_forget_batches_count_the_envelope_and_keep_a_single_oversized_entry_whole():
    from anton.cloud_turn.__main__ import _forget_events, _protocol_line

    first = {"text": "A", "scope": "global"}
    second = {"text": "茶", "scope": "project"}
    event = {"kind": "memory_forget", "entries": [first, second]}
    second["text"] += "x" * (65536 - len(_protocol_line(event)))
    assert len(_protocol_line(event)) == 65536
    oversized = {"text": "🎨" * 20000, "scope": "project"}
    batches = list(_forget_events([first, second, oversized, first]))
    assert [batch["entries"] for batch in batches] == [[first], [second], [oversized], [first]]


def test_no_memory_forget_event_when_nothing_matched(tmp_path):
    events = _drive(_ForgetSession(_cloud_cortex(tmp_path), ["no such line"], deltas=["ok"]))
    assert events == [{"kind": "delta", "text": "ok"}, {"kind": "turn_completed"}]


def test_failed_turn_emits_no_memory_forget(tmp_path):
    """Same rule as memory: a turn that raised removes nothing."""
    session = _ForgetSession(
        _cloud_cortex(tmp_path), ["Reply in Spanish"], fail_after=RuntimeError("boom"),
    )
    assert [e["kind"] for e in _drive(session)] == ["turn_failed"]


_DRAFT_MD = "---\nname: my-skill\ndescription: d\n---\nsteps"


class _DraftSession(_FakeSession):
    """A session that writes a skill draft mid-turn, like the tool would."""

    def __init__(self, drafts_root, *, write=True, **kwargs):
        super().__init__(**kwargs)
        self._skill_drafts_root = drafts_root
        self._skill_drafts_before = {}
        self._write = write

    async def turn_stream(self, user_input, **kwargs):
        if self._write:
            folder = self._skill_drafts_root / "my-skill"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "SKILL.md").write_text(_DRAFT_MD)
        async for event in super().turn_stream(user_input, **kwargs):
            yield event


def test_skill_draft_emitted_before_the_terminal_event(tmp_path):
    """Same reason as memory: cowork stops reading at the terminal reply."""
    events = _drive(_DraftSession(tmp_path, deltas=["ok"]))
    assert events == [
        {"kind": "delta", "text": "ok"},
        {"kind": "skill", "entries": [{"slug": "my-skill", "files": {"SKILL.md": _DRAFT_MD}}]},
        {"kind": "turn_completed"},
    ]


def test_no_skill_event_when_no_draft_was_built(tmp_path):
    events = _drive(_DraftSession(tmp_path, write=False, deltas=["ok"]))
    assert events == [{"kind": "delta", "text": "ok"}, {"kind": "turn_completed"}]


def test_failed_turn_emits_no_skill_draft(tmp_path):
    """A turn that raised has no trustworthy result — same rule as memory."""
    session = _DraftSession(tmp_path, deltas=["ok"])
    session._raise = RuntimeError("boom")
    assert [e["kind"] for e in _drive(session)] == ["turn_failed"]


class _ConnectorSession(_FakeSession):
    """A session whose turn builds a connector template, like the tool would."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._connector_drafts = ConnectorDraftBox()

    async def turn_stream(self, user_input, **kwargs):
        self._connector_drafts.put(parse_connector_draft(_CONNECTOR_DRAFT))
        async for event in super().turn_stream(user_input, **kwargs):
            yield event


_CONNECTOR_DRAFT = {
    "connector_id": "acme", "label": "Acme", "fields": [{"name": "api_key", "label": "Key"}],
    "auth": {"type": "header", "headers": {"Authorization": "Bearer {api_key}"}},
}


def test_connector_draft_emitted_before_the_terminal_event():
    events = _drive(_ConnectorSession(deltas=["ok"]))
    assert events == [
        {"kind": "delta", "text": "ok"},
        {"kind": "connector", "entries": [parse_connector_draft(_CONNECTOR_DRAFT).to_dict()]},
        {"kind": "turn_completed"},
    ]


def test_failed_turn_emits_no_connector_draft():
    session = _ConnectorSession(deltas=["ok"])
    session._raise = RuntimeError("boom")
    assert [e["kind"] for e in _drive(session)] == ["turn_failed"]


def test_untracked_late_write_is_not_awaited():
    """Settling is explicit: only registered writes are awaited, so the entrypoint
    never blocks on unrelated live tasks (scratchpad readers, the heartbeat)."""
    events = _drive(_MemorySession([], deltas=["ok"], encode_late=True, track=False))
    assert events == [{"kind": "delta", "text": "ok"}, {"kind": "turn_completed"}]


def test_entrypoint_wires_attachment_augmentation(tmp_path, monkeypatch):
    """Removing the build_turn_content call in __main__ must fail a test: a
    staged attachment has to reach the session as multimodal turn input."""
    att = tmp_path / "attachments" / "fid"
    att.mkdir(parents=True)
    (att / "notes.txt").write_text("hi")
    monkeypatch.setenv("ANTON_CLOUD_WORKSPACE_PATH", str(tmp_path))

    captured = {}

    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            captured["input"] = user_input
            for d in self._deltas:
                yield StreamTextDelta(text=d)

    _drive(_S())
    assert isinstance(captured["input"], list)            # augmented, not the bare "hi"
    assert any(b.get("type") == "text" and "notes.txt" in b.get("text", "") for b in captured["input"])


def test_turn_content_is_built_off_the_event_loop(tmp_path, monkeypatch):
    """The scan reads a network mount; on the loop it would stall the
    heartbeat, and the controller would see the turn go silent."""
    import threading

    import anton.cloud_turn.__main__ as entry

    monkeypatch.setenv("ANTON_CLOUD_WORKSPACE_PATH", str(tmp_path))
    seen = {}
    real = entry.build_turn_content
    resolve = entry.resolve_trusted_workspace_path

    def resolve_recording():
        seen["resolve"] = threading.current_thread()
        return resolve()

    monkeypatch.setattr(entry, "resolve_trusted_workspace_path", resolve_recording)

    def recording(base, user_text):
        seen["thread"] = threading.current_thread()
        return real(base, user_text)

    monkeypatch.setattr(entry, "build_turn_content", recording)
    _drive(_FakeSession(deltas=["ok"]))
    assert seen["thread"] is seen["resolve"] and seen["thread"] is not threading.main_thread()


# ── turn-history rows ────────────────────────────────────────────────────────

_HISTORY_TURN = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": [
        {"type": "text", "text": "looking"},
        {"type": "tool_use", "id": "t1", "name": "recall_skill", "input": {"name": "pdf"}},
    ]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "BODY"}]},
    {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
]

_EXPECTED_ROWS = [
    {"role": "assistant", "content": [
        {"type": "text", "text": "looking"},
        {"type": "tool_use", "id": "t1", "name": "recall_skill", "input": {"name": "pdf"}}]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "BODY"}]},
]


class _HistorySession(_FakeSession):
    """Grows `history` while the turn streams, like a real ChatSession.

    `seed` is what the constructor would have loaded from `initial_history`;
    `appended` is what `turn_stream` adds — including the current turn's user
    input, which lands INSIDE `turn_messages()` and must be trimmed away.
    A real ChatSession's history swaps are covered in
    tests/test_turn_rows_through_compaction.py.
    """

    def __init__(self, seed, appended, deltas=("ok",), raise_on_stream=None,
                 compact=False):
        super().__init__(deltas=deltas, raise_on_stream=raise_on_stream)
        self.history = list(seed)
        self._appended = list(appended)
        self._compact = compact
        self._turn_start = len(self.history)

    def turn_messages(self):
        return self.history[self._turn_start:]

    async def turn_stream(self, user_input, **kwargs):
        self._turn_start = len(self.history)
        self.history.extend(self._appended)
        if self._compact:
            yield StreamContextCompacted(message="squeezed")
        if self._raise:
            raise self._raise
        for d in self._deltas:
            yield StreamTextDelta(text=d)


def _history_events(events):
    return [e for e in events if e.get("kind") == "history"]


def test_history_rows_emitted_before_the_terminal_event():
    events = _drive(_HistorySession(seed=[], appended=_HISTORY_TURN))
    assert events == [
        {"kind": "delta", "text": "ok"},
        {"kind": "history", "rows": _EXPECTED_ROWS},
        {"kind": "turn_completed"},
    ]


def test_history_slice_starts_after_the_seeded_history():
    """Rows from PREVIOUS turns (already in the DB) must not be re-sent."""
    prior = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "old", "name": "x", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "old", "content": "B"}]},
    ]
    events = _drive(_HistorySession(seed=prior, appended=_HISTORY_TURN))
    assert _history_events(events) == [{"kind": "history", "rows": _EXPECTED_ROWS}]


def test_history_rows_emitted_after_a_mid_turn_compaction():
    """`turn_messages` reads across the swap, so a compacted turn still sends
    its rows instead of degrading to text-only replay."""
    events = _drive(_HistorySession(seed=[], appended=_HISTORY_TURN, compact=True))
    assert _history_events(events) == [{"kind": "history", "rows": _EXPECTED_ROWS}]
    assert events[-1] == {"kind": "turn_completed"}


def test_history_rows_not_emitted_when_the_turn_fails():
    session = _HistorySession(
        seed=[], appended=_HISTORY_TURN, raise_on_stream=RuntimeError("boom"),
    )
    events = _drive(session)
    assert _history_events(events) == []
    assert events[-1]["kind"] == "turn_failed"


def test_no_history_event_when_the_turn_used_no_tools():
    text_only = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    events = _drive(_HistorySession(seed=[], appended=text_only))
    assert _history_events(events) == []


def test_a_session_without_turn_messages_still_completes():
    """Test doubles have no `turn_messages`; capture is skipped rather than
    raising."""
    events = _drive(_FakeSession(deltas=["ok"]))
    assert events == [{"kind": "delta", "text": "ok"}, {"kind": "turn_completed"}]


# ── compaction result ────────────────────────────────────────────────────────


class _CompactingSession(_HistorySession):
    """Reports a compaction the way ChatSession.last_compaction does."""

    def __init__(self, covered_through=3, summary="EARLIER: the user asked X.", **kw):
        super().__init__(seed=[], appended=_HISTORY_TURN, compact=True, **kw)
        self.last_compaction = {"summary": summary, "covered_through": covered_through}


def _compaction_events(events):
    return [e for e in events if e.get("kind") == "compaction"]


def test_compaction_is_emitted_before_the_terminal_event():
    """Without this the pod compacts every turn and the host never learns of
    it, so the next turn resends — and re-summarizes — the whole history."""
    events = _drive(_CompactingSession())
    assert _compaction_events(events) == [
        {"kind": "compaction", "summary": "EARLIER: the user asked X.",
         "covered_through": 3},
    ]
    # Sent beside the turn's rows, not instead of them.
    assert _history_events(events) == [{"kind": "history", "rows": _EXPECTED_ROWS}]
    assert events[-1] == {"kind": "turn_completed"}


def test_no_compaction_event_when_the_turn_did_not_compact():
    session = _HistorySession(seed=[], appended=_HISTORY_TURN)
    session.last_compaction = None
    assert _compaction_events(_drive(session)) == []


def test_a_session_without_last_compaction_still_completes():
    """cowork-server and anton deploy independently: a build predating
    `last_compaction` must no-op, not fail the turn."""
    events = _drive(_FakeSession(deltas=["ok"]))
    assert _compaction_events(events) == []
    assert events[-1] == {"kind": "turn_completed"}


def test_compaction_not_emitted_when_the_turn_fails():
    """Same as memory and skills: every pre-terminal emit sits past the point a
    failure exits from. What that costs is re-compacting next turn, not a wrong
    cutoff — the count is clamped to the seed, so it cannot reach a message the
    failed turn produced."""
    session = _CompactingSession(raise_on_stream=RuntimeError("boom"))
    events = _drive(session)
    assert _compaction_events(events) == []
    assert events[-1]["kind"] == "turn_failed"


# ── build attribution rides the turn (ENG-1459 / ENG-1279) ───────────────────


class _KwargCapturingSession(_FakeSession):
    """Records the kwargs the entrypoint passes to turn_stream."""

    def __init__(self):
        super().__init__(deltas=["ok"])
        self.turn_kwargs = None

    async def turn_stream(self, user_input, **kwargs):
        self.turn_kwargs = kwargs
        for d in self._deltas:
            yield StreamTextDelta(text=d)


def _drive_with_trace(trace_json: str):
    session = _KwargCapturingSession()
    _drive(
        session,
        req_json='{"protocol_version":1,"conversation_id":"c","input":"hi",'
                 f'"trace":{trace_json}}}',
    )
    return session.turn_kwargs


def test_build_attribution_is_forwarded_onto_the_turn():
    # `cowork_server_version` / `install_channel` are ENG-1279 fields the pod
    # cannot self-report — 0 of 68 prod cloud traces carried them before this.
    kwargs = _drive_with_trace(
        '{"surface":"web","cowork_server_version":"0.26.8.17.1","install_channel":"hosted"}'
    )
    assert kwargs["trace_metadata"] == {
        "cowork_server_version": "0.26.8.17.1",
        "install_channel": "hosted",
    }


def test_surface_is_not_duplicated_into_the_turn_metadata():
    # It rides the session config instead; stamping both would put two sources
    # of truth for one value on the same trace.
    kwargs = _drive_with_trace('{"surface":"web","install_channel":"hosted"}')
    assert "surface" not in kwargs["trace_metadata"]


def test_the_account_key_is_not_forwarded_into_the_turn_metadata():
    # ENG-2121: it rides the session config, like `surface`. Kept out of the
    # gateway's Langfuse-Metadata too: the gateway already records the verified
    # user and org itself, and a client-supplied copy is a second source.
    kwargs = _drive_with_trace(
        '{"surface":"web","install_channel":"hosted",'
        '"user_id":"0f2b5c71-9e3a-4d18-bb44-7c6a1d2e5f30",'
        '"organization_id":"7c6a1d2e-5f30-4d18-bb44-0f2b5c719e3a"}'
    )
    assert kwargs["trace_metadata"] == {"install_channel": "hosted"}


def test_a_surface_only_block_forwards_no_metadata():
    kwargs = _drive_with_trace('{"surface":"web"}')
    assert kwargs["trace_metadata"] is None


def test_no_trace_block_forwards_no_metadata():
    session = _KwargCapturingSession()
    _drive(session)
    assert session.turn_kwargs["trace_metadata"] is None


def test_the_handback_marker_outlives_a_progress_flood_too():
    """It cancels the continuation boundary, so losing it is as bad as losing
    the boundary: the hand-back diagnosis would replace the answer it explains."""
    class _S(_FakeSession):
        async def turn_stream(self, user_input, **kwargs):
            for i in range(50):
                yield StreamTaskProgress(phase="progress", message=f"m{i}")
            yield StreamTaskProgress(phase="handback", message="")

    events = _drive(_S())
    phases = [e["phase"] for e in events if e.get("kind") == "progress"]
    assert phases.count("handback") == 1, (
        f"the hand-back marker was dropped by the rate limiter; phases: {phases}"
    )


# ── interactive turns: ask_user over stdin ───────────────────────────────────

import io
import os

from anton.core.interaction.elicit import AskOption, AskRequest
from anton.core.llm.provider import StreamAskUser, StreamAskUserAnswered

_QUESTION = AskRequest(
    prompt="Which database?",
    options=(AskOption(value="pg", label="postgres"), AskOption(value="my", label="mysql")),
    timeout_s=300,
)


class _AskingSession(_FakeSession):
    """Asks one question through the real elicitor it was built with, the way
    `elicit()` would, and answers it from the stdin the test provides."""

    def __init__(self):
        super().__init__()
        self.elicitor = None

    async def turn_stream(self, user_input, **kwargs):
        await self.elicitor.begin("ask:1", _QUESTION)
        yield StreamAskUser(id="ask:1", request=_QUESTION)
        answer = await self.elicitor.ask("ask:1", _QUESTION)
        await self.elicitor.end("ask:1")
        yield StreamAskUserAnswered(id="ask:1", answer=answer)


def _interactive_req(interactive=True):
    return json.dumps({"protocol_version": 1, "conversation_id": "c",
                       "input": "hi", "interactive": interactive})


def test_interactive_turn_asks_and_takes_the_stdin_answer(monkeypatch):
    import anton.cloud_turn.__main__ as entry_mod

    session = _AskingSession()
    built = {}
    # Record the reader thread so the test can join it instead of leaking it.
    threads = []
    real_start = entry_mod.start_answer_reader

    def recording_start(*args):
        thread = real_start(*args)
        threads.append(thread)
        return thread

    monkeypatch.setattr(entry_mod, "start_answer_reader", recording_start)

    def builder(req, elicitor=None):
        built["elicitor"] = elicitor
        session.elicitor = elicitor
        return session

    answer = {"kind": "answer", "question_id": "ask:1", "answer_id": "a1",
              "values": ["pg"], "text": "", "skipped": False}
    # A pipe, not BytesIO: the answer must arrive only after the question is
    # out, as it does in production — earlier, it would be `not_found`.
    read_fd, write_fd = os.pipe()
    stdin = os.fdopen(read_fd, "rb")
    events = []

    def emit(event):
        events.append(event)
        if event["kind"] == "ask_user":
            os.write(write_fd, (json.dumps(answer) + "\n").encode())

    try:
        asyncio.run(stream_turn(_interactive_req(), emit,
                                session_builder=builder, stdin=stdin))
    finally:
        os.close(write_fd)  # EOF ends the reader thread
        for thread in threads:
            thread.join(timeout=5)
        stdin.close()

    assert built["elicitor"] is not None
    assert events[0] == {
        "kind": "ask_user", "id": "ask:1", "prompt": "Which database?",
        "options": [{"value": "pg", "label": "postgres", "detail": ""},
                    {"value": "my", "label": "mysql", "detail": ""}],
        "select": "one", "allow_custom": True, "timeout_s": 300,
    }
    assert events[1] == {"kind": "ask_user_answered", "id": "ask:1", "status": "answered",
                         "values": ["pg"], "text": "", "answer_id": "a1"}
    assert events[-1] == {"kind": "turn_completed"}


def test_non_interactive_turn_builds_without_an_elicitor():
    calls = []

    def builder(req, **kwargs):
        calls.append(kwargs)
        return _FakeSession(deltas=["ok"])

    events = []
    asyncio.run(stream_turn(_interactive_req(False), events.append,
                            session_builder=builder, stdin=io.BytesIO(b"")))
    assert calls == [{}]
    assert events[-1] == {"kind": "turn_completed"}


def test_interactive_request_without_stdin_builds_without_an_elicitor():
    calls = []

    def builder(req, **kwargs):
        calls.append(kwargs)
        return _FakeSession()

    asyncio.run(stream_turn(_interactive_req(), lambda e: None, session_builder=builder))
    assert calls == [{}]
