"""Tests for the scratchpad observer dispatch in `handle_scratchpad`.

These tests verify that the observer hooks fire at the right moments
around `pad.execute()` and that the runtime stays untouched. They use
a fake observer (not the real Cerebellum) so we can assert exactly
what was passed and in what order.

The dispatcher pattern: observation is an orchestration concern that
lives at the dispatcher layer. The runtime is a pure execution engine
and never sees observers. These tests pin that contract.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.backends.base import Cell
from anton.core.tools.tool_handlers import (
    _fire_post_execute,
    _fire_pre_execute,
    handle_scratchpad as _handle_scratchpad,
)
from anton.core.tools.registry import ToolOutcome
from anton.core.utils.scratchpad import observe_scratchpad_cell


async def handle_scratchpad(session, tc_input):
    """Test shim: unwrap ToolOutcome so string assertions keep reading the text.

    Handlers migrated to explicit outcomes (ENG-1276) return ToolOutcome; these
    tests assert on the human-readable content. Outcome-field coverage lives in
    test_tool_outcome_tracking.py.
    """
    result = await _handle_scratchpad(session, tc_input)
    return result.content if isinstance(result, ToolOutcome) else result


class _RecordingAccSession:
    """Session stub that records ACC observations."""

    def __init__(self):
        self.events: list[tuple] = []

    def _acc_observe(self, kind, detail, *, severity=1):
        self.events.append((kind, detail, severity))


class TestObserveScratchpadCell:
    """observe_scratchpad_cell is the shared post-exec ACC emitter used by
    BOTH the CLI (handle_scratchpad) and streaming (turn_stream) paths."""

    def test_timeout_kill_emits_scratchpad_killed(self):
        s = _RecordingAccSession()
        cell = Cell(code="x", stdout="", stderr="", error="Cell timed out after 180s total. Process killed")
        observe_scratchpad_cell(s, "dash", cell)
        assert s.events[0][0] == "scratchpad_killed"
        assert s.events[0][1]["name"] == "dash"

    def test_inactivity_kill_emits_scratchpad_killed(self):
        s = _RecordingAccSession()
        cell = Cell(code="x", stdout="", stderr="", error="Cell killed after 60s of inactivity")
        observe_scratchpad_cell(s, "dash", cell)
        assert s.events[0][0] == "scratchpad_killed"

    def test_runtime_error_emits_result_failure(self):
        s = _RecordingAccSession()
        cell = Cell(code="x", stdout="", stderr="", error="Traceback...\nNameError: x")
        observe_scratchpad_cell(s, "dash", cell)
        assert s.events[0][0] == "scratchpad_result"
        assert s.events[0][1]["success"] is False

    def test_success_emits_result_success(self):
        s = _RecordingAccSession()
        cell = Cell(code="x", stdout="42", stderr="", error=None)
        observe_scratchpad_cell(s, "dash", cell)
        assert s.events[0][0] == "scratchpad_result"
        assert s.events[0][1]["success"] is True

    def test_none_cell_emits_nothing(self):
        s = _RecordingAccSession()
        observe_scratchpad_cell(s, "dash", None)
        assert s.events == []

    def test_no_acc_observer_is_noop(self):
        # A session without _acc_observe (e.g. ACC off) must not raise.
        observe_scratchpad_cell(SimpleNamespace(), "dash",
                                Cell(code="x", stdout="", stderr="", error=None))


# ─────────────────────────────────────────────────────────────────────────────
# Fake observer that records the cells it sees
# ─────────────────────────────────────────────────────────────────────────────


class _RecordingObserver:
    def __init__(self, *, pre_raises: Exception | None = None,
                 post_raises: Exception | None = None) -> None:
        self.pre_calls: list[Cell] = []
        self.post_calls: list[Cell] = []
        self._pre_raises = pre_raises
        self._post_raises = post_raises

    async def on_pre_execute(self, cell: Cell) -> None:
        self.pre_calls.append(cell)
        if self._pre_raises is not None:
            raise self._pre_raises

    async def on_post_execute(self, cell: Cell) -> None:
        self.post_calls.append(cell)
        if self._post_raises is not None:
            raise self._post_raises


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _fake_session(
    observers: list | None = None,
    cell_to_return: Cell | None = None,
) -> MagicMock:
    """Build a minimal session-like mock that handle_scratchpad can drive."""
    session = MagicMock()
    if observers is not None:
        session._scratchpad_observers = observers
    else:
        session._scratchpad_observers = []
    session._record_cell_explainability = MagicMock()

    # The cell that pad.execute() will return when called
    if cell_to_return is None:
        cell_to_return = Cell(
            code="print('hi')",
            stdout="hi",
            stderr="",
            error=None,
            description="say hi",
        )
    pad = MagicMock()
    pad.execute = AsyncMock(return_value=cell_to_return)
    pad.view = MagicMock(return_value="view output")
    pad.render_notebook = MagicMock(return_value="notebook")
    pad.reset = AsyncMock()
    pad.install_packages = AsyncMock(return_value="installed")

    session._scratchpads = MagicMock()
    # An unconfined pool: a MagicMock policy is refused as no policy.
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    session._scratchpads.pads = {"main": pad}
    session._scratchpads.remove = AsyncMock(return_value="removed 'main'.")
    return session, pad


# ─────────────────────────────────────────────────────────────────────────────
# _fire_pre_execute / _fire_post_execute helpers — direct unit tests
# ─────────────────────────────────────────────────────────────────────────────


class TestFireHelpers:
    @pytest.mark.asyncio
    async def test_no_observers_is_noop(self):
        session = SimpleNamespace(_scratchpad_observers=[])
        cell = Cell(code="x", stdout="", stderr="", error=None)
        # Should not raise
        await _fire_pre_execute(session, cell)
        await _fire_post_execute(session, cell)

    @pytest.mark.asyncio
    async def test_missing_attribute_is_noop(self):
        # Session that doesn't have _scratchpad_observers at all
        session = SimpleNamespace()
        cell = Cell(code="x", stdout="", stderr="", error=None)
        await _fire_pre_execute(session, cell)
        await _fire_post_execute(session, cell)

    @pytest.mark.asyncio
    async def test_observer_receives_cell(self):
        obs = _RecordingObserver()
        session = SimpleNamespace(_scratchpad_observers=[obs])
        cell = Cell(code="x", stdout="", stderr="", error=None, description="set x")
        await _fire_pre_execute(session, cell)
        assert len(obs.pre_calls) == 1
        assert obs.pre_calls[0].code == "x"
        assert obs.pre_calls[0].description == "set x"

    @pytest.mark.asyncio
    async def test_multiple_observers_all_fire(self):
        obs_a = _RecordingObserver()
        obs_b = _RecordingObserver()
        session = SimpleNamespace(_scratchpad_observers=[obs_a, obs_b])
        cell = Cell(code="y", stdout="", stderr="", error=None)
        await _fire_post_execute(session, cell)
        assert len(obs_a.post_calls) == 1
        assert len(obs_b.post_calls) == 1

    @pytest.mark.asyncio
    async def test_one_observer_raising_does_not_stop_others(self):
        bad = _RecordingObserver(pre_raises=RuntimeError("boom"))
        good = _RecordingObserver()
        session = SimpleNamespace(_scratchpad_observers=[bad, good])
        cell = Cell(code="x", stdout="", stderr="", error=None)
        # Must not raise
        await _fire_pre_execute(session, cell)
        # Good observer still fired
        assert len(good.pre_calls) == 1

    @pytest.mark.asyncio
    async def test_observer_without_method_is_skipped(self):
        # Observer with no on_pre_execute/on_post_execute methods
        bare = SimpleNamespace()
        session = SimpleNamespace(_scratchpad_observers=[bare])
        cell = Cell(code="x", stdout="", stderr="", error=None)
        # Should silently skip — no AttributeError
        await _fire_pre_execute(session, cell)
        await _fire_post_execute(session, cell)


# ─────────────────────────────────────────────────────────────────────────────
# handle_scratchpad: full dispatch flow with observers
# ─────────────────────────────────────────────────────────────────────────────


class TestHandleScratchpadObserverIntegration:
    @pytest.mark.asyncio
    async def test_exec_fires_pre_then_post(self):
        obs = _RecordingObserver()
        cell = Cell(
            code="print('hi')",
            stdout="hi",
            stderr="",
            error=None,
            description="say hi",
        )
        session, pad = _fake_session(observers=[obs], cell_to_return=cell)

        await handle_scratchpad(
            session,
            {
                "action": "exec",
                "name": "main",
                "code": "print('hi')",
                "one_line_description": "say hi",
                "estimated_execution_time_seconds": 1,
            },
        )

        # Pre-execute fired with the prelim cell (no outputs yet)
        assert len(obs.pre_calls) == 1
        prelim = obs.pre_calls[0]
        assert prelim.code == "print('hi')"
        assert prelim.description == "say hi"
        assert prelim.stdout == ""  # not yet executed
        assert prelim.error is None

        # Post-execute fired with the actual cell
        assert len(obs.post_calls) == 1
        actual = obs.post_calls[0]
        assert actual.stdout == "hi"
        assert actual.description == "say hi"

        # The order: pre fires before pad.execute, post fires after
        pad.execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_exec_passes_error_cell_to_observer(self):
        obs = _RecordingObserver()
        cell = Cell(
            code="x = 1/0",
            stdout="",
            stderr="",
            error="ZeroDivisionError: division by zero",
            description="divide by zero",
        )
        session, _ = _fake_session(observers=[obs], cell_to_return=cell)

        await handle_scratchpad(
            session,
            {
                "action": "exec",
                "name": "main",
                "code": "x = 1/0",
                "one_line_description": "divide by zero",
                "estimated_execution_time_seconds": 1,
            },
        )

        assert len(obs.post_calls) == 1
        assert obs.post_calls[0].error is not None
        assert "ZeroDivisionError" in obs.post_calls[0].error

    @pytest.mark.asyncio
    async def test_exec_with_no_observers_works_unchanged(self):
        # Empty observer list — exec should still work end-to-end
        session, _ = _fake_session(observers=[])
        result = await handle_scratchpad(
            session,
            {
                "action": "exec",
                "name": "main",
                "code": "print('hi')",
                "one_line_description": "say hi",
                "estimated_execution_time_seconds": 1,
            },
        )
        # Result is whatever format_cell_result returns — non-empty string
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_observer_exception_does_not_break_exec(self):
        # An observer that throws on every call
        bad = _RecordingObserver(
            pre_raises=RuntimeError("pre boom"),
            post_raises=RuntimeError("post boom"),
        )
        session, _ = _fake_session(observers=[bad])

        # Exec should still complete and return a result
        result = await handle_scratchpad(
            session,
            {
                "action": "exec",
                "name": "main",
                "code": "print('hi')",
                "one_line_description": "say hi",
                "estimated_execution_time_seconds": 1,
            },
        )
        assert isinstance(result, str)
        # Both observer methods were called even though they raised
        assert len(bad.pre_calls) == 1
        assert len(bad.post_calls) == 1

    @pytest.mark.asyncio
    async def test_non_exec_actions_do_not_fire_observers(self):
        """view, reset, install, dump, remove should not trigger observers."""
        obs = _RecordingObserver()
        session, _ = _fake_session(observers=[obs])

        for action in ("view", "reset", "dump"):
            await handle_scratchpad(
                session, {"action": action, "name": "main"}
            )

        await handle_scratchpad(
            session,
            {"action": "install", "name": "main", "packages": ["x"]},
        )
        await handle_scratchpad(session, {"action": "remove", "name": "main"})

        assert obs.pre_calls == []
        assert obs.post_calls == []


# ─────────────────────────────────────────────────────────────────────────────
# Single-scratchpad guard — challenge a second distinct scratchpad per task
# ─────────────────────────────────────────────────────────────────────────────

_CHALLENGE_MARK = "confirm_new_scratchpad=true"


class TestSingleScratchpadGuard:
    def _exec(self, name: str, **extra: object) -> dict:
        tc = {
            "action": "exec",
            "name": name,
            "code": "print(1)",
            "one_line_description": "do a thing",
            "estimated_execution_time_seconds": 5,
        }
        tc.update(extra)
        return tc

    @pytest.mark.asyncio
    async def test_first_scratchpad_not_challenged(self):
        session, _ = _fake_session()
        result = await handle_scratchpad(session, self._exec("dash"))
        assert _CHALLENGE_MARK not in result
        assert "dash" in session._agent_scratchpad_names

    @pytest.mark.asyncio
    async def test_reusing_same_name_not_challenged(self):
        session, _ = _fake_session()
        session._agent_scratchpad_names = {"dash"}
        result = await handle_scratchpad(session, self._exec("dash"))
        assert _CHALLENGE_MARK not in result

    @pytest.mark.asyncio
    async def test_second_distinct_name_is_challenged(self):
        session, _ = _fake_session()
        session._agent_scratchpad_names = {"dash"}
        result = await handle_scratchpad(session, self._exec("report"))
        assert _CHALLENGE_MARK in result
        # The challenged name must NOT be recorded, so a later confirm works.
        assert "report" not in session._agent_scratchpad_names
        # A challenge is not a failure — it must not contain an error marker
        # that would trip the per-tool circuit breaker.
        assert "failed" not in result and "[error]" not in result

    @pytest.mark.asyncio
    async def test_the_challenge_carries_a_reason_the_pipeline_can_recognise(self):
        """`ok=True` keeps it out of the error streak, so the reason is the
        only way `discovery.engine._exec_ran` tells this guidance from a cell
        that ran and must be recorded for the generators."""
        session, _ = _fake_session()
        session._agent_scratchpad_names = {"dash"}
        # The module-level wrapper flattens outcomes to text; the reason
        # lives on the ToolOutcome the real handler returns.
        outcome = await _handle_scratchpad(session, self._exec("report"))
        assert getattr(outcome, "ok", None) is True
        assert getattr(outcome, "reason", None) == "new_scratchpad_challenged"

    @pytest.mark.asyncio
    async def test_confirm_allows_second_scratchpad(self):
        session, _ = _fake_session()
        session._agent_scratchpad_names = {"dash"}
        result = await handle_scratchpad(
            session, self._exec("report", confirm_new_scratchpad=True)
        )
        assert _CHALLENGE_MARK not in result
        assert "report" in session._agent_scratchpad_names

    @pytest.mark.asyncio
    async def test_challenge_fires_at_most_once_per_session(self):
        # The challenge must not be able to induce its own loop: a model that
        # keeps requesting new names without confirming is nudged once, then
        # allowed (the challenge isn't an error, so nothing else would stop it).
        session, _ = _fake_session()
        session._agent_scratchpad_names = {"dash"}
        first = await handle_scratchpad(session, self._exec("report"))
        assert _CHALLENGE_MARK in first
        second = await handle_scratchpad(session, self._exec("report2"))
        assert _CHALLENGE_MARK not in second
        assert "report2" in session._agent_scratchpad_names

    @pytest.mark.asyncio
    async def test_system_pads_do_not_count_against_agent(self):
        # A system-created pad (e.g. the artifact backend launcher's slug pad)
        # lives in _scratchpads.pads but never in _agent_scratchpad_names, so
        # the agent's first real scratchpad is not challenged by its presence.
        session, _ = _fake_session()
        session._scratchpads.pads = {"my-artifact-slug": MagicMock()}
        result = await handle_scratchpad(session, self._exec("dash"))
        assert _CHALLENGE_MARK not in result

    @pytest.mark.asyncio
    async def test_challenges_a_name_first_used_in_an_EARLIER_turn(self, tmp_path):
        """The guard must see pads from previous turns (ENG-1124 Fix 5).

        A fresh `ChatSession` — and so a fresh `ScratchpadManager` and an empty
        `_agent_scratchpad_names` — is built for every user message, and the agent
        switches pad names precisely *at* turn boundaries. Before this, the guard's
        memory was always blank at exactly that moment, so it never fired: 0 challenges
        across 676 cells of a real session that ended up with 22 pad names.
        """
        from anton.core.backends.manager import ScratchpadManager

        def _mgr(pad):
            pad.start = AsyncMock()
            return ScratchpadManager(
                runtime_factory=lambda **kw: pad,
                coding_provider="", coding_model="", coding_api_key="", coding_base_url="",
                workspace_path=tmp_path, session_id="conv-1",
            )

        # Turn 1: the agent uses "forecast". Nothing to challenge.
        s1, pad1 = _fake_session()
        s1._scratchpads = _mgr(pad1)
        r1 = await handle_scratchpad(s1, self._exec("forecast"))
        assert _CHALLENGE_MARK not in r1

        # Turn 2: brand-new session + manager (empty in-memory set), and the agent asks
        # for a different name. This is the case that used to sail through.
        # A brand-new session: whatever the guard tracks in memory starts clean, which
        # is exactly the condition that used to let the switch through unchallenged.
        s2, pad2 = _fake_session()
        s2._scratchpads = _mgr(pad2)
        r2 = await handle_scratchpad(s2, self._exec("Forecast"))
        assert _CHALLENGE_MARK in r2
        assert "forecast" in r2, "the challenge should name the pad it wants reused"

    @pytest.mark.asyncio
    async def test_reusing_an_earlier_turns_name_is_not_challenged(self, tmp_path):
        """Coming back to the same pad in a later turn must stay silent."""
        from anton.core.backends.manager import ScratchpadManager

        def _mgr(pad):
            pad.start = AsyncMock()
            return ScratchpadManager(
                runtime_factory=lambda **kw: pad,
                coding_provider="", coding_model="", coding_api_key="", coding_base_url="",
                workspace_path=tmp_path, session_id="conv-2",
            )

        s1, pad1 = _fake_session()
        s1._scratchpads = _mgr(pad1)
        await handle_scratchpad(s1, self._exec("forecast"))

        s2, pad2 = _fake_session()
        s2._scratchpads = _mgr(pad2)
        r2 = await handle_scratchpad(s2, self._exec("forecast"))
        assert _CHALLENGE_MARK not in r2

    @pytest.mark.asyncio
    async def test_other_conversations_pads_do_not_count(self, tmp_path):
        """The record is per conversation — another conversation's pads are irrelevant."""
        from anton.core.backends.manager import ScratchpadManager

        def _mgr(pad, session_id):
            pad.start = AsyncMock()
            return ScratchpadManager(
                runtime_factory=lambda **kw: pad,
                coding_provider="", coding_model="", coding_api_key="", coding_base_url="",
                workspace_path=tmp_path, session_id=session_id,
            )

        s1, pad1 = _fake_session()
        s1._scratchpads = _mgr(pad1, "conv-a")
        await handle_scratchpad(s1, self._exec("alpha"))

        s2, pad2 = _fake_session()
        s2._scratchpads = _mgr(pad2, "conv-b")
        r2 = await handle_scratchpad(s2, self._exec("beta"))
        assert _CHALLENGE_MARK not in r2, "a different conversation must start clean"
