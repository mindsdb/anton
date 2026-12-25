"""A turn that runs past its time limit asks before it stops, then hands back.

Hosts that set no limit (desktop) never see it. The cloud pod sets it from the
request. "Keep going" adds one more window, not four. Every other answer ends
the turn with the same summary as the other limits, recorded as
``time_limit``.

Drives the real ``turn_stream`` with the spend-ceiling suite's scripted LLM.
The session's clock is swapped for one that moves 100 s per model call, so a
180 s limit is reached at the second round's check.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from anton.core.interaction import elicit as elicit_module
from anton.core.llm.provider import StreamAskUser, StreamTurnEnded
from anton.core.session import _HANDBACK_NOT_USER_CLAUSE, _VerifierVerdict
from anton.core.settings import CoreSettings

from tests.test_limit_continue import KEEP_GOING, STOP_HERE, _run, _ScriptedElicitor, _structured_calls
from tests.test_spend_ceiling import (
    _filter_every_handback,
    _history_text,
    _refused_reply,
    _session,
    _small,
    _text,
    _tool_call,
    workspace,  # noqa: F401 — fixture
)

LIMIT_S = 180
STEP_S = 100


@pytest.fixture
def clock(monkeypatch):
    """The session's clock, which `_timed_session` moves on per model call."""
    now = [0.0]
    monkeypatch.setattr("anton.core.session.time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def _timed_session(workspace, responses, clock):
    # A large step and token budget, so the time limit is what decides.
    session = _session(workspace, responses=responses, ceiling=10**9, per_call=1_000)
    session._max_tool_rounds = 500
    session._max_turn_seconds = LIMIT_S
    # No verification unless a test asks for it: these runs are about the clock.
    session._verify_min_tool_rounds = 10**6
    plan_stream = session._llm.plan_stream

    def _timed_plan_stream(**kwargs):
        clock[0] += STEP_S
        return plan_stream(**kwargs)

    session._llm.plan_stream = _timed_plan_stream
    return session


def test_there_is_no_time_limit_unless_a_host_sets_one():
    assert CoreSettings().max_turn_seconds == 0


async def test_a_session_without_a_limit_never_asks(workspace, clock):
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 8)] + [_text("all done")], clock)
    session._max_turn_seconds = 0
    elicitor = _ScriptedElicitor()
    session.elicitor = elicitor
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "completed"
    assert elicitor.requests == []


async def test_stop_here_at_the_time_limit_hands_back(workspace, clock):
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 8)], clock)
    elicitor = _ScriptedElicitor(STOP_HERE)
    session.elicitor = elicitor
    events, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"
    assert events[-1] == StreamTurnEnded(ended_by="time_limit")
    history = _history_text(session)
    assert "This task reached its time limit of 3 minutes per request." in history
    assert _HANDBACK_NOT_USER_CLAUSE in history
    request = elicitor.requests[0]
    assert request.prompt == "This task reached its time limit of 3 minutes per request. Keep going?"
    assert request.options[0].detail == "Allow up to 3 more minutes"


async def test_no_answer_at_the_time_limit_hands_back(workspace, clock):
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 8)], clock)
    session.elicitor = None
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"


async def test_keep_going_adds_one_window_and_asks_again_at_its_end(workspace, clock):
    """Reached at 200 s (limit 180). One "Keep going" moves the limit to 360,
    reached at 400 s, where the second answer stops the turn. A 4x grant would
    have moved it to 900 and finished the work without a second question."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 12)] + [_text("all done")], clock)
    elicitor = _ScriptedElicitor(KEEP_GOING, STOP_HERE)
    session.elicitor = elicitor
    events, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"
    assert kwargs["limit_continues"] == "1"
    assert len(elicitor.requests) == 2
    assert elicitor.requests[1].prompt.startswith(
        "This task reached its time limit of 6 minutes per request."
    )
    assert sum(isinstance(ev, StreamAskUser) for ev in events) == 2


async def test_keep_going_lets_the_work_finish(workspace, clock):
    session = _timed_session(workspace, [_tool_call(1), _tool_call(2), _text("all done")], clock)
    session.elicitor = _ScriptedElicitor(KEEP_GOING)
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "completed"
    assert kwargs["limit_continues"] == "1"


async def test_the_time_question_is_asked_after_the_question_budget_is_spent(
    workspace, clock, monkeypatch,
):
    """Counted questions are refused once the model used its budget; the time
    limit still asks, or a long turn would end without the user getting a say."""
    monkeypatch.setattr(elicit_module, "MAX_QUESTIONS_PER_TURN", 0)
    session = _timed_session(workspace, [_tool_call(1), _tool_call(2), _text("all done")], clock)
    session.elicitor = _ScriptedElicitor(KEEP_GOING)
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "completed"
    assert kwargs["limit_continues"] == "1"


async def test_the_step_limit_still_reports_itself_first(workspace, clock):
    """Both limits reached in the same round (the fifth: one step, three of
    grace, and 500 s against 450): the step limit, checked first, is the one
    recorded."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 8)], clock)
    session._max_tool_rounds = 1
    session._max_turn_seconds = 450
    session.elicitor = _ScriptedElicitor(STOP_HERE)
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "round_cap"


async def test_a_continuation_past_the_limit_asks_at_the_continuation_gate(workspace, clock):
    """The verifier's INCOMPLETE starts a continuation that answers in text, so
    the per-round check never runs; the gate asks instead."""
    session = _timed_session(
        workspace, [_tool_call(1), _text("partial"), _text("more"), _text("more")], clock,
    )
    session._verify_min_tool_rounds = 1
    session._llm.generate_object_code = AsyncMock(
        return_value=_VerifierVerdict(status="INCOMPLETE", reason="not done")
    )
    elicitor = _ScriptedElicitor(STOP_HERE)
    session.elicitor = elicitor
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"
    assert elicitor.requests[0].prompt.startswith("This task reached its time limit")


async def test_no_verdict_is_asked_after_the_time_limit_stopped_the_turn(workspace, clock):
    """An INCOMPLETE verdict would start a continuation straight past the
    user's "Stop here". Counts verifier calls rather than raising from one: the
    verdict site turns an exception into a hand-back and would hide a regression."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 8)], clock)
    session._verify_min_tool_rounds = 1
    verdict = AsyncMock(return_value=_VerifierVerdict(status="INCOMPLETE", reason="not done"))
    session._llm.generate_object_code = verdict
    session.elicitor = _ScriptedElicitor(STOP_HERE)
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"
    assert not [c for c in verdict.call_args_list if c.args and c.args[0] is _VerifierVerdict]


async def test_after_three_more_windows_the_limit_hands_back_without_asking(workspace, clock):
    """The total is four windows; past it the turn ends with a summary rather
    than asking again, so the hosting side's ceiling never cuts it off."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 30)], clock)
    elicitor = _ScriptedElicitor(KEEP_GOING, KEEP_GOING, KEEP_GOING, KEEP_GOING)
    session.elicitor = elicitor
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"
    assert kwargs["limit_continues"] == "3"
    assert len(elicitor.requests) == 3


async def test_a_message_that_says_dont_stop_still_asks_at_the_time_limit(workspace, clock):
    """The message's "don't stop" passes the step and token limits once; the
    time limit asks anyway, since the host extends the turn's key only on an
    answer."""
    session = _timed_session(workspace, [_tool_call(1), _tool_call(2), _text("all done")], clock)
    _structured_calls(session, authorized=True)
    session._verify_min_tool_rounds = 10**6
    elicitor = _ScriptedElicitor(KEEP_GOING)
    session.elicitor = elicitor
    _, kwargs = await _run(session, "Keep going, don't stop until it's done.")
    assert len(elicitor.requests) == 1
    assert elicitor.requests[0].prompt.startswith("This task reached its time limit")
    assert kwargs["limit_message_continues"] == "0"


async def test_with_nobody_to_ask_dont_stop_still_ends_at_the_time_limit(workspace, clock):
    """A scheduled or channel turn can't be asked: it ends with the summary."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 8)], clock)
    _structured_calls(session, authorized=True)
    session._verify_min_tool_rounds = 10**6
    session.elicitor = None
    _, kwargs = await _run(session, "Keep going, don't stop until it's done.")
    assert kwargs["ended_by"] == "time_limit"
    assert "This task reached its time limit of 3 minutes per request." in _history_text(session)


async def test_a_new_turn_starts_from_the_base_time_limit(workspace, clock):
    """Keep going widens the limit for its own turn only: the next turn asks at
    the base limit again."""
    session = _timed_session(workspace, [_tool_call(1), _tool_call(2), _text("first done")], clock)
    session.elicitor = _ScriptedElicitor(KEEP_GOING)
    _, first = await _run(session)
    assert first["limit_continues"] == "1"
    # The second turn's replies, on the same session and clock.
    replies = _session(workspace, responses=[_tool_call(3), _tool_call(4), _tool_call(5)])._llm.plan_stream

    def _second_turn(**kwargs):
        clock[0] += STEP_S
        return replies(**kwargs)

    session._llm.plan_stream = _second_turn
    second = _ScriptedElicitor(STOP_HERE)
    session.elicitor = second
    with patch("anton.analytics.send_event"):
        events = [event async for event in session.turn_stream("and now the next one")]
    assert events[-1] == StreamTurnEnded(ended_by="time_limit")
    assert second.requests[0].prompt.startswith(
        "This task reached its time limit of 3 minutes per request."
    )


async def test_no_tool_call_starts_after_the_limit_has_passed(workspace, clock):
    """anton checks the clock between rounds, and a round runs its tool calls
    one after another. Without a check per call, three 15-minute cells in one
    round overran the limit by 45 minutes before the question was asked, and
    the turn's key (sized for one last cell) expired first. Only the call that
    was running when the limit passed finishes; the rest are not run."""
    from anton.core.llm.provider import LLMResponse, ToolCall
    from anton.core.tools.registry import ToolOutcome

    from tests.test_spend_ceiling import _usage

    cell_s = 900

    def _cell(*_args, **_kwargs):
        clock[0] += cell_s
        return ToolOutcome(content="cell output", ok=True)

    three_cells = LLMResponse(
        content="working",
        tool_calls=[
            ToolCall(id=f"cell_{i}", name="scratchpad", input={"action": "view", "name": "main"})
            for i in range(3)
        ],
        usage=_usage(),
        stop_reason="tool_use",
    )
    session = _timed_session(workspace, [three_cells, _tool_call(9)], clock)
    session.tool_registry.dispatch_tool = AsyncMock(side_effect=_cell)
    session.elicitor = _ScriptedElicitor(STOP_HERE)

    _, kwargs = await _run(session)

    assert session.tool_registry.dispatch_tool.await_count == 1
    assert kwargs["ended_by"] == "time_limit"
    results = {
        block["tool_use_id"]: block
        for message in session._history
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    }
    for skipped in ("cell_1", "cell_2"):
        assert results[skipped]["is_error"] is True
        assert "time limit" in results[skipped]["content"]


def _cells_then(clock, cell_s, after):
    """A round of three cells, each moving the clock `cell_s`, then `after`."""
    from anton.core.llm.provider import LLMResponse, ToolCall
    from anton.core.tools.registry import ToolOutcome

    from tests.test_spend_ceiling import _usage

    def _cell(*_args, **_kwargs):
        clock[0] += cell_s
        return ToolOutcome(content="cell output", ok=True)

    three_cells = LLMResponse(
        content="working",
        tool_calls=[
            ToolCall(id=f"cell_{i}", name="scratchpad", input={"action": "view", "name": "main"})
            for i in range(3)
        ],
        usage=_usage(),
        stop_reason="tool_use",
    )
    return [three_cells, *after], AsyncMock(side_effect=_cell)


async def test_a_text_answer_after_cells_were_not_run_still_asks_at_the_time_limit(workspace, clock):
    """A cell crosses the limit mid-round, the round's other cells are not
    run, and the model answers that in text. The tool loop ends before its
    per-round check, so without a check after it the turn ended `completed`,
    never asking and never saying the limit cut it short."""
    responses, dispatch = _cells_then(clock, 900, [_small(_text("Here are the results."))])
    session = _timed_session(workspace, responses, clock)
    session.tool_registry.dispatch_tool = dispatch
    elicitor = _ScriptedElicitor(STOP_HERE)
    session.elicitor = elicitor

    events, kwargs = await _run(session)

    assert dispatch.await_count == 1
    assert len(elicitor.requests) == 1
    assert kwargs["ended_by"] == "time_limit"
    assert events[-1] == StreamTurnEnded(ended_by="time_limit")
    assert "This task reached its time limit of 3 minutes per request." in _history_text(session)


@pytest.mark.parametrize("gate", ["cells_not_run", "continuation"])
async def test_a_refused_reply_is_no_answer_at_the_time_limit(workspace, clock, gate):
    """The provider's refusal has text but answers nothing, so a filtered
    hand-back is tried twice and anton then sends its own report."""
    if gate == "cells_not_run":
        responses, dispatch = _cells_then(clock, 900, [_refused_reply()])
        session = _timed_session(workspace, responses, clock)
        session.tool_registry.dispatch_tool = dispatch
    else:
        session = _timed_session(workspace, [_tool_call(1), _refused_reply()], clock)
        session._verify_min_tool_rounds = 1
        session._llm.generate_object_code = AsyncMock(
            return_value=_VerifierVerdict(status="INCOMPLETE", reason="not done"))
    session.elicitor = _ScriptedElicitor(STOP_HERE)
    handbacks = _filter_every_handback(session)

    _, kwargs = await _run(session)

    assert len(handbacks) == 2
    assert session._history[-1]["content"].endswith('Reply "keep going" to continue from where I stopped.')
    assert kwargs["ended_by"] == "content_filter"


async def test_keep_going_after_cells_were_not_run_resumes_the_work(workspace, clock):
    """Keep going there resumes the task rather than ending on the answer the
    limit cut short."""
    responses, dispatch = _cells_then(
        clock, 150, [_small(_text("Here are the results.")), _small(_text("all done"))],
    )
    session = _timed_session(workspace, responses, clock)
    session.tool_registry.dispatch_tool = dispatch
    elicitor = _ScriptedElicitor(KEEP_GOING)
    session.elicitor = elicitor

    _, kwargs = await _run(session)

    assert len(elicitor.requests) == 1
    assert kwargs["ended_by"] == "completed"
    assert kwargs["limit_continues"] == "1"
    history = _history_text(session)
    assert "The user chose to keep going past this task's time limit." in history
    assert session._history[-1] == {"role": "assistant", "content": "all done"}


async def test_a_step_limit_stop_after_cells_were_not_run_asks_once(workspace, clock):
    """Cells were not run at the time limit, then the step limit stopped the
    turn on the next round. That stop asked and handed back; the time limit
    must not ask again, relabel the turn, or append the reply a second time."""
    responses, dispatch = _cells_then(clock, 900, [_tool_call(i) for i in range(9, 20)])
    session = _timed_session(workspace, responses, clock)
    session._max_tool_rounds = 1
    session.tool_registry.dispatch_tool = dispatch
    elicitor = _ScriptedElicitor(STOP_HERE, STOP_HERE)
    session.elicitor = elicitor

    _, kwargs = await _run(session)

    assert len(elicitor.requests) == 1
    assert kwargs["ended_by"] == "round_cap"
    assert "time limit" not in _history_text(session)


async def test_keep_going_on_a_later_question_never_overrides_stop_here(workspace, clock):
    """The user said Stop here to the step limit. A time-limit question after
    it, answered Keep going, resumed the turn the user had just stopped."""
    responses, dispatch = _cells_then(
        clock, 250, [_tool_call(9), _small(_text("diag")), _small(_text("resumed answer"))],
    )
    session = _timed_session(workspace, responses, clock)
    session._max_turn_seconds = 300
    session._max_tool_rounds = 1
    session.tool_registry.dispatch_tool = dispatch
    elicitor = _ScriptedElicitor(STOP_HERE, KEEP_GOING)
    session.elicitor = elicitor

    _, kwargs = await _run(session)

    assert len(elicitor.requests) == 1
    assert kwargs["ended_by"] == "round_cap"
    assert "resumed answer" not in _history_text(session)


async def test_a_turn_that_finishes_after_keep_going_is_not_asked_again(workspace, clock):
    """Calls were not run at the first limit and the per-round check asked;
    after Keep going the work finished in text with nothing refused. It must
    end completed, not be asked about the earlier refusal."""
    responses, dispatch = _cells_then(clock, 150, [_tool_call(9), _small(_text("all done"))])
    session = _timed_session(workspace, responses, clock)
    session.tool_registry.dispatch_tool = dispatch
    elicitor = _ScriptedElicitor(KEEP_GOING, STOP_HERE)
    session.elicitor = elicitor

    _, kwargs = await _run(session)

    assert len(elicitor.requests) == 1
    assert kwargs["ended_by"] == "completed"
    assert session._history[-1] == {"role": "assistant", "content": "all done"}


async def test_only_the_time_question_is_marked_as_the_time_limit(workspace, clock):
    """The web host extends the turn's model key on Keep going to the time
    question only, so its id says so; the step limit's does not."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 12)], clock)
    session._max_tool_rounds = 1
    session.elicitor = _ScriptedElicitor(KEEP_GOING, STOP_HERE)

    events, _ = await _run(session)

    ids = [ev.id for ev in events if isinstance(ev, StreamAskUser)]
    assert len(ids) == 2
    assert ids[0].startswith("limit:") and not ids[0].startswith("limit:time:")
    assert ids[1].startswith("limit:time:")


class _SlowElicitor(_ScriptedElicitor):
    """Moves the clock while the question waits, as a user who answers late does."""

    def __init__(self, clock, wait_s, *answers):
        super().__init__(*answers)
        self.clock, self.wait_s = clock, wait_s

    async def ask(self, question_id, request):
        self.clock[0] += self.wait_s
        return await super().ask(question_id, request)


async def test_keep_going_after_a_late_answer_still_gets_a_full_window(workspace, clock):
    """Asked at 200 s, answered at 400 s. The window counts from the answer, so
    the work goes on to 580 s; counted from the old limit it ended at 360 s, and
    the check right after the answer turned the user's Keep going into a stop."""
    session = _timed_session(workspace, [_tool_call(1), _tool_call(2), _text("all done")], clock)
    elicitor = _SlowElicitor(clock, 200, KEEP_GOING)
    session.elicitor = elicitor
    _, kwargs = await _run(session)
    assert len(elicitor.requests) == 1
    assert kwargs["ended_by"] == "completed"


async def test_late_answers_never_stretch_the_turn_past_four_windows(workspace, clock):
    """However late each answer, the turn's allowance stops at the limit plus
    three windows, which the host's backstop and the turn key are sized for."""
    session = _timed_session(workspace, [_tool_call(i) for i in range(1, 40)], clock)
    elicitor = _SlowElicitor(clock, 150, KEEP_GOING, KEEP_GOING, KEEP_GOING, KEEP_GOING)
    session.elicitor = elicitor
    _, kwargs = await _run(session)
    assert kwargs["ended_by"] == "time_limit"
    assert session._time_limit_continued_s == 3 * LIMIT_S
    assert clock[0] < 4 * LIMIT_S + 2 * STEP_S + 150


async def test_a_hand_back_after_a_time_limit_resume_restores_the_answer(workspace, clock):
    """Keep going after the answer the limit cut short resumes the work; when a
    later limit stops it, the hand-back must say so, or the host never puts back
    the answer it set aside at the resume and the user loses text they read."""
    from anton.core.llm.provider import StreamTaskProgress

    responses, dispatch = _cells_then(
        clock, 150, [_small(_text("Here are the results.")), *[_tool_call(i) for i in range(9, 30)]],
    )
    session = _timed_session(workspace, responses, clock)
    session.tool_registry.dispatch_tool = dispatch
    elicitor = _ScriptedElicitor(KEEP_GOING, STOP_HERE)
    session.elicitor = elicitor

    events, kwargs = await _run(session)

    assert kwargs["ended_by"] == "time_limit"
    phases = [ev.phase for ev in events if isinstance(ev, StreamTaskProgress) and ev.phase in ("continuation", "handback")]
    assert phases == ["continuation", "handback"]


@pytest.mark.parametrize(
    ("seconds", "more", "text"),
    [(45, False, "45 seconds"), (1, False, "1 second"), (60, False, "1 minute"), (119, False, "1 minute"),
     (3600, False, "60 minutes"), (60, True, "1 more minute"), (180, True, "3 more minutes")],
)
def test_a_limit_reads_in_the_unit_it_is_set_in(seconds, more, text):
    from anton.core.session import _duration_text

    assert _duration_text(seconds, more=more) == text
