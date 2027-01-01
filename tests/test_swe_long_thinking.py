"""One reply that only thinks must not use up a task whose time limit is unknown."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import anton.core.tools.swe_bash as sb
from anton.core.llm.provider import StreamComplete, StreamReasoningDelta, StreamTextDelta
from anton.core.session import ChatSession

DONE = StreamComplete(response=SimpleNamespace(content="done", tool_calls=[]))


@pytest.fixture(autouse=True)
def short_limits(monkeypatch):
    monkeypatch.delenv(sb.AGENT_TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(sb, "SWE_THINK_MAX_S", 0.05)
    monkeypatch.setattr(sb, "compute_swe_stream_call_timeout", lambda **_: 0.4)


async def _run(*replies, content="Solve it"):
    """Each reply is a list of events and pauses. Returns the events, the calls made and the history."""
    session = ChatSession.__new__(ChatSession)
    session._swe_mode, session._history = True, [{"role": "user", "content": content}]
    left, calls = list(replies), []

    async def stream(*, system, tools=None):
        calls.append(str(session._history[-1]["content"]))
        for step in left.pop(0):
            if isinstance(step, float):
                await asyncio.sleep(step)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step

    session.plan_stream_with_recovery = stream
    events = [e async for e in session._swe_plan_stream_with_deadline(system="s", tools=[])]
    return events, calls, session._history


async def test_a_reply_that_only_thinks_is_stopped_and_its_thinking_kept():
    events, calls, history = await _run([StreamReasoningDelta(text="use bisection"), 5.0], [DONE])
    assert len(calls) == 2 and events[-1] is DONE
    assert "use bisection" in calls[1] and "do not start over" in calls[1]
    assert len(history) == 1


async def test_a_reply_that_has_started_to_answer_is_left_alone():
    _, calls, _ = await _run([StreamReasoningDelta(text="hm"), StreamTextDelta(text="Writing"), 0.15, DONE])
    assert len(calls) == 1


async def test_a_silent_reply_keeps_the_longer_limit():
    _, calls, _ = await _run([0.15, DONE])
    assert len(calls) == 1


async def test_the_third_try_may_think_up_to_the_longer_limit():
    think = [StreamReasoningDelta(text="a"), 5.0]
    events, calls, _ = await _run(think, think, [StreamReasoningDelta(text="b"), 0.15, DONE])
    assert len(calls) == 3 and events[-1] is DONE


async def test_a_second_stop_replaces_the_first_note_and_keeps_both_thoughts():
    _, calls, history = await _run([StreamReasoningDelta(text="first."), 5.0], [StreamReasoningDelta(text="second."), 5.0], [DONE])
    assert "first.second." in calls[2] and calls[2].count("<thinking_so_far>") == 1
    assert history[0]["content"].startswith("Solve it\n\n[")


async def test_thinking_that_starts_late_ends_at_the_longer_limit():
    _, calls, _ = await _run([0.37, StreamReasoningDelta(text="a"), 5.0], [DONE])
    assert "Stream timeout:" in calls[1]


async def test_a_slow_consumer_does_not_cancel_the_turn():
    session = ChatSession.__new__(ChatSession)
    session._swe_mode, session._history = True, [{"role": "user", "content": "Solve it"}]

    async def stream(*, system, tools=None):
        yield StreamReasoningDelta(text="a")
        yield DONE

    session.plan_stream_with_recovery = stream
    got = []
    async for event in session._swe_plan_stream_with_deadline(system="s", tools=[]):
        await asyncio.sleep(0.1)
        got.append(event)
    assert got[-1] is DONE and len(got) == 2


async def test_a_known_limit_does_not_stop_thinking_early(monkeypatch):
    monkeypatch.setenv(sb.AGENT_TIMEOUT_ENV, "3600")
    _, calls, _ = await _run([StreamReasoningDelta(text="a"), 0.15, DONE])
    assert len(calls) == 1


async def test_thinking_is_kept_when_the_longer_limit_ends_the_reply(monkeypatch):
    monkeypatch.setenv(sb.AGENT_TIMEOUT_ENV, "3600")
    _, calls, history = await _run(
        [StreamReasoningDelta(text="try pivots"), 5.0], [DONE], content=[{"type": "text", "text": "Solve it"}]
    )
    assert "try pivots" in calls[1] and "Stream timeout:" in calls[1] and len(history[0]["content"]) == 2


async def test_a_timeout_from_the_provider_is_not_taken_for_long_thinking():
    _, calls, _ = await _run([StreamReasoningDelta(text="a"), TimeoutError()], [DONE])
    assert "Stream timeout:" in calls[1]


def test_only_the_end_of_long_thinking_is_kept():
    note = sb.format_swe_thinking_note("Stopped.", "x" * 50_000 + "END")
    assert "END" in note and len(note) < sb.SWE_THINK_KEPT_CHARS + 700
