"""A scratchpad exec that carries no code.

A call with no usable `code` (missing, null, not a string) is a model that did
not send code, and gets told so instead of the "payload truncated in transit"
advice an empty string gets. Earlier code-less calls are counted from the
conversation history, because the per-turn error streak resets at every turn
and a model that keeps announcing progress without code otherwise never meets
the breaker.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.root_cause import classify
from anton.core.tools.registry import ToolOutcome
from anton.core.utils.scratchpad import (
    CODELESS_NOTE_MARK,
    EMPTY_CODE_MESSAGE,
    MISSING_CODE_MESSAGE,
    count_codeless_execs,
    prepare_scratchpad_exec,
)

MODEL_HINT = "the current model is not passing code"
REPEAT = "Earlier scratchpad exec calls in this conversation"
_ids = itertools.count()


def _session(history: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        _acc_observe=MagicMock(),
        _agent_scratchpad_names=set(),
        _scratchpads=MagicMock(agent_pads=MagicMock(return_value=set())),
        _scratchpad_challenged=False,
        _history=history if history is not None else [],
    )


def _exec(tc_input: dict, result) -> list[dict]:
    """An assistant scratchpad call and the tool result answering it."""
    call_id = f"t{next(_ids)}"
    return [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": call_id, "name": "scratchpad", "input": tc_input},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": result}]},
    ]


def _codeless(kind: str = "missing") -> list[dict]:
    if kind == "missing":
        return _exec({"action": "exec", "name": "main"}, MISSING_CODE_MESSAGE)
    return _exec({"action": "exec", "name": "main", "code": ""}, EMPTY_CODE_MESSAGE)


def _ran() -> list[dict]:
    return _exec({"action": "exec", "name": "main", "code": "print(1)"}, "1")


def _acc_kinds(session) -> list[str]:
    return [call.args[0] for call in session._acc_observe.call_args_list]


async def _run(history: list | None = None, code_arg: dict | None = None, *, session=None, **kw):
    tc_input = {"action": "exec", "name": "main", **(code_arg or {})}
    return await prepare_scratchpad_exec(session or _session(history), tc_input, **kw)


class TestMissingVersusEmpty:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("code_arg", [{}, {"code": None}, {"code": 42}, {"code": ["print(1)"]}])
    async def test_no_usable_code_names_the_missing_argument(self, code_arg):
        session = _session()
        outcome = await _run(code_arg=code_arg, session=session)
        assert isinstance(outcome, ToolOutcome)
        assert outcome.ok is False
        assert outcome.reason == "scratchpad_missing_code"
        assert outcome.content == MISSING_CODE_MESSAGE
        # The ACC oversized-cell lesson is built from `scratchpad_empty_code`;
        # a model that sent no code must not teach "keep cells under 5 KB".
        assert "scratchpad_empty_code" not in _acc_kinds(session)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("code", ["", "   \n"])
    async def test_empty_code_keeps_the_truncation_advice(self, code):
        session = _session()
        outcome = await _run(code_arg={"code": code}, session=session)
        assert outcome.reason == "scratchpad_empty_code"
        assert outcome.content == EMPTY_CODE_MESSAGE
        assert "scratchpad_empty_code" in _acc_kinds(session)

    def test_missing_code_is_a_self_inflicted_missing_argument(self):
        cause = classify("scratchpad_missing_code", "")
        assert (cause.tier, cause.cls) == ("self_inflicted", "missing_argument")


class TestConversationCount:
    @pytest.mark.asyncio
    async def test_first_codeless_exec_gets_no_note(self):
        outcome = await _run()
        assert CODELESS_NOTE_MARK not in outcome.content

    @pytest.mark.asyncio
    async def test_earlier_turn_failure_adds_the_note(self):
        # An earlier turn's call reaches a new ChatSession only through the
        # replayed history; that is what the count reads.
        history = [{"role": "user", "content": "build the dashboard"}, *_codeless(),
                   {"role": "user", "content": "please proceed"}]
        outcome = await _run(history)
        assert outcome.content.startswith(MISSING_CODE_MESSAGE)
        assert f"{REPEAT} {CODELESS_NOTE_MARK} missing" in outcome.content
        assert "Do not tell the user" in outcome.content
        assert MODEL_HINT in outcome.content

    @pytest.mark.asyncio
    async def test_counted_by_the_call_not_by_its_result_wording(self):
        # Before this change a missing `code` was answered "the `code` argument
        # was empty"; such a call in an older history is still a missing one.
        history = _exec({"action": "exec", "name": "main"}, EMPTY_CODE_MESSAGE)
        outcome = await _run(history)
        assert MODEL_HINT in outcome.content

    @pytest.mark.asyncio
    async def test_empty_code_note_does_not_blame_the_model(self):
        # An empty `code` is a payload lost in transit; "switch model" would
        # contradict the size advice before it.
        outcome = await _run(_codeless("empty"), {"code": ""})
        assert outcome.content.startswith(EMPTY_CODE_MESSAGE)
        assert REPEAT in outcome.content
        assert MODEL_HINT not in outcome.content
        assert "smaller" in outcome.content

    @pytest.mark.asyncio
    async def test_kinds_are_counted_apart(self):
        # One cut payload is not evidence that the model leaves `code` out.
        outcome = await _run(_codeless("empty"))
        assert outcome.content == MISSING_CODE_MESSAGE
        outcome = await _run([*_codeless("empty"), *_codeless()])
        assert REPEAT in outcome.content

    @pytest.mark.asyncio
    async def test_a_cell_that_carried_code_resets_the_count(self):
        outcome = await _run([*_codeless(), *_ran(), *_ran()])
        assert CODELESS_NOTE_MARK not in outcome.content
        outcome = await _run([*_codeless(), *_ran(), *_codeless()])
        assert REPEAT in outcome.content

    @pytest.mark.asyncio
    async def test_the_result_is_identical_on_every_repeat(self):
        # The identical-call guard keys on the result text; a running count
        # would make every repeat look new and hide the loop.
        second = await _run(_codeless())
        fifth = await _run([*_codeless(), *_codeless(), *_codeless(), *_codeless()])
        assert second.content == fifth.content

    @pytest.mark.asyncio
    async def test_page_builder_does_not_read_the_chat_count(self):
        # The page builder's own results never reach the chat history, so the
        # chat's failures must not be reported as its repeats.
        outcome = await _run(_codeless(), origin="page_builder")
        assert outcome.content == MISSING_CODE_MESSAGE

    @pytest.mark.asyncio
    async def test_a_cell_with_code_is_not_affected_by_earlier_failures(self):
        # Reaching the pad lookup means the code check let the call through.
        session = _session(_codeless())
        session._scratchpads.get_or_create = AsyncMock(side_effect=RuntimeError("reached the pad"))
        with pytest.raises(RuntimeError, match="reached the pad"):
            await _run(code_arg={"code": "print(1)"}, session=session)

    def test_count_ignores_other_calls_and_odd_shapes(self):
        history = [
            *_exec({"action": "exec", "name": "main", "code": "x"}, "[error]\nNameError: name 'x' is not defined"),
            # A result with no scratchpad call to pair with is not counted.
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "z",
                                          "content": MISSING_CODE_MESSAGE}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "w", "name": "web_search", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "w", "content": "results"}]},
            "not a message",
            *_codeless(),
            # A call still waiting for its result is not counted yet.
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "p", "name": "scratchpad", "input": {"action": "exec"}},
            ]},
        ]
        assert count_codeless_execs(history, "missing") == 1
        assert count_codeless_execs(None, "missing") == 0

    def test_a_view_call_does_not_reset_the_count(self):
        history = [*_codeless(), *_exec({"action": "view", "name": "main"}, "cells..."), *_codeless()]
        assert count_codeless_execs(history, "missing") == 2

    @pytest.mark.asyncio
    async def test_calls_anton_answered_itself_are_not_counted(self):
        # A reply cut before `code` or a round past the time limit is answered
        # by anton with `is_error`; the model did not leave `code` out there.
        damaged = _exec({"action": "exec", "name": "main"}, "Tool call arguments arrived incomplete")
        damaged[1]["content"][0]["is_error"] = True
        outcome = await _run(damaged)
        assert outcome.content == MISSING_CODE_MESSAGE
        assert count_codeless_execs([*_codeless(), *damaged, *_codeless()], "missing") == 2

    def test_unusable_ids_are_skipped_not_fatal(self):
        history = [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": {"x": 1}, "name": "scratchpad", "input": {"action": "exec"}},
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": ["x"], "content": "?"}]},
            *_codeless(),
        ]
        assert count_codeless_execs(history, "missing") == 1


def _two_codeless_calls_response():
    from anton.core.llm.provider import LLMResponse, ToolCall, Usage

    return LLMResponse(
        content="writing the dashboard",
        tool_calls=[
            ToolCall(id=f"tc_{i}", name="scratchpad", input={"action": "exec", "name": "main"})
            for i in range(2)
        ],
        usage=Usage(input_tokens=1, output_tokens=1),
        stop_reason="tool_use",
    )


@pytest.mark.asyncio
async def test_the_tool_loop_passes_the_reason_to_the_nudge(tmp_path):
    # Two calls without code in one reply: the second reaches the streak's
    # nudge before either result is in the history, so only the reason the
    # loop hands to `_apply_error_tracking` can pick the single-call note.
    from unittest.mock import patch

    from tests.conftest import make_mock_llm

    from anton.core.llm.provider import LLMResponse, StreamComplete, Usage
    from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict

    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    responses = iter([_two_codeless_calls_response()])
    seen_by_model: list[str] = []

    def plan_stream(**kwargs):
        seen_by_model.append(str(kwargs.get("messages")))

        async def gen():
            yield StreamComplete(response=next(responses, LLMResponse(
                content="done", tool_calls=[], usage=Usage(input_tokens=1, output_tokens=1),
                stop_reason="end_turn",
            )))
        return gen()

    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))
    session._scratchpads.get_or_create = AsyncMock(side_effect=AssertionError("no cell may run"))
    try:
        with patch("anton.analytics.send_event"):
            async for _ in session.turn_stream("build the dashboard"):
                pass
    finally:
        await session.close()

    next_prompt = seen_by_model[1]
    assert next_prompt.count("arrived without a `code` argument") == 2
    assert "This scratchpad exec ran no code because `code` was missing" in next_prompt
    assert "archive.org" not in next_prompt
