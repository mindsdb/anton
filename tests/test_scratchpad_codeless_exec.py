"""A scratchpad exec that carries no code.

A call with no usable `code` (missing, null, not a string) is a model that did
not send code, and gets told so instead of the "payload truncated in transit"
advice an empty string gets. Both kinds are counted across the conversation
history, because the per-turn error streak resets at every turn and a model
that keeps announcing progress without code otherwise never meets the breaker.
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
    count_codeless_exec_results,
    prepare_scratchpad_exec,
)

MODEL_HINT = "the current model is not passing code"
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


def _codeless(message: str = MISSING_CODE_MESSAGE) -> list[dict]:
    return _exec({"action": "exec", "name": "main"}, message)


def _ran() -> list[dict]:
    return _exec({"action": "exec", "name": "main", "code": "print(1)"}, "1")


def _acc_kinds(session) -> list[str]:
    return [call.args[0] for call in session._acc_observe.call_args_list]


async def _run(history: list | None = None, code_arg: dict | None = None, **kw) -> ToolOutcome:
    tc_input = {"action": "exec", "name": "main", **(code_arg or {})}
    return await prepare_scratchpad_exec(_session(history), tc_input, **kw)


class TestMissingVersusEmpty:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("code_arg", [{}, {"code": None}, {"code": 42}, {"code": ["print(1)"]}])
    async def test_no_usable_code_names_the_missing_argument(self, code_arg):
        session = _session()
        outcome = await prepare_scratchpad_exec(session, {"action": "exec", "name": "main", **code_arg})
        assert isinstance(outcome, ToolOutcome)
        assert outcome.ok is False
        assert outcome.reason == "scratchpad_missing_code"
        assert outcome.content == MISSING_CODE_MESSAGE
        assert "truncated" not in outcome.content
        # The ACC oversized-cell lesson is built from `scratchpad_empty_code`;
        # a model that sent no code must not teach "keep cells under 5 KB".
        assert "scratchpad_empty_code" not in _acc_kinds(session)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("code", ["", "   \n"])
    async def test_empty_code_keeps_the_truncation_advice(self, code):
        session = _session()
        outcome = await prepare_scratchpad_exec(session, {"action": "exec", "name": "main", "code": code})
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
        # An earlier turn's result reaches a new ChatSession only through the
        # replayed history; that is what the count reads.
        history = [{"role": "user", "content": "build the dashboard"}, *_codeless(),
                   {"role": "user", "content": "please proceed"}]
        outcome = await _run(history)
        assert outcome.content.startswith(MISSING_CODE_MESSAGE)
        assert f"Earlier scratchpad exec calls in this conversation {CODELESS_NOTE_MARK}" in outcome.content
        assert "Do not tell the user" in outcome.content
        assert MODEL_HINT in outcome.content

    @pytest.mark.asyncio
    async def test_empty_code_note_does_not_blame_the_model(self):
        # An empty `code` is a payload lost in transit; "switch model" and
        # "send the complete cell" would contradict the size advice before it.
        outcome = await _run(_codeless(EMPTY_CODE_MESSAGE), {"code": ""})
        assert outcome.content.startswith(EMPTY_CODE_MESSAGE)
        assert "Earlier scratchpad exec calls" in outcome.content
        assert MODEL_HINT not in outcome.content
        assert "smaller" in outcome.content

    @pytest.mark.asyncio
    async def test_kinds_are_counted_apart(self):
        # One cut payload is not evidence that the model leaves `code` out, so
        # it must not turn a first missing `code` into "switch model".
        outcome = await _run(_codeless(EMPTY_CODE_MESSAGE))
        assert outcome.content == MISSING_CODE_MESSAGE
        history = [*_codeless(EMPTY_CODE_MESSAGE), *_codeless(MISSING_CODE_MESSAGE + "\n\nnote")]
        outcome = await _run(history)
        assert "Earlier scratchpad exec calls" in outcome.content

    @pytest.mark.asyncio
    async def test_a_cell_that_carried_code_resets_the_count(self):
        # One old failure, then cells with code: a later single failure is
        # not a repeat.
        outcome = await _run([*_codeless(), *_ran(), *_ran()])
        assert CODELESS_NOTE_MARK not in outcome.content
        outcome = await _run([*_codeless(), *_ran(), *_codeless()])
        assert "Earlier scratchpad exec calls" in outcome.content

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
            await prepare_scratchpad_exec(session, {"action": "exec", "name": "main", "code": "print(1)"})

    def test_count_ignores_other_results_and_odd_shapes(self):
        history = [
            *_exec({"action": "exec", "name": "main", "code": "x"}, "[error]\nNameError: name 'x' is not defined"),
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "z",
                                          "content": [{"type": "text", "text": MISSING_CODE_MESSAGE}]}]},
            {"role": "assistant", "content": MISSING_CODE_MESSAGE},
            "not a message",
            {"role": "user", "content": [{"type": "text", "text": MISSING_CODE_MESSAGE}]},
            *_codeless(),
        ]
        assert count_codeless_exec_results(history, missing=True) == 1
        assert count_codeless_exec_results(None, missing=True) == 0

    def test_a_view_call_does_not_reset_the_count(self):
        history = [*_codeless(), *_exec({"action": "view", "name": "main"}, "cells..."), *_codeless()]
        assert count_codeless_exec_results(history, missing=True) == 2
