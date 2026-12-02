"""A scratchpad exec that carries no code.

A call with no `code` key is a model that did not send code, and gets told so
instead of the "payload truncated in transit" advice an empty string gets.
Both kinds are counted across the conversation history, because the per-turn
error streak resets at every turn and a model that keeps announcing progress
without code otherwise never meets the breaker.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.root_cause import classify
from anton.core.tools.registry import ToolOutcome
from anton.core.utils.scratchpad import (
    EMPTY_CODE_MESSAGE,
    MISSING_CODE_MESSAGE,
    count_codeless_exec_results,
    prepare_scratchpad_exec,
)

NOTE_MARK = "ran no code because `code` was missing or empty"


def _session(history: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        _acc_observe=MagicMock(),
        _agent_scratchpad_names=set(),
        _scratchpads=MagicMock(agent_pads=MagicMock(return_value=set())),
        _scratchpad_challenged=False,
        _history=history if history is not None else [],
    )


def _tool_result(text) -> dict:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": text}]}


def _acc_kinds(session) -> list[str]:
    return [call.args[0] for call in session._acc_observe.call_args_list]


class TestMissingVersusEmpty:
    @pytest.mark.asyncio
    async def test_missing_code_key_names_the_missing_argument(self):
        session = _session()
        outcome = await prepare_scratchpad_exec(session, {"action": "exec", "name": "main"})
        assert isinstance(outcome, ToolOutcome)
        assert outcome.ok is False
        assert outcome.reason == "scratchpad_missing_code"
        assert outcome.content == MISSING_CODE_MESSAGE
        assert "truncated" not in outcome.content

    @pytest.mark.asyncio
    async def test_missing_code_key_records_no_oversized_cell_signal(self):
        # The ACC oversized-cell lesson is built from `scratchpad_empty_code`;
        # a model that sent no code must not teach "keep cells under 5 KB".
        session = _session()
        await prepare_scratchpad_exec(session, {"action": "exec", "name": "main"})
        assert "scratchpad_empty_code" not in _acc_kinds(session)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("code", ["", "   \n", None, 42])
    async def test_empty_or_unusable_code_keeps_the_truncation_advice(self, code):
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
        outcome = await prepare_scratchpad_exec(_session(), {"action": "exec", "name": "main"})
        assert NOTE_MARK not in outcome.content

    @pytest.mark.asyncio
    async def test_earlier_turn_failure_adds_the_note(self):
        # An earlier turn's result reaches a new ChatSession only through the
        # replayed history; that is what the count reads.
        history = [
            {"role": "user", "content": "build the dashboard"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "scratchpad", "input": {}}]},
            _tool_result(MISSING_CODE_MESSAGE),
            {"role": "user", "content": "please proceed"},
        ]
        outcome = await prepare_scratchpad_exec(_session(history), {"action": "exec", "name": "main"})
        assert outcome.content.startswith(MISSING_CODE_MESSAGE)
        assert f"2 scratchpad exec calls in this conversation {NOTE_MARK}" in outcome.content
        assert "Do not tell the user" in outcome.content

    @pytest.mark.asyncio
    async def test_both_kinds_count_together(self):
        history = [_tool_result(EMPTY_CODE_MESSAGE), _tool_result(MISSING_CODE_MESSAGE + "\n\nnote")]
        outcome = await prepare_scratchpad_exec(
            _session(history), {"action": "exec", "name": "main", "code": ""}
        )
        assert outcome.content.startswith(EMPTY_CODE_MESSAGE)
        assert "3 scratchpad exec calls" in outcome.content

    @pytest.mark.asyncio
    async def test_a_cell_with_code_is_not_affected_by_earlier_failures(self):
        # Reaching the pad lookup means the code check let the call through.
        session = _session([_tool_result(MISSING_CODE_MESSAGE)])
        session._scratchpads.get_or_create = AsyncMock(side_effect=RuntimeError("reached the pad"))
        with pytest.raises(RuntimeError, match="reached the pad"):
            await prepare_scratchpad_exec(session, {"action": "exec", "name": "main", "code": "print(1)"})

    def test_count_ignores_other_results_and_odd_shapes(self):
        history = [
            _tool_result("[error]\nNameError: name 'x' is not defined"),
            _tool_result([{"type": "text", "text": MISSING_CODE_MESSAGE}]),
            {"role": "assistant", "content": MISSING_CODE_MESSAGE},
            "not a message",
            {"role": "user", "content": [{"type": "text", "text": MISSING_CODE_MESSAGE}]},
            _tool_result(MISSING_CODE_MESSAGE),
        ]
        assert count_codeless_exec_results(history) == 1
        assert count_codeless_exec_results(None) == 0
