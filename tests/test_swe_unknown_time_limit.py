"""SWE mode paces itself when nobody gives it a time limit."""

from __future__ import annotations

import pytest

from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
from anton.core.session import ChatSession, ChatSessionConfig
from anton.core.settings import CoreSettings
from anton.core.tools import swe_bash
from anton.core.tools.swe_bash import (
    AGENT_TIMEOUT_ENV,
    NO_PROGRESS_HARD_FINALIZE_TRIGGER,
    NO_PROGRESS_SPIN_MAX_NUDGES,
    SWE_TOOL_ALLOWLIST,
    SweBashState,
    build_swe_system_prompt,
)
from anton.workspace import Workspace
from tests.conftest import make_mock_llm


@pytest.fixture(autouse=True)
def no_limit(monkeypatch):
    monkeypatch.delenv(AGENT_TIMEOUT_ENV, raising=False)


@pytest.fixture
def state(tmp_path):
    state = SweBashState.create(tmp_path)
    state.reset_turn_pacing(0.0)
    return state


def _notes(state, minutes):
    return state.collect_pacing_notes(turn_rounds=1, now=minutes * 60.0)


def test_the_elapsed_time_is_told_at_doubling_intervals(state):
    assert [m for m in range(1, 90) if _notes(state, m)] == [10, 20, 40, 80]


def test_one_long_command_gives_one_note(state):
    assert len(_notes(state, 45)) == 1
    assert not _notes(state, 46)
    assert _notes(state, 80)


def test_a_new_turn_starts_the_clock_again(state):
    assert _notes(state, 10)
    state.reset_turn_pacing(600.0)
    assert not _notes(state, 19)
    assert _notes(state, 20)


def test_no_time_note_once_tools_are_closed(state):
    state.rounds_since_progress = NO_PROGRESS_HARD_FINALIZE_TRIGGER
    state.no_progress_nudge_count = NO_PROGRESS_SPIN_MAX_NUDGES
    assert len(_notes(state, 45)) == 1
    assert state.force_text_exit
    assert not _notes(state, 90)


def test_no_command_is_cut_short_without_a_limit(state):
    assert state.clamp_bash_timeout(600, now=7200.0) == (600, False, None)


@pytest.mark.parametrize("raw", ["", "0", "-5", "abc", "inf"])
def test_an_unusable_limit_reads_as_no_limit(tmp_path, monkeypatch, raw):
    unknown = build_swe_system_prompt(tmp_path)
    monkeypatch.setenv(AGENT_TIMEOUT_ENV, raw)
    assert build_swe_system_prompt(tmp_path) == unknown
    monkeypatch.setenv(AGENT_TIMEOUT_ENV, "1800")
    assert build_swe_system_prompt(tmp_path) != unknown


def test_a_known_limit_keeps_only_its_own_notes(state, monkeypatch):
    monkeypatch.setenv(AGENT_TIMEOUT_ENV, "6000")
    assert [m for m in range(1, 100) if _notes(state, m)] == [50, 75, 90]


async def test_the_model_reads_the_note_with_its_tool_result(tmp_path, monkeypatch):
    monkeypatch.setattr(swe_bash, "UNKNOWN_LIMIT_FIRST_NOTE_S", 1e-6)
    seen = []

    async def plan_stream(*, messages, **_):
        seen.append(str(messages[-1]["content"]))
        call = [ToolCall(id="t1", name="bash", input={"command": "echo hello"})] if len(seen) == 1 else []
        yield StreamComplete(
            response=LLMResponse(
                content="" if call else "Done.", tool_calls=call, usage=Usage(),
                stop_reason="tool_use" if call else "end_turn",
            )
        )

    llm = make_mock_llm()
    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(
        llm_client=llm, settings=CoreSettings(), workspace=Workspace(tmp_path), swe_mode=True,
        tool_allowlist=SWE_TOOL_ALLOWLIST, background_memory=False,
    ))
    async for _ in session.turn_stream("Say hello."):
        pass
    assert "hello" in seen[1] and "elapsed" in seen[1]
