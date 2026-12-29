"""SWE mode paces itself when nobody gives it a time limit."""

from __future__ import annotations

import pytest

from anton.core.tools.swe_bash import AGENT_TIMEOUT_ENV, SweBashState, build_swe_system_prompt


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.delenv(AGENT_TIMEOUT_ENV, raising=False)
    state = SweBashState.create(tmp_path)
    state.reset_turn_pacing(0.0)
    return state


def _time_notes(state, minutes):
    return [n for n in state.collect_pacing_notes(turn_rounds=1, now=minutes * 60.0) if n.startswith("[Time")]


def test_the_elapsed_time_is_told_at_doubling_intervals(state):
    told = [m for m in range(1, 90) if _time_notes(state, m)]
    assert told == [10, 20, 40, 80]


def test_one_long_command_gives_one_note(state):
    notes = _time_notes(state, 45)
    assert len(notes) == 1 and "limit unknown" in notes[0]
    assert not _time_notes(state, 46)
    assert _time_notes(state, 80)


def test_a_new_turn_starts_the_clock_again(state):
    assert _time_notes(state, 10)
    state.reset_turn_pacing(600.0)
    assert not _time_notes(state, 19)
    assert _time_notes(state, 20)


def test_no_command_is_cut_short_without_a_limit(state):
    assert state.clamp_bash_timeout(600, now=7200.0) == (600, False, None)


@pytest.mark.parametrize("raw", [None, "", "0", "-5", "abc", "inf"])
def test_the_prompt_says_the_limit_is_unknown(tmp_path, monkeypatch, raw):
    monkeypatch.delenv(AGENT_TIMEOUT_ENV, raising=False)
    if raw is not None:
        monkeypatch.setenv(AGENT_TIMEOUT_ENV, raw)
    assert "Time limit: unknown." in build_swe_system_prompt(tmp_path)


def test_a_known_limit_keeps_its_own_notes(state, tmp_path, monkeypatch):
    monkeypatch.setenv(AGENT_TIMEOUT_ENV, "1800")
    assert "unknown" not in build_swe_system_prompt(tmp_path)
    notes = _time_notes(state, 16)
    assert len(notes) == 1 and "1/2 remaining" in notes[0]
