"""Tests for ChatSession._select_resilience_nudge — failure-type-aware nudging.

The generic RESILIENCE_NUDGE is scrape/fetch advice and misdirects scratchpad
failures (a too-big or too-slow cell doesn't need a different data source). The
selector routes scratchpad size/timeout failures to specific guidance and keeps
the generic nudge for everything else.
"""

from __future__ import annotations

from anton.core.llm.prompts import (
    RESILIENCE_NUDGE,
    SCRATCHPAD_SIZE_NUDGE,
    SCRATCHPAD_STUCK_NUDGE,
    SCRATCHPAD_TIMEOUT_NUDGE,
)
from anton.core.session import ChatSession

_select = ChatSession._select_resilience_nudge


class TestSelectResilienceNudge:
    def test_scratchpad_empty_code_gets_size_nudge(self):
        msg = "Scratchpad exec failed: the `code` argument was empty. ..."
        assert _select("scratchpad", msg) == SCRATCHPAD_SIZE_NUDGE

    def test_scratchpad_missing_code_with_its_note_gets_no_extra_nudge(self):
        from anton.core.utils.scratchpad import MISSING_CODE_MESSAGE, codeless_exec_note

        text = MISSING_CODE_MESSAGE + codeless_exec_note("missing", repeat=True)
        assert _select("scratchpad", text, "scratchpad_missing_code") == ""

    def test_scratchpad_missing_code_repeated_in_one_reply_gets_the_note(self):
        # Results of one reply reach the history after the round, so the
        # second result of the same reply has no note of its own.
        from anton.core.utils.scratchpad import CODELESS_NOTE_MARK, MISSING_CODE_MESSAGE

        nudge = _select("scratchpad", MISSING_CODE_MESSAGE, "scratchpad_missing_code")
        assert CODELESS_NOTE_MARK in nudge
        assert nudge != SCRATCHPAD_SIZE_NUDGE
        assert "archive.org" not in nudge

    def test_first_missing_code_after_another_failure_is_not_called_a_repeat(self):
        # The streak counts every scratchpad failure: a NameError followed by
        # the first call without code reaches the nudge, and that nudge must
        # not claim several such calls or blame the model.
        from anton.core.utils.scratchpad import MISSING_CODE_MESSAGE

        s = ChatSession.__new__(ChatSession)
        s._resilience_nudge_at = 2
        s._max_consecutive_errors = 5
        streak: dict[str, int] = {}
        nudged: set[str] = set()
        s._apply_error_tracking("[error]\nNameError: x", "scratchpad", streak, nudged, ok=False)
        out = s._apply_error_tracking(
            MISSING_CODE_MESSAGE, "scratchpad", streak, nudged, ok=False, reason="scratchpad_missing_code",
        )
        assert "This scratchpad exec ran no code because `code` was missing" in out
        assert "switching to another model" not in out

    def test_scratchpad_generic_error_gets_generic_nudge(self):
        # A NameError-style failure is neither size nor timeout; it still gets
        # the generic "failed twice, change approach" nudge (only size/timeout
        # get specialised scratchpad advice).
        assert _select("scratchpad", "[error]\nNameError: name 'data' is not defined") == RESILIENCE_NUDGE

    def test_scratchpad_nudges_never_mention_scraping(self):
        for nudge in (SCRATCHPAD_SIZE_NUDGE, SCRATCHPAD_TIMEOUT_NUDGE, SCRATCHPAD_STUCK_NUDGE):
            assert "archive.org" not in nudge
            assert "data source" not in nudge


def test_a_read_only_artifact_refusal_gets_no_resilience_nudge():
    from anton.core.tools.tool_handlers import FOREIGN_ARTIFACT_REASON

    s = ChatSession.__new__(ChatSession)
    s._resilience_nudge_at = 2
    s._max_consecutive_errors = 5
    streak: dict[str, int] = {}
    nudged: set[str] = set()
    for _ in range(2):
        out = s._apply_error_tracking(
            "refused", "edit_artifact", streak, nudged, ok=False, reason=FOREIGN_ARTIFACT_REASON,
        )

    assert out == "refused"
    assert not nudged
