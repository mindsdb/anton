"""A cell's result tells the model, and the completion verifier, what the cell showed the user."""
from __future__ import annotations

import pytest

from anton.core.backends.base import Cell
from anton.core.backends.user_text import UserText, shown_note
from anton.core.session import _render_tool_result_content, _render_verify_transcript
from anton.core.utils.scratchpad import format_cell_result


def _cell(**fields) -> Cell:
    return Cell(**{"code": "x", "stdout": "", "stderr": "", "error": None, **fields})


def test_the_note_sits_between_the_output_and_the_error():
    result = format_cell_result(
        _cell(stdout="out", logs="log", stderr="err", error="Boom"), shown_to_user="1 lines"
    )
    labels = [line for line in result.splitlines() if line.startswith("[")]
    assert labels == ["[output]", "[logs]", "[stderr]", "[shown to user]", "[error]"]


def test_a_cell_that_only_showed_text_still_says_it_printed_nothing():
    result = format_cell_result(_cell(), shown_to_user="1 lines")
    assert result == "Code executed successfully (no output).\n[shown to user]\n1 lines"
    assert format_cell_result(_cell()) == "Code executed successfully (no output)."


def _verify(result: str) -> str:
    return _render_verify_transcript([
        {"role": "user", "content": "give me dir tree"},
        {"role": "assistant", "content": [{"type": "tool_use", "name": "scratchpad", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "content": result}]},
        {"role": "assistant", "content": "The tree is above."},
    ])


@pytest.mark.parametrize("error", [None, "Traceback\n" + "frame\n" * 200 + "OSError: libodbc.so.2 is missing"])
def test_the_verifier_reads_that_the_text_was_shown_and_why_a_cell_failed(error):
    note = shown_note([UserText("dir\n" * 2_000, "text", 8_000)], failed=bool(error))
    transcript = _verify(format_cell_result(_cell(stdout="line\n" * 500, error=error), shown_to_user=note))
    assert "TOOL RESULT: [shown to user] 2,000 lines" in transcript
    assert "The user sees this text above your reply" in transcript
    if error:
        assert "OSError: libodbc.so.2 is missing" in transcript


def test_a_short_result_reaches_the_verifier_unchanged_with_the_label_once():
    text = format_cell_result(_cell(stdout="ok"), shown_to_user="1 lines")
    assert _render_tool_result_content(text, 400) == text
    transcript = _verify(text)
    assert transcript.count("[shown to user]") == 1
    assert "TOOL RESULT: [output]\nok\n[shown to user]\n1 lines" in transcript


def test_a_result_with_a_screenshot_keeps_the_line_too():
    text = format_cell_result(_cell(stdout="line\n" * 500), shown_to_user="2 lines. The user sees this text.\nx")
    blocks = [{"type": "text", "text": text}, {"type": "image"}]
    assert _render_tool_result_content(blocks, 400).startswith("[shown to user] 2 lines. The user sees this text.")


def test_a_long_line_after_the_label_keeps_the_verifiers_limit():
    assert len(_verify("[shown to user]\n" + "x" * 900_000)) < 1_500
