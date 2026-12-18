import re
from pathlib import Path

import pytest

from anton.core.backends.base import Cell
from anton.core.backends.wire import (
    MAX_OUTPUT,
    TAIL_OUTPUT,
    TRUNCATION_END_PREFIX,
    TRUNCATION_PREFIX,
    WHOLE_OUTPUT_MAX,
    cut_output,
)
from anton.core.llm.prompt_builder import LEAN_PROMPT_HEADER
from anton.core.llm.prompts import CHAT_SYSTEM_PROMPT
from anton.core.memory import skills
from anton.core.tools.tool_defs import SCRATCHPAD_TOOL, lean_scratchpad_description
from anton.core.utils.scratchpad import format_cell_result
from tests.test_scratchpad import make_scratchpad

ROWS = "print(''.join(f\"('id{i:06d}', 'Article title number {i:03d}')\\n\" for i in range(1, %d)), end='')"


def _cell(stdout: str, *, code: str = "x") -> Cell:
    return Cell(code=code, stdout=stdout, stderr="", error=None)


@pytest.fixture
async def pad():
    pad = make_scratchpad(name="long-output")
    await pad.start()
    try:
        yield pad
    finally:
        await pad.close()


def test_the_notes_count_what_is_shown_and_point_at_the_gap():
    cut = cut_output("h" * 6_000, "t" * 4_000, omitted=4_867, rest=(5_984, 10_867))

    middle, end = cut.split("t" * 4_000)
    assert TRUNCATION_PREFIX in middle and TRUNCATION_END_PREFIX in end
    for note in (middle, end):
        assert "4,867 characters between them have been omitted" in note
        assert "print(last_output[5984:10867])" in note


@pytest.mark.parametrize("text", [
    CHAT_SYSTEM_PROMPT,
    LEAN_PROMPT_HEADER,
    SCRATCHPAD_TOOL.description,
    lean_scratchpad_description(),
    (Path(skills.__file__).parent / "builtin_skills" / "reading-files" / "SKILL.md").read_text(encoding="utf-8"),
], ids=["system-prompt", "lean-prompt", "tool", "lean-tool", "reading-files-skill"])
def test_what_the_model_is_told_matches_the_limit(text):
    assert f"{WHOLE_OUTPUT_MAX:,}" in text


@pytest.mark.parametrize("text", [
    CHAT_SYSTEM_PROMPT,
    SCRATCHPAD_TOOL.description,
    lean_scratchpad_description(),
], ids=["system-prompt", "tool", "lean-tool"])
def test_what_the_model_is_told_matches_the_split(text):
    assert f"{MAX_OUTPUT - TAIL_OUTPUT:,}" in text
    assert f"{TAIL_OUTPUT:,}" in text


def test_output_already_cut_reaches_the_model_as_it_is():
    """The pad's cut and its notes stand, however long the line at the start is."""
    line = "[" + ", ".join(f'{{"id": {i}}}' for i in range(2_000))
    stdout = cut_output(line[:MAX_OUTPUT], "", omitted=len(line) - MAX_OUTPUT, rest=(MAX_OUTPUT, len(line))) + "(cwd is the project folder)"

    assert format_cell_result(_cell(stdout)) == f"[output]\n{stdout}"


def test_a_long_json_line_below_the_limit_reaches_the_model_whole():
    line = "[" + ", ".join(f'{{"id": {i}, "name": "customer {i:03d}"}}' for i in range(300)) + "]\n"
    assert 6_000 < len(line) < WHOLE_OUTPUT_MAX

    assert format_cell_result(_cell(line)) == f"[output]\n{line}"


async def test_every_record_of_a_one_line_json_reaches_the_model(pad):
    """A record in the middle of the line may override one near its start."""
    cell = await pad.execute(
        "import json\n"
        "notes = [{'id': i, 'text': f'Policy note {i:02d}: ' + 'general guidance ' * 6} for i in range(1, 61)]\n"
        "notes[4]['text'] = 'Online orders can be returned within 30 days.'\n"
        "notes[30]['text'] = 'Replaces note 5: online orders can be returned within 14 days.'\n"
        "print(json.dumps(notes))"
    )
    assert 6_000 < len(cell.stdout) < WHOLE_OUTPUT_MAX

    result = format_cell_result(cell)
    assert "within 30 days" in result and "within 14 days" in result
    assert TRUNCATION_PREFIX not in result


async def test_a_one_line_json_over_the_limit_gets_the_general_cut(pad):
    cell = await pad.execute(
        "import json; print(json.dumps([{'id': i, 'name': f'customer {i:04d}'} for i in range(1_000)]))"
    )

    result = format_cell_result(cell)
    assert TRUNCATION_PREFIX in result
    assert "structured data omitted" not in result


async def test_output_up_to_the_flexible_limit_is_shown_whole(pad):
    whole = await pad.execute(f"print('x' * {WHOLE_OUTPUT_MAX - 1})")
    cut = await pad.execute(f"print('x' * {WHOLE_OUTPUT_MAX})")

    assert whole.stdout == "x" * (WHOLE_OUTPUT_MAX - 1) + "\n"
    assert TRUNCATION_PREFIX in cut.stdout


async def test_a_folder_note_does_not_push_whole_output_over_the_limit(pad, tmp_path):
    cell = await pad.execute(f"import os\nos.chdir({str(tmp_path)!r})\nprint('x' * {WHOLE_OUTPUT_MAX - 1})")

    assert "changed the working directory" in cell.stdout
    assert format_cell_result(cell) == f"[output]\n{cell.stdout}"


async def test_the_suggested_slice_shows_exactly_what_was_left_out(pad):
    cut = await pad.execute(ROWS % 351)
    suggested = re.search(r"print\(last_output\[\d+:\d+\]\)", cut.stdout)[0]
    middle = await pad.execute(suggested)

    shown = cut.stdout.split("\n...\n")
    tail = shown[2].split(f"\n\n{TRUNCATION_END_PREFIX}")[0]
    head = shown[0][: shown[0].rfind("\n") + 1]
    rows = "".join(f"('id{i:06d}', 'Article title number {i:03d}')\n" for i in range(1, 351))
    assert head + middle.stdout[:-1] + tail == rows


async def test_a_long_gap_is_read_in_whole_lines_that_are_not_cut_again(pad):
    cut = await pad.execute(ROWS % 3_001)
    start, end = map(int, re.search(r"last_output\[(\d+):(\d+)\]", cut.stdout).groups())
    middle = await pad.execute(f"print(last_output[{start}:{end}], end='')")

    assert end > MAX_OUTPUT
    assert TRUNCATION_PREFIX not in middle.stdout
    assert middle.stdout.startswith("('id") and middle.stdout.endswith("')\n")


async def test_text_outside_ascii_is_cut_as_any_other(pad):
    """Each character takes 6 or 12 bytes on the wire, so the result is one very long line."""
    cut = await pad.execute("print('\u044f\U0001f600' * 9_000)")
    after = await pad.execute("print('next')")

    assert cut.error is None
    assert cut.stdout.startswith("\u044f\U0001f600" * 2_500)
    assert TRUNCATION_PREFIX in cut.stdout
    assert after.stdout == "next\n"


async def test_reading_the_saved_output_keeps_it(pad):
    await pad.execute(ROWS % 351)
    found = await pad.execute("print([l for l in last_output.splitlines() if 'id000200' in l])")
    await pad.execute(f"print(last_output[2000:{2_000 + MAX_OUTPUT}])")
    last = await pad.execute("print(last_output.count('\\n'))")

    assert "Article title number 200" in found.stdout
    assert last.stdout == "350\n"


async def test_a_failed_cell_keeps_its_long_output_too(pad):
    failed = await pad.execute("print('line\\n' * 5000)\nraise ValueError('stop')")
    saved = await pad.execute("print(len(last_output))")

    assert "ValueError: stop" in failed.error
    assert saved.stdout == "25001\n"


async def test_the_agents_own_variable_of_that_name_is_left_alone(pad):
    await pad.execute("last_output = 'mine'")
    cut = await pad.execute("print('x\\n' * 9000)")
    own = await pad.execute("print(last_output)")

    assert "`last_output` holds a value your code set" in cut.stdout
    assert "print(last_output[" not in cut.stdout
    assert own.stdout == "mine\n"


async def test_very_long_lines_give_the_start_the_whole_limit(pad):
    """The end is dropped there, and an end of one line break must not count as kept."""
    cut = await pad.execute("print(('word ' * 700 + '\\n\\n') * 60)")

    assert f"Only the first {MAX_OUTPUT:,} characters are shown" in cut.stdout
    assert len(cut.stdout) > MAX_OUTPUT


async def test_the_saved_output_stays_out_of_the_session_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "true")
    first = make_scratchpad(name="kept", _venvs_base=tmp_path / "venvs", session_id="c")
    await first.start()
    await first.execute("kept = 1\ndef f(): return kept\nprint('snapshot leak\\n' * 9000)")
    still_there = await first.execute("print(len(last_output))")
    await first.close()
    snapshot = first._session_snapshot_path().read_bytes()

    second = make_scratchpad(name="kept", _venvs_base=tmp_path / "venvs", session_id="c")
    await second.start()
    names = await second.execute("print(kept, 'last_output' in globals())")
    again = await second.execute("print('x\\n' * 9000)")
    await second.close()

    assert still_there.stdout == "126001\n"
    assert b"snapshot leak\nsnapshot leak" not in snapshot
    assert names.stdout == "1 False\n"
    assert "available in the variable `last_output`" in again.stdout
