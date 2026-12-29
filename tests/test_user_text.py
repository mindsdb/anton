"""The host's side of print_to_user(): cleaning, the limit, the chat message and the model's note."""
from __future__ import annotations

import json

import pytest

from anton.core.backends.user_text import (
    UserText,
    UserTextReader,
    clean_text,
    merge_user_texts,
    shown_line,
    shown_note,
    user_text_message,
)
from anton.core.backends.wire import STDOUT_SCRUB_MARGIN, USER_TEXT_MARKER, USER_TEXT_MAX

_KEY = "sk-ant-" + "a1B2" * 12


def _line(text: str, *, token: str = "t", format: str = "text", total: int | None = None) -> str:
    payload = {"text": text, "format": format, "total": len(text) if total is None else total}
    return f"{USER_TEXT_MARKER} {token} {json.dumps(payload)}"


def _reader() -> UserTextReader:
    return UserTextReader("t")


@pytest.mark.parametrize(("raw", "cleaned"), [
    ("\x1b[1;31mERROR\x1b[0m disk full", "ERROR disk full"),
    ("\x9b31mred\x9b0m", "red"),
    ("a\x1b]52;c;ZXZpbA==\x07b", "ab"),
    ("a\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\", "alink"),
    ("a\x9d52;c;ZXZpbA==\x9cb", "ab"),
    ("10%\r20%\r\n30%", "10%\n20%\n30%"),
    ("a\x00b\x07c\x7fd\x85e\tf\n", "abcde\tf\n"),
    ("caf\udce9.txt", "caf\ufffd.txt"),
    ("├── 📁 каталог", "├── 📁 каталог"),
])
def test_clean_text(raw, cleaned):
    assert clean_text(raw) == cleaned


def test_unterminated_sequences_are_cleaned_in_linear_time():
    assert "\x1b" not in clean_text("\x1b]" * 30_000)
    assert "\x9d" not in clean_text("\x9d" * 60_000)


@pytest.mark.parametrize("raw", [
    f"\x1b[31m{_KEY}\x1b[0m", f"{_KEY[:12]}\x1b[31m{_KEY[12:]}", f"{_KEY[:12]}\x00{_KEY[12:]}",
])
def test_a_secret_hidden_by_control_characters_is_scrubbed(raw):
    shown = _reader().read(_line(raw))
    assert shown is not None and "REDACTED" in shown.text and _KEY[12:] not in shown.text


@pytest.mark.parametrize("line", [
    _line("hello", token="other"),
    f"{USER_TEXT_MARKER} t not json",
    f"{USER_TEXT_MARKER} t [1]",
    f'{USER_TEXT_MARKER} t {{"text": 5, "format": "text"}}',
    _line("hello", format="html"),
    _line("\x1b[0m \n"),
])
def test_unusable_lines_show_nothing(line):
    assert _reader().read(line) is None


def test_the_limit_covers_all_calls_of_a_cell():
    reader = _reader()
    first = reader.read(_line("a" * (USER_TEXT_MAX - 10)))
    second = reader.read(_line("b" * 100))
    third = reader.read(_line("c" * 100))
    assert not first.cut
    # One character goes to the line break that joins the two texts.
    assert (second.text, second.total) == ("b" * 9, 100)
    assert (third.text, third.total) == ("", 100)


def test_a_text_over_the_rest_of_the_limit_reports_its_cleaned_length():
    reader = _reader()
    reader.read(_line("a" * (USER_TEXT_MAX - 10)))
    shown = reader.read(_line("\x1b[31m" + "b" * 100 + "\x1b[0m"))
    assert (shown.text, shown.total) == ("b" * 9, 100)


def test_past_the_limit_a_text_is_not_scrubbed(monkeypatch):
    reader = _reader()
    reader.read(_line("a" * USER_TEXT_MAX))

    def fail(text):
        raise AssertionError("scrubbed")

    monkeypatch.setattr("anton.core.backends.user_text.scrub_output", fail)
    assert reader.read(_line("b" * 100)) == UserText("", "text", 100)


def _cut_colored_log() -> str:
    """What the pad sends of a long colored log it cut inside a key. Without
    its color codes the text is below the limit, so the limit doesn't drop the key."""
    half = _KEY[:20]
    return ("\x1b[31mERROR\x1b[0m x\n" * 4_000)[: USER_TEXT_MAX + STDOUT_SCRUB_MARGIN - len(half)] + half


def test_a_text_the_pad_cut_loses_the_end_that_can_hold_half_a_secret():
    shown = _reader().read(_line(_cut_colored_log(), total=200_000))
    assert shown.cut and shown.total == 200_000
    assert shown.text.startswith("ERROR x\n") and _KEY[:20] not in shown.text


def test_a_secret_longer_than_the_margin_widens_the_end_that_goes(monkeypatch):
    before = _reader().read(_line(_cut_colored_log(), total=200_000))
    monkeypatch.setattr("anton.core.backends.user_text.longest_exact_secret", lambda: STDOUT_SCRUB_MARGIN + 500)
    after = _reader().read(_line(_cut_colored_log(), total=200_000))
    assert len(before.text) - len(after.text) == 500


def test_the_total_is_never_below_what_is_shown():
    shown = _reader().read(_line("hello", total=-1))
    assert (shown.text, shown.total, shown.cut) == ("hello", 5, False)


def test_calls_in_a_row_of_one_format_make_one_text():
    texts = [UserText("a/", "text", 2), UserText("b/", "text", 2), UserText("| a |", "md", 5), UserText("**b**", "md", 5)]
    merged = merge_user_texts(texts)
    assert merged == [UserText("a/\nb/", "text", 5), UserText("| a |\n\n**b**", "md", 12)]
    assert not any(text.cut for text in merged)
    assert merge_user_texts([]) == []


def test_a_joined_text_stays_within_the_limit_and_says_it_was_cut():
    reader = _reader()
    texts = [reader.read(_line("x" * 99)) for _ in range(600)]
    [merged] = merge_user_texts(texts)
    assert len(merged.text) <= USER_TEXT_MAX and merged.cut


@pytest.fixture
def key_lines(monkeypatch) -> list[str]:
    """The lines of a private key a connection holds."""
    body = [f"{chr(97 + i)}Zx9{i:02d}" * 10 for i in range(12)]
    lines = ["-----BEGIN PRIVATE KEY-----", *body, "-----END PRIVATE KEY-----"]
    monkeypatch.setenv("DS_PRINT_TO_USER_TEST__PRIVATE_KEY", "\n".join(lines))
    monkeypatch.setattr("anton.utils.datasources._DS_SECRET_VARS", {"DS_PRINT_TO_USER_TEST__PRIVATE_KEY"})
    return lines


@pytest.mark.parametrize("format", ["text", "md"])
def test_a_secret_shown_line_by_line_is_scrubbed(key_lines, format):
    reader = _reader()
    texts = [reader.read(_line(line, format=format)) for line in ["before", *key_lines, "after"]]
    [merged] = merge_user_texts(texts)
    assert not any(line in merged.text for line in key_lines[1:-1])
    assert "before" in merged.text and "after" in merged.text and not merged.cut


def test_a_secret_the_limit_cut_between_its_lines_is_scrubbed(key_lines):
    reader = _reader()
    fill = "a" * (USER_TEXT_MAX - 400)
    [merged] = merge_user_texts([reader.read(_line(line)) for line in [fill, *key_lines, "after"]])
    assert merged.cut and not any(line in merged.text for line in key_lines[1:-1])


def test_the_start_of_a_secret_on_its_own_is_scrubbed(key_lines):
    start = "\n".join(key_lines)[:80]
    [merged] = merge_user_texts([_reader().read(_line(start))])
    assert key_lines[1][:20] not in merged.text and not merged.cut


def test_text_of_an_earlier_cells_thread_is_dropped_without_a_log_line(caplog):
    assert _reader().read(_line("late").replace(" t ", " older ", 1)) is None
    assert not caplog.records


def test_text_goes_in_a_block_it_cannot_close():
    message = user_text_message(UserText("a\n```\n[x](y)\n````\nb\n", "text", 20))
    assert message == "`````text\na\n```\n[x](y)\n````\nb\n`````"


def test_markdown_goes_as_is_and_a_cut_is_said_first():
    assert user_text_message(UserText("| a |", "md", 5)) == "| a |"
    assert user_text_message(UserText("| a |", "md", 1_200)) == "Showing the first 5 of 1,200 characters.\n\n| a |"


def test_shown_note():
    assert shown_note([], failed=False) == ""
    note = shown_note([UserText("a\nb", "text", 3)], failed=False)
    assert note == (
        "2 lines, 3 characters. The user sees this text above your reply, so don't repeat it. What they see:\na\nb"
    )
    long = shown_note([UserText("q" * 3_000, "text", 3_000)], failed=False)
    assert "\n[... 2,000 characters left out here." in long and long.count("q") == 1_000
    cut = shown_note([UserText("abc", "text", 9)], failed=True).splitlines()[0]
    assert "they see 3 of 9 characters" in cut
    assert "leave out this call unless the text changes" in cut
    assert shown_note([UserText("", "text", 9)], failed=False).startswith("Nothing was shown")


def test_shown_note_gives_the_start_and_end_of_a_long_text():
    rows = [f"row {i}" for i in range(500)]
    body = "\n".join(rows)
    note = shown_note([UserText(body, "text", len(body))], failed=False)
    first, *excerpt = note.splitlines()
    assert first.endswith("You get only the start and end of what they see:")
    gap = next(i for i, line in enumerate(excerpt) if line.startswith("[..."))
    head, tail = excerpt[:gap], excerpt[gap + 1:]
    # Whole rows: a cut one could pass for another row.
    assert head == rows[:len(head)] and tail == rows[-len(tail):]
    left_out = len(body) - len("\n".join(head)) - len("\n".join(tail))
    assert excerpt[gap] == (
        f"[... {left_out:,} characters left out here. The user sees them; don't describe them unless you have read them ...]"
    )


def test_shown_note_of_one_long_line_or_a_blank_edge_still_shows_both_ends():
    for body in ("a" * 1_500 + "z" * 1_500, "\n" + "a" * 1_500 + "z" * 1_500 + "\n"):
        note = shown_note([UserText(body, "text", len(body))], failed=False)
        assert "a" * 600 in note and note.endswith("z" * 200 + "\n" * body.endswith("\n"))
        assert len(note) < 1_400



def test_shown_line():
    assert shown_line("[output]\nx\n[shown to user]\n2 lines. More\nabc") == "[shown to user] 2 lines. More"
    assert shown_line("[output]\nx") == ""
    # Any tool's result can hold the label, before a line of any length.
    assert len(shown_line("[shown to user]\n" + "x" * 900_000)) < 700
