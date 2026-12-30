"""The computer tool's line grammar, against the shared contract fixtures
(tests/fixtures/computer-contract/lines.txt and lines.expected.json)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anton.core.computer.commands import (
    MAX_TYPE_CHARS,
    Command,
    LineParser,
    Rejected,
    clean,
    parse_all,
    parse_combo,
    parse_line,
)
from anton.core.computer.models import Observation

FIXTURES = Path(__file__).parent / "fixtures" / "computer-contract"
OBS = Observation.model_validate_json((FIXTURES / "observe.json").read_text())
EXPECTED = json.loads((FIXTURES / "lines.expected.json").read_text(encoding="utf-8"))
LINES = (FIXTURES / "lines.txt").read_text(encoding="utf-8").splitlines()


def parse(line: str):
    return parse_line(line, width=OBS.frame.width, height=OBS.frame.height, elements=OBS.elements)


def test_fixture_pairs_line_up():
    assert [c["line"] for c in EXPECTED["cases"]] == LINES
    assert EXPECTED["frame"] == {"width": OBS.frame.width, "height": OBS.frame.height}


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda c: c["line"][:40])
def test_each_fixture_line_parses_as_pinned(case):
    parsed = parse(case["line"])
    got = {"prose": True} if parsed is None else parsed.as_json()
    assert got == case["expect"]


def test_the_fixture_covers_every_wire_op_and_rejects_and_prose():
    ops = {c["expect"].get("op") for c in EXPECTED["cases"]}
    assert {"move", "click", "drag", "scroll", "type", "press", "wait", "open", "el_press", "el_focus", "el_type", "say", "done"} <= ops
    assert any("reject" in c["expect"] for c in EXPECTED["cases"])
    assert any(c["expect"].get("prose") for c in EXPECTED["cases"])


def test_the_streaming_parser_gives_each_line_as_soon_as_it_ends():
    parser = LineParser(width=1280, height=832, elements=OBS.elements)
    assert parser.feed("click 10 ") == []
    first = parser.feed("20\npress #")
    assert [p.raw for p in first] == ["click 10 20"]
    assert parser.feed("1") == []
    assert [p.as_json() for p in parser.flush()] == [{"op": "el_press", "n": 1}]


def test_fences_and_language_tags_are_skipped():
    parsed, prose = parse_all("```text\nclick 1 2\n```\n```click 3 4```\nSure, here goes.\n", width=100, height=100)
    assert [p.as_json() for p in parsed] == [
        {"op": "click", "x": 1, "y": 2, "button": "left", "count": 1},
        {"op": "click", "x": 3, "y": 4, "button": "left", "count": 1},
    ]
    assert prose == ["Sure, here goes."]


def test_points_outside_the_frame_are_rejected_never_clamped():
    for line in ("click 1280 0", "click 0 832", "move -1 0", "drag 0 0 0 900"):
        p = parse(line)
        assert isinstance(p, Rejected) and p.code == "out_of_bounds", line
    assert parse("click 1279 831").as_json()["x"] == 1279


def test_element_lines_need_the_table_and_an_enabled_element():
    assert parse_line("press #1", width=10, height=10).code == "no_table"
    disabled = OBS.elements.model_copy(update={"items": [OBS.elements.items[0].model_copy(update={"enabled": False})]})
    assert parse_line("press #1", elements=disabled).code == "element_disabled"
    # Focusing a disabled element is harmless.
    assert parse_line("focus #1", elements=disabled).verb == "el_focus"
    el = parse("press #1")
    assert isinstance(el, Command) and el.element.name == "Send"


def test_limits():
    assert parse('type "' + "a" * MAX_TYPE_CHARS + '"').verb == "type"
    assert parse("wait 10000").args == {"ms": 10000}
    assert parse("wait 10001").code == "bad_wait"
    assert parse('open "' + "x" * 200 + '"').verb == "open"


def test_cleaning():
    assert clean("  * click(1, 2);") == "click 1, 2"
    assert clean("`click(1, 2)`") == "click 1, 2"
    assert parse("• press cmd + l").args == {"keys": ["cmd", "l"]}


def test_key_aliases_map_to_the_contract_names():
    assert parse_combo("command+option+control+shift+fn+a") == ["cmd", "alt", "ctrl", "shift", "fn", "a"]
    assert parse_combo("cmd++") == ["cmd", "+"]
    assert parse_combo("cmd+") is None
    assert parse_combo("esc") == ["escape"]


def test_wire_form_leaves_say_and_done_in_anton():
    assert parse('say "hi"').wire() is None
    assert parse("done").as_json() == {"op": "done", "text": ""}
    assert parse("click 1 2").wire() == {"op": "click", "x": 1, "y": 2, "button": "left", "count": 1}
