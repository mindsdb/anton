"""The live tail decodes `write_file`'s `content` from streamed JSON argument deltas."""
from __future__ import annotations

import json

import pytest

from anton.core.tools.generate_artifact.content_stream import ContentArgDecoder


def _decode(pieces) -> str:
    decoder = ContentArgDecoder()
    return "".join(decoder.feed(p) for p in pieces)


def _every_split(raw: str):
    """Each two-piece split of `raw`, plus one piece per character."""
    for i in range(len(raw) + 1):
        yield [raw[:i], raw[i:]]
    yield list(raw)


@pytest.mark.parametrize("args, expected", [
    ({"path": "index.html", "content": "<html>\n  <p>\"hi\" \\ / \t</p>\n</html>"},
     "<html>\n  <p>\"hi\" \\ / \t</p>\n</html>"),
    ({"content": "first", "path": "index.html", "mode": "a"}, "first"),
    ({"path": "index.html", "mode": "w", "content": "last"}, "last"),
    ({"content": "Привет, мир 😀 é"}, "Привет, мир 😀 é"),
    ({"content": ""}, ""),
])
@pytest.mark.parametrize("ascii_only", [True, False])
def test_content_survives_any_split(args, expected, ascii_only):
    raw = json.dumps(args, ensure_ascii=ascii_only)
    for pieces in _every_split(raw):
        assert _decode(pieces) == expected, pieces


def test_a_nested_content_key_is_not_the_top_level_one():
    raw = '{"meta": {"content": "no", "list": ["}", {"content": "no"}]}, "content": "yes"}'
    for pieces in _every_split(raw):
        assert _decode(pieces) == "yes"


def test_strings_with_brackets_and_quotes_in_other_values_are_skipped():
    raw = json.dumps({"path": "a\"}{[", "note": "x\\\"]", "content": "ok"})
    assert _decode([raw]) == "ok"


@pytest.mark.parametrize("raw", ['{"content": 5}', '{"content": null}', '{"content": {"a": "b"}}',
                                 '{"content": ["a"]}', '{"content": true}'])
def test_a_non_string_content_yields_nothing(raw):
    assert _decode([raw]) == ""


def test_only_the_first_content_is_used():
    assert _decode(['{"content": "a", "content": "b"}']) == "a"
    assert _decode(['{"content": {"a": "b"}, "content": "x"}']) == ""
    assert _decode(['{"content": 5, "content": "x"}']) == ""


@pytest.mark.parametrize("escape", ["\\u1_f3", "\\u+1f3", "\\u 1f3", "\\uzzzz"])
def test_a_bad_unicode_escape_stops_the_decoder(escape):
    assert _decode(['{"content": "a' + escape + 'b"}']) == "a"


@pytest.mark.parametrize("raw", ["not json", '["content", "x"]', '{"content" "x"}', '{"path": "a",, "content": "x"}'])
def test_malformed_input_yields_nothing_and_never_raises(raw):
    assert _decode(list(raw)) == ""


def test_a_lone_surrogate_becomes_a_replacement_character():
    replacement = chr(0xFFFD)
    assert _decode(['{"content": "a\\ud83d b"}']) == "a" + replacement + " b"
    assert _decode(['{"content": "a\\ude00"}']) == "a" + replacement


def test_text_streams_as_it_arrives():
    decoder = ContentArgDecoder()
    assert decoder.feed('{"path": "i.html", "content": "<ht') == "<ht"
    assert decoder.feed('ml>\\n<bo') == "ml>\n<bo"
    assert decoder.feed('dy>"}') == "dy>"
