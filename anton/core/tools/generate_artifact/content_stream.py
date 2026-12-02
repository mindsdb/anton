"""The text of a `write_file` call's `content`, decoded while its arguments stream in.

The live tail in the progress footer shows the file being written. The file
travels as the `content` argument of `write_file`, so the tail has to read it
out of JSON argument deltas, which split anywhere, escape sequences included.
"""

from __future__ import annotations

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_WHITESPACE = " \t\r\n"
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_REPLACEMENT = chr(0xFFFD)


class ContentArgDecoder:
    """Incrementally decode one top-level string value out of a streamed JSON object.

    `feed` takes the argument deltas of one tool call in order and returns the
    characters of the `key` value decoded so far by that delta. Only a string
    value of the top-level key is emitted, and only its first occurrence.
    Input it cannot follow stops it for good: the tail is cosmetic, so a
    decoder that gives up must never take the response down with it.
    """

    def __init__(self, key: str = "content") -> None:
        self._key = key
        self._state = "start"
        self._name = ""
        self._seen_key = False
        self._depth = 0
        self._nested_string = False
        self._nested_escape = False
        self._hex = ""
        self._high: int | None = None

    def feed(self, delta: str) -> str:
        out: list[str] = []
        for ch in delta:
            if self._state in ("dead", "done"):
                break
            self._step(ch, out)
        return "".join(out)

    def _emit(self, text: str, out: list[str]) -> None:
        if self._high is not None:
            out.append(_REPLACEMENT)
            self._high = None
        out.append(text)

    def _code_point(self, code: int, out: list[str]) -> None:
        if 0xD800 <= code <= 0xDBFF:
            if self._high is not None:
                out.append(_REPLACEMENT)
            self._high = code
        elif 0xDC00 <= code <= 0xDFFF:
            if self._high is None:
                out.append(_REPLACEMENT)
            else:
                out.append(chr(0x10000 + ((self._high - 0xD800) << 10) + (code - 0xDC00)))
                self._high = None
        else:
            self._emit(chr(code), out)

    def _step(self, ch: str, out: list[str]) -> None:
        state = self._state
        if state == "start":
            if ch == "{":
                self._state = "key_or_end"
            elif ch not in _WHITESPACE:
                self._state = "dead"
        elif state in ("key_or_end", "key_start"):
            if ch == '"':
                self._name = ""
                self._state = "key"
            elif ch == "}" and state == "key_or_end":
                self._state = "done"
            elif ch not in _WHITESPACE:
                self._state = "dead"
        elif state == "key":
            if ch == "\\":
                self._name += ch
                self._state = "key_escape"
            elif ch == '"':
                self._state = "colon"
            else:
                self._name += ch
        elif state == "key_escape":
            self._name += ch
            self._state = "key"
        elif state == "colon":
            if ch == ":":
                self._state = "value"
            elif ch not in _WHITESPACE:
                self._state = "dead"
        elif state == "value":
            if ch in _WHITESPACE:
                return
            if ch == '"':
                if self._name == self._key and not self._seen_key:
                    self._seen_key = True
                    self._state = "content"
                else:
                    self._state = "skip_string"
            elif ch in "{[":
                if self._name == self._key:
                    self._seen_key = True
                self._depth = 1
                self._nested_string = False
                self._nested_escape = False
                self._state = "skip_nested"
            else:
                if self._name == self._key:
                    self._seen_key = True
                self._state = "scalar"
        elif state == "content":
            if ch == "\\":
                self._state = "content_escape"
            elif ch == '"':
                if self._high is not None:
                    out.append(_REPLACEMENT)
                    self._high = None
                self._state = "after_value"
            else:
                self._emit(ch, out)
        elif state == "content_escape":
            if ch == "u":
                self._hex = ""
                self._state = "content_hex"
            elif ch in _ESCAPES:
                self._emit(_ESCAPES[ch], out)
                self._state = "content"
            else:
                self._state = "dead"
        elif state == "content_hex":
            if ch not in _HEX_DIGITS:
                self._state = "dead"
                return
            self._hex += ch
            if len(self._hex) == 4:
                self._code_point(int(self._hex, 16), out)
                self._state = "content"
        elif state == "skip_string":
            if ch == "\\":
                self._state = "skip_string_escape"
            elif ch == '"':
                self._state = "after_value"
        elif state == "skip_string_escape":
            self._state = "skip_string"
        elif state == "skip_nested":
            if self._nested_string:
                if self._nested_escape:
                    self._nested_escape = False
                elif ch == "\\":
                    self._nested_escape = True
                elif ch == '"':
                    self._nested_string = False
            elif ch == '"':
                self._nested_string = True
            elif ch in "{[":
                self._depth += 1
            elif ch in "}]":
                self._depth -= 1
                if self._depth == 0:
                    self._state = "after_value"
        elif state == "scalar":
            if ch == ",":
                self._state = "key_start"
            elif ch == "}":
                self._state = "done"
        elif state == "after_value":
            if ch == ",":
                self._state = "key_start"
            elif ch == "}":
                self._state = "done"
            elif ch not in _WHITESPACE:
                self._state = "dead"
