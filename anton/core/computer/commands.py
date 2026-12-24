# Adapted from Freefall (https://github.com/walidboulanouar/freefall), MIT License,
# Copyright (c) 2026 Freefall contributors.
"""The computer tool's line grammar (contract §4): one command per line.

    move X Y | click X Y [left|right|middle] [xN] | double X Y
    drag X1 Y1 X2 Y2 | scroll X Y DX DY
    type "text" | press KEY[+KEY] | wait MS | open "App" | open "https://…"
    say "…" | done "summary"
    press #N | click #N | focus #N | type #N "text"

Coordinates are pixels of the screenshot the model was shown, origin top
left, and a point outside it is rejected, never clamped. ``#N`` names an
element of the table shown with that screenshot; it must be in that table.
Lines parse to the bridge's commands (``Command.wire``); ``say`` and
``done`` stay in anton.

Key names are the OS's own (``platform``): a Mac's cmd, ctrl, alt, shift
and fn; Windows' ctrl, alt, shift and win, where Delete is the key that
deletes forward and Backspace the one that deletes back. Inside anton a key
has one name on every OS (a Mac's: ``delete`` is Backspace,
``forwarddelete`` Delete), so the gate reads one vocabulary; on the wire and
on screen each OS's own names are used (contract v1.6, ``os_keys``).

The parser is lenient with what models write: bullets, numbering,
backticks, code fences, smart quotes, commas between numbers and call
syntax (``click(10, 20)``) are cleaned off, and verb aliases (doubleclick,
hotkey, key, sleep, finish, write) map to the canonical verbs. A line that
is prose rather than a command (``Click the Send button.``) is kept as
prose, not reported as an error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Union
from urllib.parse import unquote, urlsplit

from anton.core.computer.models import TERMINAL_ROLE, Element, Elements
from anton.core.computer.per_os import DARWIN, WIN32, os_of, vocabulary

MAX_TYPE_CHARS = 2_000
MAX_WAIT_MS = 10_000
MAX_OPEN_CHARS = 200
MAX_SAY_CHARS = 500
#: The most commands one /act call, or one reply in the ``do`` loop, carries.
MAX_COMMANDS = 12
MAX_ELEMENT_ID = 100_000

VERBS = {"move", "click", "double", "drag", "scroll", "type", "press", "wait", "open", "say", "done", "focus"}
VERB_ALIASES = {
    "doubleclick": "double",
    "double_click": "double",
    "dblclick": "double",
    "rightclick": "click",
    "right_click": "click",
    "mouse_move": "move",
    "hover": "move",
    "key": "press",
    "hotkey": "press",
    "keypress": "press",
    "sleep": "wait",
    "finish": "done",
    "write": "type",
}
#: Verbs that only talk to the user or end the run; the bridge never sees them.
LOCAL_VERBS = {"say", "done"}
ELEMENT_VERBS = {"el_press", "el_focus", "el_type"}
TEXT_VERBS = {"type", "el_type"}
#: Verbs that change something on screen (the settle and repeat guard read these).
MUTATING = {"click", "drag", "scroll", "type", "press", "open"} | ELEMENT_VERBS
STRING_VERBS = {"type", "say", "done", "open"}

# ── keys ───────────────────────────────────────────────────────────────────

MODIFIERS = frozenset({"cmd", "ctrl", "alt", "shift", "fn"})
_NAMED_KEYS = frozenset({
    "return", "tab", "space", "delete", "escape", "forwarddelete", "home", "end", "pageup", "pagedown",
    "left", "right", "down", "up", "help", "capslock", "volumeup", "volumedown", "mute",
    *(f"f{i}" for i in range(1, 13)),
})
_CHAR_KEYS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789=+-][';\\,./`")
KEYS = MODIFIERS | _NAMED_KEYS | _CHAR_KEYS
KEY_ALIASES = {
    "command": "cmd", "meta": "cmd", "super": "cmd", "win": "cmd", "⌘": "cmd", "rightcmd": "cmd",
    "control": "ctrl", "ctl": "ctrl", "⌃": "ctrl", "rightctrl": "ctrl", "rightcontrol": "ctrl",
    "option": "alt", "opt": "alt", "⌥": "alt", "rightalt": "alt", "rightoption": "alt",
    "⇧": "shift", "rightshift": "shift",
    "enter": "return", "ret": "return", "↩": "return",
    "esc": "escape", "backspace": "delete", "bksp": "delete", "del": "forwarddelete",
    "pgup": "pageup", "pgdn": "pagedown", "page_up": "pageup", "page_down": "pagedown",
    "arrowleft": "left", "arrowright": "right", "arrowup": "up", "arrowdown": "down", "spacebar": "space",
    "minus": "-", "equal": "=", "equals": "=", "comma": ",", "period": ".", "slash": "/", "backslash": "\\",
    "semicolon": ";", "quote": "'", "backtick": "`", "grave": "`", "plus": "+",
}


#: Windows' keys (ENG-5822): ctrl, alt, shift and win are the modifiers, sent
#: as written ("win" is the Windows key). A Mac habit still reads right: cmd
#: is ctrl, which is what the Windows helper presses for it. Delete is the
#: key that deletes forward (``forwarddelete`` on the wire) and Backspace
#: the one that deletes back (``delete``). There is no fn key.
WIN32_MODIFIERS = frozenset({"ctrl", "alt", "shift", "win"})
WIN32_KEYS = WIN32_MODIFIERS | _NAMED_KEYS | _CHAR_KEYS
WIN32_KEY_ALIASES = {
    **KEY_ALIASES,
    "cmd": "ctrl", "command": "ctrl", "⌘": "ctrl", "rightcmd": "ctrl",
    "win": "win", "windows": "win", "meta": "win", "super": "win", "⊞": "win", "lwin": "win", "rwin": "win",
    "rightwin": "win",
    "delete": "forwarddelete", "del": "forwarddelete",
}
#: Windows' names for the keys anton names a Mac's way (contract v1.6): on
#: the wire and on screen Backspace is ``backspace`` and Delete is ``delete``.
WIN32_KEY_NAMES = {"delete": "backspace", "forwarddelete": "delete"}


def os_keys(keys, platform: str | None = None) -> list[str]:
    """``keys`` as ``platform`` names them on the wire and on screen."""
    if os_of(platform) != WIN32:
        return list(keys)
    return [WIN32_KEY_NAMES.get(k, k) for k in keys]


#: Each OS's modifiers, keys and key aliases.
MODIFIERS_BY_OS = {DARWIN: MODIFIERS, WIN32: WIN32_MODIFIERS}
KEYS_BY_OS = {DARWIN: KEYS, WIN32: WIN32_KEYS}
KEY_ALIASES_BY_OS = {DARWIN: KEY_ALIASES, WIN32: WIN32_KEY_ALIASES}


def normalize_key(name: str, platform: str | None = None) -> str | None:
    """The canonical key name on ``platform`` (a Mac's modifiers cmd ctrl alt
    shift fn; Windows' ctrl alt shift win), or None."""
    os_ = os_of(platform)
    keys = KEYS_BY_OS[os_]
    k = name.strip().lower()
    if not k:
        return None
    if len(k) == 1 and k in keys:
        return k
    k = KEY_ALIASES_BY_OS[os_].get(k, k)
    return k if k in keys else None


def parse_combo(combo: str, platform: str | None = None) -> list[str] | None:
    """``cmd+shift+t`` -> ["cmd", "shift", "t"]; None if any key is unknown on ``platform``."""
    text = combo.strip().replace(" ", "")
    if not text or text == "+":
        return None
    parts = text.split("+")
    # "cmd++" is cmd and "+".
    if len(parts) >= 3 and parts[-1] == "" and parts[-2] == "":
        parts = parts[:-2] + ["+"]
    keys: list[str] = []
    for part in parts:
        key = normalize_key(part, platform) if part else None
        if key is None:
            return None
        if key not in keys:
            keys.append(key)
    return keys


# ── parsed lines ───────────────────────────────────────────────────────────


@dataclass
class Command:
    """One parsed command. ``args`` are its fields on the wire (contract §1);
    ``element`` is the table element an ``el_*`` command names."""

    verb: str
    args: dict[str, Any]
    raw: str
    index: int = 0
    element: Element | None = None
    #: The OS the line was written for: its keys go to the bridge in that OS's names.
    platform: str | None = None

    def wire(self) -> dict | None:
        """The bridge command, or None for ``say`` and ``done``."""
        if self.verb in LOCAL_VERBS:
            return None
        if self.verb == "press":
            return {"op": self.verb, **self.args, "keys": os_keys(self.args["keys"], self.platform)}
        return {"op": self.verb, **self.args}

    def as_json(self) -> dict:
        """The structured form ``lines.expected.json`` pins."""
        return {"op": self.verb, **self.args}


@dataclass
class Rejected:
    """A line that is a command but can't run: ``code`` is stable, ``reason`` is for the model."""

    raw: str
    code: str
    reason: str
    index: int = 0

    def as_json(self) -> dict:
        return {"reject": self.code}


Parsed = Union[Command, Rejected]

_PREFIX = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?")
_NUM = r"-?\d+(?:\.\d+)?"
_SMART = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})
_ELEMENT = re.compile(r"#(\d{1,6})\b(.*)$", re.S)


def quote(text: str) -> str:
    """Double-quoted, with the escapes ``_unquote`` reads."""
    s = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return f'"{s}"'


def _unquote(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1]
        out, i = [], 0
        while i < len(s):
            ch = s[i]
            if ch == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                out.append({"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}.get(nxt, "\\" + nxt))
                i += 2
                continue
            out.append(ch)
            i += 1
        return "".join(out)
    return s


def _quoted(text: str) -> bool:
    return len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]


def _unterminated_quote(text: str) -> bool:
    s = text.strip()
    if not s or s[0] not in "\"'":
        return False
    i = 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == s[0]:
            return False
        i += 1
    return True


def clean(line: str) -> str:
    """The line without the markup models put around commands."""
    s = line.translate(_SMART).strip()
    s = _PREFIX.sub("", s, count=1)
    s = s.rstrip("`").strip()
    s = re.sub(r"^([A-Za-z_]+)\((.*)\)\s*;?$", r"\1 \2", s)
    return s


def _nums(tokens: list[str], n: int) -> list[int] | None:
    if len(tokens) < n:
        return None
    out = []
    for t in tokens[:n]:
        if not re.fullmatch(_NUM, t):
            return None
        value = float(t)
        if not -(2**31) <= value <= 2**31 - 1:
            return None
        out.append(round(value))
    return out


def open_target_error(target: str, platform: str | None = None) -> str | None:
    """Why ``open`` refuses the target, or None. A name (app, bundle id,
    folder; on Windows a Start menu app or a folder) is the bridge's to
    resolve; a URL must be http(s) (on Windows https, which is all its
    helper opens) or a mailto draft with only a subject and a body."""
    name = target.strip()
    if not name or len(name) > MAX_OPEN_CHARS or not name.isprintable():
        return f"open needs an app, folder or link (1-{MAX_OPEN_CHARS} printable characters)"
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", name):
        if "/" in name or "\\" in name:
            return "open takes an app or folder name, not a path"
        return None
    if name.partition(":")[0].lower() not in {"http", "https", "mailto"}:
        return "open takes only https://, http:// or mailto: links"
    if os_of(platform) == WIN32 and name.partition(":")[0].lower() == "http":
        return "open takes only https:// or mailto: links on Windows"
    if re.search(r'[\s\\"<>]|%(?![0-9a-fA-F]{2})', name) or not unquote(name).isprintable():
        return "open: check the address and encode spaces as %20"
    try:
        url = urlsplit(name)
        if url.scheme.lower() == "mailto":
            if name[7:].startswith("//") or "#" in name or not re.fullmatch(r"[^@/:,;?&%]+@[\w.-]+", url.path):
                return "open: a mailto link takes one address, a subject and a body"
            if url.query and any(
                "=" not in f or f.partition("=")[0].lower() not in {"subject", "body"} for f in url.query.split("&")
            ):
                return "open: a mailto link takes one address, a subject and a body"
        elif not url.hostname or "@" in url.netloc or "%" in url.netloc or url.port == 0 or url.netloc.endswith(":"):
            return "open: check the address"
    except ValueError:
        return "open: check the address"
    return None


def _element_line(verb: str, verb_raw: str, verb_word: str, rest: str, raw: str, index: int, elements: Elements | None) -> Parsed | None:
    def bad(code: str, reason: str) -> Rejected:
        return Rejected(raw=raw, code=code, reason=reason, index=index)

    m = _ELEMENT.match(rest)
    if not m:
        return None if verb_word[0].isupper() else bad("bad_args", f"{verb} needs #N, an element number from the table")
    n, tail = int(m.group(1)), m.group(2).strip()
    if not 1 <= n <= MAX_ELEMENT_ID:
        return bad("no_element", f"no element #{n} in the table")
    text = None
    if verb in {"press", "click"}:
        if verb_raw in {"rightclick", "right_click"} or tail:
            return bad("bad_args", f"{verb} #N takes no options; use coordinates for right or multiple clicks")
        kind = "el_press"
    elif verb == "focus":
        if tail:
            return bad("bad_args", "focus #N takes no options")
        kind = "el_focus"
    elif verb == "type":
        if tail.startswith(":"):
            tail = tail[1:].strip()
        if _unterminated_quote(tail):
            return bad("unterminated_quote", "unterminated quoted string")
        if not _quoted(tail):
            return bad("bad_args", 'type #N needs quoted text: type #N "text"')
        text = _unquote(tail)
        if not text:
            return bad("empty_text", "type needs text")
        if len(text) > MAX_TYPE_CHARS:
            return bad("too_long", f"type text is longer than {MAX_TYPE_CHARS} characters")
        kind = "el_type"
    else:
        return bad("bad_args", f"{verb} doesn't take an element")
    if elements is None:
        return bad("no_table", "there is no element table for this screenshot; use coordinates")
    el = elements.get(n)
    if el is None:
        return bad("no_element", f"no element #{n} in the table")
    if (el.role or "").lower() == TERMINAL_ROLE:
        # Contract v1.7: the output area is read only; typing goes to the
        # terminal's own focus, through the gate's terminal rules.
        return bad(
            "read_only",
            f"#{n} is the terminal's output and is read only; to type a command, use type \"…\" in the "
            "focused terminal (click its window first if it isn't)",
        )
    if kind != "el_focus" and not el.enabled:
        return bad("element_disabled", f"element #{n} is disabled")
    args: dict[str, Any] = {"n": n}
    if text is not None:
        args["text"] = text
    return Command(kind, args, raw, index, element=el)


def parse_line(
    line: str, *, width: int | None = None, height: int | None = None, index: int = 0, elements: Elements | None = None,
    platform: str | None = None,
) -> Parsed | None:
    """One line as a Command or a Rejected; None for a blank line or prose.

    ``width``/``height`` are the screenshot's size in pixels, ``elements`` the
    element table shown with it. Without a table, ``#N`` lines are rejected
    so the model falls back to coordinates. ``platform`` names the OS whose
    keys ``press`` takes."""
    s = clean(line)
    if not s or s.startswith("#") or s.startswith("//"):
        return None
    m = re.match(r"([A-Za-z_]+)\b(.*)$", s, re.S)
    if not m:
        return None
    verb_word = m.group(1)
    verb_raw = verb_word.lower()
    verb = VERB_ALIASES.get(verb_raw, verb_raw)
    rest = m.group(2).strip()
    if verb not in VERBS:
        return None
    raw = s

    def bad(code: str, reason: str) -> Rejected:
        return Rejected(raw=raw, code=code, reason=reason, index=index)

    def in_bounds(x: int, y: int) -> bool:
        if width is None or height is None:
            return x >= 0 and y >= 0
        return 0 <= x < width and 0 <= y < height

    def outside(x: int, y: int) -> Rejected:
        size = f" {width}x{height}" if width is not None and height is not None else ""
        return bad("out_of_bounds", f"point {x},{y} is outside the{size} screenshot")

    if verb == "focus" or (verb in {"press", "click", "type"} and rest.startswith("#")):
        return _element_line(verb, verb_raw, verb_word, rest, raw, index, elements)

    if verb in STRING_VERBS:
        if not _quoted(rest) and verb_word[0].isupper():
            # "Type the query into the box" is prose, not a command.
            return None
        if rest.startswith(":"):
            rest = rest[1:].strip()
        if _unterminated_quote(rest):
            return bad("unterminated_quote", "unterminated quoted string")
        text = _unquote(rest)
        if verb == "type":
            if not text:
                return bad("empty_text", "type needs text")
            if len(text) > MAX_TYPE_CHARS:
                return bad("too_long", f"type text is longer than {MAX_TYPE_CHARS} characters")
            return Command("type", {"text": text}, raw, index)
        if verb == "open":
            error = open_target_error(text, platform)
            if error:
                return bad("bad_target", error)
            return Command("open", {"target": text.strip()}, raw, index)
        if len(text) > MAX_SAY_CHARS:
            return bad("too_long", f"{verb} text is longer than {MAX_SAY_CHARS} characters")
        return Command(verb, {"text": text}, raw, index)

    tokens = [t for t in re.split(r"[\s,]+", rest) if t]
    numeric_start = bool(tokens) and re.fullmatch(_NUM, tokens[0]) is not None

    if verb in {"move", "double"}:
        xy = _nums(tokens, 2)
        if xy is None:
            return bad("bad_args", f"{verb} needs X Y") if numeric_start else None
        if len(tokens) > 2:
            return bad("bad_args", f"{verb} takes only X Y")
        if not in_bounds(*xy):
            return outside(*xy)
        if verb == "double":
            return Command("click", {"x": xy[0], "y": xy[1], "button": "left", "count": 2}, raw, index)
        return Command("move", {"x": xy[0], "y": xy[1]}, raw, index)

    if verb == "click":
        xy = _nums(tokens, 2)
        if xy is None:
            return bad("bad_args", "click needs X Y") if numeric_start else None
        if not in_bounds(*xy):
            return outside(*xy)
        button = "right" if verb_raw in {"rightclick", "right_click"} else "left"
        count = 1
        for t in tokens[2:]:
            tl = t.lower()
            if tl in {"left", "right", "middle"}:
                button = tl
            elif re.fullmatch(r"x[1-3]", tl):
                count = int(tl[1:])
            else:
                return bad("unknown_option", f"unknown click option {t!r}")
        return Command("click", {"x": xy[0], "y": xy[1], "button": button, "count": count}, raw, index)

    if verb == "drag":
        v = _nums(tokens, 4)
        if v is None or len(tokens) != 4:
            return bad("bad_args", "drag needs X1 Y1 X2 Y2") if numeric_start or not tokens else None
        for x, y in ((v[0], v[1]), (v[2], v[3])):
            if not in_bounds(x, y):
                return outside(x, y)
        return Command("drag", {"x1": v[0], "y1": v[1], "x2": v[2], "y2": v[3]}, raw, index)

    if verb == "scroll":
        v = _nums(tokens, 4)
        if v is None or len(tokens) != 4:
            return bad("bad_args", "scroll needs X Y DX DY") if numeric_start or not tokens else None
        if not in_bounds(v[0], v[1]):
            return outside(v[0], v[1])
        return Command("scroll", {"x": v[0], "y": v[1], "dx": v[2], "dy": v[3]}, raw, index)

    if verb == "press":
        if not tokens:
            return bad("bad_args", "press needs KEY[+KEY]")
        if len(tokens) > 1 and "+" not in rest:
            example = f"press {vocabulary(platform).mod}+l"
            return None if verb_word[0].isupper() else bad("unknown_key", f"press takes one key or combo, e.g. {example}; got {rest!r}")
        keys = parse_combo(rest, platform)
        if keys is None:
            return bad("unknown_key", f"unknown key in {rest!r}")
        return Command("press", {"keys": keys}, raw, index, platform=platform)

    if verb == "wait":
        v = _nums(tokens, 1)
        if v is None or len(tokens) != 1:
            return bad("bad_args", "wait needs MS") if numeric_start or not tokens else None
        if not 0 <= v[0] <= MAX_WAIT_MS:
            return bad("bad_wait", f"wait must be 0-{MAX_WAIT_MS} ms")
        return Command("wait", {"ms": v[0]}, raw, index)

    return None


@dataclass
class LineParser:
    """Feed streamed text; get complete, validated lines back as soon as each
    line ends. ``width``/``height`` are the screenshot's size, ``elements``
    the table shown with it, ``platform`` the OS whose keys ``press`` takes."""

    width: int | None = None
    height: int | None = None
    elements: Elements | None = None
    platform: str | None = None
    buffer: str = ""
    count: int = 0
    in_fence: bool = False
    prose: list[str] = field(default_factory=list)

    def feed(self, chunk: str) -> list[Parsed]:
        self.buffer += chunk
        out: list[Parsed] = []
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            out.extend(self._line(line))
        return out

    def flush(self) -> list[Parsed]:
        line, self.buffer = self.buffer, ""
        return self._line(line) if line.strip() else []

    def _line(self, line: str) -> list[Parsed]:
        stripped = line.strip()
        if stripped.startswith("```"):
            self.in_fence = not self.in_fence
            rest = stripped.strip("`").strip()
            # ```text is a language tag; ```click 1 2``` is a command.
            if not rest or (re.fullmatch(r"[A-Za-z0-9_-]+", rest) and rest.lower() not in VERBS):
                return []
            line = rest
        parsed = parse_line(
            line, width=self.width, height=self.height, index=self.count, elements=self.elements, platform=self.platform,
        )
        if parsed is None:
            if stripped:
                self.prose.append(stripped)
            return []
        self.count += 1
        return [parsed]


def parse_all(
    text: str, *, width: int | None = None, height: int | None = None, elements: Elements | None = None,
    platform: str | None = None,
) -> tuple[list[Parsed], list[str]]:
    """Every line of ``text``, and the prose lines left out."""
    parser = LineParser(width=width, height=height, elements=elements, platform=platform)
    parsed = parser.feed(text) + parser.flush()
    return parsed, parser.prose


def describe(cmd: Command) -> str:
    """The line plus what an element number stands for, for the pill and
    the model: ``press #12 (button "Send")``. Untrusted app text, capped."""
    el = cmd.element
    if el is None:
        return cmd.raw
    name = (el.name or "").strip()
    what = f'{el.role} {quote(name[:60])}' if name else el.role
    return f"{cmd.raw} ({what})"
