"""Which commands send something outside this computer, read from their words.

`command_sends` answers for one command: `curl -d ...`, `gh pr comment`,
`psql -c "UPDATE ..."`, `npm publish`. For a program the tables here know, it
asks unless the command is a known read or stays on this computer. A program
no table knows sends only where its own words say so, as `tool issue create`
does: the scratchpad withholds the saved connections' credentials from it
instead (`send_guard`).

`shell_commands` takes a shell's line apart, and `started_by` finds the
program a command really starts under `sudo`, `npx` or `doppler run --`.
Reading a command's own scripts, files and tasks is `outside_sends`' work,
which calls these for each command it finds. `launch_sends` puts them
together for the pad, which asks as a program is about to start.

This module needs nothing but Python's own library and runs on Python 3.9,
since the pad's guard loads it in whatever Python a step starts.

A `git push` is the person's own setup to allow or refuse, so git sends only
where it mails a patch.
"""

from __future__ import annotations

import configparser
import itertools
import json
import os
import posixpath
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple
from urllib.parse import unquote_plus

from anton.core.utils.known_reads import (
    HOLE, SAFE_METHODS, BodyFields, aws_operation_reads, graphql_only_reads, is_this_computer,
    request_only_reads, sql_only_reads,
)


@dataclass(frozen=True)
class CommandPart:
    """One argument of a command that sends. With `shown` false, its value
    comes from somewhere the words don't show, such as a file."""

    name: str
    text: str
    shown: bool = True


@dataclass(frozen=True)
class CommandSend:
    """What one command sends: a word on what it does, and its parts. For one
    that only opens a way to another computer, `ports` holds the ports of
    this computer that lead there, `*` for any."""

    why: str
    parts: tuple[CommandPart, ...] = field(default=())
    ports: tuple[str, ...] = ()


#: Whether SQL text only reads, as the caller reads SQL.
SqlReads = Callable[[str], bool]
#: The text of a file a command names; None when it isn't found or is too big.
ReadFile = Callable[[str], "str | None"]

_HELP = frozenset({"--help", "-h", "-help", "help", "--version", "version"})
#: The flags whose value is a text a person writes.
_TEXT_FLAGS = frozenset({
    "-b", "--body", "-t", "--title", "-m", "--message", "-n", "--notes", "-s", "--subject", "-c", "--comment", "-f", "--field", "--raw-field",
})
_DRY_RUN = re.compile(r"--dry[-_]?run(=(client|server|true))?$")

# ── A shell's line ────────────────────────────────────────────────────────

#: What stands for a `$` or a backtick the shell leaves as it is, as in `'costs $5'`.
_KEPT_DOLLAR, _KEPT_TICK = "\x04", "\x05"
#: What stands in a script for a command substituted into another (`take_apart`).
SET_APART = re.compile(r"\$\{SUBSTITUTED_(\d+)\}")
#: What stands in it for a here-document.
HELD_APART = re.compile("\x06(\\d+)\x06")
ASSIGNMENT = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
VARIABLE = re.compile(r"\$(?:(\w+)|\{(\w+)(?::?-[^${}]*)?\})")
#: Every element of an array, or every word a script is given: `${args[@]}`, `${args[@]+"${args[@]}"}`, `$@`.
_ALL_OF = re.compile(r"\$\{(\w+)\[[@*]\][^}]*\}+\"?\}?|\$([@*])|\$\{([@*])(?::[ ]*(\d+))?\}")

_TOKEN = re.compile(
    r"(?P<space>(?:[ \t\r]|\\\r?\n)+)|(?P<line>\n)|\x06(?P<held>\d+)\x06"
    r"|(?P<made>[<>]\()|(?P<redirect>(?:\d+|&)?(?:<<<|<>|>>|>\||[<>])(?:&(?:\d+|-)?)?)"
    r"|(?P<end>;;&?|;&|&&|\|\||\|&|[;&|()])"
    r"|(?P<single>'[^']*(?:'|$))|(?P<ansi>\$'(?:\\.|[^'\\])*(?:'|$))|(?P<double>\$?\"(?:\\.|[^\"\\])*(?:\"|$))"
    r"|(?P<escaped>\\.?)|(?P<plain>(?:\$\{(?:[^{}\n]|\$?\{[^{}\n]*\})*\}|[^\s;&|()<>'\"\\$\x06]|\$(?!['\"]))+|.)", re.S)
_ANSI = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "e": "\x1b", "E": "\x1b", "0": "\0"}
_ANSI_ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}|U[0-9a-fA-F]{1,8}|.)", re.S)
#: What a stretch of a script outside its words may start: a quote, a comment, a here-document, a command in a command.
_STOPS = re.compile(r"[\\'\"$`#<\n]")
_HERE_OPENS = re.compile(r"<<(?P<tabs>-?)[ \t]*(?:'(?P<single>[^'\n]*)'|\"(?P<double>[^\"\n]*)\"|(?P<escaped>\\?)(?P<plain>[\w.!@%+-]+))")
_TEST_ENDS = re.compile(r"\s\]\](?=[\s;&|)]|$)")


class Splits(str):
    """A word the shell splits at its spaces once it has filled it in: `$OPTS`, which no quotes hold."""


@dataclass
class ShellCommand:
    """One command of a shell script, without its redirections."""

    words: list[str] = field(default_factory=list)
    #: The command whose output it reads through a pipe, or as a file it makes: `x | sh`, `source <(x)`.
    fed_by: ShellCommand | None = None
    #: The text of its input, as `<<<` or a here-document writes it, and the file `<` names.
    stdin: str | None = None
    file: str = ""
    #: The files it writes, `> out.json`, and whether it adds to what they hold.
    into: list[str] = field(default_factory=list)
    adds: bool = False
    #: The arrays it sets, `args=(-X POST)`.
    arrays: dict[str, list[str]] = field(default_factory=dict)
    #: The subshells it runs in, the outer ones first: `(...)`, one side of a pipe, and what `&` leaves running. What it changes ends with them.
    within: tuple[int, ...] = ()
    #: Of one that opens a loop or another block, how many of the commands after it are in that, its last word's among them.
    holds: int = 0


class Apart(NamedTuple):
    """A shell script taken apart: its text without comments, with a mark in
    place of each command substituted into another and of each here-document;
    those commands; and those documents' text. Several scripts may share the
    two lists, which each adds to."""

    text: str
    inner: list[str]
    held: list[str]


def _ansi(text: str) -> str:
    """What `$'...'` holds, with its escapes read."""
    def read(found: re.Match[str]) -> str:
        code = found.group(1)
        if code[0] in "xuU" and len(code) > 1:
            return chr(int(code[1:], 16)) if int(code[1:], 16) < 0x110000 else ""
        return _ANSI.get(code, code)

    return _ANSI_ESCAPE.sub(read, text)


def kept(text: str) -> str:
    """Text the shell leaves as it is, with its `$` and backticks marked so."""
    return text.replace("$", _KEPT_DOLLAR).replace("`", _KEPT_TICK)


def as_written(word: str) -> str:
    """A word with the `$` and the backticks the shell leaves alone back in place."""
    return word.replace(_KEPT_DOLLAR, "$").replace(_KEPT_TICK, "`")


def _piece(found: re.Match[str]) -> str:
    """What one stretch of a word is once the shell has read its quotes."""
    text, kind = found.group(), found.lastgroup
    if kind == "single":
        return kept(text[1:-1] if text.endswith("'") and len(text) > 1 else text[1:])
    if kind == "ansi":
        return kept(_ansi(text[2:-1] if text.endswith("'") and len(text) > 2 else text[2:]))
    if kind == "double":
        text = text[text.index('"') + 1:]
        return _unescaped(text[:-1] if text.endswith('"') else text, r"\\([\\\"$`\n])")
    return kept(text[1:]) if kind == "escaped" else text


def _unescaped(text: str, escapes: str) -> str:
    return re.sub(escapes, lambda m: "" if m.group(1) == "\n" else kept(m.group(1)), text) if "\\" in text else text


#: The words that open a block of a script, and those that close one.
_OPENS_A_BLOCK, _CLOSES_A_BLOCK = frozenset({"if", "for", "while", "until", "case", "select"}), frozenset({"fi", "done", "esac"})
#: How many blocks and subshells, each in the one before, are told apart.
_DEEPEST_BLOCK = 20


@dataclass
class _Block:
    """An `if`, a loop, a `case` or a group that a script is in as it is read:
    the word that opens it, where its commands start, and where the list of
    commands it is a part of does."""

    opens: str
    first: int
    listed: int
    #: Of a `case`, where the pattern of the branch being read starts.
    pattern: int = 0
    #: Of a group, the subshells around it, the command around a `<(...)`, and the function whose body it is, with where that starts.
    shells: int = 0
    around: ShellCommand | None = None
    function: str = ""
    body: int = 0


def shell_commands(script: Apart, *, functions: dict[str, str] | None = None) -> list[ShellCommand]:
    """A shell script's commands, in order: split where `;`, `&&`, `|`, a
    parenthesis or a line break ends one. A quoted `#` or `>` belongs to its
    word. A text whose quotes don't pair is read to its end. With `functions`,
    the body of each function the script defines goes there, by its name, and
    its commands aren't listed, since only a call of it runs them."""
    text = script.text
    out: list[ShellCommand] = []
    now, word, quoted = ShellCommand(), None, False  # type: ShellCommand, str | None, bool
    # What the next word is for: a redirection's file, or an array's element.
    waits, array = "", None  # type: str, list[str] | None
    # The blocks being read, and which of them are groups.
    blocks: list[_Block] = []
    groups: list[int] = []
    # The subshells around the next command, and for each side of a pipe among them how many blocks were open where it starts.
    shells: list[tuple[int, int | None]] = []
    # Where the command that just ended and the list it is a part of start, and the function that the next group is the body of.
    element, listed, naming, defining = 0, 0, "", False
    # Whether the command before a `|` or a `&&` still waits for the one after it.
    waiting = False
    at, tests, made = 0, True, 0

    def word_ends() -> None:
        nonlocal word, quoted, waits
        if word is None:
            return
        done, plain = word, not quoted
        word, quoted = None, False
        if waits == "<<<":
            now.stdin = done
        elif waits.endswith("<"):
            now.file = done
        elif waits:
            now.into.append(done)
            now.adds = waits == ">>"
        elif array is not None:
            array.append(done)
        else:
            now.words.append(Splits(done) if plain and "$" in done and _ALL_VARIABLES.fullmatch(done) else done)
        waits = ""

    def command_ends() -> ShellCommand:
        nonlocal now, element, listed, naming, waiting
        word_ends()
        if now.words[:1] == ["function"]:
            naming, now.words = "".join(now.words[1:2]), now.words[2:]  # `function name { ... }`, whose name starts nothing.
        ended, now = now, ShellCommand()
        if not (ended.words or ended.arrays or ended.stdin is not None or ended.into):
            return ended
        naming, waiting = "", False
        element = element if ended.words[:1] == ["}"] else len(out)
        ended.within = tuple(number for number, _ in shells)
        out.append(ended)
        for one in itertools.takewhile(lambda w: w in _KEYWORDS or w in _OPENS_A_BLOCK, ended.words):
            if one in _OPENS_A_BLOCK:
                blocks.append(_Block(one, element, listed, pattern=len(out)))
        if ended.words[:1] and ended.words[0] in _CLOSES_A_BLOCK and blocks and blocks[-1].opens in _OPENS_A_BLOCK:
            element, listed = blocks[-1].first, blocks[-1].listed
            out[element].holds = len(out) - 1 - element
            blocks.pop()
        return ended

    def in_a_subshell(first: int) -> None:
        """Puts the commands from a place on in a subshell of their own."""
        nonlocal made
        made += 1
        if max(len(shells), len(blocks)) < _DEEPEST_BLOCK:
            for one in out[first:]:
                one.within = (*one.within[:len(shells)], made, *one.within[len(shells):])

    def pipe_ends() -> bool:
        """Leaves the side of a pipe that ends here, if one does."""
        ends = bool(shells) and shells[-1][1] == len(blocks)
        if ends:
            shells.pop()
        return ends

    def piped(first: int) -> None:
        """Starts the next side of a pipe whose last one starts at a place."""
        nonlocal made, waiting
        if not pipe_ends():
            in_a_subshell(first)
        made, waiting = made + 1, True
        if len(shells) < _DEEPEST_BLOCK:
            shells.append((made, len(blocks)))

    def group_opens(opens: str, around: ShellCommand | None = None) -> None:
        nonlocal listed, naming, defining, made
        starts = functions is not None and not defining and bool(naming) and opens != "<("
        groups.append(len(blocks))
        blocks.append(_Block(opens, len(out), listed, shells=len(shells), around=around, function=naming if starts else "", body=at))
        naming, defining, listed = "", defining or starts, len(out)
        made += 1
        if opens != "{" and len(shells) < _DEEPEST_BLOCK:
            shells.append((made, None))

    def group_ends(ended: ShellCommand, end: int) -> bool:
        """Closes the group being read, whose body ends at a place of the text. Says whether that used up what closes it."""
        nonlocal now, listed, element, defining, waiting, at
        group = blocks[groups[-1]]
        del blocks[groups.pop():]
        del shells[group.shells:]
        element, listed, waiting = group.first, group.listed, False
        if group.around is not None:
            now = group.around
            now.words.append("/dev/fd/63")
            now.fed_by = now.fed_by or ended
        elif group.function:
            keep_function(group, end)
            defining = False
        elif (pipe := re.compile(r"\s*\|&?(?!\|)").match(text, at)) is not None:
            at = pipe.end()
            piped(group.first)
            now.fed_by = _group(out[group.first:]) if len(blocks) < _DEEPEST_BLOCK else ShellCommand(words=[_GROUP], stdin="$UNREAD")
        else:
            return False
        return True

    def keep_function(group: _Block, end: int) -> None:
        body = text[group.body:end] if group.opens == "{" else f"({text[group.body:end]})"
        if functions is not None:
            functions[group.function] = f"{functions.get(group.function, '')}\n{body}"
        del out[group.first:]

    while at < len(text):
        found = _TOKEN.match(text, at)
        if found is None:
            break
        at, kind, token = found.end(), found.lastgroup, found.group()
        if kind == "redirect" and word is not None and token[0] in "0123456789&":
            # `v2>x` is the word `v2` and a redirection.
            digits = len(token) - len(token.lstrip("0123456789"))
            word, token = word + token[:digits], token[digits:]
        if kind == "space":
            if word == "[[" and not quoted and tests and all(w in _KEYWORDS for w in now.words):
                # `[[ -f x && $a != b ]]` only looks, and its `&&` starts no command.
                ends = _TEST_ENDS.search(text, at - 1)
                tests = ends is not None
                word, at = ("true", ends.end()) if ends is not None else (word, at)
            word_ends()
        elif kind == "held":
            word_ends()
            now.stdin = script.held[int(found["held"])]
        elif kind == "line":
            if array is not None:
                word_ends()
            else:
                command_ends()
                if not waiting:
                    pipe_ends()
                    listed = len(out)
        elif kind == "redirect":
            word_ends()
            waits = "" if token[-1] in "0123456789-" else token.lstrip("0123456789&").rstrip("&") or ">"
        elif kind == "made":
            word_ends()
            waits = ""
            group_opens("<(", now)
            now = ShellCommand()
        elif kind == "end":
            if token == "(" and word is not None and array is None and re.fullmatch(r"[A-Za-z_]\w*\+?=", word):
                array = now.arrays.setdefault(word.rstrip("+="), [])
                word, quoted = None, False
                continue
            if array is not None:
                word_ends()
                array = None if token == ")" else array
                continue
            if token == "(" and (closes := re.compile(r"[ \t]*\)").match(text, at)) is not None:
                # `name() { ... }` or `name () { ... }`, whose name starts nothing.
                word_ends()
                naming, now.words, at = "".join(now.words[-1:]), [], closes.end()
                continue
            if token == "(" and blocks and blocks[-1].opens == "case" and blocks[-1].pattern == len(out) and word is None and not now.words:
                continue  # A branch's pattern may have a parenthesis on both sides.
            ended = command_ends()
            if token in ("|", "|&"):
                piped(element)
                now.fed_by = ended
            elif token == "(":
                group_opens("(")
            elif token == ")" and blocks and blocks[-1].opens == "case" and blocks[-1].pattern >= 0:
                # The pattern of a branch, `build|test)`, names no command.
                pipe_ends()
                del out[blocks[-1].pattern:]
                listed, blocks[-1].pattern = len(out), -1
            elif token == ")":
                if groups and blocks[groups[-1]].opens != "{":
                    group_ends(ended, found.start())
            else:
                pipe_ends()
                if token == "&":
                    in_a_subshell(listed)
                waiting = token in ("&&", "||")
                listed = listed if waiting else len(out)
                if token.startswith(";;") or token == ";&":
                    for block in blocks[-1:]:
                        block.pattern = len(out)
        else:
            quoted = quoted or kind != "plain"
            word = (word or "") + _piece(found)
            if word == "{" and not quoted and (not now.words or now.words[0] == "function" and len(now.words) == 2):
                if now.words:
                    naming, now.words = now.words[1], []
                word = None if naming and functions is not None and not defining else word
                group_opens("{")
            elif word == "}" and not quoted and not now.words and groups and blocks[groups[-1]].opens == "{" and group_ends(now, found.start()):
                word = None
    command_ends()
    for group in [block for block in blocks if block.function]:
        keep_function(group, len(text))  # One that never closes reaches to the end.
    return out


#: The program that stands for a group whose commands print one after another: `{ echo a; echo b; } | sh`.
_GROUP = "{ ... }"
_ALL_VARIABLES = re.compile(r"(?:\$\w+|\$\{[^}\s]*\}|\$[@*])+")


def _group(commands: Sequence[ShellCommand]) -> ShellCommand:
    """The commands of a group as one that feeds the next."""
    return commands[0] if len(commands) == 1 else ShellCommand(words=[_GROUP], arrays={}, fed_by=None, stdin="\n".join(
        printed if (printed := printed_by(one, read_file=lambda name: None)) is not None else "$UNREAD" for one in commands if not one.into))


def take_apart(text: str, *, inner: list[str] | None = None, held: list[str] | None = None) -> Apart:
    """A shell script without its comments, its substituted commands and its
    here-documents, which stand apart, in the lists given or in new ones. What
    a double quote holds then reads as one word, whatever quotes a command in
    it has. A command that never closes reaches to the end."""
    out: list[str] = []
    inner, held = [] if inner is None else inner, [] if held is None else held
    waiting: list[tuple[str, bool]] = []  # The here-documents this line opens: each one's end, and whether the shell fills it in.
    at, quoted = 0, False
    while (found := _STOPS.search(text, at)) is not None:
        out.append(text[at:found.start()])
        at, char = found.start(), found.group()
        if char == "\\":
            out.append(text[at:at + 2])
            at += 2
        elif char in "$`" and (made := _substituted(text, at, inner)) is not None:
            out.append(made[0])
            at = made[1]
        elif char == "$" and not quoted and text.startswith("$'", at):
            end = re.compile(r"(?:\\.|[^'\\])*'?", re.S).match(text, at + 2).end()  # type: ignore[union-attr]
            out.append(text[at:end])
            at = end
        elif char == "'" and not quoted:
            end = text.find("'", at + 1)
            end = len(text) if end < 0 else end + 1
            out.append(text[at:end])
            at = end
        elif char == '"':
            quoted = not quoted
            out.append(char)
            at += 1
        elif not quoted and char == "#" and (at == 0 or text[at - 1] in " \t\n;&|("):
            end = text.find("\n", at)
            at = len(text) if end < 0 else end
        elif not quoted and text.startswith("<<<", at):
            out.append("<<<")
            at += 3
        elif not quoted and char == "<" and (opens := _HERE_OPENS.match(text, at)) is not None:
            end_word = next(w for w in (opens["single"], opens["double"], opens["plain"]) if w is not None)
            out.append(f" \x06{len(held) + len(waiting)}\x06 ")
            waiting.append((end_word, opens["plain"] is not None and not opens["escaped"]))
            at = opens.end()
        elif not quoted and char == "\n" and waiting:
            at += 1
            for end_word, fills in waiting:
                body, at = _here_document(text, at, end_word)
                held.append(_filled_body(body, inner) if fills else kept(body))
            waiting = []
            out.append("\n")
        else:
            out.append(char)
            at += 1
    held += [""] * len(waiting)
    return Apart("".join([*out, text[at:]]), inner, held)


def _here_document(text: str, at: int, end_word: str) -> tuple[str, int]:
    """A here-document that starts at `at`, and where the script goes on after it."""
    closes = re.compile(rf"^[ \t]*{re.escape(end_word)}[ \t\r]*(?:\n|\Z)", re.M).search(text, at)
    return (text[at:], len(text)) if closes is None else (text[at:closes.start()], closes.end())


def _filled_body(body: str, inner: list[str]) -> str:
    """A here-document's text the shell fills in, with each command in it taken out."""
    out: list[str] = []
    at = 0
    while (found := re.compile(r"[$`]|\\[\\$`\n]").search(body, at)) is not None:
        out.append(body[at:found.start()])
        made = _substituted(body, found.start(), inner) if found.group() in "$`" else None
        out.append(made[0] if made else _unescaped(found.group(), r"\\([\\$`\n])") if found.group()[0] == "\\" else found.group())
        at = made[1] if made else found.end()
    return "".join([*out, body[at:]])


def _substituted(text: str, at: int, inner: list[str]) -> tuple[str, int] | None:
    """The mark for what a `$(...)`, a `$((...))` or a pair of backticks at `at` gives, and where it ends."""
    if text[at] == "`":
        end = re.compile(r"(?:\\.|[^`\\])*", re.S).match(text, at + 1).end()  # type: ignore[union-attr]
        inner.append(re.sub(r"\\([`\\$])", r"\1", text[at + 1:end]))
        return f"${{SUBSTITUTED_{len(inner) - 1}}}", end + 1
    if not text.startswith("$(", at):
        return None
    end = _closing_paren(text, at + 2)
    if text.startswith("$((", at) and text[end - 1:end + 1] == "))" and _closing_paren(text, at + 3) == end - 1:
        _filled_body(text[at + 3:end - 1], inner)  # A sum may take a number from a command.
        return "${ARITHMETIC}", end + 1
    inner.append(text[at + 2:end])
    return f"${{SUBSTITUTED_{len(inner) - 1}}}", end + 1


def _closing_paren(text: str, at: int) -> int:
    """Where the parenthesis opened before `at` closes, past the quotes, the
    here-documents and the parentheses between; the text's end when it doesn't."""
    depth, quote = 1, ""
    waiting: list[str] = []
    stops = re.compile(r"[\\'\"()<\n]")
    while (found := stops.search(text, at)) is not None:
        at, char = found.end(), found.group()
        if char == "\\":
            at += quote != "'"
        elif quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "<" and text.startswith("<<<", at - 1):
            at += 2
        elif char == "<" and (opens := _HERE_OPENS.match(text, at - 1)) is not None:
            waiting.append(next(w for w in (opens["single"], opens["double"], opens["plain"]) if w is not None))
            at = opens.end()
        elif char == "\n" and waiting:
            for end_word in waiting:
                _, at = _here_document(text, at, end_word)
            waiting = []
        elif char in "()":
            depth += 1 if char == "(" else -1
            if depth == 0:
                return at - 1
    return len(text)


def with_values(word: str, env: Mapping[str, str]) -> str:
    """A shell word with each variable the script itself set filled in."""
    return VARIABLE.sub(lambda m: env.get(m.group(1) or m.group(2)) or m.group(), word) if env else word


def filled_words(
    words: Sequence[str], env: Mapping[str, str], *, lists: Mapping[str, Sequence[str]] = MappingProxyType({}),
) -> list[str]:
    """A command's words as the shell hands them on, with each variable it
    knows filled in: one no quotes hold is split at its spaces, and an array
    gives a word for each element. `lists` holds the arrays, and the script's
    own words under `@`."""
    out: list[str] = []
    for word in words:
        every = _ALL_OF.fullmatch(word)
        name = every and (every.group(1) or "@")
        if name in lists:
            first = int(every.group(4) or 1) - 1  # type: ignore[union-attr]
            out += [with_values(one, env) for one in lists[name][max(first, 0):]]
        elif every and "+" in word:
            continue  # `${args[@]+"${args[@]}"}` is no word at all where nothing sets the array.
        elif isinstance(word, Splits):
            one = VARIABLE.fullmatch(word)
            named = one and (one.group(1) or one.group(2))
            if named in lists and named not in env:
                out += lists[named]
                continue
            now = with_values(word, env)
            out += [Splits(now)] if now == word else now.split() if not re.search(r"['\"]", now) else _split(now)
        else:
            out.append(with_values(word, env))
    return out


def _split(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


_SOCKET = re.compile(r"/dev/(?:tcp|udp)/([^/\s]+)/")


def writes_to_a_socket(command: ShellCommand) -> bool:
    """Whether the shell itself sends what a command prints to another
    computer: `cat x > /dev/tcp/host/25`. A bare `echo` only looks whether a
    port answers."""
    hosts = [found.group(1) for file in command.into if (found := _SOCKET.match(file)) is not None]
    return any(not names_this_computer(host) for host in hosts) and started_by(command.words).words not in (["echo"], [":"], ["true"])


#: A text, a name `--arg` gives and a key of the object `jq` makes.
_JQ_PARTS = re.compile(r'"(?:[^"\\]|\\.)*"|\$(\w+)|([A-Za-z_]\w*)(?=\s*:)')


def _made_by_jq(args: Sequence[str]) -> str | None:
    """The object `jq -n --arg q "$Q" '{query: $q}'` prints, where its words hold all of it."""
    names: dict[str, str] = {}
    filters: list[str] = []
    words = iter(args)
    for word in words:
        if word in ("--arg", "--argjson"):
            name, value = next(words, ""), next(words, "")
            names[name] = json.dumps(value, ensure_ascii=False) if word == "--arg" else value
        elif word not in ("--null-input", "--compact-output") and not re.fullmatch(r"-[ncM]+", word):
            filters.append(as_written(word))
    made = _JQ_PARTS.sub(lambda m: names.get(m[1], "?") if m[1] else f'"{m[2]}"' if m[2] else m[0], " ".join(filters))
    try:
        json.loads(made)
    except ValueError:
        return None
    return made


def printed_by(command: ShellCommand | None, *, read_file: ReadFile, depth: int = 0) -> str | None:
    """What a command of a pipe prints, where its own words say so; None for any other."""
    if command is None or depth > 8 or command.into:
        return None
    if command.words == [_GROUP]:
        return None if "$UNREAD" in (command.stdin or "") else command.stdin
    words = started_by(command.words).words
    if not words:
        return None
    verb, args = program_name(words[0]), words[1:]
    if verb == "echo":
        while args and re.fullmatch(r"-[neE]+", args[0]):
            args = args[1:]
        return " ".join(args)
    if verb == "printf" and args:
        form, given = args[0].replace("\\n", "\n").replace("\\t", "\t"), args[1:]
        places = len(re.findall(r"%[a-z]", form))
        if not places:
            return form
        rounds = [given[at:at + places] for at in range(0, max(len(given), 1), places)]
        return "".join(re.sub(r"%[a-z]", lambda m, held=iter(one): next(held, ""), form) for one in rounds)
    if verb == "jq":
        return _made_by_jq(args)
    if verb in ("cat", "tee"):
        named = [a for a in args if not a.startswith("-")] if verb == "cat" else []
        if named:
            texts = [read_file(as_written(name)) for name in named]
            return None if None in texts else "".join(t for t in texts if t is not None)
        return input_text(command, read_file=read_file, depth=depth + 1)
    return None


def input_text(command: ShellCommand, *, read_file: ReadFile, depth: int = 0) -> str | None:
    """The text a command reads as its input, where the script or a file it names holds it."""
    if command.stdin is not None:
        return as_written(command.stdin)
    if command.file:
        return read_file(as_written(command.file))
    made = printed_by(command.fed_by, read_file=read_file, depth=depth)
    return None if made is None else as_written(made)


# ── Windows' shells ───────────────────────────────────────────────────────

_CMD_VARIABLE = re.compile(r"%(\w+)%")


def from_cmd(text: str) -> str:
    """A line for Windows' own shell, or a batch file, written as `sh` reads the
    same commands: a backslash stands for itself unless it comes before a
    quote, and `%NAME%` is a variable."""
    lines = []
    for line in re.sub(r"\^\r?\n", " ", text).splitlines():
        line = line.strip().lstrip("@")
        if re.match(r"(rem\b|::|:\w|echo\s+(on|off)\b)", line, re.I):
            continue
        line = re.sub(r"\^(.)", r"\1", line)
        line = re.sub(r"^set\s+\"?(\w+)=([^\"\n]*)\"?\s*$", lambda m: f"export {m.group(1)}={shlex.quote(m.group(2))}", line, flags=re.I)
        line = re.sub(r"(^|[&|(]\s*)(?:call\s+|start\s+(?:\"[^\"]*\"\s+)?(?:/\w+\s+)*|(?:if\s+(?:/i\s+)?(?:not\s+)?"
                      r"(?:exist\s+\S+|errorlevel\s+\d+|defined\s+\w+|\S+\s*==\s*\S+)|else)\s+|for\s+%%?\w\s+in\s*\([^)]*\)\s+do\s+)+",
                      r"\1", line, flags=re.I)
        lines.append(_CMD_VARIABLE.sub(r"${\1}", line))
    return re.sub(r"\\(?!\")", r"\\\\", "\n".join(lines)).replace("'", "\\'")


def from_powershell(text: str) -> str:
    """A PowerShell script written as `sh` reads the same commands."""
    text = re.sub(r"`\r?\n", " ", text)
    text = re.sub(r"(?m)^\s*#.*$", "", re.sub(r"`(.)", r"\1", text))
    text = re.sub(r"(?m)(^|;)[ \t]*\$(?:env:)?(\w+)[ \t]*=[ \t]*(?=['\"\w])([^\n;|]*?(?:'[^']*'|\"[^\"]*\")?)[ \t]*(?=$|;)", r"\1\2=\3", text)
    text = re.sub(r"\$env:(\w+)", r"${\1}", text, flags=re.I)
    return re.sub(r"\\(?!\")", r"\\\\", text)


# ── The program a command starts ──────────────────────────────────────────

def program_name(word: str) -> str:
    """The program a command's first word names: without its folder, whichever
    slash it has, and without a Windows program's ending, as
    `.venv\\Scripts\\python.exe` names `python`. Every Python 3 is `python`."""
    name = re.split(r"[/\\]", word)[-1]
    bare = re.sub(r"\.(?:exe|cmd|bat|ps1)$", "", name, flags=re.I)
    if bare != name or "\\" in word or sys.platform == "win32" or re.fullmatch(r"[A-Z][a-z]+-[A-Z]\w+", bare):
        bare = bare.lower()
    return "python" if re.fullmatch(r"python[\d.]*w?", bare) else bare


SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "tcsh", "csh", "ash"})
_POWERSHELLS = frozenset({"powershell", "pwsh"})
#: Programs that run a script's text: a shell, `eval` and PowerShell's own `iex`.
RUNS_TEXT = frozenset({*SHELLS, *_POWERSHELLS, "cmd", "eval", "iex", "invoke-expression"})
_KEYWORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "{", "&"})


class _Runner(NamedTuple):
    """How a program starts another: after which word of its own (`run` in
    `uv run`), its flags that take the next word, how many words of its own
    come before the other program's, and the flags whose value is a whole
    command line."""

    after: str = ""
    takes: str = ""
    own: int = 0
    line: str = ""


_PACKAGE_RUNNER = "--with --from -p --package --group --extra --python --env-file --project --directory --with-requirements " \
    "--with-editable --index-url --default-index --extra-index-url --index --only-group --no-group --env --env-name -e --color " \
    "--cache-dir --config-file -C --dir --filter -F -w --workspace --prefix --cwd"
_RUNNERS: dict[str, tuple[_Runner, ...]] = {
    "sudo": (_Runner(takes="-u -g -U -p -C -h -r -t -T -D -R"),), "doas": (_Runner(takes="-u -C"),),
    "env": (_Runner(takes="-u -C --unset --chdir"),), "nohup": (_Runner(),), "setsid": (_Runner(),), "busybox": (_Runner(),),
    "time": (_Runner(takes="-f -o"),), "command": (_Runner(),), "exec": (_Runner(takes="-a"),), "nice": (_Runner(takes="-n"),),
    "xargs": (_Runner(takes="-n -I -P -L -s -d -a -E --max-args --max-procs --delimiter --arg-file"),),
    "timeout": (_Runner(takes="-s -k --signal --kill-after", own=1),), "stdbuf": (_Runner(takes="-i -o -e"),),
    "ionice": (_Runner(takes="-c -n -p"),), "caffeinate": (_Runner(takes="-t -w"),), "unbuffer": (_Runner(),),
    "xvfb-run": (_Runner(takes="-e -f -n -p --server-num --server-args"),), "chrt": (_Runner(own=1),), "taskset": (_Runner(own=1),),
    "flock": (_Runner(takes="-w --timeout -E", own=1, line="-c --command"),), "watch": (_Runner(takes="-n --interval"),),
    "parallel": (_Runner(takes="-j --jobs -a --arg-file -N -L -n -I --delay --joblog"),), "retry": (_Runner(takes="-t -d -m", own=1),),
    "su": (_Runner(takes="-s --shell -g -G", line="-c --command"),), "runuser": (_Runner(takes="-u -g -s", line="-c --command"),),
    "script": (_Runner(own=1, line="-c --command"),), "strace": (_Runner(takes="-e -o -p -s -u"),), "arch": (_Runner(takes="-e -d"),),
    "npx": (_Runner(takes=_PACKAGE_RUNNER, line="-c --call"),), "bunx": (_Runner(takes=_PACKAGE_RUNNER),),
    "pnpx": (_Runner(takes=_PACKAGE_RUNNER),), "uvx": (_Runner(takes=_PACKAGE_RUNNER),),
    "npm": (_Runner("exec", _PACKAGE_RUNNER, line="-c --call"), _Runner("x", _PACKAGE_RUNNER, line="-c --call")),
    "pnpm": (_Runner("dlx", _PACKAGE_RUNNER), _Runner("exec", _PACKAGE_RUNNER)),
    "yarn": (_Runner("dlx", _PACKAGE_RUNNER), _Runner("exec", _PACKAGE_RUNNER)), "bun": (_Runner("x", _PACKAGE_RUNNER),),
    "uv": (_Runner("run", _PACKAGE_RUNNER), _Runner("tool run", _PACKAGE_RUNNER)),
    **{name: (_Runner("run", _PACKAGE_RUNNER),) for name in ("poetry", "pipenv", "pipx", "hatch", "pdm", "rye", "pixi", "devbox")},
    **{name: (_Runner("run", "-n --name -p --prefix --cwd"),) for name in ("conda", "mamba", "micromamba")},
    "bundle": (_Runner("exec"),), "asdf": (_Runner("exec"),), "direnv": (_Runner("exec", own=1),),
    "mise": (_Runner("exec", "-C --cd -j", line="-c --command"), _Runner("x", "-C --cd -j", line="-c --command")),
    "doppler": (_Runner("run", "-p --project -c --config -t --token --mount --name-transformer", line="--command"),),
    "infisical": (_Runner("run", "--env --path --projectId --token -t", line="--command"),),
    "op": (_Runner("run", "--env-file --account"),), "dotenvx": (_Runner("run", "-f --env-file -e --env -fk"),),
    "dotenv": (_Runner("run", "-f --file -e --export"), _Runner("", "-f --file -e -c -v")), "teller": (_Runner("run", "-c --config"),),
    "aws-vault": (_Runner("exec", "-d --duration --region -t --mfa-token", own=1),), "chamber": (_Runner("exec", own=1),),
    "envchain": (_Runner(own=1),), "cross-env": (_Runner(),), "env-cmd": (_Runner(takes="-f --file -e --environments"),),
    "nix": (_Runner("develop", line=""), _Runner("shell", line="")), "nix-shell": (_Runner(takes="-p -A -I", line="--run --command"),),
    "flox": (_Runner("activate", "-d --dir -r --remote"),), "railway": (_Runner("run", "-s --service -e --environment -p --project"),),
    "sops": (_Runner("exec-env", own=1), _Runner("exec-file", own=1)), "lerna": (_Runner("exec", "--scope --ignore --concurrency"),),
    "nx": (_Runner("exec"),), "heroku": (_Runner("local:run", "-e --env -p --port"),), "honcho": (_Runner("run", "-e --env -f"),),
    "foreman": (_Runner("run", "-e --env -f"),), "netlify": (_Runner("dev:exec"),), "vercel": (_Runner("env run", "-e --environment"),),
    "tmux": tuple(_Runner(verb, "-s -n -c -t -x -y -F -e -f -l -p", own=0) for verb in (
        "new", "new-session", "neww", "new-window", "splitw", "split-window", "send", "send-keys")),
    "screen": (_Runner(takes="-S -c -h -p -t -T -s"),), "start-process": (_Runner(takes="-workingdirectory -windowstyle -verb"),),
    "saps": (_Runner(takes="-workingdirectory -windowstyle -verb"),),
}
_RUNNERS["gtimeout"] = _RUNNERS["timeout"]
#: Programs that take one whole command line as one word, which a shell then runs.
_TAKES_A_LINE = frozenset({"watch", "parallel", "sops", "screen"})
#: The program a package's own runner starts, where the package has another name.
_PACKAGES = {
    "firebase-tools": "firebase", "netlify-cli": "netlify", "eas-cli": "eas", "aws-cdk": "cdk", "awscli": "aws", "@sentry/cli": "sentry-cli",
    "@railway/cli": "railway", "@shopify/cli": "shopify", "@changesets/cli": "changeset", "@playwright/test": "playwright",
    "@openai/codex": "codex", "httpie": "http",
}
#: The Python modules that are programs of their own: `python -m alembic upgrade head`.
_MODULES = frozenset({
    "twine", "alembic", "dbt", "awscli", "flask", "pytest", "unittest", "httpie", "ansible", "locust", "coverage", "ipython", "IPython",
    "cProfile", "profile", "trace", "pdb", "ipdb", "kernprof", "pyinstrument", "scalene", "viztracer", "memray", "papermill", "jupyter",
    "invoke", "nox", "tox", "poethepoet", "poetry", "uv", "hatch", "pdm", "flit", "build",
})


class Started(NamedTuple):
    """The program a command starts: its words, the settings before it, and the programs it is started through."""

    words: list[str]
    settings: dict[str, str]
    through: tuple[str, ...] = ()


def _flags_end(words: Sequence[str], takes: frozenset[str]) -> int:
    """How many of a program's first words are its flags, with the values of those in `takes`."""
    at = 0
    while at < len(words) and words[at].startswith("-") and words[at] != "--":
        at += 2 if words[at] in takes else 1
    return min(at, len(words))


def started_by(words: Sequence[str]) -> Started:
    """What a command starts under the programs that only start another:
    `sudo -u app npx wrangler@3 deploy` starts `wrangler deploy`."""
    now, settings, through = list(words), {}, []  # type: list[str], dict[str, str], list[str]
    for _ in range(12):
        while now and (now[0] in _KEYWORDS or ASSIGNMENT.fullmatch(now[0]) and not now[0].startswith("$")):
            found = ASSIGNMENT.fullmatch(now.pop(0))
            if found is not None:
                settings[found.group(1)] = found.group(2)
        if not now:
            break
        name = program_name(now[0])
        if name == "python" and now[1:2] == ["-m"] and now[2:3] and now[2] in _MODULES:
            now = [_PACKAGES.get(now[2], now[2]), *now[3:]]
            continue
        if name == "node" and now[1:2] == ["--run"]:
            now = ["npm", "run", *now[2:]]
            continue
        rest = _under(name, now)
        if rest is None:
            break
        through.append(name)
        now = rest
    return Started(now, settings, tuple(through))


def _under(name: str, words: Sequence[str]) -> list[str] | None:
    """The words of the command the program `name` starts, or None for one that starts none here."""
    if name == "command" and any(re.fullmatch(r"-p?[vV]", w) for w in itertools.takewhile(lambda w: w.startswith("-"), words[1:])):
        return []  # It only looks where the program is.
    for runner in _RUNNERS.get(name, ()):
        takes, line = frozenset(runner.takes.split()), frozenset(runner.line.split())
        rest, after = list(words[1:]), runner.after.split()
        if after:
            at = _flags_end(rest, takes)
            if rest[at:at + len(after)] != after:
                continue
            rest = rest[at + len(after):]
        if name in ("start-process", "saps"):
            return _start_process(rest)
        if name == "tmux":
            return _tmux(words[1:], takes)
        if name == "su":
            rest = [*rest[:1], *(w for w in rest[1:] if w != "-")] if rest[:1] != ["-"] else rest[1:]
        own = runner.own
        while rest:
            word, given = rest[0].partition("=")[0], rest[0].partition("=")[2]
            if rest[0] == "--":
                return [*_named(rest[1:])]
            if word in line:
                return ["sh", "-c", given if "=" in rest[0] else "".join(rest[1:2])]
            if name == "env" and word in ("-S", "--split-string"):
                return [*_split(given or "".join(rest[1:2])), *rest[1 if given else 2:]]
            if name == "nix" and word in ("-c", "--command"):
                return rest[1:]
            if word in ("-m", "--module") and after:
                return ["python", "-m", *rest[1:]]
            if name == "screen" and re.fullmatch(r"-\w+S", word):
                rest = rest[2:]
            elif word.startswith("-") and len(word) > 1:
                rest = rest[2:] if word in takes and "=" not in rest[0] else rest[1:]
            elif own and (name != "retry" or rest[0].isdigit()):
                rest, own = rest[1:], own - 1
            elif name == "su":
                rest = rest[1:]  # The person it runs as.
            else:
                break
        if name in ("nix", "nix-shell", "su", "flox"):
            return []
        if own < runner.own and "--" in rest and name in ("chamber", "mise"):
            rest = rest[rest.index("--") + 1:]
        if name in _TAKES_A_LINE and rest and (len(rest) == 1 and re.search(r"\s", rest[0])):
            return ["sh", "-c", rest[0]]
        return _named(rest)
    return None


def _tmux(words: Sequence[str], takes: frozenset[str]) -> list[str]:
    """The commands tmux starts in its windows, or types into them, as one script."""
    lines = []
    for ends, one in itertools.groupby(words, lambda w: w == ";"):
        rest = [] if ends else list(one)[1:]
        rest = rest[_flags_end(rest, takes):]
        lines.append(rest[0] if rest and re.search(r"\s", rest[0]) else shlex.join(rest))
    return ["sh", "-c", "\n".join(line for line in lines if line)]


def _named(words: Sequence[str]) -> list[str]:
    """A runner's command with its program by its own name: `wrangler@3` is `wrangler`, and a Python file is run by Python."""
    if not words:
        return []
    first = words[0]
    if first.endswith(".py") or first == "-":
        return ["python", *words]
    if "@" in first[1:] and "/" not in first[first.index("@", 1):] and "://" not in first:
        first = first[:first.index("@", 1)]
    return [_PACKAGES.get(first, first), *words[1:]]


def _start_process(words: Sequence[str]) -> list[str]:
    """The command PowerShell's `Start-Process` starts."""
    program, given, at = "", [], 0  # type: str, list[str], int
    while at < len(words):
        flag = words[at].lower()
        if flag == "-filepath" or flag.startswith("-arg"):
            value = "".join(words[at + 1:at + 2])
            program, given = (value, given) if flag == "-filepath" else (program, [*given, *value.split(",")])
            at += 2
        elif flag.startswith("-"):
            at += 2 if flag in ("-workingdirectory", "-windowstyle", "-verb") else 1
        else:
            program, given = (words[at], given) if not program else (program, [*given, *words[at].split(",")])
            at += 1
    joined = [part.strip(" '\"") for part in given if part.strip(" '\"")]
    return [program, *(joined if len(joined) != 1 else _split(joined[0]))] if program else []


class ScriptText(NamedTuple):
    """What a shell is given to run: its text, or the file that holds it with
    the words after it. Neither when the shell reads its input."""

    text: str | None = None
    file: str = ""
    args: tuple[str, ...] = ()


def shell_script(verb: str, args: Sequence[str]) -> ScriptText:
    """The script one of `RUNS_TEXT` runs, by its words, written as `sh` reads it."""
    if verb in ("eval", "iex", "invoke-expression"):
        given = [a for a in args if a.lower() != "-command"]
        return ScriptText(" ".join(given) if given else None)
    if verb == "cmd":
        at = next((i for i, a in enumerate(args) if re.fullmatch(r"/[ckrCKR]", a)), None)
        return ScriptText() if at is None else ScriptText(from_cmd(" ".join(args[at + 1:])))
    if verb in _POWERSHELLS:
        at = 0
        while at < len(args):
            flag = args[at].lower().replace("/", "-", 1)
            if flag in ("-command", "-c"):
                return ScriptText(from_powershell(" ".join(args[at + 1:])))
            if flag in ("-file", "-f"):
                return ScriptText(None, "".join(args[at + 1:at + 2]), tuple(args[at + 2:]))
            if re.fullmatch(r"-e(c|nc\w*)?", flag):
                return ScriptText("$ENCODED")
            if not flag.startswith("-"):
                if flag.endswith(".ps1"):
                    return ScriptText(None, args[at], tuple(args[at + 1:]))
                return ScriptText(from_powershell(" ".join(args[at:])))
            at += 1 if re.fullmatch(r"-(no\w*|sta|mta|login|interactive)", flag) else 2
        return ScriptText()
    at = 0
    while at < len(args) and args[at][:1] in ("-", "+") and args[at] not in ("-", "--"):
        if not args[at].startswith("--") and "c" in args[at]:
            # `-euo pipefail -c text`: a group that ends in `o` takes the next word first.
            return ScriptText("".join(args[at + 1:at + 2]), "", tuple(args[at + 3:]))
        at += 2 if re.fullmatch(r"[-+][a-zA-Z]*[oO]|--(rcfile|init-file)", args[at]) else 1
    if "-s" in args[:at] or args[at:at + 1] in ([], ["-"], ["/dev/stdin"]) or args[at:at + 1] == ["--"] and not args[at + 1:]:
        return ScriptText()
    at += args[at] == "--"
    return ScriptText(None, args[at], tuple(args[at + 1:]))


# ── Flags and what they take ──────────────────────────────────────────────

def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


#: Flags that take a value, so the value isn't read as the command's verb.
_VALUE_FLAGS: dict[str, frozenset[str]] = {name: _words(flags) for name, flags in {
    "gh": "-R --repo --hostname", "glab": "-R --repo --hostname",
    "kubectl": "-n --namespace --context --cluster --user --kubeconfig -s --server --token --as --as-group --request-timeout -v "
               "-l --selector -o --output -c --container --field-selector -f --filename --tail --since",
    "helm": "-n --namespace --kube-context --kubeconfig --kube-apiserver --kube-token -f --values --version --set --set-string",
    "docker": "-H --host -c --context --config -l --log-level", "podman": "--url --connection -c --log-level --identity",
    "nerdctl": "-H --host -n --namespace -a --address", "docker-compose": "-H --host -f --file -p --project-name --context --profile --env-file",
    "aws": "--profile --region --output --query --endpoint-url --color --ca-bundle --cli-read-timeout --cli-connect-timeout --acl "
           "--cache-control --content-type --content-disposition --content-encoding --content-language --expires --metadata "
           "--metadata-directive --storage-class --sse --sse-kms-key-id --include --exclude --grants --source-region "
           "--website-redirect --expected-size --checksum-algorithm --page-size --request-payer --copy-props --sse-c",
    "gcloud": "--project --account --configuration --format --filter --verbosity --impersonate-service-account --region --zone "
              "--limit --sort-by --location --billing-project",
    "az": "--subscription -o --output --query -g --resource-group -n --name",
    "wrangler": "-c --config -e --env --cwd --command --file --persist-to", "stripe": "--api-key --project-name --config --color -p --profile",
    "vercel": "-t --token -S --scope --cwd -A --local-config -Q --global-config -e --env -b --build-env -m --meta -T --team",
    "bq": "--project_id --dataset_id --location --format --credential_file --max_rows -n --job_id",
    "celery": "-A --app -b --broker --result-backend --loader --config --workdir -l --loglevel -n --hostname -Q --queues -c --concurrency -P --pool",
    "gsutil": "-o -u -h -i", "netlify": "--auth -s --site --filter --cwd", "firebase": "-P --project --config --token --only --except -m --message",
    "fly": "-a --app -c --config -t --access-token -o --org -r --region", "flyctl": "-a --app -c --config -t --access-token -o --org -r --region",
    "railway": "-s --service -e --environment -p --project", "heroku": "-a --app -r --remote -t --team -c --command",
    "npm": "--prefix -C --workspace -w --registry --tag --access --otp --userconfig --loglevel",
    "pnpm": "-C --dir --filter -F --registry --tag --access --otp", "yarn": "--cwd --tag --access", "bun": "--cwd --tag --access",
    "uv": "--directory --project --config-file --cache-dir --color --index --publish-url --token", "poetry": "-C --directory -P --project",
    "pdm": "-p --project", "hatch": "-p --project -e --env", "cargo": "--manifest-path --config -Z --color -C --token --registry --index -p --package",
    "terraform": "", "alembic": "-c --config -x -n --name --raiseerr", "prisma": "--schema --config",
    "drizzle-kit": "--config --dialect --schema --url", "knex": "--env --knexfile --cwd --client --connection --migrations-directory",
    "sequelize-cli": "--env --config --url --migrations-path --seeders-path --models-path --options-path",
    "typeorm": "-d --dataSource -f --config -c --connection", "dbmate": "-u --url -e --env -d --migrations-dir -s --schema-file --wait-timeout",
    "dbt": "--profiles-dir --project-dir --profile --target -t --select -s --exclude --vars --threads --log-level", "flyway": "",
    "supabase": "--workdir --project-ref --db-url --profile --network-id -o --output",
    "databricks": "-p --profile -t --target -o --output --log-level", "snow": "--config-file -c --connection --format",
    "pulumi": "-s --stack -C --cwd --color", "argocd": "--server --auth-token --grpc-web-root-path --config --core",
    "sam": "--profile --region -t --template-file --config-env --stack-name", "eb": "--profile -r --region -e --environment",
    "serverless": "-s --stage -r --region -c --config -f --function --aws-profile", "cdk": "-a --app --profile -c --context -o --output",
    "sentry-cli": "--url --auth-token -o --org -p --project --log-level --header", "eas": "-p --platform -e --profile",
    "mongosh": "--eval -f --file --host --port -u --username -p --password --authenticationDatabase --authenticationMechanism",
    "rclone": "--config --transfers --checkers --bwlimit --log-level --log-file --filter --include --exclude --max-age --min-age",
    "dotnet": "-s --source -k --api-key", "grpcurl": "-H -d -import-path -proto -protoset -max-time -authority -connect-timeout -rpc-header "
    "-reflect-header -cert -key -cacert -servername -user-agent -format",
}.items()}
_VALUE_FLAGS.update({
    "tofu": _VALUE_FLAGS["terraform"], "sls": _VALUE_FLAGS["serverless"], "sequelize": _VALUE_FLAGS["sequelize-cli"],
    "mongo": _VALUE_FLAGS["mongosh"],
})
#: Flags that take no value, whatever the program.
_ALONE = _words(
    "-y --yes --json --all -a -A --force -f --prod --verbose -v -vv -q --quiet --debug --web -w --watch --wait --non-interactive --ci "
    "--recursive -r --remote --local --linked --draft --squash --auto-approve --no-input --production --staging --execute -x")


def _readings(verb: str, args: Sequence[str]) -> list[list[str]]:
    """A command's words that aren't flags or a flag's value, up to `--`: read
    with each flag no table knows taking the next word, and with it taking
    none, where the two differ."""
    takes = _VALUE_FLAGS.get(verb, frozenset())

    def read(*, unknown_takes: bool) -> list[str]:
        out, skip = [], False
        for word in args:
            if skip and not word.startswith("-"):
                skip = False
            elif word == "--":
                break
            elif word.startswith("-") and len(word) > 1:
                skip = "=" not in word and (word in takes or unknown_takes and word not in _ALONE and not word.startswith("--no-"))
            else:
                skip = False
                out.append(word)
        return out

    with_values, without = read(unknown_takes=True), read(unknown_takes=False)
    return [with_values] if with_values == without else [with_values, without]


def _operands(verb: str, args: Sequence[str]) -> list[str]:
    """A command's words that aren't flags or a known flag's value, up to `--`."""
    return _readings(verb, args)[-1]


def _parsed(
    args: Sequence[str], takes: frozenset[str], *, joined: str = "", equals: bool = False,
) -> tuple[list[tuple[str, str]], list[str]]:
    """A command's flags with their values, and its other words. Short flags
    run together are taken apart, `-sSd x` as `-s -S -d x` and `-XPOST` as
    `-X POST`. Those in `joined` take a value only where it is joined to them,
    and `equals` drops the `=` of `-f=x`."""
    given: list[tuple[str, str]] = []
    others: list[str] = []
    at = 0
    while at < len(args):
        word = args[at]
        at += 1
        if word == "--":
            return given, [*others, *args[at:]]
        name, eq, value = word.partition("=")
        if word.startswith("--") or name in takes and len(name) > 2:
            if not eq and name in takes:
                value = "".join(args[at:at + 1])
                at += 1
            given.append((name, value))
        elif word.startswith("-") and len(word) > 1:
            rest = word[1:]
            while rest:
                flag, rest = f"-{rest[0]}", rest[1:]
                if flag in takes or flag[1] in joined:
                    if not rest and flag in takes:
                        rest = "".join(args[at:at + 1])
                        at += 1
                    given.append((flag, rest[1:] if equals and rest.startswith("=") else rest))
                    break
                given.append((flag, ""))
        else:
            others.append(word)
    return given, others


def _value(args: Sequence[str], *flags: str) -> str | None:
    """The value the last of `flags` gives, as `-X POST`, `-XPOST` or `--request=POST`."""
    found = None
    for i, word in enumerate(args):
        for flag in flags:
            if word == flag:
                found = args[i + 1] if i + 1 < len(args) else ""
            elif len(flag) > 2 and word.startswith(f"{flag}="):
                found = word.partition("=")[2]
            elif len(flag) == 2 and word.startswith(flag) and len(word) > 2 and not word.startswith("--"):
                found = word[2:]
    return found


def _values(args: Sequence[str], *flags: str) -> list[tuple[str, str]]:
    """Every value one of `flags` gives, with the flag."""
    out = []
    for i, word in enumerate(args):
        name, eq, given = word.partition("=")
        if word in flags:
            out.append((word, args[i + 1] if i + 1 < len(args) else ""))
        elif eq and name in flags and name.startswith("--"):
            out.append((name, given))
    return out


def json_fields(text: str) -> BodyFields | None:
    """A JSON object's fields, for the known-reads table; None for anything else."""
    try:
        got = json.loads(text, strict=False)
    except (ValueError, RecursionError):
        return None

    def read(value: object) -> str | BodyFields | list | None:
        if isinstance(value, dict):
            return {str(k): read(v) for k, v in value.items()}
        if isinstance(value, list):
            return [read(v) for v in value]
        return value if isinstance(value, str) else None

    return {str(k): read(v) for k, v in got.items()} if isinstance(got, dict) else None


# ── Addresses ─────────────────────────────────────────────────────────────

_SHELL_VARIABLE = re.compile(r"\$\{[^}]*\}|\$\w+|\$\([^)]*\)|`[^`]*`|\ue000\d*\ue001|[\x00\x01]\*?")
#: A part of a word only the run can tell: a variable, or a value the code picks.
_UNREAD = re.compile(r"[\x00\x01\x02\ue000]|\$[\w{(@*]|`")
#: A folder of this computer that a variable or a command gives: `$HOME/x`, `$(mktemp -d)`.
_HERE = re.compile(r"\$(?:\{(?:HOME|PWD|TMPDIR|OLDPWD|RUNNER_TEMP|GITHUB_WORKSPACE)\}|(?:HOME|PWD|TMPDIR|OLDPWD)\b|\((?:mktemp|pwd)\b)")
#: A connection's address or settings, given as one word, that name this computer.
_LOCAL_DATABASE = re.compile(
    r"^\w+://([^/@]*@)?(localhost|127\.0\.0\.1|\[::1\])([:/?]|$)|(^|\s)host=(localhost|127\.0\.0\.1|/[^\s]*)(\s|$)"
    r"|^postgres(ql)?:///[^?]*$")
#: The settings a migration tool or a client reads its server's address from.
_ADDRESS_SETTING = re.compile(r"(\w+_)?(URL|URI|DSN|HOST|ENDPOINT|CONNECTION_STRING)|PGHOST", re.I)
_NAMES_A_DATABASE = re.compile(r"DATABASE|DB|PG|POSTGRES|SQL|DSN|MONGO", re.I)
_LOCAL_HOST = re.compile(r"(?<![\w.-])(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1?\]|::1)(?![\w.-])")
#: What stands for this computer's own address in a command that runs on another one, or after a tunnel to one is open.
_ELSEWHERE = "another-computer.invalid"


def _holes(text: str) -> str:
    """A word with `HOLE` for each part only the run can tell, and every other character as the program gets it."""
    return as_written(_SHELL_VARIABLE.sub(HOLE, text))


def names_this_computer(text: str) -> bool:
    """Whether an address or a connection's settings name this computer, or a database file on it."""
    if text == "::1" or _LOCAL_DATABASE.search(text) or text.startswith(("sqlite:", "duckdb:", "file:")):
        return True
    host = re.match(r"(?:[a-z][\w+.-]*://)?(?:[^/@]*@)?(\[[^\]]*\]|[^:/?]+)", text, re.I)
    return host is not None and is_this_computer(host.group(1).strip("[]"))


def _uses_a_local_server(env: Mapping[str, str]) -> bool:
    """Whether every server address the command is started with names this
    computer, a database's among them."""
    addresses = {name: value for name, value in env.items() if _ADDRESS_SETTING.fullmatch(name)}
    return any(_NAMES_A_DATABASE.search(name) for name in addresses) and all(
        names_this_computer(value) for value in addresses.values())


def as_elsewhere(words: Sequence[str], ports: Sequence[str] = ("*",)) -> list[str]:
    """A command's words with this computer's address as another one's: what
    `localhost` means where the command runs elsewhere, or through a tunnel."""
    if "*" in ports:
        return [_LOCAL_HOST.sub(_ELSEWHERE, word) for word in words]
    named = any(re.fullmatch(rf"(?:.*[:=])?(?:{'|'.join(map(re.escape, ports))})(?:[/?].*)?", word) for word in words) if ports else False
    return [_LOCAL_HOST.sub(_ELSEWHERE, word) for word in words] if named else list(words)


# ── HTTP programs ─────────────────────────────────────────────────────────

_CURL_DATA = ("-d", "--data", "--data-raw", "--data-binary", "--data-urlencode", "--data-ascii", "--json", "-F",
              "--form", "--form-string", "-T", "--upload-file")
_CURL_UPLOAD = frozenset({"-T", "--upload-file"})
_CURL_READS_FILE = frozenset({"-d", "--data", "--data-binary", "--data-ascii", "--json"})
_CURL_FORM = frozenset({"-F", "--form", "--form-string"})
#: What has curl send a mail, or run a command on an FTP or SSH server.
_CURL_ACTS = frozenset({"--mail-rcpt", "-Q", "--quote"})
_CURL_VALUE_FLAGS = frozenset({*_CURL_DATA, *_CURL_ACTS, *_words(
    "-H --header -u --user -o --output -A --user-agent -e --referer -b --cookie -c --cookie-jar -m --max-time -w --write-out --retry "
    "--retry-delay --retry-max-time -x --proxy --cacert --capath -E --cert --cert-type --key --key-type --connect-timeout --connect-to "
    "--resolve -r --range --oauth2-bearer --limit-rate -D --dump-header --url --url-query -X --request -K --config --max-redirs "
    "--unix-socket --abstract-unix-socket -C --continue-at --alt-svc --aws-sigv4 --ciphers --tls13-ciphers --crlfile --curves "
    "--dns-interface --dns-ipv4-addr --dns-ipv6-addr --dns-servers --doh-url --engine --etag-compare --etag-save --expect100-timeout "
    "--ftp-account --ftp-method -P --ftp-port --happy-eyeballs-timeout-ms --hostpubmd5 --hostpubsha256 --hsts --interface "
    "--keepalive-time --krb --libcurl --local-port --login-options --mail-auth --mail-from --max-filesize --netrc-file --noproxy "
    "--output-dir --parallel-max --pass --pinnedpubkey --preproxy --proto --proto-default --proto-redir -U --proxy-user --proxy-header "
    "--proxy-cacert --proxy-cert --proxy-key --proxy1.0 --pubkey --random-file --rate --request-target --sasl-authzid --service-name "
    "--socks4 --socks4a --socks5 --socks5-hostname -Y --speed-limit -y --speed-time --stderr --tls-max --tlsauthtype --tlspassword "
    "--tlsuser --trace --trace-ascii --trace-config --variable -z --time-cond")})


def _http_send(
    method: str, url: str, *, body: BodyFields | None, parts: tuple[CommandPart, ...], text: str | None = None,
) -> CommandSend | None:
    address = _holes(url)
    if not re.match(r"[a-z][a-z0-9+.-]*://", address, re.I) and not address.startswith(HOLE):
        address = f"http://{address}"
    if request_only_reads(method, address, body=body, text=text):
        return None
    return CommandSend(why=method, parts=parts)


def _form_fields(data: Sequence[tuple[str, str]]) -> BodyFields | None:
    """The fields of the form curl's data flags make, `-d a=1 -d b=2`; None for anything else, or a name given twice."""
    out: dict[str, str] = {}
    for flag, value in data:
        encodes = flag == "--data-urlencode"  # It encodes the text itself; the others send it as it is written.
        for part in [value] if encodes else value.split("&"):
            name, given, held = part.partition("=")
            if not given or name in out or not re.fullmatch(r"[\w.\[\]-]+", name):
                return None
            out[name] = held if encodes else unquote_plus(held)
    return out


#: A line of the file `curl -K` names: `url = "https://..."`, `-X POST`. A comment is none.
_CURL_SETTING = re.compile(r"\s*(?P<dashes>-?-?)(?P<name>\w[\w.-]*)(?:[ \t]*[=:][ \t]*|[ \t]+|$)(?:\"(?P<quoted>(?:\\.|[^\"\\])*)\"|(?P<bare>\S*))")


def _curl_config(text: str) -> list[str]:
    """The flags a file of curl's settings holds, as words of its command."""
    out = []
    for found in filter(None, map(_CURL_SETTING.match, text.splitlines())):
        out.append(f"{found['dashes'] or '--'}{found['name']}")
        if found["quoted"] is not None:
            out.append(kept(re.sub(r"\\(.)", lambda m: {"t": "\t", "n": "\n", "r": "\r", "v": "\v"}.get(m.group(1), m.group(1)), found["quoted"])))
        elif found["bare"]:
            out.append(kept(found["bare"]))
    return out


def _curl(args: Sequence[str], *, written: Mapping[str, str], stdin: str | None, read_file: ReadFile) -> CommandSend | None:
    """What curl sends, a request at a time: `--next` starts another."""
    at = next((i for i, a in enumerate(args[:-1]) if a in ("-K", "--config")), None)
    if at is not None:
        name = as_written(args[at + 1])
        text = stdin if name == "-" else written.get(name) or read_file(name)
        held = _curl_config(text or "")
        if held and not {"-K", "--config"} & set(held):
            return _curl([*args[:at], *held, *args[at + 2:]], written=written, stdin=stdin, read_file=read_file)
    at = next((i for i, a in enumerate(args) if a in ("--next", "-:")), None)
    if at is not None:
        sent = [one for part in (args[:at], args[at + 1:])
                if (one := _curl(part, written=written, stdin=stdin, read_file=read_file)) is not None]
        return CommandSend(sent[0].why, tuple(part for one in sent for part in one.parts)) if sent else None
    given, operands = _parsed(args, _CURL_VALUE_FLAGS)
    flags = dict(given)
    if "-K" in flags or "--config" in flags:
        return CommandSend(why="reads its request from a file", parts=(CommandPart("--config", "a file", shown=False),))
    if "--unix-socket" in flags or "--abstract-unix-socket" in flags:
        return None  # A server on this computer.

    def held(flag: str, value: str) -> str:
        """The text `-d @body.json` sends, where the same script writes `body.json` out or gives it as input."""
        if flag not in _CURL_READS_FILE or not value.startswith("@"):
            return value
        text = stdin if value == "@-" else written.get(value[1:])
        return value if text is None else text

    data = [(flag, held(flag, value)) for flag, value in given if flag in _CURL_DATA]
    urls = [value for flag, value in given if flag == "--url"] + operands
    method = flags.get("--request", flags.get("-X"))
    if method is None:
        if "-I" in flags or "--head" in flags:
            method = "HEAD"
        elif "-G" in flags or "--get" in flags or not data:
            method = "GET"
        else:
            method = "PUT" if any(flag in _CURL_UPLOAD for flag, _ in data) else "POST"
    # A value still in its flag's own `@` form names a file; a text that came from one may start with anything.
    raw = [value for flag, value in given if flag in _CURL_DATA]
    parts = tuple(
        CommandPart(flag, value, shown=not (value.startswith("@") and value == was or flag in _CURL_UPLOAD
                                            or flag in ("-F", "--form") and re.search(r"=[@<]", value) is not None))
        for (flag, value), was in zip(data, raw)
    )
    if _CURL_ACTS & set(flags):
        return CommandSend(why="acts on a mail or file server", parts=parts)
    text = _holes(data[0][1]) if len(data) == 1 and parts[0].shown else None
    body = json_fields(text) if text is not None else None
    if body is None and data and all(part.shown and flag not in _CURL_FORM for part, (flag, _) in zip(parts, data)):
        body = _form_fields([(flag, _holes(value)) for flag, value in data])
    return next((sent for url in urls or [HOLE]
                 if (sent := _http_send(method.upper(), url, body=body, parts=parts, text=text)) is not None), None)


_WGET_DATA = ("--post-data", "--body-data", "--post-file", "--body-file")
_WGET_VALUE_FLAGS = frozenset({*_WGET_DATA, *_words(
    "-O --output-document -o --output-file -a --append-output -P --directory-prefix -t --tries -T --timeout -w --wait --waitretry -U "
    "--user-agent --header --user --password --method -A --accept -R --reject -l --level -Q --quota --limit-rate -e --execute --referer "
    "--load-cookies --save-cookies --ca-certificate --certificate --private-key -D --domains -I -X -i --input-file -B --base --max-redirect "
    "--dns-timeout --connect-timeout --read-timeout --http-user --http-password --progress --restrict-file-names --cut-dirs")})


def _wget(args: Sequence[str]) -> CommandSend | None:
    given, urls = _parsed(args, _WGET_VALUE_FLAGS)
    data = [(flag, value) for flag, value in given if flag in _WGET_DATA]
    method = dict(given).get("--method") or ("POST" if data else "GET")
    parts = tuple(CommandPart(flag, value, shown=not flag.endswith("-file")) for flag, value in data)
    text = _holes(data[0][1]) if len(data) == 1 and parts[0].shown else None
    body = json_fields(text) if text is not None else None
    return next((sent for url in urls or [HOLE]
                 if (sent := _http_send(method.upper(), url, body=body, parts=parts, text=text)) is not None), None)


_HTTPIE_VALUE_FLAGS = _words(
    "-a --auth -A --auth-type -o --output -s --style -p --print --session --session-read-only --timeout --proxy --verify --cert --cert-key "
    "--max-redirects --response-charset --response-mime --format-options --pretty --raw --boundary --default-scheme --ssl --ciphers")
_HTTPIE_ITEM = re.compile(r"(?P<name>(?:\\.|[^=:@\\])*)(?P<by>==|:=@|:=|=@|=|@|:)(?P<value>.*)", re.S)


def _httpie(verb: str, args: Sequence[str], *, stdin: str | None, fed: str) -> CommandSend | None:
    given, words = _parsed(args, _HTTPIE_VALUE_FLAGS)
    flags = dict(given)
    if "--offline" in flags:
        return None  # It prints the request it would make.
    method = words.pop(0) if len(words) > 1 and re.fullmatch(r"[A-Za-z]+", words[0]) else None
    url, items = (words[0], words[1:]) if words else (HOLE, [])
    if url.startswith(":"):  # HTTPie's short form of an address on this computer.
        url = f"localhost{url if url[1:2].isdigit() else url[1:]}"
    read = [found for item in items if (found := _HTTPIE_ITEM.fullmatch(item)) is not None]
    data = [found for found in read if found["by"] not in ("==", ":")]
    parts = tuple(CommandPart("item", found.group(), shown="@" not in found["by"]) for found in data)
    if "--raw" in flags:
        parts = (*parts, CommandPart("--raw", flags["--raw"]))
    takes_input = not {"-I", "--ignore-stdin"} & set(flags) and "--raw" not in flags
    piped = takes_input and (stdin is not None or bool(fed))
    # A step has no terminal, so HTTPie takes its empty input for a body and posts it.
    posts = bool(parts) or piped or takes_input and verb in ("http", "https")
    body = {f["name"]: _holes(f["value"]) for f in data} if data and all(f["by"] == "=" for f in data) else None
    text = _holes(flags["--raw"]) if "--raw" in flags else stdin if piped else None
    body = json_fields(text) if text is not None and body is None else body
    return _http_send((method or ("POST" if posts else "GET")).upper(), url, body=body, parts=parts, text=text)


#: PowerShell's own programs for a request, by their full and their short names.
_WEB_CMDLETS = frozenset({"invoke-restmethod", "invoke-webrequest", "irm", "iwr"})


def _web_cmdlet(args: Sequence[str]) -> CommandSend | None:
    """What PowerShell's `Invoke-RestMethod -Method Post -Uri ... -Body ...` sends."""
    given: dict[str, str] = {}
    at = 0
    while at < len(args):
        name, colon, held = args[at].partition(":")
        if name.startswith("-") and len(name) > 1:
            taken = colon or at + 1 < len(args) and not re.match(r"-[A-Za-z]", args[at + 1])
            given[name.lower()] = held if colon else args[at + 1] if taken else ""
            at += 2 if taken and not colon else 1
        else:
            given.setdefault("-uri", args[at])
            at += 1

    def of(name: str, least: int) -> str | None:
        return next((v for k, v in given.items() if len(k) > least and name.startswith(k)), None)

    method, body, file = of("-method", 3) or of("-custommethod", 3), of("-body", 2), of("-infile", 3)
    parts = tuple(CommandPart(name, value, shown=name == "-Body") for name, value in (("-Body", body), ("-InFile", file)) if value is not None)
    text = _holes(body) if body is not None else None
    return _http_send(_holes(method or "GET").upper(), of("-uri", 1) or HOLE, body=json_fields(text) if text else None, parts=parts, text=text)


# ── What a program's words say ────────────────────────────────────────────

_READS, _WRITES = "reads", "writes"
#: Programs with deep command groups, whose words read in any place.
_CLOUD_WRITES = _words(
    "create delete update deploy set add remove import patch submit call publish send start stop restart enable disable undelete purge "
    "invoke execute resume suspend cancel move copy rename restore reset add-iam-policy-binding remove-iam-policy-binding set-iam-policy "
    "upload attach detach failover promote put post insert append replace rollback destroy edit assign approve reject close reopen merge "
    "comment reply archive trigger rerun retry scale grant revoke invite sync push write bulk terminate reboot drain pause transition "
    "notify run up down rm del redeploy finalize")
_CLOUD_READS = _words(
    "list ls show get describe view read tail logs log status info search find query download export wait diff inspect history validate "
    "lint test whoami version help open preview plan count exists head cat check display print dev local synth build serve")
_CLOUD_LOCAL = _words("config configure auth login logout components completion account")
#: Words that write in a program the tables know, beside those that do in any.
_MORE_WRITES = frozenset({*_CLOUD_WRITES, *_words(
    "new resize clone link transfer rotate regenerate generate-access-token apply exec ssh connect launch toggle deallocate mb mv cp "
    "pay capture finalize void confirm refund accept decline close-out mute unmute resolve unresolve bootstrap provision clear flush seed "
    "stamp upgrade downgrade migrate repair baseline undo clean refresh yank unpublish register open-port upsert")})
#: Words that read in a deep program the tables know. A build or a test runs on the service's own computers.
_DEEP_READS = (_CLOUD_READS - _words("build test serve dev local")) | _words("retrieve fetch pull browse ps explain what-if decrypt encrypt "
                                                                               "docs can-i current me summary schema login")
#: Of those, the ones that name a group as often, alone or as part of a word: `gcloud logging logs delete`.
_GROUP_NAMES = _words("logs log status history query search version plan preview export help schema docs current")
#: The exports that go to a bucket or a storage account: `gcloud sql export sql`, `az sql db export`.
_EXPORTS_THERE = re.compile(r"(sql|firestore|datastore|asset)( [\w-]+)? export\b")
#: Programs whose first word is always a group, `run` in `gcloud run services list` among them.
_GROUP_FIRST = frozenset({"gcloud", "az", "doctl", "ibmcloud", "oci"})


class _Deep(NamedTuple):
    """What one deep program's own words are: those that read beside
    `_DEEP_READS`, and the first words of what stays on this computer."""

    reads: str = ""
    here: str = "config auth login logout completion help version init"


_DEEP: dict[str, _Deep] = {
    "gcloud": _Deep("get-credentials print-access-token config-ssh tail-serial-port-output lint-condition access",
                    "config auth components completion init info version help topic feedback survey cheat-sheet docker"),
    "az": _Deep("query-text url", "login logout account extension upgrade bicep cloud config configure cache version find interactive feedback"),
    "doctl": _Deep("kubeconfig", "auth completion version"), "ibmcloud": _Deep("", "login logout config plugin target version help"),
    "oci": _Deep("", "session setup"), "stripe": _Deep("listen samples upcoming resources", "login logout config listen open version help completion"),
    "sf": _Deep("open display", "config alias plugins login autocomplete help version update"), "sfdx": _Deep("", "config alias plugins help"),
    "databricks": _Deep("list-runs", "configure auth completion version help"), "snow": _Deep("list-files", "connection init helpers"),
    "linear": _Deep("id title url", "auth config completion schema"), "jira": _Deep("serverinfo", "init completion man open login session"),
    "acli": _Deep("", "auth config completion"), "op": _Deep("inject signin signout", "signin signout inject update completion plugin"),
    "sentry-cli": _Deep("propose-version bundle-sources bundle-jvm explain inject", "login info update uninstall completions"),
    "circleci": _Deep("process pack source", "setup diagnostic config local update version completion"), "bk": _Deep("", "configure use init"),
    "argocd": _Deep("manifests resources context bcrypt", "login logout context version completion relogin"),
    "ecs-cli": _Deep("ps images", "configure local help"), "copilot": _Deep("package", "completion docs version help"),
    "neonctl": _Deep("connection-string cs", "auth login set-context completion init"), "neon": _Deep("connection-string cs", "auth set-context"),
    "pscale": _Deep("", "auth completion version signup"), "turso": _Deep("", "auth config dev update quickstart"),
    "hf": _Deep("scan-cache env papers", "auth cache env version login logout"),
    "huggingface-cli": _Deep("scan-cache env", "login logout env scan-cache delete-cache"),
    "twilio": _Deep("", "profiles plugins login config autocomplete help"), "shopify": _Deep("dev serve build package console generate init "
                                                                                             "typegen", "auth config plugins version help"),
    "launchdarkly": _Deep(), "ldcli": _Deep("toggle-status", "config login dev-server completion"),
    "wandb": _Deep("verify docker", "login offline online enabled disabled init docker server status verify"),
    "modal": _Deep("serve", "token profile config setup serve"),
}


def _verb_kind(op: str, reads: frozenset[str]) -> str:
    """Whether one of a command's words says that it reads or writes, as
    `list-services` and `hosting:clone` do by one of their own words."""
    if not re.fullmatch(r"[A-Za-z][\w:-]*", op):
        return ""
    pieces = [op, *re.split(r"[:_-]", op)[:1], *re.split(r":", op)[1:], *op.split("-")[1:][-1:]]
    if op.startswith("admin-"):
        pieces = [op[len("admin-"):].partition("-")[0]]
    return next((kind for piece in pieces for kind in (
        (_READS,) if piece in reads else (_WRITES,) if piece in _MORE_WRITES else ())), "")


def _deep_kind(verb: str, ops: Sequence[str]) -> str:
    """What a deep program's words say: the first that reads or writes does,
    past a word that names a group. `az` takes no words of its user's, so its
    last one is its verb: `az policy set-definition list`."""
    deep = _DEEP[verb]
    ops = [op for op in ops if op not in ("alpha", "beta")]
    # `az account show` works here, and `az account lock create` doesn't.
    if not ops or ops[0] in deep.here.split() and (verb != "az" or len(ops) < 3 and ops[-1] != "publish"):
        return _READS
    reads = _DEEP_READS | _words(deep.reads)
    if any(re.match(r"gs://|s3://", op) for op in ops) and "export" in ops or _EXPORTS_THERE.match(" ".join(ops)):
        return _WRITES  # An export to a bucket writes there.
    at = len(ops) - 1 if verb == "az" else 1 if verb in _GROUP_FIRST and len(ops) > 1 else 0
    verbs = reads | _MORE_WRITES - {"bulk"}  # `sf data export bulk` says how it exports.
    for i, op in enumerate(ops[at:at + 6], at):
        kind = _verb_kind(op, reads)
        if kind == _READS and _GROUP_NAMES & {op, *op.split("-")} and verbs & set(ops[i + 1:i + 3]):
            continue
        # `comment list` and `record-set list` name what they list.
        if kind == _WRITES and (op == "comment" or "-" in op and not _verb_kind(op.rpartition("-")[0], reads)) and verbs & set(ops[i + 1:i + 2]):
            continue
        if kind:
            return kind
    return ""


#: What the other programs' commands that only read, or change this computer
#: alone, are called: after no word (""), after a group (`rollout`), and after
#: any (`*`). `+` names the groups that need no words of their own, and `!`
#: what does something with no word after it. A `*` at a word's end stands for any ending.
_COMMANDS: dict[str, dict[str, str]] = {
    "gh": {
        "": "search status browse auth config completion alias extension co help copilot ext version licenses",
        "*": "view list status diff checks watch download checkout browse token verify get logs ls show trace lint export verify-asset "
             "item-list field-list set-default trusted-root", "repo": "clone gitignore license", "gist": "clone", "ruleset": "check",
        "codespace ports": "", "cs ports": "",
        "+": "pr issue run release workflow label secret variable cache codespace cs ssh-key gpg-key org project attestation preview at "
             "autolink deploy-key environment agent-task",
    },
    "glab": {
        "": "auth config completion alias help version check-update user", "*": "view list status diff checks watch download checkout browse "
        "get ports ls trace lint export artifact search contributors issues approvers", "repo": "clone archive", "stack": "save amend next prev first last "
        "list move", "changelog": "generate", "+": "mr issue ci pipeline pipe release label variable schedule snippet ssh-key token incident iteration "
        "milestone job cluster deploy-key securefile project",
    },
    "kubectl": {
        "": "get describe logs top version explain api-resources api-versions cluster-info diff wait events config completion options plugin "
            "kustomize help krew ns ctx neat tree stern who-can view-secret", "auth": "can-i whoami", "rollout": "status history",
        "apply": "view-last-applied", "argo": "version", "argo rollouts": "get list status version dashboard lint", "!": "apply",
    },
    "helm": {
        "": "list ls get status history show inspect template lint pull fetch search repo dependency dep dependencies package create version env "
            "completion verify plugin help diff registry", "secrets": "view dec decrypt enc encrypt edit",
    },
    "terraform": {
        "": "init plan validate fmt show output providers graph version get console login logout metadata help modules query",
        "state": "list show pull", "workspace": "list show select new",
    },
    "netlify": {
        "": "status dev open link unlink login logout logs watch recipes switch completion help build serve",
        "*": "list get dev build serve open", "+": "sites env functions blobs addons", "functions": "list create invoke serve build", "api": "list* get*",
        "dev": "exec",
    },
    "firebase": {
        "": "login logout use open serve emulators init help target experiments setup",
        "*": "list get log open access info sdkconfig profile indexes shell versions", "auth": "export", "ext": "export", "dataconnect": "sdk",
        "+": "projects apps functions config secrets hosting sites channel database settings instances firestore databases remoteconfig auth ext "
             "appdistribution testers groups",
    },
    "fly": {
        "": "status logs version doctor platform auth dig ping docs dashboard open help history releases incidents info settings",
        "*": "list ls show status", "config": "validate save env display", "sftp": "get find ls", "certs": "check", "image": "show",
        "+": "apps secrets scale machine machines m volumes ips regions checks orgs postgres pg db users redis storage tokens services mpg "
             "snapshots extensions ext wireguard",
        "apps": "releases", "volumes": "snapshots", "!": "scale launch",
    },
    "railway": {
        "": "status logs whoami list login logout link unlink open docs completion help version shell run", "variables": "", "variable": "list",
        "environment": "list",
    },
    "gsutil": {
        "": "ls cat stat du hash version help config signurl", "*": "get list",
        "+": "acl iam cors lifecycle web versioning logging label defacl retention notification requesterpays ubla bucketpolicyonly kms rpo pap "
             "autoclass defstorageclass",
    },
    "rclone": {
        "": "ls lsd lsf lsjson lsl cat size about check cryptcheck hashsum md5sum sha1sum config listremotes tree version help ncdu obscure "
            "completion selfupdate",
    },
    "vercel": {
        "": "dev build pull link unlink logs inspect list ls whoami login logout switch help init open telemetry", "*": "ls list inspect", "env": "pull",
        "domains": "price check", "teams": "switch", "integration": "open", "blob": "get", "+": "domains dns certs alias project projects target blob "
        "integration env teams crons cache", "!": "",
    },
    "heroku": {
        "": "logs status help version whoami login logout open local info plugins autocomplete git regions dashboard",
        "*": "info list ls get logs open status wait diagnose locks bloat outliers url schedules download vacuum-stats index-size "
             "index-usage cache-hit table-size docs plans services diff stacks errors types", "pg": "pull ps", "pg settings": "", "container": "login",
        "buildpacks": "search",
        "+": "apps ps config releases addons domains certs access members orgs pipelines spaces teams keys webhooks deliveries events stack "
             "features sessions labs drains notifications pg redis backups credentials buildpacks auth ci reviewapps",
    },
    "wrangler": {
        "": "dev types init build login logout whoami docs tail check telemetry complete setup", "*": "list ls get info tail status view export "
        "download describe dev", "d1": "create-migration", "d1 time-travel": "info", "d1 migrations": "create", "pages functions": "build", "deployments": "status",
        "+": "d1 kv kv:namespace kv:key key namespace r2 object bucket secret queues pages functions deployment deployments versions project "
             "hyperdrive vectorize workflows instances migrations consumer containers images dispatch-namespace ai cert mtls-certificate pipelines",
    },
    "supabase": {
        "": "start stop init status gen login logout link unlink services completion inspect help", "db": "reset start diff dump lint pull",
        "migration": "new list up down squash fetch", "functions": "serve new download", "projects": "api-keys", "test": "db new", "seed": "buckets",
        "storage": "ls", "sso": "show info", "vanity-subdomains": "check-availability", "*": "list get",
        "+": "secrets orgs branches domains network-bans network-restrictions postgres-config ssl-enforcement snippets encryption",
    },
    "pulumi": {
        "": "preview pre about config login logout whoami version new plugin schema gen-completion logs console help install convert org",
        "stack": "ls select output graph history export unselect", "package": "add new info gen-sdk get-schema get-mapping",
    },
    "cdk": {"": "synth synthesize list ls diff init doctor docs context metadata notices acknowledge ack version drift"},
    "sam": {"": "build validate init logs traces docs local", "list": "endpoints resources stack-outputs"},
    "eb": {"": "status health logs events list open printenv use tags", "config": "list get", "platform": "show list status", "!": "config"},
    "serverless": {
        "": "print package info logs metrics offline login logout config help plugin doctor dashboard dev create", "invoke": "local",
        "deploy": "list", "!": "invoke deploy",
    },
    "eas": {
        "": "whoami config login logout init diagnostics open help autocomplete credentials fingerprint", "*": "list view inspect info pull "
        "get", "project": "status", "+": "project build update submit env secret device channel branch webhook metadata account workflow deploy analytics",
        "!": "build update submit deploy",
    },
    "alembic": {"": "current history heads branches show check init revision merge edit list_templates"},
    "prisma": {"": "generate validate format studio init version debug introspect telemetry mcp", "migrate": "status diff", "db": "pull"},
    "drizzle-kit": {"": "generate check up studio introspect pull export drop"},
    "knex": {"": "init", "migrate": "make currentVersion status list", "seed": "make"},
    "sequelize-cli": {"": "init", "init": "config migrations models seeders", "migration": "generate create", "seed": "generate create",
                      "model": "generate create", "db": "", "db migrate": "status", "!": "db migrate"},
    "typeorm": {"": "init version help", "migration": "generate create show", "entity": "create", "subscriber": "create", "schema": "log"},
    "dbmate": {"": "new n status dump wait help"}, "flyway": {"": "info validate check version help init auth"},
    "dbt": {"": "compile parse ls list docs debug deps clean init show test source environment"},
    # Message queues, and the services a cluster keeps its settings, secrets and jobs in.
    "rpk": {"": "version help profile debug plugin generate", "*": "list ls describe consume info status health metadata",
            "+": "topic cluster group acl security registry schema transform connect redpanda"},
    "nats": {"": "context rtt latency help cheat errors schema sub subscribe", "*": "list ls info report view get subjects ping state watch history",
             "+": "stream str consumer con kv object obj server srv account auth"},
    "rabbitmqadmin": {"": "list show export help", "!": ""},
    "vault": {"": "status read list login help version print path-help", "kv": "get list", "kv metadata": "get", "policy": "list read fmt",
              "auth": "list help", "secrets": "list", "token": "lookup capabilities", "audit": "list", "lease": "lookup"},
    "consul": {"": "members info version catalog monitor validate help", "kv": "get export", "config": "list read", "acl": "",
               "acl token": "list read", "acl policy": "list read", "acl role": "list read", "intention": "list get check match"},
    "etcdctl": {"": "get version watch check help", "endpoint": "health status hashkv", "member": "list", "alarm": "list", "snapshot": "save status",
                "lease": "list timetolive", "user": "list get", "role": "list get"},
    "nomad": {"": "status version monitor validate plan ui help fmt", "*": "status inspect list info read logs fs history validate plan",
              "+": "job node alloc deployment acl namespace var eval operator server system volume service"},
    "flux": {"": "check get logs version tree trace diff export completion help stats events build"},
    "eksctl": {"": "get version info help completion"},
    "temporal": {"": "version help env config", "*": "list describe show count trace result query stack", "server": "start-dev",
                 "+": "workflow activity schedule task-queue operator batch"},
    "skopeo": {"": "inspect list-tags login logout help manifest-digest"},
    "crane": {"": "ls digest manifest config pull export catalog blob validate version auth completion help"},
    "oras": {"": "pull discover login logout version help resolve", "repo": "ls tags", "manifest": "fetch", "blob": "fetch"},
    "s3cmd": {"": "ls la get info du"}, "hcloud": {"": "version context completion help", "*": "list describe",
              "+": "server image ssh-key volume network firewall load-balancer floating-ip primary-ip certificate placement-group"},
}
for _same, _as in (("tofu", "terraform"), ("flyctl", "fly"), ("sls", "serverless"), ("sequelize", "sequelize-cli")):
    _COMMANDS[_same] = _COMMANDS[_as]
_COMMANDS["oc"] = {**_COMMANDS["kubectl"], "": f"{_COMMANDS['kubectl']['']} whoami project projects login logout status"}
_COMMANDS["terragrunt"] = {
    **_COMMANDS["terraform"], "": f"{_COMMANDS['terraform']['']} hclfmt render-json graph-dependencies output-module-groups find list",
    "run-all": "plan validate output show init providers",
}
_COMMAND_WORDS = {verb: {path: _words(words) for path, words in table.items()} for verb, table in _COMMANDS.items()}
#: Programs whose commands join their words with a colon: `env:set`.
_COLONS = frozenset({"netlify", "heroku", "firebase", "knex", "sequelize", "sequelize-cli", "typeorm", "eas"})
#: The flags that have a command change something though its words read, by its program and its first word.
_WRITING_FLAGS: dict[tuple[str, ...], frozenset[str]] = {
    ("railway", "variables"): _words("--set"), ("railway", "variable"): _words("--set"),
    ("eb", "tags"): _words("-a --add -d --delete -u --update"),
    **{(name, "init"): _words("-migrate-state --migrate-state -force-copy --force-copy") for name in ("terraform", "tofu", "terragrunt")},
}
#: Service programs' commands that change the project's own database here unless one of these says otherwise.
_ELSEWHERE_FLAGS = frozenset({"--linked", "--db-url", "--remote", "--project-ref"})


def _command_kind(verb: str, ops: Sequence[str]) -> str:
    """What the words of a program in `_COMMANDS` say, a group at a time."""
    table, path = _COMMAND_WORDS[verb], ""
    every, groups = table.get("*", frozenset()), table.get("+", frozenset())
    if verb in _COLONS:
        ops = [*ops[:1][0].split(":"), *ops[1:]] if ops else []

    def among(op: str, words: frozenset[str]) -> bool:
        return op in words or any(word.endswith("*") and op.startswith(word[:-1]) for word in words if "*" in word)

    for op in ops:
        if among(op, table.get(path, frozenset())) or path and among(op, every):
            return _READS
        here = f"{path} {op}".strip()
        if here not in table and op not in groups:
            return _WRITES if _verb_kind(op, frozenset()) else ""
        path = here
    return _WRITES if "!" in table and (path.rpartition(" ")[2] in table["!"] or not path and not table["!"]) else _READS


def _known_read(kinds: Sequence[str]) -> bool:
    """Whether a command only reads, by what each way to read its flags says."""
    return _READS in kinds and _WRITES not in kinds


# ── Copies ────────────────────────────────────────────────────────────────

#: What each program that copies calls a place on another computer, and its flags that take a value.
_PLACES: dict[str, tuple[str, frozenset[str]]] = {
    "scp": (r"[^/\\]+:|scp://", _words("-P -i -F -o -c -l -J -S -D -X")),
    "rsync": (r"[^/\\]+:|rsync://", _words("-e --rsh -f --filter --exclude --include --exclude-from --include-from --files-from "
                                                            "--port --timeout --contimeout --bwlimit --chmod --chown --out-format --log-file "
                                                            "--partial-dir --backup-dir --suffix --password-file --rsync-path --max-size -T -B")),
    "gsutil": (r"gs://|s3://", _words("-h -o -u -J -s -a -z -x -L -c")), "rclone": (r":?[\w-]+:", _VALUE_FLAGS["rclone"]),
    "aws": (r"s3://", _VALUE_FLAGS["aws"]), "kubectl": (r"[^/\\]*[^/\\:]:|[\w.-]+/[\w.-]+:", _VALUE_FLAGS["kubectl"]),
    "gcloud": (r"(gs|s3)://|[^/\\]+:", _VALUE_FLAGS["gcloud"] | _words("--content-type --cache-control --storage-class")),
    "az": (r"https?://", _VALUE_FLAGS["az"]), "databricks": (r"dbfs:/|/Volumes/", _VALUE_FLAGS["databricks"]),
    "snow": (r"@|snow://", _VALUE_FLAGS["snow"]), "supabase": (r"ss://", _VALUE_FLAGS["supabase"]), "s5cmd": (r"s3://", _words("--endpoint-url")),
    "azcopy": (r"https?://", _words("--from-to")), "turso": (r"\w+:", frozenset()),
}


def _is_elsewhere(verb: str, place: str) -> bool:
    """Whether a copy's place is on another computer. `h:/x` is, but for a drive of Windows' own."""
    return re.match(_PLACES[verb][0], place) is not None and not (sys.platform == "win32" and re.match(r"[A-Za-z]:[\\/]", place))


def _copies_out(verb: str, args: Sequence[str], *, skip: int = 0) -> bool:
    """Whether a copy, whose words past the first `skip` name its places, ends
    on another computer. The last place says so. One only the run can tell
    counts as another computer, unless the copy starts from one."""
    takes = _PLACES[verb][1]
    given, places = [], []  # type: list[str], list[str]
    at = 0
    while at < len(args):
        word, last = args[at], at + 1 == len(args)
        if word.startswith("-") and len(word) > 1:
            known = word in takes or "=" in word or word in _ALONE or re.fullmatch(
                r"-[a-zA-Z]{2,}|--(no-\w+|delete|recursive|dry-?run)", word)
            if word in takes and not last:
                at += 1
            elif not known and not last and not args[at + 1].startswith("-"):
                given.append(args[at + 1])  # A flag's value, or a place after a flag that takes none.
                at += 1
        else:
            places.append(word)
        at += 1
    places = places[skip:]
    if len(places) < 2:
        places += [word for word in given if len(places) == 0 or _is_elsewhere(verb, word) or _UNREAD.search(word)]
    if not places:
        return True
    if _is_elsewhere(verb, places[-1]):
        return True
    if not _UNREAD.search(places[-1]) or _HERE.match(places[-1]):
        return False
    return not any(_is_elsewhere(verb, place) for place in places[:-1])


# ── Service programs ──────────────────────────────────────────────────────

_GH_API_FLAGS = _words("-f -F --field --raw-field -X --method --input -H --header -q --jq -t --template --hostname --cache -p --preview --form")


def _gh(verb: str, args: Sequence[str], *, stdin: str | None, read_file: ReadFile) -> CommandSend | None:
    ops = _operands(verb, args)
    if ops[:1] == ["api"]:
        return _gh_api(args[args.index("api") + 1:], stdin=stdin, read_file=read_file)
    if _known_read([_command_kind(verb, words) for words in _readings(verb, args)]) or "--list" in args and ops[:2] == ["issue", "develop"]:
        return None
    if len(ops) > 1 and f" {ops[0]} " not in f" {' '.join(_COMMANDS[verb]['+'].split() + list(_COMMANDS[verb]))} " and ops[1] in _CLOUD_READS:
        return None  # An extension's own command.
    if ops[:2] == ["repo", "sync"] and len(ops) == 2:
        return None  # It brings this computer's copy up to date.
    given, _ = _parsed(args, _TEXT_FLAGS | _words(
        "-F --body-file --notes-file -R --repo -H --head -B --base -a --assignee -l --label -r --reviewer"), equals=True)
    parts = [CommandPart(flag, value, shown=flag not in ("-F", "--body-file", "--notes-file"))
             for flag, value in given if flag in _TEXT_FLAGS and value or flag in ("-F", "--body-file", "--notes-file")]
    parts += [CommandPart(flag, "the commits' text", shown=False)
              for flag in ("--fill", "--fill-first", "--fill-verbose", "--generate-notes") if flag in args]
    return CommandSend(why=" ".join(ops[:2]), parts=tuple(parts))


def _gh_api(args: Sequence[str], *, stdin: str | None, read_file: ReadFile) -> CommandSend | None:
    given, ops = _parsed(args, _GH_API_FLAGS, equals=True)
    flags = dict(given)

    def field(flag: str, value: str) -> str:
        """The field `-F query=@q.graphql` sends, with the file's text where the check has it. `-f` sends the `@` as it is."""
        name, _, file = value.partition("=@")
        text = None if flag not in ("-F", "--field") or not file else stdin if file == "-" else read_file(as_written(file))
        return value if text is None else f"{name}={kept(text)}"

    fields = [field(flag, value) for flag, value in given if flag in ("-f", "-F", "--field", "--raw-field", "--form")]
    parts = tuple(CommandPart("field", value, shown="=@" not in value) for value in fields)
    if "--input" in flags:
        parts = (*parts, CommandPart("--input", flags["--input"], shown=False))
    if "graphql" in ops:
        queries = [value.partition("=")[2] for value in fields if value.startswith("query=")]
        if queries and all(graphql_only_reads(_holes(q)) and not q.startswith("@") for q in queries):
            return None
        return CommandSend(why="GraphQL", parts=parts)
    method = _holes(flags.get("--method", flags.get("-X")) or ("POST" if parts else "GET")).upper()
    return None if method in SAFE_METHODS else CommandSend(why=method, parts=parts)


#: The commands of the AWS program that are no operation of a service, and only read, sign in or work something out here.
_AWS_HERE = _words("ls presign wait tail login start-live-tail update-kubeconfig generate-db-auth-token generate-db-connect-auth-token "
                   "generate-db-connect-admin-auth-token")
#: The flags an AWS command gives the SQL it runs in.
_AWS_SQL = ("--query-string", "--sql", "--sqls", "--statement")


def _aws(args: Sequence[str], *, sql_reads: SqlReads) -> CommandSend | None:
    ops = _operands("aws", args)
    if len(ops) < 2 or ops[0] in ("configure", "sso", "help") or _readings("aws", args)[0][-1:] == ["help"]:
        return None
    if ops[0] == "s3" and ops[1] in ("cp", "sync"):
        # A download writes a file here; an upload, or a copy between buckets, writes there.
        if len(ops) == 3 and ops[2].startswith("s3://") and "-" in args[args.index(ops[2]):]:
            return None  # `aws s3 cp s3://bucket/key -` prints the file.
        return CommandSend(why=f"s3 {ops[1]}") if _copies_out("aws", args, skip=2) else None
    said = _values(args, *_AWS_SQL)
    if said and ops[0] != "logs" and re.search(r"(query|statement)(-execution)?$", ops[1]):
        reads = all(sql_reads(as_written(text)) for _, text in said)
        return None if reads else CommandSend(why="SQL", parts=tuple(CommandPart(flag, text) for flag, text in said))
    operation = "".join(word[:1].upper() + word[1:] for word in ops[1].split("-"))
    if ops[0] in ("bedrock-runtime", "sts") or ops[1] in _AWS_HERE or aws_operation_reads(operation):
        return None
    if ops[:2] == ["lambda", "invoke"] and _value(args, "--invocation-type") == "DryRun":
        return None  # It only checks that the caller may run the function.
    return CommandSend(why=" ".join(ops[:2]))


#: A Kubernetes context a local cluster makes, by the name its tool gives it.
_LOCAL_CLUSTER = re.compile(r"(kind|k3d|k3s|minikube|colima|microk8s|crc)([-_].*)?|docker-desktop|docker-for-desktop"
                            r"|rancher-desktop|orbstack|podman-desktop")
#: Docker's own names for the one on this computer.
_LOCAL_DOCKER = re.compile(rf"default|desktop-(linux|windows)|rootless|{_LOCAL_CLUSTER.pattern}")
#: The commands that make or start one, after which `kubectl` with no context acts on it.
_STARTS_CLUSTER = frozenset({("kind", "create"), ("minikube", "start"), ("k3d", "cluster"), ("colima", "start")})

#: Words that copy between places, where the last one says which way.
_COPIES = frozenset({"cp", "copy", "mv", "rsync", "scp"})
#: The ones clear enough to hand a saved credential to a program no table knows.
_SAYS_IT_READS = _words("list ls show get describe view read tail logs status info search find query download export count whoami pull fetch "
                        "diff check validate history")
#: Database tools that copy data out, and those that load it.
_DUMPS = _words("pg_dump pg_dumpall pg_isready mysqldump mariadb-dump mongodump mongoexport")
_MONGO_LOAD_FLAGS = _words("-h --host --port -u --username -p --password --authenticationDatabase --authenticationMechanism -d --db -c --collection "
                           "--uri --config --nsInclude --nsExclude --nsFrom --nsTo --dir --file --type -f --fields --fieldFile --mode --upsertFields")
_LOADS: dict[str, frozenset[str]] = {
    "pg_restore": _words("-d --dbname -F --format -f --file -I --index -j --jobs -L --use-list -n --schema -N --exclude-schema -P --function "
                         "-S --superuser -t --table -T --trigger --section -h --host -p --port -U --username --role"),
    "mysqlimport": _words("-h --host -P --port -u --user -S --socket --protocol --default-character-set --defaults-file --defaults-extra-file"),
    "mongorestore": _MONGO_LOAD_FLAGS, "mongoimport": _MONGO_LOAD_FLAGS,
}
#: Programs that cut a release: push a tag, publish a package, post its notes. Any of the words, or any run at all.
_RELEASES: dict[str, frozenset[str]] = {
    "semantic-release": frozenset(), "release-it": frozenset(), "np": frozenset(), "release-please": frozenset(),
    "goreleaser": _words("release publish continue"), "release-plz": _words("release release-pr"),
    "auto": _words("shipit release canary latest next"),
}
#: What keeps a release on this computer.
_RELEASE_STAYS = frozenset({"--snapshot", "--skip-publish", "--skip=publish", "--print", "-d", "--noop"})
#: Commands that open a way from an address on this computer to another one's
#: server. What goes through it later looks as if it stays here, so opening it
#: asks, unless a script does nothing with it but read.
_OPENS_A_WAY = frozenset({
    ("kubectl", "port-forward"), ("kubectl", "proxy"), ("fly", "proxy"), ("flyctl", "proxy"), ("cloud-sql-proxy",),
    ("cloud_sql_proxy",), ("pscale", "connect"), ("heroku", "ps:forward"), ("tsh", "proxy"),
})
#: The one word that says a program no table knows sends. Any other word needs a group before it, as `issue create`.
_ONE_WORD_SENDS = frozenset({"deploy", "publish", "upload", "push"})
#: Programs that build and run things on this computer, whatever their words say.
_LOCAL_PROGRAMS = _words(
    "npm pnpm yarn bun deno node uv pip pip3 poetry pdm hatch conda mamba cargo go brew apt apt-get gem bundle rails rake mix composer php "
    "make gmake just task nx turbo docker docker-compose podman kind minikube colima k3d nerdctl systemctl launchctl pm2 django-admin "
    "manage.py jupyter pre-commit tmux screen osascript defaults createdb dropdb pg_ctl initdb mysqladmin sqlite3 duckdb asdf mise nvm "
    "pyenv direnv hg svn jj gt vagrant packer ansible-galaxy cmake ninja bazel gradle mvn dotnet swift xcodebuild xcrun pod flutter adb celery "
    "tar zip unzip openssl ssh-keygen gpg "
    # What takes a file or a pattern, which may be named for anything.
    "ls cat cp mv rm mkdir rmdir touch ln tree du df head tail wc sort uniq cut tr sed gsed awk gawk grep egrep fgrep rg ag ack fd find tee "
    "diff cmp patch file stat chmod chown which whereis type command man less more date sleep kill pkill killall ps top lsof open pbcopy "
    "printf echo read jq yq xmllint bat code vim vi nano ruby perl tsx ts-node time watch wait basename dirname realpath readlink seq xargs "
    "exit return trap source . local declare unset shift function for while if case python py pytest ruff mypy black eslint prettier tsc "
    "vitest jest playwright git-lfs shellcheck")

#: The words with which some of them do something elsewhere all the same.
_SENDS_BY_WORDS: dict[str, re.Pattern[str]] = {
    "packer": re.compile(r"build\b"),
    "ansible-galaxy": re.compile(r"((role )?(import|delete|setup)|collection publish)\b"),
    "xcrun": re.compile(r"(\S+ )*?(notarytool submit|altool (\S+ )*?--(upload-(app|package)|notarize-app))\b"),
    "celery": re.compile(r"(call|purge|control)\b"),
}
#: The builders of Packer's that make an image on this computer.
_PACKS_HERE = re.compile(r"docker|virtualbox-\w+|vmware-\w+|parallels-\w+|hyperv-\w+|utm-\w+|qemu|vagrant|lxc|lxd|tart|null|file")

#: The commands that change what a package's registry holds.
_PUBLISH: dict[str, frozenset[str]] = {name: _words(words) for name, words in {
    "npm": "publish unpublish deprecate dist-tag owner access token team org hook star unstar", "pnpm": "publish", "yarn": "publish",
    "bun": "publish", "deno": "publish", "uv": "publish", "poetry": "publish", "pdm": "publish", "hatch": "publish", "flit": "publish",
    "cargo": "publish yank owner", "gem": "push yank owner", "twine": "upload register", "pod": "trunk", "flutter": "", "dart": "",
    "mix": "hex.publish", "jsr": "publish", "vsce": "publish unpublish", "nerdctl": "push", "docker-compose": "push",
}.items()}
#: Those of their own words that only look: `npm owner ls`.
_PUBLISH_READS = _words("ls list get info me")
#: Two words that publish, for the programs whose first one isn't enough.
_PUBLISH_PAIRS = frozenset({
    ("yarn", "npm", "publish"), ("flutter", "pub", "publish"), ("dart", "pub", "publish"), ("dotnet", "nuget", "push"),
    ("dotnet", "nuget", "delete"), ("yarn", "npm", "tag"),
})
#: The address a package goes to, where a flag or a setting names it.
_REGISTRY_FLAGS = ("--registry", "--repository-url", "--publish-url", "--publish-registry", "--index-url", "--source", "-s", "--host")
_REGISTRY_SETTINGS = _words("npm_config_registry NPM_CONFIG_REGISTRY TWINE_REPOSITORY_URL UV_PUBLISH_URL YARN_NPM_REGISTRY_SERVER")
#: Build tools' tasks that publish, wherever they stand among the others.
_PUBLISH_TASKS: dict[str, re.Pattern[str]] = {
    "gradle": re.compile(r"(:?[\w-]+:)*(publish(?!ToMavenLocal)\w*|uploadArchives|closeAndRelease\w*)"),
    "mvn": re.compile(r"(\S+:)?deploy(-file)?|release:(perform|prepare)"),
}
_PUBLISH_TASKS["gradlew"], _PUBLISH_TASKS["mvnw"] = _PUBLISH_TASKS["gradle"], _PUBLISH_TASKS["mvn"]

#: Migration tools that change the database the project's own settings name.
_MIGRATIONS = _words("alembic prisma drizzle-kit knex sequelize-cli sequelize typeorm dbmate flyway dbt")
#: The files that give a migration tool its server, and what in one says the address comes from elsewhere.
_MIGRATION_SETTINGS = {
    "knex": ("knexfile.js", "knexfile.ts", "knexfile.cjs", "knexfile.mjs"), "drizzle-kit": ("drizzle.config.ts", "drizzle.config.js"),
}
#: What has an `env.py` of Alembic's take its server from elsewhere than `alembic.ini`, and what has it take that one.
_OWN_SERVER = re.compile(
    r"set_(?:main|section)_option|environ|getenv|settings|create_(?:async_)?engine\(|\burl\s*=(?!\s*(?:config\.|url\b))"
    r"|sqlalchemy\.url['\"]\s*(?:\]\s*=|:)|(?<!sqlalchemy)\.engine\b"
    r"|^[ \t]*from[ \t]+(?!(?:alembic|sqlalchemy|logging)\b)[\w.]+[ \t]+import[ \t]+(?:\([^)]*?|[^\n(]*?)(?:engine|ur[il]|dsn|config)", re.M | re.I)
_TAKES_THE_FILES = re.compile(r"engine_from_config|get_main_option|get_section")
_FROM_THE_ENVIRONMENT = re.compile(r"process\.env|import\.meta\.env")

_SQL_TAKES: dict[str, frozenset[str]] = {name: _words(flags) for name, flags in {
    "psql": "-c --command -d --dbname -f --file -F --field-separator -h --host -L --log-file -o --output -p --port -P --pset -R "
            "--record-separator -T --table-attr -U --username -v --set --variable",
    "mysql": "-e --execute -h --host -P --port -u --user -D --database -S --socket --defaults-file --defaults-extra-file --protocol "
             "--default-character-set",
    "snowsql": "-q --query -f --filename -a --accountname -u --username -d --dbname -s --schemaname -r --rolename -w --warehouse -c --connection "
               "-o --option --config",
    "sqlcmd": "-Q -q -i -o -S -U -P -d -v -s -W -t -l", "clickhouse-client": "-q --query -h --host --port -u --user --password -d --database "
    "--queries-file -f --format", "trino": "--execute -f --file --server --catalog --schema --user --output-format",
    "bq": "--project_id --dataset_id --location --format --credential_file --max_rows -n", "cqlsh": "-e --execute -f --file -u --username -p "
    "--password -k --keyspace", "snow": "-q --query -f --filename -c --connection --format --database --schema --role --warehouse",
}.items()}
_SQL_TAKES["mariadb"], _SQL_TAKES["clickhouse"] = _SQL_TAKES["mysql"], _SQL_TAKES["clickhouse-client"]
_SQL_TEXT = _words("-c --command -e --execute -q -Q --query")
#: Snowflake's `-c` names one of the user's saved connections.
_NAMES_A_CONNECTION = {name: frozenset({"-c"}) for name in ("snowsql", "snow")}
#: Programs that run SQL, or a database's own script, from their words or their input.
SQL_PROGRAMS = frozenset({*_SQL_TAKES, "mongosh", "mongo", "redis-cli"})
_SQL_FILES = _words("-f --file --filename -i --queries-file")
_SQL_HOSTS = ("-h", "--host")
#: The database programs that talk to this computer when they are told of no server, with the settings that tell them of one.
_HERE_BY_DEFAULT: dict[str, frozenset[str]] = {
    **{name: _words("PGHOST PGHOSTADDR PGSERVICE") for name in ("psql", "pg_restore")},
    **{name: _words("MYSQL_HOST") for name in ("mysql", "mariadb", "mysqlimport")},
    **{name: frozenset() for name in ("mongorestore", "mongoimport", "clickhouse-client", "clickhouse")},
}
#: The flags that name a file or a saved entry which may give a server.
_NAMES_SETTINGS = _words("--login-path --defaults-file --defaults-extra-file --defaults-group-suffix --connection --config --config-file")
#: The flags that point a local program at a server elsewhere.
_SERVER_FLAGS: dict[str, tuple[str, ...]] = {
    "docker": ("-H", "--host"), "docker-compose": ("-H", "--host"), "podman": ("--url",), "nerdctl": ("-H", "--host"),
    "systemctl": ("-H", "--host"), "mysqladmin": ("-h", "--host"), "createdb": ("-h", "--host"), "dropdb": ("-h", "--host"),
}
_DOCKERS = frozenset({"docker", "docker-compose", "podman", "nerdctl"})
_SERVER_READS = _words("ps images stats top events port is-active is-enabled list-units ping processlist extended-status variables config df system")
_DOCKER_GROUPS = _words("compose container image volume network system service node stack context")

#: What a command on another computer may run and only look: these programs, and these words of the others.
_REMOTE_LOOKS = _words(
    "cat ls head tail grep egrep fgrep zgrep zcat less more wc sort uniq cut tr df du free uptime ps top who w whoami id uname printenv echo "
    "printf stat file readlink realpath basename dirname md5sum sha256sum sha1sum cksum lsof ss netstat vmstat iostat nproc lscpu lsblk pwd "
    "which type command test [ true false jq yq pgrep cd column tree diff cmp exit export getent groups arch sleep last nslookup dig host "
    "ping traceroute locale findmnt rg read done fi esac tac nl od xxd strings")
_REMOTE_WORDS: dict[str, frozenset[str]] = {name: _words(words) for name, words in {
    "systemctl": "status show cat is-active is-enabled is-failed list-units list-timers list-unit-files get-default",
    "docker": "ps logs images stats inspect top version info port diff events", "podman": "ps logs images stats inspect top version info",
    "git": "status log diff show rev-parse describe ls-files blame shortlog ls-remote cat-file", "supervisorctl": "status tail",
    "pm2": "list ls status logs show", "crontab": "-l", "launchctl": "list print", "brew": "list info", "pip": "list show freeze",
    "npm": "ls list view", "apt": "list show", "dpkg": "-l -L -s --list", "rpm": "-q -qa -qi", "ufw": "status", "nginx": "-t -T -v -V",
}.items()}
#: The flags that have a program that looks change something, and `git branch`'s that don't.
_CHANGES = {
    "find": _words("-delete -exec -execdir -ok -okdir -fprint -fprintf -fls"), "sort": _words("-o --output"),
    "journalctl": _words("--rotate --flush --sync --relinquish-var"), "dmesg": _words("-C -c --clear --read-clear"), "tree": _words("-o"),
    "date": _words("-s --set"), "tail": frozenset(), "ss": _words("-K --kill"),
}
#: The flags of a `tar` that only prints, and the programs that pack a file in its place, or print it packed with `-c`.
_TAR_READS = _words("-c -t -z -j -J -v -h -p -P -f -C -X --create --list --gzip --xz --zstd --verbose --file --directory --exclude --exclude-from")
_PACKS = _words("gzip gunzip pigz bzip2 xz zstd")
_SSH_VALUE_FLAGS = _words("-B -b -c -D -E -e -F -I -i -J -L -l -m -O -o -p -Q -R -S -W -w")
#: The hosts that only greet an SSH sign-in: `ssh -T git@github.com`.
_GREETS = re.compile(r"git@(github\.com|gitlab\.[\w.]+|bitbucket\.org|ssh\.dev\.azure\.com|[\w.-]*gitlab[\w.-]*)")

_MAIL_AND_SHELLS = _words("ssh sftp ftp lftp mail mailx sendmail mutt neomutt msmtp swaks telnet nc ncat netcat socat websocat wscat grpcurl "
                          "mosh send-mailmessage")
#: What `sftp` is told in a batch and changes nothing there.
_SFTP_READS = _words("get reget mget ls dir cd pwd df lls lcd lpwd lmkdir lumask progress help ? version bye exit quit")
#: The methods of a gRPC service that only read, by the first word of their name.
_GRPC_READS = re.compile(r"(?:.*[./])?(Get|List|Describe|Search|Query|Find|Read|Watch|Check|Lookup|Count|BatchGet|Fetch|Stream|Ping|Health)[A-Z]?\w*")
_REDIS_READS = _words(
    "get mget keys scan ping info ttl pttl type exists strlen hget hgetall hkeys hvals hlen hscan hrandfield lrange llen smembers scard "
    "sismember smismember srandmember sinter sunion sdiff sscan zrange zscore zmscore zcard zscan zrangebyscore zrevrangebyscore zrangebylex "
    "xrange xrevrange xlen xpending dbsize time lindex lpos hexists hmget hstrlen zcount zlexcount zrank zrevrank zrevrange getrange getbit "
    "bitcount bitpos pfcount randomkey lastsave role echo dump expiretime pexpiretime geopos geodist geohash geosearch sort_ro subscribe "
    "psubscribe monitor json.get json.mget json.type ft.search ft.info ft._list ts.get ts.range ts.info command")
#: Redis commands whose next word decides.
_REDIS_GROUPS = {name: _words(words) for name, words in {
    "client": "list getname id info", "memory": "usage stats doctor malloc-stats", "object": "encoding idletime freq refcount help",
    "xinfo": "stream groups consumers", "slowlog": "get len", "config": "get", "cluster": "info nodes slots shards keyslot myid links",
    "latency": "latest history doctor graph", "acl": "list whoami users getuser cat", "script": "exists", "pubsub": "channels numsub numpat",
    "module": "list", "function": "list stats dump",
}.items()}
_REDIS_LOOKS = frozenset({"--scan", "--bigkeys", "--memkeys", "--hotkeys", "--stat", "--latency"})
_REDIS_TAKES = _words("-h -p -s -a --user --pass -u -n -r -i -x --pattern --count -d -D")
#: What a MongoDB script may call and change nothing.
_MONGO_READS = _words(
    "find findOne aggregate count countDocuments estimatedDocumentCount distinct getIndexes getIndexKeys stats dataSize storageSize totalSize "
    "totalIndexSize explain limit sort skip project projection toArray forEach map filter reduce pretty getCollectionNames getCollectionInfos "
    "getCollection getSiblingDB getDB getName getMongo listCollections listDatabases getDBNames hello isMaster serverStatus version hostInfo "
    "printjson print tojson toString hasNext next itcount size hint batchSize readPref maxTimeMS allowDiskUse collation comment stringify parse "
    "join length keys values entries slice includes push concat split trim toISOString getTime getTimestamp valueOf log isCapped "
    "getShardDistribution currentOp getProfilingStatus getReplicationInfo status conf config watch latencyStats validate match")
_MONGO_COMMANDS = re.compile(r"\.(?:runCommand|adminCommand)\(\s*(?:\{\s*)?['\"]?(\w+)")
_MONGO_COMMAND_READS = _words("ping hello isMaster buildInfo serverStatus dbStats collStats listCollections listDatabases listIndexes count "
                              "distinct find getParameter hostInfo connectionStatus replSetGetStatus top usersInfo rolesInfo explain getLog")

#: Test programs. One that is told of a server on another computer acts on it.
_TESTS = _words("pytest unittest nose2 playwright cypress jest vitest mocha ava newman k6 locust behave robot rspec cucumber wdio testcafe "
                "nightwatch artillery bruno bru hurl schemathesis tavern-ci tox nox")
_REMOTE_SERVER = re.compile(r"\b(?:https?|wss?)://(?![^/\s]*(?:\.invalid|\.test|\.localhost)\b)[^\s'\"]+", re.I)
_NOT_THE_TESTED = re.compile(
    r"(PIP|UV|NPM|npm|YARN|HF|OTEL|SENTRY|CODECOV|COVERALLS|BUILDKITE|GITHUB|CI|HTTPS?_PROXY|https?_proxy|NO_PROXY)(_\w+)?|\w*DSN", re.A)
_NOT_THE_TESTED_FLAGS = re.compile(r"--?(index-url|extra-index-url|registry|proxy|reporter\S*|k|m|g|grep|t|testNamePattern|coverage-\S*)(=.*)?$")

#: Programs of message queues whose flags say what they do, with those that only look. One with none always sends.
_LOOKS_BY_FLAG: dict[str, frozenset[str]] = {
    **{name: _words("-C -G -L -Q") for name in ("kcat", "kafkacat")}, "kafka-topics": _words("--list --describe"), "kafka-configs": _words("--describe"),
    "kafka-consumer-groups": _words("--list --describe"), "kafka-acls": _words("--list"), "kafka-console-producer": _words("--version"),
    "kafka-delete-records": _words("--version"), "kafka-reassign-partitions": _words("--list --verify --generate"),
    "mosquitto_pub": _words("--version"), "amqp-publish": _words("-?"),
}
_LOOKS_BY_FLAG.update({f"{name}.sh": flags for name, flags in _LOOKS_BY_FLAG.items() if name.startswith("kafka-")})
#: Where those programs, and the ones a cluster keeps its settings in, are told of their server.
_QUEUE_SERVERS = (
    "-b", "--bootstrap-server", "--broker-list", "--bootstrap-servers", "--brokers", "-h", "--host", "-H", "-s", "--server", "--url",
    "-address", "--address", "-http-addr", "--http-addr", "--endpoints",
)
_TELLS_ITS_SERVER = frozenset({*_LOOKS_BY_FLAG, *_words("rpk nats rabbitmqadmin vault consul etcdctl nomad temporal")})

#: Every program a table here knows: one of these that `command_sends` finds
#: nothing for only reads, so it may be handed a saved connection's credential.
KNOWN_PROGRAMS = frozenset({
    "curl", "wget", "wget2", "http", "https", "xh", "xhs", "aws", "scp", "rsync", "ansible", "ansible-playbook", *_WEB_CMDLETS,
    *_SERVER_FLAGS, *_DEEP, *(_COMMANDS), *_MAIL_AND_SHELLS, *SQL_PROGRAMS, *_MIGRATIONS, *_DUMPS, *_LOADS, *_LOOKS_BY_FLAG,
})
#: Those of them that reach another computer in all they do.
SERVICE_PROGRAMS = KNOWN_PROGRAMS - _LOCAL_PROGRAMS


# ── SQL and other databases ───────────────────────────────────────────────

#: What psql does for itself, a line at a time: it describes, or sets how it prints.
_PSQL_LOOKS = re.compile(
    r"^[ \t]*\\(d\w*\+?|l\+?|z|conninfo|timing|x|pset|echo|q|a|t|H|c|connect|set|encoding|sf\+?|sv\+?|o(?![ \t]*\|))(?!\w)[^\n]*$",
    re.M | re.I)
#: What psql hands to a program, and the statements it makes of a query's rows.
_PSQL_RUNS = re.compile(r"\\(gexec\b|[og]\w*[ \t]*\|)", re.I)
#: A table or a query copied to a file here, or to the program's output.
_COPIES_OUT = re.compile(
    r"\\?\bcopy\s+(\(.*?\)|[\w.\"]+(\s*\([^)]*\))?)\s+to\s+stdout\b[^;\n]*"
    r"|^[ \t]*\\copy\s+(\((?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*\)|[\w.\"]+(\s*\([^)\n]*\))?)\s+to\b(?![^\n]*\bprogram\b)[^\n]*$",
    re.I | re.S | re.M)
#: The flags that have a BigQuery query keep its answer in a table, or run again later.
_BQ_KEEPS = frozenset({"destination_table", "append_table", "replace", "schedule"})


def _statements_read(text: str, *, sql_reads: SqlReads) -> bool:
    """Whether what a SQL program is given only reads, psql's own commands and `COPY ... TO STDOUT` included."""
    text = re.sub(r"(?<=\s)\\\\(?=\s)", "\n", as_written(text))  # psql reads what follows `\\\\` as another line.
    if _PSQL_RUNS.search(text):
        return False
    copied = [m.group(1) or m.group(3) for m in _COPIES_OUT.finditer(text)]
    rest = _PSQL_LOOKS.sub("", _COPIES_OUT.sub("select 1", text))
    return (not rest.strip(" \t\n;") or sql_reads(rest)) and all(not c.startswith("(") or sql_reads(c[1:-1]) for c in copied)


#: The settings that name a database program's server, as they are once something the check can't read may have set them.
UNREAD_SERVERS: Mapping[str, str] = MappingProxyType({name: HOLE for names in _HERE_BY_DEFAULT.values() for name in names})
#: The programs that hand the one they start the settings of a file or of a store of secrets.
_HANDS_SETTINGS = frozenset({
    "doppler", "infisical", "op", "dotenvx", "dotenv", "teller", "aws-vault", "chamber", "envchain", "env-cmd", "direnv", "sops", "railway",
    "heroku", "honcho", "foreman", "netlify", "vercel",
})


def sets_servers(words: Sequence[str], through: Sequence[str] = ()) -> bool:
    """Whether a command may set a database's server where the check can't read it: a file it sources, a line it
    makes as it runs, or a program it starts the command `through`."""
    made = words[:1] == ["export"] and any(not ASSIGNMENT.fullmatch(w) and SET_APART.search(w) for w in words[1:])
    sourced = words[:1] in (["source"], ["."]) and not "".join(words[1:2]).endswith("/activate")
    return made or sourced or words[:1] == ["eval"] or bool(_HANDS_SETTINGS.intersection(through))


def _is_here(verb: str, given: Sequence[tuple[str, str]], others: Sequence[str], *, env: Mapping[str, str]) -> bool:
    """Whether a database program talks to this computer: the server its flags, its words or its settings name is
    here, or none of them names one."""
    if _NAMES_SETTINGS & {flag for flag, _ in given}:
        return False
    servers = [value for flag, value in given if flag in (*_SQL_HOSTS, "--uri")]
    for word in [*others, *(value for flag, value in given if flag in ("-d", "--dbname"))]:
        if "://" in word or _UNREAD.search(word) and not _HERE.match(word):
            servers.append(word)
        elif "=" in word:  # `dbname=app host=db.example.com`
            servers += re.findall(r"\b(?:host|hostaddr|service)\s*=\s*(\S+)", word)
    if not servers:
        settings = _HERE_BY_DEFAULT.get(verb)
        told = [HOLE] if settings is None else [s for name in settings if (s := env.get(name) or os.environ.get(name))]
        servers = [server for server in told if server != HOLE] or told
    return all(server.startswith("/") or names_this_computer(server) for server in servers)


def _sql(
    verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads, read_file: ReadFile, env: Mapping[str, str],
) -> CommandSend | None:
    given, others = _parsed(args, _SQL_TAKES[verb], joined="p" if verb in ("mysql", "mariadb") else "")
    flags = dict(given)
    if {"-l", "--list", "-V", "--version", "-?"} & set(flags) and verb in ("psql", "mysql", "mariadb"):
        return None
    server = flags.get("-S") or flags.get("--server") if verb in ("sqlcmd", "trino") else None
    if server is not None and names_this_computer(server):
        return None
    if verb != "bq" and server is None and _is_here(verb, given, others or [env.get("PGDATABASE", "")] * (verb == "psql"), env=env):
        return None
    if verb == "bq":
        if not others or others[0] in ("ls", "show", "head", "version", "wait", "help", "init"):
            return None
        said = [("query", others[-1])] if others[0] == "query" and len(others) > 1 else []
        if said and any(name.lstrip("-") in _BQ_KEEPS for name, _ in given):
            return CommandSend(why="a table its query fills", parts=(CommandPart("query", others[-1]),))
        if others[0] != "query":
            return CommandSend(why=others[0])
    else:
        # psql's and mysql's `-q` is no query.
        said = [(flag, value) for flag, value in given if flag in _SQL_TEXT & _SQL_TAKES[verb] - _NAMES_A_CONNECTION.get(verb, frozenset())]
    files = [(flag, name, stdin if name == "-" else read_file(as_written(name))) for flag, name in given if flag in _SQL_FILES] \
        if verb not in ("mysql", "mariadb") else []
    if not said and not files and stdin is not None:
        said = [("input", stdin)]
    texts = [text for _, text in said] + [text for _, _, text in files]
    if texts and all(text is not None and _statements_read(text, sql_reads=sql_reads) for text in texts):
        return None
    parts = tuple(CommandPart(flag, text) for flag, text in said)
    parts += tuple(CommandPart(f"{flag} {name}", text or name, shown=text is not None) for flag, name, text in files)
    return CommandSend(why="SQL", parts=parts)


def _mongo_reads(text: str) -> bool:
    """Whether a MongoDB script calls nothing but what reads."""
    if re.search(r"\$(out|merge)\b|\b(load|connect|Mongo|require|fetch|eval|Function)\(", text):
        return False
    called = [name for name in re.findall(r"\.\s*(\w+)\s*\(", text) if name not in ("runCommand", "adminCommand")]
    commands = _MONGO_COMMANDS.findall(text)
    return len(commands) == len(re.findall(r"\b(?:runCommand|adminCommand)\b", text)) and all(
        name in _MONGO_READS for name in called) and all(name in _MONGO_COMMAND_READS for name in commands) and (
        not re.search(r"\[\s*['\"`]\w+['\"`]\s*\]\s*\(", text))


def _mongosh(args: Sequence[str], *, stdin: str | None, read_file: ReadFile) -> CommandSend | None:
    given, others = _parsed(args, _VALUE_FLAGS["mongosh"])
    flags = dict(given)
    files = [name for name in [flags.get("-f"), flags.get("--file"), *(o for o in others if o.endswith((".js", ".mongodb")))] if name]
    places = [o for o in others if o not in files] + [value for flag, value in given if flag == "--host"]
    texts = [("--eval", flags["--eval"])] if "--eval" in flags else []
    texts += [(name, read_file(as_written(name))) for name in files] or ([("input", stdin)] if not texts and stdin is not None else [])
    here = all(names_this_computer(p) or re.fullmatch(r"[\w-]+", p) for p in places)
    if texts and all(text is not None and (here and not re.search(r"\b(connect|Mongo|load)\(", text) or _mongo_reads(as_written(text)))
                     for _, text in texts):
        return None  # With no address, or only a database's name, it goes to the server on this computer.
    return CommandSend(why="a database script", parts=tuple(CommandPart(name, text or name, shown=text is not None) for name, text in texts))


def _redis_reads(words: Sequence[str]) -> bool:
    first = [word.lower() for word in words[:2]]
    return bool(first) and (first[0] in _REDIS_READS or first[0] in _REDIS_GROUPS and first[1:2] != [] and first[1] in _REDIS_GROUPS[first[0]])


def _redis(args: Sequence[str], *, stdin: str | None) -> CommandSend | None:
    """What redis-cli sends to the server it names. With none, it talks to the one on this computer."""
    given, at = {}, 0  # type: dict[str, str], int
    while at < len(args) and args[at].startswith("-"):
        given[args[at]] = "".join(args[at + 1:at + 2])
        at += 2 if args[at] in _REDIS_TAKES else 1
    address, words = given.get("-u") or given.get("-h"), args[at:]
    if address is None or names_this_computer(address) or _REDIS_LOOKS & set(args) or "--pipe" not in args and _redis_reads(words):
        return None
    if not words and stdin is not None and all(_redis_reads(line.split()) for line in stdin.splitlines() if line.strip()):
        return None
    return CommandSend(why="a Redis command")


# ── Other computers ───────────────────────────────────────────────────────

def _ssh(args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads) -> CommandSend | None:
    """What `ssh` does on another computer: it runs a command, or opens a way to a server there."""
    at = 0
    while at < len(args) and args[at].startswith("-"):
        at += 2 if args[at] in _SSH_VALUE_FLAGS else 1
    flags, remote = args[:at], " ".join(args[at + 1:])
    if any(a in ("-V", "-G", "-Q") for a in flags) or args[at:at + 1] and _GREETS.fullmatch(args[at]) and not remote:
        return None
    ports = _tunnel_ports(flags)
    if ports:
        # What it runs beside the tunnel must only look too; with none, the tunnel is all it does.
        quiet = not remote.strip() or looks_only(remote, sql_reads=sql_reads)
        return CommandSend(why="opens a way to another computer", ports=ports if quiet else ())
    if re.fullmatch(r"\s*(?:sudo\s+)?(?:ba|z|da)?sh(?:\s+-[sel]+)*\s*", remote) or not remote.strip():
        remote = stdin or ""
    if remote.strip() and looks_only(remote, sql_reads=sql_reads):
        return None
    return CommandSend(why="runs a command on another computer")


def _tunnel_ports(flags: Sequence[str]) -> tuple[str, ...]:
    """The ports of this computer `ssh -L 5432:db:5432` and `-D 1080` lead elsewhere; `*` for any other tunnel."""
    out = []
    for i, word in enumerate(flags):
        if re.match(r"-[a-zA-Z]*[LRDwW]", word) and not word.startswith("--") and not re.match(r"-[oiFpJlbcEeIOQSBm]", word):
            given = re.sub(r"^-[a-zA-Z]*?[LRDwW]", "", word) or "".join(flags[i + 1:i + 2])
            found = re.fullmatch(r"(?:[\w.*-]*:)?(\d+):[^:]+:\d+", given) if "L" in word else None
            out.append(found.group(1) if found else "*")
    return tuple(out)


def looks_only(text: str, *, sql_reads: SqlReads) -> bool:
    """Whether a command line run on another computer only looks: each
    command of it is one that prints something, and none writes a file."""
    script = take_apart(text)
    return all(looks_only(one, sql_reads=sql_reads) for one in script.inner) and all(
        not any(file != "/dev/null" for file in command.into)
        and _words_look_only(command.words, sql_reads=sql_reads, stdin=command.stdin) for command in shell_commands(script))


def _words_look_only(words: Sequence[str], *, sql_reads: SqlReads, stdin: str | None = None) -> bool:
    words = started_by([w for w in words if w not in ("fi", "done", "esac")]).words
    if not words or words[0] in ("for", "case", "in") or words == ["env"]:
        return True
    verb, rest = program_name(words[0]), words[1:]
    if verb in SHELLS:
        text = shell_script(verb, rest).text
        return text is not None and looks_only(as_written(text), sql_reads=sql_reads)
    if verb in _SQL_TAKES and verb != "bq":
        given, _ = _parsed(rest, _SQL_TAKES[verb], joined="p")
        said = [value for flag, value in given if flag in _SQL_TEXT] or [stdin or ""]
        return bool(said[0]) and not any(flag in _SQL_FILES for flag, _ in given) and all(
            _statements_read(text, sql_reads=sql_reads) for text in said)
    if verb == "redis-cli":
        return _redis(["-h", _ELSEWHERE, *as_elsewhere(rest)], stdin=stdin) is None
    if verb in ("mongosh", "mongo"):
        text = _value(rest, "--eval")
        return text is not None and _mongo_reads(as_written(text))
    if verb in _LOADS:
        return False  # With no host, it loads the database of the computer it runs on.
    if verb == "service":
        return rest[1:] == ["status"] or rest == ["--status-all"]
    if verb == "mount":
        return not rest or rest == ["-l"]
    if verb == "tar":
        # `tar czf - /data` prints what it packs, and `tar tf x.tgz` what one holds.
        given, _ = _parsed([re.sub(r"^(?!-)", "-", "".join(rest[:1])), *rest[1:]], _words("-f --file -C --directory --exclude -X --exclude-from"))
        flags = dict(given)
        prints = "-c" in flags and flags.get("-f", flags.get("--file", "-")) == "-"
        return ("-t" in flags or prints) and set(flags) <= _TAR_READS
    if verb in _PACKS:
        return all(w.startswith("-") for w in rest) or any(re.fullmatch(r"-\w*c\w*|--(to-)?stdout", w) for w in rest)
    if verb in _DOCKERS and (inner := container_command(verb, rest)) is not None and "exec" in rest:
        return bool(inner) and _words_look_only(inner, sql_reads=sql_reads, stdin=stdin)
    first = next((w for w in rest if not w.startswith("-") or verb in ("crontab", "dpkg", "rpm", "nginx")), None)
    if verb in ("docker", "docker-compose", "podman") and (verb == "docker-compose" or first in _DOCKER_GROUPS):
        ops = [w for w in rest if not w.startswith("-") and w not in _DOCKER_GROUPS]
        return bool(ops) and ops[0] in _REMOTE_WORDS["docker"] | _CLOUD_READS and (_CLOUD_WRITES & set(ops[1:2])) == set()
    if verb in _CHANGES and any(w.partition("=")[0] in _CHANGES[verb] or w.startswith("--vacuum") for w in rest):
        return False
    if verb in ("sed", "gsed"):
        return not any(re.match(r"-[a-zA-Z]*i|--in-place", w) or re.search(r"(^|[;/\s])w\s+\S", w) for w in rest)
    if verb in ("awk", "gawk", "mawk"):
        # `$5 > 80` compares, and `print $1 > "x"` writes a file. A quoted text may hold either sign.
        bare = re.sub(r"\"(?:[^\"\\]|\\.)*\"", '""', " ".join(rest))
        return not re.search(r"\bprintf?\b[^;}\n]*>|\bsystem\(|(?<!\|)\|(?!\|)|-i\b|--in-?place", bare)
    if verb == "ip":
        return not {"add", "del", "delete", "set", "flush", "change", "replace"} & set(rest)
    if verb == "git" and first in ("branch", "remote", "tag", "stash", "config"):
        ops = [w for w in rest[rest.index(first) + 1:]]
        return ops in ([], ["-a"], ["-v"], ["-r"], ["-vv"], ["--list"], ["list"], ["-l"], ["--show-current"], ["-l", "--list"]) or (
            first == "config" and ops[:1] in (["--get"], ["--list"], ["-l"]) or first == "remote" and ops[:1] in (["get-url"], ["show"]))
    if verb == "hostname":
        return first is None
    if verb in ("find", "journalctl", "dmesg", "date"):
        return True
    if verb in KNOWN_PROGRAMS and verb not in _REMOTE_WORDS and verb not in _DOCKERS and verb not in ("systemctl", "mysqladmin", "createdb", "dropdb"):
        return command_sends(verb, as_elsewhere(rest), stdin=stdin, sql_reads=sql_reads) is None
    if verb == "mysqladmin":
        return first in _SERVER_READS
    return verb in _REMOTE_LOOKS or first in _REMOTE_WORDS.get(verb, frozenset())


#: What a container's flags take, and the program an image runs when its command names none.
_CONTAINER_FLAGS = _words(
    "-v --volume -e --env -p --publish --name --network --net --env-file -w --workdir -u --user --entrypoint --platform --mount -h --hostname "
    "-l --label --add-host --cpus -m --memory --gpus --link --device --shm-size --restart --pull --ulimit --log-driver --log-opt --dns --ip "
    "--cap-add --cap-drop --security-opt --tmpfs --stop-signal --index -f --file --project-name --profile -c --context -H --host --detach-keys")
_IMAGE_PROGRAMS = {
    "curlimages/curl": "curl", "alpine/curl": "curl", "amazon/aws-cli": "aws", "public.ecr.aws/aws-cli/aws-cli": "aws", "bitnami/kubectl": "kubectl",
    "alpine/k8s": "", "hashicorp/terraform": "terraform", "alpine/helm": "helm", "rclone/rclone": "rclone", "alpine/httpie": "http",
    "postman/newman": "newman", "grafana/k6": "k6", "flyway/flyway": "flyway", "amacneil/dbmate": "dbmate",
}


def container_command(verb: str, args: Sequence[str]) -> list[str] | None:
    """The command `docker run`, `docker exec` or `docker compose run` runs in
    a container, with the program its image starts; None for any other."""
    if verb not in _DOCKERS:
        return None
    at = _flags_end(args, _CONTAINER_FLAGS)
    if args[at:at + 1] in (["compose"], ["container"]):
        at += 1 + _flags_end(args[at + 1:], _CONTAINER_FLAGS)
    if args[at:at + 1] not in (["run"], ["exec"]):
        return None
    rest = args[at + 1:]
    end = _flags_end(rest, _CONTAINER_FLAGS)
    entry = _value(rest[:end], "--entrypoint")
    end += rest[end:end + 1] == ["--"]
    image = "".join(rest[end:end + 1])
    program = entry or _IMAGE_PROGRAMS.get(re.sub(r"^docker\.io/|[:@].*$", "", image), "") if args[at] == "run" else ""
    return [*([program] if program else []), *rest[end + 1:]]


# ── What one command sends ────────────────────────────────────────────────

def _first_words(ops: Sequence[str], args: Sequence[str]) -> list[str]:
    """A command's words up to its first flag past them, which are values as often as verbs after it."""
    return list(itertools.takewhile(lambda word: not word.startswith("-"), args[args.index(ops[0]):])) if ops else []


def _decisive_word(ops: Sequence[str], args: Sequence[str]) -> str | None:
    """The first of a command's words that says whether it writes, as `create`
    in `issue create`; None when a word that reads comes first, or none says."""
    for op in _first_words(ops, args):
        for word in (op, *re.split(r"[:_-]", op)[:1], *re.split(r":", op)[1:], *op.split("-")[1:][-1:]):
            if word in _CLOUD_READS:
                return None
            if word in _CLOUD_WRITES:
                return op
    return None


def _past_first_flags(args: Sequence[str]) -> Sequence[str]:
    """The words past the flags a command starts with, each taken with the
    value after it: `tool --config f.json --api-key k push` starts at `push`."""
    at = 0
    while at < len(args) and args[at].startswith("-"):
        alone = "=" in args[at] or at + 1 < len(args) and (
            args[at + 1].startswith("-") or args[at + 1] in _CLOUD_WRITES | _CLOUD_READS
        )
        at += 1 if alone else 2
    return args[at:]


def says_it_reads(args: Sequence[str]) -> bool:
    """Whether the first word a program is given says it only reads, as `query` does."""
    words = _past_first_flags(args)
    return bool(words) and words[0] in _SAYS_IT_READS


def uses_local_cluster(verb: str, args: Sequence[str], *, before: bool) -> bool:
    """Whether `kubectl` with no context acts on a cluster on this computer after a command: one that
    makes such a cluster, or picks a context. Any other command leaves that as it was `before`."""
    if (verb, *args[:1]) in _STARTS_CLUSTER:
        return True
    if verb == "kubectx" or tuple(args[:2]) in (("config", "use-context"), ("config", "use")):
        return _LOCAL_CLUSTER.fullmatch("".join(args[-1:])) is not None
    return before and not {"get-credentials", "update-kubeconfig"} & set(args)


def _unknown_program(verb: str, args: Sequence[str]) -> CommandSend | None:
    """A program no table knows sends when a group and a verb say it writes,
    as `issue create`, or one word does, as `deploy`."""
    if args[:1] and args[0].startswith("-"):
        args = _past_first_flags(args)
    ops = _operands(verb, args)
    if verb in _LOCAL_PROGRAMS or ops[:1] and ops[0] in _CLOUD_LOCAL or "--local" in args:
        return None
    word = _decisive_word(ops, args)
    if word is None or "/" in word or "." in word:
        return None
    one_word = word in _ONE_WORD_SENDS or word.rpartition("-")[2] in _ONE_WORD_SENDS
    return CommandSend(why=" ".join(ops[:3])) if (one_word if word == ops[0] else word in _CLOUD_WRITES) else None


def _sends_by_words(verb: str, args: Sequence[str], *, read_file: ReadFile) -> CommandSend | None:
    """What a program that works here sends by some of its words, such as `packer build` for a cloud's image."""
    ops = args if verb == "xcrun" else _operands(verb, args)
    found = _SENDS_BY_WORDS[verb].match(" ".join(ops))
    if found is None:
        return None
    if verb == "packer":
        text = read_file(as_written(ops[-1])) or ""
        made = re.findall(r"^\s*source\s+\"([\w-]+)\"", text, re.M)
        if made and all(map(_PACKS_HERE.fullmatch, made)) and not re.search(r"post-processor\s+\"[\w-]*(push|import|cloud|registry|upload)", text):
            return None
    return CommandSend(why=" ".join(ops[:3]))


def _publishes(verb: str, ops: Sequence[str], args: Sequence[str], *, env: Mapping[str, str]) -> bool | None:
    """Whether a command changes what a package's registry on another computer holds; None when it publishes nothing."""
    tasks = _PUBLISH_TASKS.get(verb)
    said = tasks is not None and any(tasks.fullmatch(op) for op in ops)
    said = said or bool(ops) and ops[0] in _PUBLISH.get(verb, frozenset()) and not (
        _PUBLISH_READS & set(ops[1:2]) or {"--list", "-l"} & set(args))
    said = said or (verb, *ops[:2]) in _PUBLISH_PAIRS or verb == "rake" and ops[:1] == ["release"]
    said = said or verb == "cargo" and ops[:1] == ["release"] and bool({"--execute", "-x"} & set(args))
    if not said or verb == "pod" and ops[1:2] in (["me"], ["info"], ["register"]):
        return None
    place = _value(args, *_REGISTRY_FLAGS) or next((env[name] for name in _REGISTRY_SETTINGS if name in env), None)
    return place is None or not names_this_computer(place)


def _docker(verb: str, args: Sequence[str], *, env: Mapping[str, str]) -> CommandSend | None:
    """What docker does on another computer: it changes the server it is
    pointed at, or it pushes an image."""
    first = _flags_end(args, _VALUE_FLAGS[verb])
    before, rest = args[:first], args[first:]
    server = _value(before, *_SERVER_FLAGS[verb]) or env.get("DOCKER_HOST" if verb != "podman" else "CONTAINER_HOST")
    context = _value(before, "--context", "--connection", *(("-c",) if verb != "docker-compose" else ())) or env.get("DOCKER_CONTEXT")
    remote = server is not None and not names_this_computer(server) and not server.startswith(("unix:", "npipe:"))
    remote = remote or server is None and context is not None and not _LOCAL_DOCKER.fullmatch(context)
    ops = [w for w in _operands(verb, rest) if w not in _DOCKER_GROUPS]
    if remote and rest and not (ops[:1] and ops[0] in _CLOUD_READS | _SERVER_READS):
        return CommandSend(why=f"on {server or context}")
    pushes = any(a == "--push" or re.match(r"(--output=|-o=?)?type=registry|(--output=|-o)?.*\bpush=true", a) for a in rest)
    if pushes and {"build", "bake"} & set(ops[:3]) or "imagetools" in ops[:2] and "create" in ops[:3] and "--dry-run" not in rest:
        return CommandSend(why="push")
    if "push" not in ops[:3]:
        return None
    image = next((op for op in reversed(ops) if op != "push"), "")
    return None if "compose" not in rest[:1] and image and "/" in image and names_this_computer(image) else CommandSend(why="push")


def _wrangler(ops: Sequence[str], args: Sequence[str], *, sql_reads: SqlReads, read_file: ReadFile) -> CommandSend | None:
    remote = "--remote" in args
    if ops[:2] == ["d1", "execute"]:
        said, file = _value(args, "--command"), _value(args, "--file")
        text = said if said is not None else read_file(as_written(file)) if file else None
        if not remote or text is not None and _statements_read(text, sql_reads=sql_reads):
            return None
        return CommandSend(why="SQL", parts=() if text is None else (CommandPart("--command" if said is not None else f"--file {file}", text),))
    if ops[:3] == ["d1", "migrations", "apply"]:
        return CommandSend(why="d1 migrations apply") if remote else None
    if "--local" in args or _known_read([_command_kind("wrangler", words) for words in _readings("wrangler", args)]):
        return None
    return CommandSend(why=" ".join(ops[:3]) or "deploy") if ops else None


class AlembicFiles(NamedTuple):
    """What Alembic is set up by: the address its `alembic.ini` gives, and the path and the text of the project's `env.py`."""

    address: str = ""
    env_path: str = ""
    env: str = ""


def alembic_files(args: Sequence[str], *, read_file: ReadFile) -> AlembicFiles:
    path = as_written(_value(args, "-c", "--config") or "alembic.ini")
    held = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        held.read_string(read_file(path) or "")
    except configparser.Error:
        return AlembicFiles()
    folder = held.get("alembic", "script_location", fallback="alembic").replace("%(here)s/", "")
    env_path = posixpath.normpath(posixpath.join(posixpath.dirname(path), folder, "env.py"))
    return AlembicFiles(held.get("alembic", "sqlalchemy.url", fallback=""), env_path, read_file(env_path) or "")


def alembic_address(files: AlembicFiles) -> str | None:
    """The database `alembic.ini` names, or None when `env.py` may take another one, or nothing has replaced
    the address `alembic init` writes there."""
    code = files.env
    if not code or _OWN_SERVER.search(code) or "configure(" in code and not _TAKES_THE_FILES.search(code):
        return None
    return None if not files.address or files.address.startswith("driver://") else files.address


def _migrates(verb: str, args: Sequence[str], *, env: Mapping[str, str], read_file: ReadFile) -> CommandSend | None:
    """What a migration tool changes in the database it is pointed at, or the project's own settings name."""
    if _uses_a_local_server(env) or _known_read([_command_kind(verb, ops) for ops in _readings(verb, args)]):
        return None
    if {"--sql", "--create-only", "-dryRunOutput"} & {a.partition("=")[0] for a in args}:
        return None  # It writes the statements out and runs none.
    address = _value(args, "--url", "--connection", *(("-u",) if verb == "dbmate" else ())) or next(
        (a.partition("=")[2] for a in args if a.startswith("-url=")), None)
    if address is not None and names_this_computer(re.sub(r"^jdbc:", "", address)):
        return None
    if verb == "alembic":
        address = alembic_address(alembic_files(args, read_file=read_file))
        if address is not None and names_this_computer(address):
            return None
    elif verb in _MIGRATION_SETTINGS:
        named = _value(args, "--knexfile", "--config")
        text = next((t for name in ([named] if named else _MIGRATION_SETTINGS[verb]) if (t := read_file(as_written(name)))), None)
        if text is not None and not _FROM_THE_ENVIRONMENT.search(text):
            places = re.findall(r"\b(?:host|url|connectionString|connection)\s*:\s*['\"`]([^'\"`]+)", text)
            files = re.search(r"\b(?:client|dialect)\s*:\s*['\"](?:better-)?sqlite", text)
            if places and all(map(names_this_computer, places)) or files and not places:
                return None
    return CommandSend(why="changes the database the project's settings name")


def _tests_a_server(args: Sequence[str], *, env: Mapping[str, str]) -> CommandSend | None:
    """Whether a test run is told of a server on another computer, in its own words or an address it is started with."""
    # A flag that names no tested server, `--registry` or `-k`, and the value after it.
    aside = [_NOT_THE_TESTED_FLAGS.match(a) is not None for a in args]
    after = [False, *(held and "=" not in a for held, a in zip(aside, args))]
    words = [a for a, held, value in zip(args, aside, after) if not held and not value]
    given = [found.group() for word in words for found in _REMOTE_SERVER.finditer(word)]
    given += [value for name, value in env.items() if _REMOTE_SERVER.match(value) and not _NOT_THE_TESTED.fullmatch(name)
              and not _NAMES_A_DATABASE.search(name)]
    server = next((address for address in given if not names_this_computer(address)), None)
    return None if server is None else CommandSend(why="tests a server on another computer", parts=(CommandPart("the server it tests", server),))


def _runs_tests(verb: str, args: Sequence[str]) -> bool:
    if verb in ("npm", "pnpm", "yarn", "bun"):
        ops = _operands(verb, args)
        name = "".join(ops[1:2]) if ops[:1] in (["run"], ["run-script"]) else "".join(ops[:1])
        return re.fullmatch(r"(t|tst|test|e2e|smoke|integration)([:_-].*)?|.*[:_-](test|e2e|smoke)s?", name) is not None
    return verb in _TESTS or verb == "python" and args[:2] in (["-m", "pytest"], ["-m", "unittest"])


def _only_fetches(args: Sequence[str], *, stdin: str | None, fed: str, read_file: ReadFile) -> bool:
    """Whether `sftp` changes nothing there: each command it is given fetches or looks, or it is given none and a file's place."""
    given, places = _parsed(args, _words("-B -b -c -D -F -i -J -l -o -P -R -S -s -X"))
    batch = dict(given).get("-b", "-" if fed else "")
    text = stdin if batch in ("", "-") else read_file(as_written(batch))
    if text is None:
        return not batch and re.match(r"(sftp://)?[^/:]+[:/].", "".join(places[:1])) is not None
    commands = [line.strip().lstrip("-@").split() for line in text.splitlines()]
    return all(words[0].lower() in _SFTP_READS for words in commands if words and not words[0].startswith("#"))


def _connects(
    verb: str, args: Sequence[str], *, stdin: str | None, fed: str, sql_reads: SqlReads, read_file: ReadFile,
) -> CommandSend | None:
    """What a mail program, or one that opens a connection, sends."""
    if verb == "ssh":
        return _ssh(args, stdin=stdin, sql_reads=sql_reads)
    if verb == "sftp" and _only_fetches(args, stdin=stdin, fed=fed, read_file=read_file):
        return None
    if verb in ("nc", "ncat", "netcat") and (any(re.fullmatch(r"-\w*z\w*", a) for a in args) or any(
            re.fullmatch(r"-\w*l\w*|--listen", a) for a in args) and not any(re.fullmatch(r"-\w*[ec]\w*|--(sh-)?exec", a) for a in args)):
        return None  # `nc -z` looks whether a port answers, and `nc -l` waits for another to connect. `-e` gives that one a shell.
    if verb == "grpcurl":
        given, ops = _parsed(args, _VALUE_FLAGS["grpcurl"])
        if ops[:1] and names_this_computer(ops[0]) or {"list", "describe"} & set(ops) or len(ops) > 1 and _GRPC_READS.fullmatch(ops[-1]):
            return None
        return CommandSend(why="calls a method", parts=tuple(CommandPart(f, v) for f, v in given if f == "-d"))
    if verb == "swaks" and (server := _value(args, "--server", "-s")) is not None and names_this_computer(server):
        return None
    places = [a for a in args if not a.startswith("-")]
    if verb in ("telnet", "nc", "ncat", "netcat", "websocat", "wscat") and any(map(names_this_computer, places)):
        return None
    return CommandSend(why="opens a connection")


def command_sends(
    verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads,
    read_file: ReadFile = lambda name: None, env: Mapping[str, str] = MappingProxyType({}),
    written: Mapping[str, str] = MappingProxyType({}), fed: str = "",
) -> CommandSend | None:
    """What `verb`, a program's name, sends outside this computer given
    `args`, with the text its input gives it; None when it surely sends
    nothing, or when nothing here says it does. `read_file` gives a project
    file's text, `env` what the shell sets for the command, `written` the
    text of each file the script around it writes out, and `fed` names an
    input whose text the check can't read. Text the shell leaves alone
    comes as `shell_commands` writes it, so a literal `$` isn't a variable."""
    sent = _one_command(verb, args, stdin=stdin, sql_reads=sql_reads, read_file=read_file, env=env, written=written, fed=fed)
    if sent is None or stdin is None and not fed or sent.ports:
        return sent
    if verb == "curl" and not any(re.search(r"(^|=)[@<]?-$", a) for a in args) or any(stdin is not None and p.text == stdin for p in sent.parts):
        return sent
    # What it reads through a pipe or from a file is part of what it sends.
    kept = tuple(p for p in sent.parts if p.text not in ("-", "@-"))
    return CommandSend(sent.why, (*kept, CommandPart("its input", fed if stdin is None else stdin, shown=stdin is not None)))


def _shows_help(verb: str, args: Sequence[str]) -> bool:
    """Whether a flag has a command only print its help. `--body --help` gives a text."""
    last = len(args) if verb in ("ssh", "kubectl", *_DOCKERS) else len(args) - 1
    takes = _TEXT_FLAGS | _VALUE_FLAGS.get(verb, frozenset()) | {"-d", "--data", "--text", "--description"}
    return any((word == "--help" or at == last and word in ("-h", "-help")) and not (at and args[at - 1] in takes) for at, word in enumerate(args))


def _one_command(
    verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads, read_file: ReadFile, env: Mapping[str, str],
    written: Mapping[str, str], fed: str,
) -> CommandSend | None:
    if len(args) == 1 and args[0] in _HELP or _shows_help(verb, args):
        return None
    if verb == "git":
        ops = _operands(verb, args)
        return CommandSend(why=ops[0]) if ops[:1] in (["send-email"], ["imap-send"]) and "--dry-run" not in args else None
    if verb in _WEB_CMDLETS or verb in ("curl", "wget") and any(re.match(r"-(method|uri|body|usebasicparsing)\b", a, re.I) for a in args):
        return _web_cmdlet(args)
    if verb == "curl":
        return _curl(args, written=written, stdin=stdin, read_file=read_file)
    if verb in ("wget", "wget2"):
        return _wget(args)
    if verb in ("http", "https", "xh", "xhs"):
        return _httpie(verb, args, stdin=stdin, fed=fed)
    if any(_DRY_RUN.match(a) for a in args) and verb != "ssh" or verb == "aws" and "--dryrun" in args:
        return None
    if verb in ("gh", "glab"):
        return _gh(verb, args, stdin=stdin, read_file=read_file)
    if verb == "aws":
        endpoint = _value(args, "--endpoint-url") or env.get("AWS_ENDPOINT_URL")
        return None if endpoint and names_this_computer(endpoint) else _aws(args, sql_reads=sql_reads)
    if verb in _SQL_TAKES and (verb != "snow" or "sql" in args):
        return _sql(verb, args, stdin=stdin, sql_reads=sql_reads, read_file=read_file, env=env)
    if verb in ("mongosh", "mongo"):
        return _mongosh(args, stdin=stdin, read_file=read_file)
    if verb == "redis-cli":
        return _redis(args, stdin=stdin)
    ops = _operands(verb, args)
    if (publishes := _publishes(verb, ops, args, env=env)) is not None:
        return CommandSend(why=" ".join(ops[:2])) if publishes else None
    if verb in _DOCKERS:
        return _docker(verb, args, env=env)
    server = _value(args, *_SERVER_FLAGS[verb]) or (env.get("PGHOST") if verb in ("createdb", "dropdb") else None) if verb in _SERVER_FLAGS else None
    if server and not names_this_computer(server) and not server.startswith("/"):
        return None if ops[:1] and ops[0] in _CLOUD_READS | _SERVER_READS else CommandSend(why=f"on {server}")
    if verb in _SERVER_FLAGS:
        return None
    if verb in ("ansible", "ansible-playbook"):
        here = _value(args, "-c", "--connection") == "local" or any(a in ("--check", "-C", "--syntax-check") for a in args)
        return None if here or any(a.startswith("--list-") for a in args) else CommandSend(why="changes the hosts it names")
    if verb in _MIGRATIONS:
        return _migrates(verb, args, env=env, read_file=read_file)
    if verb in _DUMPS:
        return None
    if verb in _LOADS:
        given, others = _parsed(args, _LOADS[verb], joined="p" if verb == "mysqlimport" else "")
        # `pg_restore` with no database prints what a dump holds. A file's name says nothing of the server.
        prints = verb == "pg_restore" and not {"-d", "--dbname"} & set(dict(given))
        here = prints or _is_here(verb, given, others if verb.startswith("mongo") else (), env=env)
        return None if here else CommandSend(why="loads a database")
    if _runs_tests(verb, args):
        return _tests_a_server(args, env=env)
    if verb in ("kubectl", "helm"):
        context, address = _value(args, "--context", "--kube-context"), _value(args, "--server", "-s", "--kube-apiserver")
        if context is not None and _LOCAL_CLUSTER.fullmatch(context) or address is not None and names_this_computer(address):
            return None
    if (verb, *ops[:1]) in _OPENS_A_WAY or (verb,) in _OPENS_A_WAY or "start-iap-tunnel" in ops[:3] or ops[:3] == ["run", "services", "proxy"]:
        return CommandSend(why="opens a way to another computer", ports=_way_ports(verb, ops, args))
    if verb in _MAIL_AND_SHELLS:
        return _connects(verb, args, stdin=stdin, fed=fed, sql_reads=sql_reads, read_file=read_file)
    if verb == "rsync" and any(re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*|--list-only", a) for a in args):
        return None  # `-n` is its dry run.
    if verb in ("scp", "rsync"):
        return CommandSend(why="upload") if ops and _copies_out(verb, args) else None
    if verb in _RELEASES:
        cuts = not _RELEASE_STAYS & set(args) and (not _RELEASES[verb] or bool(set(ops[:1]) & _RELEASES[verb]))
        return CommandSend(why="cuts a release") if cuts else None
    if verb in _TELLS_ITS_SERVER and (named := _value(args, *_QUEUE_SERVERS)) and all(map(names_this_computer, named.split(","))):
        return None
    if verb in _LOOKS_BY_FLAG:
        looks = any(a in _LOOKS_BY_FLAG[verb] for a in args) or not args
        return None if looks else CommandSend(why="to a message queue")
    if verb in _SENDS_BY_WORDS:
        return _sends_by_words(verb, args, read_file=read_file)
    if verb in _COMMANDS or verb in _DEEP:
        return _service(verb, ops, args, sql_reads=sql_reads, read_file=read_file)
    return _unknown_program(verb, args)


def _way_ports(verb: str, ops: Sequence[str], args: Sequence[str]) -> tuple[str, ...]:
    """The ports of this computer a tunnel command leads elsewhere, `*` for any."""
    if verb == "kubectl" and ops[:1] == ["proxy"]:
        return (_value(args, "--port", "-p") or "8001",)
    named = [found.group(1) for op in ops[1:] if (found := re.fullmatch(r"(\d+)(?::\d+)?", op))]
    return tuple(named) if verb in ("kubectl", "fly", "flyctl") and named else ("*",)


def _remote_command(verb: str, ops: Sequence[str], args: Sequence[str]) -> str | None:
    """The command line a service's program runs on another computer, "" when
    it opens a shell there; None when this one runs none."""
    if verb == "kubectl" and ops[:1] == ["exec"]:
        return shlex.join(args[args.index("--") + 1:]) if "--" in args else " ".join(ops[2:])
    if verb in ("fly", "flyctl") and ops[:1] == ["ssh"] and ops[1:2] != ["issue"]:
        return _value(args, "-C", "--command") or ""
    if verb == "gcloud" and ops[:2] == ["compute", "ssh"]:
        return _value(args, "--command") or (shlex.join(args[args.index("--") + 1:]) if "--" in args else "")
    if verb == "doctl" and ops[:2] == ["compute", "ssh"]:
        return _value(args, "--ssh-command") or ""
    if verb == "heroku" and ops[:1] in (["run"], ["run:detached"], ["ps:exec"]):
        return " ".join(args[args.index("--") + 1:]) if "--" in args else " ".join(ops[1:])
    return None


def _service(
    verb: str, ops: Sequence[str], args: Sequence[str], *, sql_reads: SqlReads, read_file: ReadFile,
) -> CommandSend | None:
    """What a service's own program does: it asks, unless its words are a known read."""
    remote = _remote_command(verb, ops, args)
    if remote is not None:
        return None if remote and looks_only(remote, sql_reads=sql_reads) else CommandSend(why="runs a command on another computer")
    if verb == "wrangler":
        return _wrangler(ops, args, sql_reads=sql_reads, read_file=read_file)
    copy = next((i for i, op in enumerate(ops[:3]) if op in _COPIES or verb == "rclone" and op in ("copyto", "sync")), None)
    if copy is not None and verb in _PLACES and (verb not in ("az", "kubectl", "rclone", "gsutil") or copy == 0 or verb == "az"):
        source = _value(args, "--source", "--source-local-path", "-s")
        if verb == "az" and source is not None:
            place = _value(args, "--destination", "--destination-local-path", "-d")
            here = place is not None and not _is_elsewhere("az", place) and not _UNREAD.search(place)
            return None if here else CommandSend(why="copy")
        moves = ops[copy] in ("mv", "move") and any(_is_elsewhere(verb, op) for op in ops[copy + 1:])
        return CommandSend(why=" ".join(ops[:copy + 1])) if moves or _copies_out(verb, args, skip=copy + 1) else None
    if (verb, *ops[:1]) == ("heroku", "pg:psql") or (verb, *ops[:2]) in (("turso", "db", "shell"), ("supabase", "db", "query")):
        text = _value(args, "-c", "--command") or (" ".join(ops[3:]) if verb == "turso" else " ".join(ops[2:]) if verb == "supabase" else None)
        if text and _statements_read(text, sql_reads=sql_reads):
            return None
        return CommandSend(why="SQL", parts=(CommandPart("the SQL", text),) if text else ())
    if verb in ("linear", "databricks") and ops[:1] == ["api"]:
        reads = graphql_only_reads(_holes(" ".join(ops[1:]))) if verb == "linear" else ops[1:2] == ["get"]
        return None if reads else CommandSend(why="api")
    if verb == "az" and ops[:1] == ["rest"]:
        return None if (_value(args, "--method", "-m") or "get").lower() in ("get", "head") else CommandSend(why="rest")
    if "-help" in args or "--local" in args and verb != "supabase":
        return None
    readings = [_first_words(ops, args)] if verb == "az" else _readings(verb, args)
    kinds = [_deep_kind(verb, words) if verb in _DEEP else _command_kind(verb, words) for words in readings]
    elsewhere = verb == "supabase" and _ELSEWHERE_FLAGS & {a.partition("=")[0] for a in args} and (
        ops[:2] in (["db", "reset"], ["migration", "up"], ["migration", "down"], ["seed", "buckets"], ["test", "db"])
        and not names_this_computer(_value(args, "--db-url") or "elsewhere"))
    sets = _WRITING_FLAGS.get((verb, *ops[:1]), frozenset()) & {a.partition("=")[0] for a in args}
    if _known_read(kinds) and not elsewhere and not sets or verb == "supabase" and ops[:2] == ["db", "push"] and "--local" in args:
        return None
    if verb == "pulumi" and "--preview-only" in args or verb == "copilot" and not ops:
        return None
    files = [(flag, name) for flag, name in _values(args, "-f", "--filename", "-k", "--kustomize", "--values", "--var-file") if name != "-"]
    return CommandSend(why=" ".join(ops[:3]) or "deploy", parts=tuple(CommandPart(flag, name, shown=False) for flag, name in files))


# ── A program about to start ──────────────────────────────────────────────

_DEPTH = 4


def launch_sends(
    command: str | Sequence[str], *, env: Mapping[str, str], read_file: ReadFile = lambda name: None, stdin: str | None = None,
) -> str | None:
    """What a program about to start would send outside this computer, in a
    few words for the refusal, or None when it surely sends nothing or no
    table knows it. `command` is a shell's line or a program's words, `env`
    what the program starts with, `read_file` gives a file's text, and
    `stdin` is the program's input where the caller knows it."""
    # A web address this process has too says nothing about the server a test run is told of.
    env = {name: value for name, value in env.items()
           if not _REMOTE_SERVER.match(value) or names_this_computer(value) or os.environ.get(name) != value}
    if isinstance(command, str):
        line = from_cmd(command) if sys.platform == "win32" else command
        return _line_sends(line, env=env, read_file=read_file, stdin=stdin, depth=0)
    return _start_sends([kept(word) for word in command], env=env, read_file=read_file, stdin=stdin, fed="", depth=0)


def _handed(started: Started) -> dict[str, str]:
    """The settings a program is started with, beside those of its shell."""
    return {**(UNREAD_SERVERS if sets_servers((), started.through) else {}), **started.settings}


def _line_sends(
    text: str, *, env: Mapping[str, str], read_file: ReadFile, stdin: str | None, depth: int, args: Sequence[str] = (),
) -> str | None:
    """What a shell's line or script sends, in the words of the first command that does."""
    if depth > _DEPTH:
        return "a shell more than four shells deep"
    script = take_apart(text)
    for one in script.inner:
        sent = _line_sends(one, env=env, read_file=read_file, stdin=None, depth=depth + 1)
        if sent is not None:
            return sent
    held, lists = dict(env), {"@": [kept(a) for a in args]}  # type: dict[str, str], dict[str, Sequence[str]]
    ways: list[str] = []
    waiting: tuple[str, bool] | None = None  # A tunnel this line opens, and whether a read went through it.
    unread: Mapping[str, str] = {}
    for one in shell_commands(script):
        for name, words in one.arrays.items():
            lists[name] = [*lists.get(name, ()), *words]
        if writes_to_a_socket(one):
            return "a shell's own connection"
        words = filled_words(one.words, held, lists=lists)
        if sets_servers(words):
            held, unread = {name: value for name, value in held.items() if name not in UNREAD_SERVERS}, UNREAD_SERVERS
        settings = [ASSIGNMENT.fullmatch(w) for w in words[1:] if words[0] == "export"] if words[:1] == ["export"] else [
            ASSIGNMENT.fullmatch(w) for w in words]
        if words and all(settings):
            held.update((found.group(1), found.group(2)) for found in settings if found is not None)
            continue
        given = input_text(one, read_file=read_file)
        fed = "" if given is not None else as_written(one.file) or ("what the command before it prints" if one.fed_by is not None else "")
        given = stdin if given is None and not fed else given
        started = started_by(words)
        verb = program_name(started.words[0]) if started.words else ""
        through = started.words[1:] if not ways else as_elsewhere(started.words[1:], ways)
        sent = _start_sends(
            [*started.words[:1], *through], env={**unread, **held, **_handed(started)}, read_file=read_file, stdin=given, fed=fed, depth=depth)
        if sent is None:
            waiting = (waiting[0], waiting[1] or through != started.words[1:]) if waiting is not None else None
            continue
        opened = command_sends(verb, started.words[1:], stdin=None, sql_reads=sql_only_reads, env=held)
        if opened is None or not opened.ports:
            return sent
        ways += opened.ports
        waiting = (sent, False)
    return waiting[0] if waiting is not None and not waiting[1] else None


def _start_sends(
    words: Sequence[str], *, env: Mapping[str, str], read_file: ReadFile, stdin: str | None, fed: str, depth: int,
) -> str | None:
    """What one program's start sends."""
    started = started_by(words)
    if not started.words:
        return None
    verb, args = program_name(started.words[0]), started.words[1:]
    env = {**env, **_handed(started)}
    if verb in RUNS_TEXT:
        script = shell_script(verb, args)
        given = script.args
        text = script.text if script.text is not None else read_file(as_written(script.file)) if script.file else stdin
        if text is None:
            return f"{verb} runs {fed}" if fed and not script.file else None
        text = as_written(text) if script.text is not None else text
        return _line_sends(text, env=env, read_file=read_file, stdin=None, depth=depth + 1, args=given)
    if (inner := container_command(verb, args)) and program_name(inner[0]) not in SQL_PROGRAMS | _MIGRATIONS:
        sent = _start_sends(inner, env=env, read_file=read_file, stdin=stdin, fed=fed, depth=depth + 1) if depth <= _DEPTH else None
        if sent is not None:
            return sent
    sent = command_sends(verb, args, stdin=stdin, sql_reads=sql_only_reads, read_file=read_file, env=env, fed=fed)
    return None if sent is None else f"{verb} {sent.why}"
