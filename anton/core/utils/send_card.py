"""The card a step gets under the "outside" write scope, the one a page's own
server gets before it starts, and the one an address gets that acts when it is
only opened.

An Allow covers what the card lists and no more, so the card is built in two
passes. The first puts everything the step would change outside this computer
on a line of its own: what it does, where it goes and to whom. A step whose
lines don't fit on one card gets none (`step_card` gives None). The second
adds the texts those lines leave out, each cut to the same length, until the
card is full, and names every text it cut or left out.
"""

from __future__ import annotations

import ast
import re
import shlex
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from email.utils import getaddresses

from anton.core.utils.scratchpad import _CALL_VIA, _cause_lines, _code_span, _fence, _inert, _statement_text
from anton.core.utils import write_check as wc
from anton.core.utils.script_runs import FUNCTIONS, parsed
from anton.core.utils.sender_programs import SET_APART, take_apart
from anton.core.utils.write_check import CallWrite, CellWrites, OutsideSend, SentPart, SqlWrite
from anton.utils.datasources import scrub_output

#: The most characters a whole card has. A host may cut a longer one at 8,192, or refuse its answer.
CARD_CHARS = 8000
#: The most characters of one text, but for the step's code, which takes what room is left.
_TEXT_CHARS = 2000
#: The fewest a text is worth quoting with. Below this it is named as left out.
_FEWEST_CHARS = 80
#: The most characters of an address, a call or a statement in its line of the list.
_LINE_CHARS = 200
#: The most of a command, whose last words, such as its address, say where it goes.
_COMMAND_CHARS = 400
_WORD_CHARS = 60
#: The most of the code a line quotes for a place the check couldn't read, and how many such places it quotes.
_CAUSE_CHARS = 300
_CAUSES = 3
_PEOPLE = 10

_STOPS = "Don't allow, Skip or no answer stops it."


@dataclass(frozen=True)
class _Text:
    """A longer text the card quotes under its list."""

    lead: str
    text: str
    #: The number of the change it belongs to, 0 for the step's own code.
    item: int = 0


@dataclass(frozen=True)
class _Detail:
    """A text one line of the list leaves out, with the words around the
    line's number that name it: `What 2 sends as ...`."""

    before: str
    after: str
    text: str


@dataclass(frozen=True)
class _Item:
    """One change outside this computer: its line on the card, and the texts the line leaves out."""

    line: int
    says: str
    details: tuple[_Detail, ...] = ()


# ── Text as the card shows it ─────────────────────────────────────────────

#: Characters that show as nothing, and that no Unicode category says so of.
_BLANK = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\uffa0\U000e0100-\U000e01ef]"
    # One that picks how the symbol before it looks shows as that symbol does.
    "|(?<![\u00a9-\ufdff\ufe10-\U0010ffff])[\ufe00-\ufe0f](?!\u20e3)")
_UNSEEN = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})


def visible(text: str) -> str:
    """`text` with each character that doesn't show, or that changes the
    direction of what follows, written as its code point: `\u27e6U+202E\u27e7`."""
    text = text.replace("\r\n", "\n")
    if text.isascii() and text.isprintable():
        return text
    text = _BLANK.sub(lambda m: _code_point(m.group()), text)
    return "".join(
        _code_point(c) if c not in "\n\t" and unicodedata.category(c) in _UNSEEN else c for c in text
    )


def _code_point(char: str) -> str:
    return f"\u27e6U+{ord(char):04X}\u27e7"


def _span(text: str) -> str:
    """`text` on one line, as code nothing inside it can end."""
    text = _inert(visible(text).replace("\n", " \u23ce ").replace("\t", " "))
    if "`" in text and ("$" in text or "\\" in text):
        # Cowork reads code as one backtick to the next, so it would take a `$` between two of these for math.
        text = text.replace("`", _code_point("`"))
    return _code_span(text)


def _short(text: str, limit: int = _LINE_CHARS) -> str:
    """`text` within `limit` characters: its start and its end, with an ellipsis for the rest."""
    if len(text) <= limit:
        return text
    end = limit // 4
    return f"{text[:limit - end - 1]}\u2026{text[-end:]}"


def _short_command(command: str) -> str:
    """A command on one line, its long words shortened first: a message goes, and the address and the flags stay."""
    if len(command) <= _LINE_CHARS:
        return command
    # What stands in a `$(...)` has quotes of its own, so it is one word for the command around it.
    apart = take_apart(command)
    try:
        words = shlex.split(apart.text)
    except ValueError:
        return _short(command, _COMMAND_CHARS)
    return _short(command if apart.held else " ".join(_short_word(w, apart.inner) for w in words), _COMMAND_CHARS)


def _short_word(word: str, made_by: Sequence[str]) -> str:
    """A word of a command, shortened, in the quotes it needs. `made_by` holds the commands that its marks stand for."""
    if SET_APART.search(word) is None:
        return shlex.quote(word if "://" in word else _short(word, _WORD_CHARS))
    pieces = SET_APART.split(word)  # What stands around the marks, and every other one a mark's number.
    return '"' + "".join(f"$({_short(made_by[int(piece)], _WORD_CHARS)})" if i % 2 else re.sub(r'(["\\])', r"\\\1", piece) for i, piece in enumerate(pieces)) + '"'


def _quote(text: str, limit: int) -> list[str]:
    """`text`, already `visible`, in a fence, and how much of it is left off."""
    cut = len(text) - limit
    left = "1 more character isn't" if cut == 1 else f"{cut:,} more characters aren't"
    return [_fence(text[:limit]), "", *([f"{left} shown here.", ""] if cut > 0 else [])]


# ── Who a send goes to ────────────────────────────────────────────────────

#: What a send's arguments call the people and the places it goes to, each with the word the card says before it.
_COPIES = ("with a copy to", "with a hidden copy to")
_NAMES_SOMEONE = re.compile(r"[@#+:]|^\d{7,}$")
_GOES_TO = {
    **dict.fromkeys(("to", "to_addrs", "to_addr", "to_emails", "to_email", "recipient", "recipients", "receiver",
                     "receivers", "torecipients"), "to"),
    **dict.fromkeys(("cc", "ccrecipients"), _COPIES[0]), **dict.fromkeys(("bcc", "bccrecipients"), _COPIES[1]),
    **dict.fromkeys(("channel", "channel_id", "chat_id", "room", "room_id", "conversation_id", "topic", "phone_number"), "to"),
    "subject": "with the subject",
}


@dataclass(frozen=True)
class _Set:
    """One change the code makes to what a name holds: a key it sets, `msg["To"] = ...`, `payload.update(to=...)`, or takes away (`value` is None)."""

    key: str
    value: ast.AST | None
    #: Where in the step it is, 0 for one of an earlier step.
    line: int
    #: How the code writes it: `[]`, or the method that makes the change.
    how: str
    #: Whether it stands on its own in the step or in a function, not under an `if` or in a loop.
    always: bool


class _Code:
    """What the steps' code gives its names and changes in them, read once:
    `people = [...]`, `people.append(...)`, `msg["To"] = ...` and
    `session.headers.update(...)`. A name a later step makes again starts over."""

    def __init__(self, trees: Sequence[ast.Module]) -> None:
        self.bound: dict[str, list[ast.AST]] = {}
        #: What a list or a set gains.
        self.added: dict[str, list[ast.AST]] = {}
        self.keys: dict[str, list[_Set]] = {}
        #: The names that change in a way this doesn't follow, and what a session is given, `session.verify = False`.
        self.unclear: set[str] = set()
        self.settings: dict[str, list[tuple[str, ast.AST | None]]] = {}
        for tree in trees:
            self.last = tree is trees[-1]
            for statement in tree.body:
                for target in statement.targets if isinstance(statement, ast.Assign) else ():
                    if isinstance(target, ast.Name):
                        self._start_over(target.id)
            alone = [s for n in ast.walk(tree) if isinstance(n, (ast.Module, *FUNCTIONS)) for s in n.body]
            always = {id(s.value if isinstance(s, ast.Expr) else s) for s in alone}
            for node in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0)):
                self._read(node, always=id(node) in always)

    def _start_over(self, name: str) -> None:
        self.unclear.discard(name)
        for held in (self.bound, self.added, self.keys, self.settings):
            held.pop(name, None)

    def _read(self, node: ast.AST, *, always: bool) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self._gives(target, node.value, always=always)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            if isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.List, ast.Tuple, ast.Set, ast.Name)):
                self.bound.setdefault(node.target.id, []).append(node.iter)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if isinstance(node.op, ast.BitOr) and isinstance(node.value, ast.Dict):
                self._keys_of(node.target.id, node.value, how="update", always=always)
            else:
                self.added.setdefault(node.target.id, []).append(node.value)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    self._key(target.value.id, target.slice, None, how="del", always=always)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            self._called(node, node.func, always=always)

    def _gives(self, target: ast.AST, value: ast.AST, *, always: bool) -> None:
        holder = target.value if isinstance(target, (ast.Attribute, ast.Subscript)) else None
        if isinstance(target, ast.Name):
            self.bound.setdefault(target.id, []).append(value)
        elif isinstance(target, ast.Subscript) and isinstance(holder, ast.Name):
            self._key(holder.id, target.slice, value, how="[]", always=always)
        elif isinstance(target, ast.Subscript) and isinstance(holder, ast.Attribute) and isinstance(holder.value, ast.Name):
            self.settings.setdefault(holder.value.id, []).append((holder.attr, ast.Dict([target.slice], [value])))
        elif isinstance(target, ast.Attribute) and isinstance(holder, ast.Name):
            self.settings.setdefault(holder.id, []).append((target.attr, value))

    def _called(self, call: ast.Call, method: ast.Attribute, *, always: bool) -> None:
        holder, how = method.value, method.attr
        if isinstance(holder, ast.Attribute) and isinstance(holder.value, ast.Name) and how in ("update", "set", "setdefault"):
            given = call.args[0] if how == "update" and len(call.args) == 1 and not call.keywords else None
            self.settings.setdefault(holder.value.id, []).append((holder.attr, given))
        if not isinstance(holder, ast.Name):
            return
        if how in ("append", "add", "insert", "extend") and call.args:
            self.added.setdefault(holder.id, []).append(call.args[-1])
        elif how in ("add_header", "replace_header", "setdefault") and len(call.args) > 1:
            self._key(holder.id, call.args[0], call.args[1], how=how, always=always)
        elif how == "update":
            for given in (*call.args, ast.Dict([ast.Constant(k.arg) if k.arg else None for k in call.keywords], [k.value for k in call.keywords])):
                self._keys_of(holder.id, given, how=how, always=always)
        elif how == "pop" and call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
            self._key(holder.id, call.args[0], None, how=how, always=always)
        elif how in ("pop", "remove", "discard", "clear", "popitem"):
            self.unclear.add(holder.id)

    def _keys_of(self, name: str, given: ast.AST, *, how: str, always: bool) -> None:
        if not isinstance(given, ast.Dict) or None in given.keys:
            self.unclear.add(name)
            return
        for key, value in zip(given.keys, given.values, strict=True):
            self._key(name, key, value, how=how, always=always)

    def _key(self, name: str, key: ast.AST | None, value: ast.AST | None, *, how: str, always: bool) -> None:
        if isinstance(key, ast.Constant):
            line = getattr(key, "lineno", getattr(value, "lineno", 0)) if self.last else 0
            self.keys.setdefault(name, []).append(_Set(str(key.value), value, line, how, always))
        else:
            self.unclear.add(name)

    def set_before(self, names: Iterable[str], line: int, *, mail: bool = False) -> list[_Set]:
        """The keys that the code sets in what some names hold before one of the step's lines. Of a name that
        holds several things it can't say which has them, but a mail's headers all count."""
        return sorted((one for name in names for one in self.keys.get(name, ()) if one.line <= line and (
            len(self.bound.get(name, ())) < 2 or mail and one.how in ("[]", "add_header"))), key=lambda one: one.line)

    def held(self, node: ast.AST | None) -> ast.AST | None:
        """What a name holds, when the code gives it one thing."""
        bound = self.bound.get(node.id, []) if isinstance(node, ast.Name) else []
        return bound[0] if len(bound) == 1 else node


def _call_of(send: OutsideSend) -> ast.Call | None:
    """The call that sends, as the code writes it."""
    return next((n for n in ast.walk(parsed(send.call) or ast.Module([], [])) if isinstance(n, ast.Call)), None)


def _names_in(nodes: Iterable[ast.AST]) -> list[str]:
    return list(dict.fromkeys(n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)))


def _changed_since(send: OutsideSend, code: _Code) -> dict[str, ast.AST]:
    """The parts of a send that the list shows as they were first written, before the step changed them,
    `payload.pop("cc")`, each with what the call is given for it."""
    call = _call_of(send)
    given = {k.arg: k.value for k in call.keywords} | {f"argument {i}": a for i, a in enumerate(call.args, 1)} if call is not None else {}
    parts = {part.name: given[part.name] for part in send.parts if part.shown and part.name in given}
    names = {part: _names_in([node, *([held] if (held := code.held(node)) is not None else [])]) for part, node in parts.items()}
    return {part: node for part, node in parts.items() if code.unclear & set(names[part]) or code.set_before(names[part], send.line)}


#: The settings of a request that don't change what it does beyond what the list says, and the headers that don't.
_PLAIN_SETTINGS = frozenset({"url", "method", "timeout", "auth", "token", "stream", "base_url"})
_PLAIN_HEADERS = frozenset({"authorization", "content-type", "accept", "user-agent"})


def _unlisted(send: OutsideSend, code: _Code) -> list[ast.AST]:
    """The settings of a request, or the session it goes through, that may change what it does and that the
    list doesn't show: a header such as `X-HTTP-Method-Override`, a proxy, a cookie."""
    call = _call_of(send)
    if call is None or send.route != "http":
        return []
    shown = {part.name.partition(": ")[0] for part in send.parts} | {"json", "data", "params", "content", "files"}

    def plain(name: str | None, value: ast.AST | None) -> bool:
        held = code.held(value)
        if name is None:  # `requests.post(**opts)`
            return isinstance(held, ast.Dict) and all(plain(getattr(k, "value", None), v) for k, v in zip(held.keys, held.values, strict=True))
        return name in shown or name in _PLAIN_SETTINGS or name == "headers" and _plain_headers(value, code, send.line)

    out = [k.value for k in call.keywords if not plain(k.arg, k.value)]
    session = call.func.value if isinstance(call.func, ast.Attribute) else None
    made = code.held(session)
    given = [(k.arg, k.value) for k in made.keywords] if isinstance(made, ast.Call) else []
    if isinstance(session, ast.Name) and not all(plain(name, value) for name, value in (*given, *code.settings.get(session.id, ()))):
        out.append(session)
    return out


def _plain_headers(value: ast.AST | None, code: _Code, line: int) -> bool:
    """Whether headers say only who asks and in what form, and all their names are written out."""
    held, name = code.held(value), value.id if isinstance(value, ast.Name) else ""
    if not isinstance(held, ast.Dict) or name in code.unclear:
        return False
    names = [getattr(key, "value", None) for key in held.keys] + [one.key for one in code.set_before([name], line)]
    return all(str(one).lower() in _PLAIN_HEADERS for one in names)


def _said(part: SentPart, call: ast.Call | None) -> ast.AST:
    """A part's value: the list or the call its text is the code of, its text itself, or, where that is
    only how the step makes it, what the call is given for it."""
    tree = parsed(part.text)
    value = tree.body[0].value if isinstance(tree, ast.Module) and len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) else None
    if value is None and not part.shown:
        return next((k.value for k in (call.keywords if call is not None else ()) if k.arg == part.name), ast.Name(part.text))
    if value is None or part.shown and not (
        isinstance(value, (ast.List, ast.Tuple, ast.Dict)) and not any(isinstance(n, ast.Name) for n in ast.walk(value))
    ):
        return ast.Constant(part.text)
    return value


def _values(node: ast.AST, code: _Code, followed: set[str] | None = None) -> list[tuple[str, bool]]:
    """The people or the text a value names, each with whether the code
    writes it out. A name is followed once: its people are listed by then."""
    followed = set() if followed is None else followed
    held: list[ast.AST] | None = None
    if isinstance(node, ast.Constant):
        return [(str(node.value), True)] if node.value not in (None, "") else []
    if isinstance(node, ast.Name) and len(bound := code.bound.get(node.id, [])) == 1 and node.id not in code.unclear:
        held = [] if node.id in followed else [*bound, *code.added.get(node.id, ())]
        followed.add(node.id)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        held = node.elts
    elif isinstance(node, ast.Dict):  # `{"email": "a@example.com", "name": "A"}`
        held = [v for k, v in zip(node.keys, node.values, strict=True)
                if isinstance(k, ast.Constant) and str(k.value).lower() in ("email", "address", "emailaddress", "id")]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join" and node.args:
        held = node.args[:1]  # `", ".join(people)`
    if held is None:
        try:
            return [(ast.unparse(node), False)]
        except RecursionError:
            return [("...", False)]
    return [value for item in held for value in _values(item, code, followed)]


def _people(value: str) -> list[str]:
    """The addresses one text names, as a header does, or the text itself where it names none or isn't well formed."""
    found = [address for _, address in getaddresses([value])] if "@" in value else []
    return found if found and all(found) else [value]


def _goes_to(send: OutsideSend, code: _Code) -> tuple[str, list[_Detail]]:
    """Whom `send` reaches, in the words its line ends with, and each list of people too long for it."""
    found: list[tuple[str, ast.AST]] = []
    call, changed = _call_of(send), _changed_since(send, code)
    later: list[_Set] = []
    for part in send.parts:
        name = part.name.rpartition(": ")[2]  # `json: to`, one key of a long body.
        if name.lower() in _GOES_TO:
            found.append((name, changed.get(name) or _said(part, call)))
        elif (tree := code.held(changed[part.name]) if part.name in changed else parsed(part.text)) is not None:
            if isinstance(tree, ast.Module) and len(tree.body) > 1:  # The code that makes it, where another function's has the same names.
                own = _Code([tree])
                later += [replace(one, always=False) for held in own.keys if len(code.bound.get(held, ())) > 1 for one in own.keys[held]]
            found += [(str(k.value), v) for n in ast.walk(tree) if isinstance(n, ast.Dict)
                      for k, v in zip(n.keys, n.values, strict=True) if isinstance(k, ast.Constant)]
    given = [] if call is None else call.args
    if send.route == "mail" and call is not None:
        # `sendmail(sender, people, text)`, `send_message(msg, sender, people)`
        at = {"sendmail": 1, "send_message": 2}.get(wc._last_name(call.func))
        found += [("to", people) for people in given[at:at + 1]] if at is not None else []
    named = {part.name.lower() for part in send.parts}  # What the message held as it was sent.
    names = _names_in([*given, *(k.value for k in (call.keywords if call is not None else ()))])
    for one in [*later, *code.set_before(names, send.line, mail=send.route == "mail")]:
        key = one.key.lower()
        adds = one.how == "add_header" or one.how == "[]" and send.route == "mail"
        if one.always and not adds:
            found = [held for held in found if held[0].lower() != key]
            named.discard(key)
        if one.value is not None and not (adds and key in named):
            found.append((one.key, one.value))
    said: dict[str, dict[tuple[str, bool], None]] = {}
    for name, node in found:
        if (word := _GOES_TO.get(name.lower().replace("-", "_"))) is None:
            continue
        for value, written in _values(node, code):
            # `"to": "2026-01-31"` ends a report's dates and names no one.
            if send.route == "http" and name.lower() == "to" and written and not _NAMES_SOMEONE.search(value):
                continue
            for who in _people(value) if written and word != "with the subject" else [value]:
                said.setdefault(word, {})[who, written] = None
    out, details = "", []
    for word in dict.fromkeys(_GOES_TO.values()):
        if not (values := list(said.get(word, ()))):
            continue
        out += f", {word} " + ", ".join(
            _span(_short(value, _WORD_CHARS)) + ("" if written else " (the step works it out as it runs)")
            for value, written in values[:_PEOPLE])
        if len(values) > _PEOPLE:
            out += f" and {len(values) - _PEOPLE:,} more"
            details.append(_Detail("Everyone", f"goes {word}", "\n".join(value for value, _ in values)))
    if send.route == "mail" and not any(said.get(word) for word in ("to", *_COPIES)):
        out += ". The check can't tell who gets it"
    return out, details


# ── The list ──────────────────────────────────────────────────────────────

#: A part of an address only the step knows, by its code, and one of a command, whose own braces mean something else.
_WORKED_OUT = re.compile(r"\{[^{}]*\}")
_FILLED_IN = "{...}"


def _address(target: str) -> str:
    """Where a request goes, and what of its address only the step knows."""
    host = target.partition("://")[2].partition("/")[0] if "://" in target else target.partition("/")[0]
    if not target:
        return "an address the step works out as it runs"
    if _WORKED_OUT.search(host):
        return f"an address the step works out as it runs, {_span(_short(target))}"
    works_out = ", where the step works out the part in braces as it runs" if _WORKED_OUT.search(target) else ""
    return f"{_span(_short(target))}{works_out}"


#: What a project file's code does, when a line calls into it, and when that line is known to change a connected source.
_FILE_SENDS = "sends something outside this computer"
_FILE_CHANGES_DATA = "changes data in a connected source"


def _what(send: OutsideSend) -> str:
    """What one send does and where it goes."""
    if send.route == "http":
        if send.action == "a request":
            what = "send a request, whose method the step picks as it runs,"
        else:
            what = f"send {send.action if send.action.isalpha() else _span(send.action)}"
        at = "" if send.target else f", in {_span(_short(send.call))}"
        return f"{what} to {_address(send.target)}{at}"
    if send.route == "program":
        first, _, then = send.target.partition("\n")
        if then and send.note.startswith("The first line runs"):
            return f"run {_span(_short_command(first))}, which runs {_span(_short_command(then))}"
        return f"run {_span(_short_command(send.target))}"
    if send.route == "mail":
        return "send an email"
    if send.route == "remote_file":
        return f"write a file to {_address(send.target)}" + ("" if send.target else f", in {_span(_short(send.call))}")
    if send.route == "socket":
        return f"send data over a network connection{f' to {_span(_short(send.target))}' if send.target else ''}, in {_span(_short(send.call))}"
    if send.route == "database":
        return f"change data in a connected source, in {_span(_short(send.call))}"
    if send.route == "script":
        # The file's own text isn't on the card.
        file = _span(_short(send.target))
        what = f"import {file}" if send.action == "import" else f"call {_span(_short(send.action))} from {file}"
        if send.named:
            return f"{what}, {'a file' if send.named == send.target else f'which loads {_span(_short(send.named))}, a file'} that the check can't read"
        return f"{what}, a file whose code {_FILE_SENDS}. This card doesn't show that code"
    source = send.target or send.library
    return f"call {_span(_short(send.action))}" + (f" from {_span(_short(source))}" if source else "")


def _send_item(send: OutsideSend, code: _Code, *, command: bool) -> _Item:
    people, details = _goes_to(send, code)
    says = _what(send) + people
    if send.script:
        says += f", in {_span(send.script)}"
    if send.note and not (send.note.startswith("The first line runs") and "\n" in send.target):
        says += f". {send.note.removesuffix('.').replace('{}', _span(_short(send.named)))}"
    whole = send.target if send.route in ("http", "remote_file", "program") else send.call
    shortened = _short_command(whole) != whole if send.route == "program" else len(whole) > _LINE_CHARS
    # A command step shows its whole command, which holds this one but where another program starts it.
    if shortened and not (command and "\n" not in send.target):
        details.append(_Detail("The whole of", "", whole))
    verb = "runs or sends" if send.route == "program" else "sends"
    changed = _changed_since(send, code)
    for part in send.parts:
        if part.shown and part.name.lower() in _GOES_TO and len(part.text) <= _WORD_CHARS:
            continue  # Its line says it.
        then = ", before the step changes it" if part.name in changed else _worked_out(part, send)
        details.append(_Detail("What", f"{verb} as {_span(part.name)}{then}", part.text))
    return _Item(line=send.line, says=says, details=tuple(details))


def _worked_out(part: SentPart, send: OutsideSend) -> str:
    """What the card says of a part the check couldn't read whole, naming its pieces that aren't known yet."""
    if part.shown and not (send.route == "program" and _FILLED_IN in part.text):
        return ""
    if not part.run_time or part.run_time == (part.text,):
        return ", which the step makes or reads as it runs"
    pieces = [_span(_short(piece)) for piece in part.run_time]
    named = f"{', '.join(pieces[:-1])} and {pieces[-1]}" if len(pieces) > 1 else pieces[0]
    return f", where the step works out {named} as it runs"


def _sql_item(write: SqlWrite) -> _Item:
    text = _statement_text(write)
    values = f" and the values {_span(_short(write.values))}" if write.values else ""
    where = f", in {_span(write.script)}" if write.script else ""
    works_out = ", where the step fills in the part in braces as it runs" if write.run_time_parts else ""
    return _Item(line=write.line, says=f"change data in a connected source with {_span(_short(write.statement))}{values}{works_out}{where}",
                 details=(_Detail("The whole of", "", text),) if len(text) > _LINE_CHARS or "\n" in write.statement else ())


def _call_item(call: CallWrite) -> _Item:
    where = f", in {_span(call.script)}" if call.script else ""
    details = [_Detail("The whole of", "", call.call)] if len(call.call) > _LINE_CHARS else []
    if call.runs and call.runs != call.call:
        details.append(_Detail("The code", "runs", call.runs))
    return _Item(line=call.line, says=f"{_CALL_VIA[call.via]}, in {_span(_short(call.call))}{where}", details=tuple(details))


def _same(a: str, b: str) -> bool:
    """Whether one of two pieces of code holds the other."""
    a, b = " ".join(a.split()), " ".join(b.split())
    return a in b or b in a


def _joined(items: Sequence[_Item]) -> _Item:
    """One entry for one action, with what each reading of it knows."""
    says = items[0].says
    if any(item.says.startswith("change data") for item in items[1:]):
        says = says.replace(_FILE_SENDS, _FILE_CHANGES_DATA)
    return replace(items[0], says=says, details=tuple(dict.fromkeys(d for item in items for d in item.details)))


def _once(sends: Sequence[OutsideSend]) -> list[list[OutsideSend]]:
    """The sends, those that say the same thing twice together: a request read as `gql(ADD)` makes it and as the function
    `gql` holds it, or a call into a project file, listed as the file's and as the change to a database that it makes."""
    out: list[list[OutsideSend]] = []
    for send in sends:
        for held in out:
            first = held[0]
            if (first.line, first.call, first.script) != (send.line, send.call, send.script):
                continue
            if {first.route, send.route} == {"script", "database"}:
                change, call = (first, send) if first.route == "database" else (send, first)
                if change.action not in change.call and call.action in call.call:
                    held[:] = [call, change]
                    break
            elif (first.route, first.action, first.target, first.note) == (send.route, send.action, send.target, send.note):
                known, less = sorted((_unknown(first), _unknown(send)), key=len)
                if known < less or first == send:
                    held.insert(0 if _unknown(send) < _unknown(first) else len(held), send)
                    break
        else:
            out.append([send])
    return out


def _unknown(send: OutsideSend) -> set[tuple[str, str]]:
    """The pieces of what a send holds that only the run knows."""
    return {(part.name, piece) for part in send.parts for piece in part.run_time}


def _items(writes: CellWrites, code: _Code, *, command: bool = False, together: bool = False) -> list[_Item]:
    """Everything the step would change outside this computer, in the order of
    its code. Two parts of the check may find the same change: it is listed
    once. With `together`, the statements that add rows to one table are one."""
    sends: dict[int, list[OutsideSend]] = {}
    for send in writes.sends:
        sends.setdefault(send.line, []).append(send)
    sql = [w for w in writes.sql if not any(
        w.statement in s.target or any(w.statement in part.text for part in s.parts) for s in sends.get(w.line, ()))]
    read = [w.line for w in sql]  # A statement the check read says more than the call that runs it.
    sent = [s for s in writes.sends if s.route != "database" or s.action != "SQL" or read.count(s.line) < sum(
        o.route == "database" for o in sends[s.line])]
    calls = [c for c in writes.calls if not any(_same(c.call, s.call) for s in sends.get(c.line, ()))]
    items = [*(_rows_items(sql) if together else map(_sql_item, sql)), *map(_call_item, calls),
             *(_joined([_send_item(s, code, command=command) for s in held]) for held in _once(sent))]
    return sorted(items, key=lambda item: item.line)


_ADDS_ROWS = re.compile(r"\s*(insert\s+into\s+[\w.\"`\[\]]+)", re.I)


def _rows_items(sql: Sequence[SqlWrite]) -> Iterator[_Item]:
    """The statements, with those that add rows to one table on one line, for
    a step that fills a table with more of them than the card has lines."""
    groups: dict[tuple[object, str], list[SqlWrite]] = {}
    for n, write in enumerate(sql):
        found = _ADDS_ROWS.match(write.statement)
        groups.setdefault((" ".join(found.group(1).split()).upper() if found else n, write.script), []).append(write)
    for (_, script), held in groups.items():
        if len(held) == 1:
            yield _sql_item(held[0])
            continue
        starts = _span(_short(" ".join(_ADDS_ROWS.match(held[0].statement).group(1).split())))
        yield _Item(
            line=held[0].line,
            says=f"change data in a connected source with {len(held):,} statements that each start with {starts}"
                 + (f", in {_span(script)}" if script else ""),
            details=(_Detail("The statements of", "", "\n".join(map(_statement_text, held))),),
        )


# ── The whole card ────────────────────────────────────────────────────────

def _numbers(found: Iterable[int]) -> str:
    """`1, 4 and 8 to 23`."""
    runs: list[list[int]] = []
    for n in sorted(set(found)):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    said = [str(a) if a == b else f"{a} to {b}" for a, b in runs]
    return said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"


def _left_out(texts: Sequence[_Text], kept: int) -> list[str]:
    """The line that names each text the card has no room for."""
    out, shown = texts[kept:], {t.item for t in texts[:kept]}
    if not out:
        return []
    named = []
    if whole := [t.item for t in out if t.item and t.item not in shown]:
        named.append(f"what {_numbers(whole)} would send")
    if rest := [t.item for t in out if t.item in shown and t.item]:
        named.append(f"the rest of what {_numbers(rest)} would send")
    named += [t.lead[:1].lower() + t.lead[1:] for t in out if not t.item]
    return [f"Not shown here, because the card has no more room: {', and '.join(named)}.", ""]


def _most(low: int, high: int, fits: Callable[[int], bool]) -> int:
    """The largest number from `low` to `high` that fits, given that `low` does."""
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if fits(middle) else (low, middle - 1)
    return low


def _laid_out(head: Sequence[str], texts: Sequence[_Text], foot: Sequence[str]) -> str | None:
    """The card: `head` and `foot` whole, and as much of `texts` between them
    as there is room for. None when `head` and `foot` don't fit on their own."""
    texts = [_Text(t.lead, visible(t.text).strip("\n"), t.item) for t in texts]

    def card(kept: int, limit: int, code: int = 0) -> str:
        lines = list(head)
        for t in texts[:kept]:
            most = max(limit, code) if not t.item else limit
            if "\n" not in t.text and len(t.text) <= _FEWEST_CHARS:
                lines += [f"{t.lead}: {_span(t.text)}", ""]
            else:
                lines += [f"{t.lead}:", "", *_quote(t.text, most)]
        return "\n".join([*lines, *_left_out(texts, kept), *foot])

    def fits(kept: int, limit: int, code: int = 0) -> bool:
        return len(card(kept, limit, code)) <= CARD_CHARS

    if not fits(0, 0):
        return None
    kept = len(texts) if fits(len(texts), _FEWEST_CHARS) else _most(0, len(texts), lambda n: fits(n, _FEWEST_CHARS))
    limit = _most(_FEWEST_CHARS, _TEXT_CHARS, lambda n: fits(kept, n))
    return card(kept, limit, _most(limit, CARD_CHARS, lambda n: fits(kept, limit, n)))


def _listed(items: Sequence[_Item], *, lines: bool) -> list[str]:
    return [f"{n}. Line {item.line}: {item.says}." if lines and item.line else f"{n}. {item.says[:1].upper()}{item.says[1:]}."
            for n, item in enumerate(items, 1)]


def _texts_of(items: Sequence[_Item]) -> list[_Text]:
    return [_Text(" ".join([d.before, "it" if len(items) == 1 else str(n), *([d.after] if d.after else [])]), d.text, n)
            for n, item in enumerate(items, 1) for d in item.details]


def _bound(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _made_earlier(writes: CellWrites, code: str, read: _Code, earlier: Sequence[str]) -> list[_Text]:
    """The earlier steps' code that made what this step sends by its name alone, as `msg` in `send_message(msg)`,
    or that set how it sends it, as `session.headers.update(...)` does."""
    names = {n.id for send in writes.sends for part in send.parts if not part.shown
             for n in ast.walk(parsed(part.text) or ast.Module([], [])) if isinstance(n, ast.Name)}
    names |= {name for send in writes.sends for name in _names_in(_unlisted(send, read))}
    names -= _bound(parsed(code) or ast.Module([], []))
    made: dict[str, list[str]] = {}
    for cell in earlier if names else ():
        tree = parsed(cell)
        for statement in tree.body if isinstance(tree, ast.Module) else ():
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                continue
            bound = _bound(statement)
            # `msg["To"] = ...` and `msg.attach(...)` change what an earlier statement bound.
            stored = {id(n) for a in ast.walk(statement) if isinstance(a, ast.Assign) for t in a.targets for n in ast.walk(t)}
            changed = {n.value.id for n in ast.walk(statement) if isinstance(n, (ast.Attribute, ast.Subscript))
                       and isinstance(n.value, ast.Name)
                       and (id(n) in stored or isinstance(n.ctx, ast.Store) or isinstance(statement, ast.Expr) and isinstance(n, ast.Attribute))}
            source = ast.get_source_segment(cell, statement) or ast.unparse(statement)
            for name in names & (bound | changed):
                made[name] = [*(() if name in bound else made.get(name, ())), source]
    return [_Text(f"{_span(name)}, which an earlier step made", scrub_output("\n".join(lines)))
            for name, lines in sorted(made.items())]


def _says_it_all(writes: CellWrites, code: str, read: _Code) -> bool:
    """Whether the list and the texts under it already show all of a step that only sends what they name."""
    if writes.unchecked or writes.sql or writes.calls or not writes.sends:
        return False
    if any(not part.shown or _WORKED_OUT.search(send.target) for send in writes.sends for part in send.parts):
        return False
    if any(_unlisted(send, read) or _changed_since(send, read) for send in writes.sends):
        return False
    tree = parsed(code)
    top = {line for s in tree.body if isinstance(s, (ast.Expr, ast.Assign)) for line in range(s.lineno, (s.end_lineno or s.lineno) + 1)
           } if isinstance(tree, ast.Module) else set()
    # A library's client is made on another line, which may be the only one that says where it sends.
    return all(s.route == "http" and s.parts and not s.note and s.line in top for s in writes.sends)


def _shows_command(writes: CellWrites, command: str) -> bool:
    """Whether the one line of a command step already is its whole command."""
    if len(writes.sends) != 1 or writes.sql or writes.calls or writes.unchecked:
        return False
    (send,) = writes.sends
    if command.strip() == send.target:
        return _short_command(command) == command
    if "$" in command or "`" in command or not all(part.shown for part in send.parts):
        return False  # Its quotes say what the shell fills in.
    try:
        return shlex.split(command) == shlex.split(send.target) and _short_command(send.target) == send.target
    except ValueError:
        return False


def _why_unread(writes: CellWrites) -> list[str]:
    """Why the check couldn't read a step, each reason with the code it quotes, cut to a few lines."""
    causes = writes.model_copy(update={"causes": writes.causes[:_CAUSES]})
    more = len(writes.causes) - _CAUSES
    return [*_cause_lines(causes, quote=lambda code: _quote(visible(code), _CAUSE_CHARS)),
            *([f"The check stopped at {more:,} more places like these.", ""] if more > 0 else [])]


def step_card(writes: CellWrites, code: str, *, earlier: Sequence[str] = (), guarded: bool = True) -> str | None:
    """The card for one step, or None when it changes more than a card can
    list. `earlier` is the code of the steps before it. With `guarded` the pad
    lets nothing out of the step but what the card lists."""
    from anton.core.tools.run_command import command_of, folder_of

    command, folder = command_of(code), folder_of(code)
    read = _Code([tree for source in (*earlier, code) if (tree := parsed(source)) is not None])
    texts: list[_Text] = []
    if command is None:
        texts += _made_earlier(writes, code, read, earlier)
        if not _says_it_all(writes, code, read):
            texts.append(_Text("The step's code", scrub_output(code)))
    elif not _shows_command(writes, command):
        texts.append(_Text("The whole command", scrub_output(command)))
    if writes.unchecked:
        foot = ["The check couldn't read all of this step, so Allow covers everything it does, listed here or not."]
    elif guarded:
        foot = ["Allow covers only what is listed here. Anton refuses anything else the step tries to send."]
    else:
        foot = ["Allow runs the whole step."]
    foot = [*foot, "", f"It runs only if you allow it. {_STOPS}"]
    for together in (False, True):
        items = _items(writes, read, command=command is not None, together=together)
        head = ["**Allow this step to change something outside this computer?**", ""]
        if items:
            head += ["This step would:", "", *_listed(items, lines=command is None), ""]
        if folder:
            head += [f"It runs in {_span(_short(scrub_output(folder)))}.", ""]
        if writes.unchecked:
            head += ["This step can't be checked before it runs.", "", *_why_unread(writes)]
        said = _texts_of(items)
        card = _laid_out(head, [*texts, *said] if writes.unchecked else [*said, *texts], foot)
        if card is not None:
            return card
    return None


def address_card(url: str) -> str:
    """The card for opening one address that changes something when it is only opened."""
    return _laid_out(
        ["**Allow this step to change something outside this computer?**", "",
         "This step would open an address that may change something when it is opened.", ""],
        [_Text("The address", scrub_output(url))],
        [f"Allow opens it once. It opens only if you allow it. {_STOPS}"],
    ) or ""


def app_card(
    *, app: str, file: str, source: str, connections: Sequence[str], writes: CellWrites | None,
) -> str:
    """The card for a page's own server before it starts. `writes` is what its
    code would change, None when the check couldn't read the code. Nothing
    watches the server while it runs, so an Allow covers all it does, and a
    list too long for the card says how many more there are."""
    items = [] if writes is None else _items(writes, _Code([tree for tree in (parsed(source),) if tree is not None]))
    unread = writes is None or writes.unchecked
    with_them = " with your saved connections" if connections else ""
    head = [f"**Allow this app to start{with_them}?**", ""]
    starts = f"This step would start {_span(_short(file))} for {_span(_short(app))}"
    if connections:
        head += [f"{starts}, with the credentials of:", "", *_quote(visible("\n".join(connections)), _TEXT_CHARS),
                 "While it runs it can read from them and write to them, and no card asks about each request.", ""]
    else:
        head += [f"{starts}.", ""]
    if unread:
        head += ["The check couldn't read this code, so this card can't say all that it sends.", ""]
        head += [] if writes is None else _why_unread(writes)
    foot = [f"Allow covers everything the app does while it runs. It starts only if you allow it. {_STOPS}"]

    def card(shown: int) -> str | None:
        lines = _listed(items[:shown], lines=True)
        more = len(items) - shown
        listed = ["Its code would, as it starts or while it runs:", "", *lines, ""] if lines else []
        listed += [f"It would make {more:,} more such changes, which this card has no room to list.", ""] if more else []
        texts = _texts_of(items[:shown])
        if unread and source.strip():
            texts.append(_Text("The app's code", scrub_output(source)))
        return _laid_out([*head, *listed], texts, foot)

    return card(_most(0, len(items), lambda n: card(n) is not None)) or ""
