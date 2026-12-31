"""What one command proves about the script it runs.

`python labels.py` runs a script whose changes wait for `--apply`, and
`BASE_URL=http://localhost:8000 python seed.py` one that sends to this
computer. The functions here leave out of a script's code what its command
proves it doesn't run, and fill in the addresses the command sets.

They act only on proof. A flag counts as not given when `argparse` or `click`
alone sets it and every word of the command is known; anything else the
script may do with it, such as a default from a config file, leaves every
branch in place. No other test is judged, whatever it compares.
"""

from __future__ import annotations

import ast
import posixpath
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

from anton.core.utils.sender_programs import names_this_computer

#: What a shell, a cell or another script fills in as it runs.
_RUN_TIME = re.compile(r"[$`{}\x00-\x08\ue000\ue001]")


@dataclass(frozen=True)
class ScriptRun:
    """How a command starts a script: the words after its name, None when
    the check doesn't have them all, and the settings its shell hands it."""

    args: tuple[str, ...] | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    #: The folder it runs in, where Python looks for modules when it runs one, `python -m app.sync`.
    folder: str = "."
    as_module: bool = False
    #: Whether it runs with nothing in that Python to refuse a send, as `python -I` does.
    unguarded: bool = False

    @property
    def words(self) -> tuple[str, ...] | None:
        """Every word, each as the script gets it, or None."""
        return None if self.args is None or any(_RUN_TIME.search(a) for a in self.args) else self.args

    @property
    def local(self) -> dict[str, str]:
        """The settings that name this computer."""
        return {name: value for name, value in self.env.items() if names_this_computer(value)}


# ── Paths ─────────────────────────────────────────────────────────────────

_SAME_PATH = frozenset({"Path", "PurePath", "str", "fspath", "abspath", "realpath", "normpath", "expanduser", "resolve", "absolute", "as_posix"})


def written_path(node: ast.AST | None, path: str, tree: ast.Module, *, depth: int = 0) -> str | None:
    """The text a value in the file at `path` has, such as `str(HERE / "b.py")` with
    `HERE = Path(__file__).parent`; None when the code doesn't write it all out."""
    def of(inner: ast.AST | None) -> str | None:
        return written_path(inner, path, tree, depth=depth + 1)

    if depth > 12:
        return None
    if isinstance(node, ast.Constant):
        return str(node.value) if isinstance(node.value, (str, int)) else None
    if isinstance(node, ast.Name):
        if node.id == "__file__":
            return path
        stored = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == node.id and not isinstance(n.ctx, ast.Load)
                  or isinstance(n, ast.arg) and n.arg == node.id]
        made = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == node.id for t in n.targets)]
        return of(made[0]) if len(stored) == len(made) == 1 else None
    if isinstance(node, ast.JoinedStr):
        parts = [of(part.value if isinstance(part, ast.FormattedValue) else part) for part in node.values]
        return None if None in parts else "".join(p for p in parts if p is not None)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
        left, right = of(node.left), of(node.right)
        if left is None or right is None:
            return None
        return posixpath.normpath(posixpath.join(left, right)) if isinstance(node.op, ast.Div) else left + right
    if isinstance(node, ast.Attribute):
        if ast.unparse(node) == "sys.executable":
            return "python3"
        held = of(node.value) if node.attr in ("parent", "name", "stem") else None
        if held is None:
            return None
        base = posixpath.basename(held)
        return _above(held, 1) if node.attr == "parent" else base if node.attr == "name" else posixpath.splitext(base)[0]
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
        held, up = of(node.value.value), of(node.slice)
        return _above(held, int(up) + 1) if held is not None and up is not None and up.isdigit() else None
    if isinstance(node, ast.Call):
        last = last_name(node.func)
        given = [of(a) for a in node.args]
        if ast.unparse(node.func) in ("os.getcwd", "Path.cwd"):
            return "."
        on_a_path = last == "joinpath" and isinstance(node.func, ast.Attribute)
        if on_a_path or ast.unparse(node.func).endswith("path.join"):
            parts = [of(node.func.value), *given] if on_a_path else given
            return None if None in parts else posixpath.normpath(posixpath.join(*(p for p in parts if p is not None)))
        if last == "dirname" and len(given) == 1:
            return None if given[0] is None else _above(given[0], 1)
        if last in _SAME_PATH:
            return given[0] if node.args else of(node.func.value) if isinstance(node.func, ast.Attribute) else None
    return None


def _above(path: str, levels: int) -> str:
    """The folder some levels above a path, from the same place: above `s.py` is `.`, and above that `..`."""
    for _ in range(levels):
        path = posixpath.normpath(posixpath.join(path, ".."))
    return path


def folders_added(tree: ast.Module, path: str) -> tuple[str, ...]:
    """The folders a script adds to where Python looks for modules: `sys.path.insert(0, str(HERE / "lib"))`."""
    given = [n.args[-1] for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
             and ast.unparse(n.func) in ("sys.path.insert", "sys.path.append")]
    for node in ast.walk(tree):
        target = node.target if isinstance(node, ast.AugAssign) else node.targets[0] if isinstance(node, ast.Assign) else None
        if target is not None and ast.unparse(target).startswith("sys.path") and isinstance(node.value, ast.List):
            given += node.value.elts
        elif isinstance(node, ast.Call) and node.args and ast.unparse(node.func) == "sys.path.extend" and isinstance(node.args[0], ast.List):
            given += node.args[0].elts
    return tuple(dict.fromkeys(f for g in given if (f := written_path(g, path, tree)) is not None))


# ── Python ────────────────────────────────────────────────────────────────

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
Function = ast.FunctionDef | ast.AsyncFunctionDef
#: How many functions deep a flag is followed as one passes it to the next.
_PASSES = 4
_BLOCKS = ("body", "orelse", "finalbody")
_ENVIRONMENT = frozenset({"os.environ", "environ"})
_ENVIRONMENT_READS = frozenset({"os.environ.get", "environ.get", "os.getenv", "getenv"})
#: What may set a flag's value, or a variable, with no name for it in the code.
_SETS_UNNAMED = frozenset({
    "setattr", "vars", "globals", "locals", "exec", "eval", "__dict__", "Namespace", "fromfile_prefix_chars",
    "prefix_chars", "parse_known_args", "parse_intermixed_args", "REMAINDER", "namespace",
})
#: What may set a `click` flag from elsewhere than the command's own words, or run a command with others.
_SETS_CLICK_FLAGS = frozenset({
    "auto_envvar_prefix", "default_map", "envvar", "invoke", "forward", "callback", "make_context", "params",
    "token_normalize_func", "CliRunner", "context_settings", "result_callback", "argv", "rich_click", "cloup",
})

#: `click`'s own decorators, none of which changes what a flag's parameter is given.
_CLICK_DECORATORS = frozenset({
    "command", "group", "option", "argument", "pass_context", "pass_obj", "version_option", "help_option", "password_option",
    "confirmation_option",
})


def parsed(text: str) -> ast.Module | None:
    """The tree of Python code, or None when Python can't read it."""
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def last_name(node: ast.AST | None) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def called_name(node: ast.AST | None) -> str:
    return last_name(node.func) if isinstance(node, ast.Call) else ""


def _names(tree: ast.AST) -> set[str]:
    """Every name code uses: a variable, an attribute, an argument's name or an import."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.alias):
            out |= {node.name, node.asname or node.name}
        elif isinstance(node, ast.keyword):
            out.add(node.arg or "**")
        else:
            out.add(last_name(node))
    return out


def _is_argv(node: ast.AST) -> bool:
    """`sys.argv[1:]`, which is what `parse_args()` reads itself."""
    return ast.unparse(node) == "sys.argv[1:]"


@dataclass(frozen=True)
class _Switch:
    """An on/off flag: how a command spells it to turn it on or off, and what it is when no word does."""

    on: list[str]
    off: list[str]
    default: bool

    def told(self, words: Iterable[str], *, alone: bool) -> bool | None:
        """What a command makes of it, None when that isn't sure (`_given`)."""
        words = list(words)
        on, off = _given(words, self.on, alone=alone), _given(words, self.off, alone=alone)
        return self.default if on is False and off is False else on if off is False else None if on is not False or off is None else False


def _plain_flag(call: ast.Call, *, on: str) -> _Switch | None:
    """The on/off flag that an option is, or None for any other option. `on` is the keyword that makes it
    one: `is_flag=True`, or `action="store_true"`, `"store_false"` or `argparse.BooleanOptionalAction`."""
    words = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    given = {k.arg: k.value.value if isinstance(k.value, ast.Constant) else k.value for k in call.keywords}
    kind, both = given.get(on), last_name(next((k.value for k in call.keywords if k.arg == on), None)) == "BooleanOptionalAction"
    default = given.get("default", None if both else kind == "store_false")
    if not both and kind not in ("store_true", "store_false", True) or not isinstance(default, bool) or (
        not both and default is not (kind == "store_false")
    ) or not set(given) <= {on, "default", "help", "dest", "show_default"} or len(words) != len(call.args):
        return None
    if not words or not all(w.startswith("-") for w in words):
        return None
    if both:
        return _Switch(words, [f"--no-{w[2:]}" for w in words if w.startswith("--")], default)
    return _Switch([], words, True) if kind == "store_false" else _Switch(words, [], False)


def _takes_the_rest(call: ast.Call) -> bool:
    """Whether an option takes every word after it, a flag's too: `nargs="..."`, as `argparse.REMAINDER` is."""
    return any(k.arg == "nargs" and isinstance(k.value, ast.Constant) and k.value.value in ("...", "A...") for k in call.keywords)


def _given(words: Iterable[str], flags: list[str], *, alone: bool) -> bool | None:
    """Whether a command gives a flag, spelled any of these ways. That it does
    is only sure where one option alone has the flag (`alone`)."""
    words = list(words)
    if not any(_may_give(word, flag) for word in words for flag in flags):
        return False
    return True if alone and "--" not in words and any(w in flags for w in words) else None


def _makes_a_parser(value: ast.AST | None) -> bool:
    return isinstance(value, ast.Call) and ast.unparse(value.func) in ("argparse.ArgumentParser", "ArgumentParser")


#: The settings of a parser that leave what its flags are given as each flag says.
_PLAIN_SETTINGS = frozenset({
    "prog", "usage", "description", "epilog", "formatter_class", "add_help", "allow_abbrev", "exit_on_error", "help", "aliases", "parents",
    "title", "dest", "metavar", "required",
})
_ASKS_FOR_HELP = frozenset({"--help", "-h"})


class _Flags:
    """The on/off flags of a script that `argparse` alone sets, with what one command makes of each."""

    def __init__(self, tree: ast.Module, words: tuple[str, ...]) -> None:
        self.tree = tree
        self.words = words
        self.nodes = list(ast.walk(tree))
        self.calls = [n for n in self.nodes if isinstance(n, ast.Call)]
        self.functions = [n for n in self.nodes if isinstance(n, FUNCTIONS)]
        # The functions with a parameter of the same name as the parsed flags, which may be something else there.
        self.shadowed: set[int] = set()
        self.parse: ast.Call | None = None
        self.held_in = self._namespace()
        #: The flags the parser takes that the command settles, and those whose value is one of its words.
        self.values = self._values() if self.held_in else {}
        self.picks = self._picks() if self.held_in else frozenset()

    def _namespace(self) -> str:
        """The one variable that holds what `parse_args()` gives and nothing else, or ""."""
        parses = [c for c in self.calls if called_name(c) == "parse_args" and isinstance(c.func, ast.Attribute)]
        if len(parses) != 1 or _names(self.tree) & _SETS_UNNAMED or not self._reads_the_command(parses[0]) or not self._plain_parser(parses[0]):
            return ""
        self.parse = parses[0]
        given = self._given_back(parses[0])
        kept = [n for n in self.nodes if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is given]
        targets = [t for n in kept for t in (n.targets if isinstance(n, ast.Assign) else [n.target])]
        name = targets[0].id if len(targets) == 1 and isinstance(targets[0], ast.Name) else ""
        return name if name and self._only(name, targets[0]) else ""

    def _given_back(self, parse: ast.Call) -> ast.Call:
        """What gives the script its parsed flags: `parse_args()` itself, or the one call of a function that only returns it."""
        helper = next((f for f in self.functions if isinstance(f.body[-1], ast.Return) and f.body[-1].value is parse), None)
        calls = [c for c in self.calls if helper is not None and isinstance(c.func, ast.Name) and c.func.id == helper.name]
        if helper is None or helper.decorator_list or isinstance(helper, ast.AsyncFunctionDef) or len(calls) != 1:
            return parse
        named = [n for n in self.nodes if isinstance(n, ast.Name) and n.id == helper.name]
        return calls[0] if len(named) == 1 and sum(isinstance(n, ast.Return) for n in ast.walk(helper)) == 1 else parse

    def _plain_parser(self, parse: ast.expr | None) -> bool:
        """Whether `argparse`'s own parser reads the words, and only code in this file touches it."""
        for node in self.nodes:
            module = f"{node.module}." if isinstance(node, ast.ImportFrom) else ""
            for alias in node.names if isinstance(node, (ast.Import, ast.ImportFrom)) else ():
                known = {"argparse": "argparse", "ArgumentParser": "argparse.ArgumentParser"}.get(alias.asname or alias.name)
                if known is not None and known != f"{module}{alias.name}":
                    return False
            if isinstance(node, ast.ClassDef) and node.name == "ArgumentParser":
                return False
        makes = {"add_argument_group", "add_mutually_exclusive_group", "add_subparsers", "add_parser"}
        own = {f.name for f in self.functions}
        assigned = [(t.id, n.value) for n in self.nodes if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
        reader = parse.func.value if isinstance(parse, ast.Call) and isinstance(parse.func, ast.Attribute) else None
        name = reader.id if isinstance(reader, ast.Name) else ""
        made = [value for given, value in assigned if given == name] if name else [reader]
        if not made or not all(_makes_a_parser(value) or called_name(value) in own for value in made):
            return False
        parsers = {given for given, value in assigned if given == name or _makes_a_parser(value) or called_name(value) in makes}
        for call in self.calls:
            if not (_makes_a_parser(call) or called_name(call) in makes):
                continue
            given_to = {k.arg or "**": k.value for k in call.keywords}
            above = given_to.get("parents", ast.List([]))
            if not set(given_to) <= _PLAIN_SETTINGS or not isinstance(above, (ast.List, ast.Tuple)) or not {last_name(p) for p in above.elts} <= parsers:
                return False  # `argument_default=True`, or a parent another file made, gives flags values of its own.
        # A function that makes the parser hands it back to the call that reads the words with it.
        makers = {called_name(value) for value in made if not _makes_a_parser(value)}
        handed_back = {id(n.value) for f in self.functions if f.name in makers and self._mentions(f.name) == len(made)
                       for n in ast.walk(f) if isinstance(n, ast.Return)}
        return all(self._stays_here(given, but=handed_back) for given in parsers)

    def _mentions(self, name: str) -> int:
        return sum(isinstance(n, ast.Name) and n.id == name for n in self.nodes)

    def _stays_here(self, name: str, *, but: AbstractSet[int] = frozenset()) -> bool:
        """Whether a variable is only read, printed, or handed to this file's own functions, `but` for some places."""
        own = {f.name for f in self.functions} | {"print"}
        fine = {id(n.value) for n in self.nodes if isinstance(n, (ast.Attribute, ast.FormattedValue))}
        for call in self.calls:
            theirs = isinstance(call.func, ast.Attribute) and last_name(call.func.value) != "self" and call.func.attr not in self._handler_keys()
            if called_name(call) in ("add_parser", "ArgumentParser") or not theirs and (called_name(call) in own or isinstance(call.func, ast.Attribute)):
                fine |= {id(a) for a in (*call.args, *(k.value for k in call.keywords), *(
                    held for a in call.args if isinstance(a, ast.List) for held in a.elts))}
                fine |= {id(held) for k in call.keywords if isinstance(k.value, ast.List) for held in k.value.elts}
        return all(id(n) in fine or id(n) in but for n in self.nodes
                   if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load))

    def _handler_keys(self) -> set[str]:
        """The names `set_defaults(func=push)` keeps functions of this file under."""
        own = {f.name for f in self.functions}
        return {k.arg for c in self.calls if called_name(c) == "set_defaults" for k in c.keywords if k.arg and last_name(k.value) in own}

    def _reads_the_command(self, call: ast.expr | None) -> bool:
        """Whether `parse_args` reads the command's own words, which nothing in the script changes."""
        if not isinstance(call, ast.Call) or call.keywords or len(call.args) > 1:
            return False
        given = call.args[0] if call.args else None
        fine = [given] if given is not None and _is_argv(given) else []
        if isinstance(given, ast.Name):
            inside = [f for f in self.functions if any(n is call for n in ast.walk(f))]
            if not inside or not self._takes_no_words(inside[-1], given.id, but=call):
                return False
            fine = [a for c in self.calls if c is not call and last_name(c.func) == inside[-1].name for a in c.args]
        elif given is not None and not fine:
            return False
        kept = {id(n) for a in fine for n in ast.walk(a)}
        elsewhere = any(isinstance(n, ast.Attribute) and n.attr == "argv" and id(n) not in kept for n in self.nodes)
        return not elsewhere and not any(isinstance(n, ast.ImportFrom) and n.module == "sys" for n in self.nodes)

    def _takes_no_words(self, function: Function, name: str, *, but: ast.Call) -> bool:
        """Whether a function's parameter for the words is None, or the command's own, on every call `but` the parser's."""
        args = function.args
        if [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)] != [name] or args.vararg or args.kwarg:
            return False
        default = next(iter([*args.defaults, *args.kw_defaults]), None)
        if not isinstance(default, ast.Constant) or default.value is not None:
            return False
        stored = any(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) for n in ast.walk(function))
        calls = [c for c in self.calls if c is not but and last_name(c.func) == function.name]
        named = [n for n in self.nodes if isinstance(n, (ast.Name, ast.Attribute)) and n is not but.func and last_name(n) == function.name]
        return not stored and len(named) == len(calls) and all(
            not c.keywords and (not c.args or len(c.args) == 1 and _is_argv(c.args[0])) for c in calls)

    def _only(self, name: str, target: ast.AST) -> bool:
        """Whether a name holds the parsed flags wherever the file uses it."""
        for node in self.nodes:
            if isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load) and node is not target:
                return False
            if isinstance(node, ast.alias) and name in (node.asname or node.name, "*") or isinstance(node, ast.alias) and node.name == "*":
                return False
            if isinstance(node, ast.Lambda) and any(a.arg == name for a in ast.walk(node.args) if isinstance(a, ast.arg)):
                return False
            if isinstance(node, (ast.ExceptHandler, ast.ClassDef, ast.MatchAs, ast.MatchStar, *FUNCTIONS)) and node.name == name:
                return False
            if isinstance(node, ast.MatchMapping) and node.rest == name:
                return False
        takers = [f for f in self.functions if any(a.arg == name for a in ast.walk(f.args) if isinstance(a, ast.arg))]
        self.shadowed = {id(n) for f in takers if not self._always_gets(f, name) for n in ast.walk(f)}
        return self._stays_here(name)

    def _always_gets(self, function: Function, name: str) -> bool:
        """Whether each call of a function passes the parsed flags for its parameter of that name."""
        places = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
        if name not in places or function.decorator_list or function.args.defaults:
            return False
        at, keys = places.index(name), self._handler_keys()
        kept = {id(n) for c in self.calls if called_name(c) == "set_defaults" for k in c.keywords for n in ast.walk(k.value)}
        for call in self.calls:
            if last_name(call.func) != function.name and not (isinstance(call.func, ast.Attribute) and call.func.attr in keys):
                continue
            kept.add(id(call.func))
            given = call.args[at] if len(call.args) > at else next((k.value for k in call.keywords if k.arg == name), None)
            if last_name(given) != name or not isinstance(given, ast.Name) or any(isinstance(a, ast.Starred) for a in call.args):
                return False
        return not any(last_name(n) == function.name and id(n) not in kept for n in self.nodes)

    def _values(self) -> dict[str, bool | str]:
        made: defaultdict[str, list[_Switch | None]] = defaultdict(list)
        addresses: defaultdict[str, set[str | None]] = defaultdict(set)
        for call in (c for c in self.calls if called_name(c) == "add_argument"):
            if _takes_the_rest(call):
                return {}
            words = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            dest = next((k.value for k in call.keywords if k.arg == "dest"), None)
            if len(words) != len(call.args) or any(k.arg is None for k in call.keywords) or dest and not isinstance(dest, ast.Constant):
                return {}
            long = next((w for w in words if w.startswith("--")), words[0] if words else "")
            name = str(dest.value) if isinstance(dest, ast.Constant) else long.lstrip("-").replace("-", "_")
            made[name].append(_plain_flag(call, on="action"))
            plain = {k.arg for k in call.keywords if k.arg != "type" or last_name(k.value) != "str"} <= {"default", "help", "dest", "metavar", "required"}
            addresses[name].add(_address_given(self.words, words) if plain else None)
        changed = self._changed()
        if "**" in changed:
            return {}
        out: dict[str, bool | str] = {
            name: address for name, (address, *more) in addresses.items() if address is not None and not more and name not in changed}
        # `--send` and `--no-send`, two options for one flag, which starts as the first one says. A parser of its own for a command may set it again.
        one_parser = not any(called_name(c) == "add_parser" for c in self.calls)
        for name, flags in made.items():
            kept = [f for f in flags if f is not None]
            if name in changed or len(kept) < len(flags) or not one_parser and len({f.default for f in kept}) > 1:
                continue
            spelled = [w for f in kept for w in (*f.on, *f.off)]
            whole = _Switch([w for f in kept for w in f.on], [w for f in kept for w in f.off], kept[0].default)
            told = whole.told(self.words, alone=len(kept) == 1 or one_parser and len(set(spelled)) == len(spelled))
            out |= {} if told is None else {name: told}
        return out

    def _changed(self) -> set[str]:
        """The flags the code sets itself."""
        changed = {n.attr for n in self.nodes if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load)}
        return changed | {k.arg or "**" for c in self.calls if called_name(c) == "set_defaults" for k in c.keywords}

    def _picks(self) -> frozenset[str]:
        """The flags that hold one of the command's words as it is: the command a parser with several was given, or a plain operand."""
        out: set[str] = set()
        for call in self.calls:
            given = {k.arg: k.value for k in call.keywords}
            if called_name(call) == "add_subparsers" and isinstance(dest := given.get("dest"), ast.Constant):
                out.add(str(dest.value))
            elif called_name(call) == "add_argument" and len(call.args) == 1 and set(given) <= {"help", "choices", "metavar"}:
                word = call.args[0].value if isinstance(call.args[0], ast.Constant) else "-"
                out |= {word} if isinstance(word, str) and not word.startswith("-") else set()
        options = {str(n.value).lstrip("-").replace("-", "_") for c in self.calls if called_name(c) == "add_argument"
                   for n in (*c.args, *(k.value for k in c.keywords if k.arg == "dest")) if isinstance(n, ast.Constant) and (n not in c.args or str(n.value).startswith("-"))}
        return frozenset(out - self._changed() - options)

    def _read(self, node: ast.AST | None) -> str:
        """The flag that code reads, `args.apply`, or ""."""
        plain = isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == self.held_in and id(node) not in self.shadowed
        return node.attr if plain and isinstance(node, ast.Attribute) else ""

    def _told_by_words(self, node: ast.AST) -> bool | None:
        """What `args.command == "push"` comes to when no word of the command is `push`."""
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or self._read(node.left) not in self.picks:
            return None
        named = [n.value for n in ast.walk(node.comparators[0]) if isinstance(n, ast.Constant)]
        whole = isinstance(node.comparators[0], (ast.Constant, ast.Tuple, ast.List, ast.Set))
        if not whole or not named or not all(isinstance(n, str) for n in named) or set(named) & set(self.words):
            return None
        return {ast.Eq: False, ast.In: False, ast.NotEq: True, ast.NotIn: True}.get(type(node.ops[0]))

    def fill(self) -> bool:
        """Writes what the command settles where the code reads it, and says whether there was anything."""
        if not self.held_in:
            return False
        wrote = _write_in(self.tree, lambda n: self.values.get(self._read(n)))
        wrote |= _write_in(self.tree, self._told_by_words) | _write_in(self.tree, _trimmed)
        return self._leave_out_others() or wrote

    def _leave_out_others(self) -> bool:
        """Takes out the functions kept for a command that this one doesn't name: `p.set_defaults(func=push)`, `{"push": push}[args.command]`."""
        own, wrote = {f.name for f in self.functions}, False
        for block in _blocks(self.tree):
            for at, statement in enumerate(block):
                call = statement.value if isinstance(statement, ast.Expr) else None
                if not isinstance(call, ast.Call) or called_name(call) != "set_defaults" or not isinstance(call.func, ast.Attribute):
                    continue
                made: ast.AST | None = call.func.value
                if isinstance(made, ast.Name):
                    before = next((s for s in reversed(block[:at]) if any(
                        isinstance(n, ast.Name) and n.id == made.id and isinstance(n.ctx, ast.Store) for n in ast.walk(s))), None)  # type: ignore[union-attr]
                    made = before.value if isinstance(before, ast.Assign) and isinstance(before.targets[0], ast.Name) else None
                names = _command_names(made)
                if names and not names & set(self.words):
                    kept = [k for k in call.keywords if last_name(k.value) not in own]
                    wrote |= len(kept) < len(call.keywords)
                    call.keywords = kept
        for table in self._tables():
            pairs = [(k, v) for k, v in zip(table.keys, table.values, strict=True)
                     if not isinstance(k, ast.Constant) or not isinstance(k.value, str) or k.value in self.words]
            wrote |= len(pairs) < len(table.keys)
            table.keys, table.values = [k for k, _ in pairs], [v for _, v in pairs]
        return wrote

    def _tables(self) -> list[ast.Dict]:
        """The dicts the code only ever looks up the command's name in."""
        held = [n.value for n in self.nodes if isinstance(n, ast.Subscript) and self._read(n.slice) in self.picks] + [
            c.func.value for c in self.calls if isinstance(c.func, ast.Attribute) and c.func.attr == "get" and c.args and self._read(c.args[0]) in self.picks]
        out = [h for h in held if isinstance(h, ast.Dict)]
        for name in {h.id for h in held if isinstance(h, ast.Name)}:
            made = [n.value for n in self.nodes if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
            if len(made) == 1 and isinstance(made[0], ast.Dict) and self._mentions(name) == 1 + sum(isinstance(h, ast.Name) and h.id == name for h in held):
                out.append(made[0])
        return out

    def stop_for_help(self) -> bool:
        """Leaves out what follows the call that reads the words when they ask for help, which `argparse` prints and ends."""
        settings = {k.arg for c in self.calls for k in c.keywords}
        asked = _ASKS_FOR_HELP & set(self.words[:self.words.index("--")] if "--" in self.words else self.words)
        if self.parse is None or not asked or settings & {"add_help", "conflict_handler"} or any(map(_takes_the_rest, self.calls)):
            return False
        ends = {id(self.parse)}
        for _ in range(_PASSES):
            for block in _blocks(self.tree):
                at = next((i for i, s in enumerate(block) if not isinstance(s, (*FUNCTIONS, ast.ClassDef, ast.Match)) and not any(getattr(s, b, None) for b in _BLOCKS)
                           and any(id(n) in ends for n in ast.walk(s))), None)
                if at is not None:
                    block[at:] = [ast.Raise(ast.Name("SystemExit", ast.Load()))]
                    ends |= {id(c) for f in self.functions if f.body is block for c in self.calls if isinstance(c.func, ast.Name) and c.func.id == f.name}
        ast.fix_missing_locations(self.tree)
        return True


def _trimmed(node: ast.AST) -> str | None:
    """An address the command settles without its last slash: `args.url.rstrip("/")`."""
    held = node.func.value if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("strip", "rstrip") else None
    settled = isinstance(held, ast.Constant) and isinstance(held.value, str) and getattr(held, "settled", False)
    return held.value.rstrip("/ ") if settled and isinstance(held, ast.Constant) else None


def _address_given(words: Sequence[str], flags: Sequence[str]) -> str | None:
    """The address on this computer that a command gives an option, `--url http://localhost:8000`, or its one operand; None when it isn't sure."""
    if "--" in words or not flags:
        return None
    if not flags[0].startswith("-"):
        operands = [w for w in words if not w.startswith("-")]
        return operands[0] if len(operands) == 1 and names_this_computer(operands[0]) else None
    given = [i for i, w in enumerate(words) if any(_may_give(w, f) for f in flags)]
    name, _, value = words[given[0]].partition("=") if len(given) == 1 else ("", "", "")
    value = value or "".join(words[given[0] + 1:given[0] + 2]) if name in flags else ""
    return value if value and names_this_computer(value) else None


def _command_names(made: ast.AST | None) -> set[str]:
    """The names of the command a parser is for, `sub.add_parser("push", aliases=["p"])`, or none when they aren't all written out."""
    if not isinstance(made, ast.Call) or called_name(made) != "add_parser" or not made.args:
        return set()
    written = [made.args[0], *(e for k in made.keywords if k.arg == "aliases" for e in (k.value.elts if isinstance(k.value, (ast.List, ast.Tuple)) else [k.value]))]
    return {str(n.value) for n in written if isinstance(n, ast.Constant)} if all(isinstance(n, ast.Constant) for n in written) else set()


def _blocks(tree: ast.AST) -> list[list[ast.stmt]]:
    return [block for node in ast.walk(tree) for name in _BLOCKS if isinstance(block := getattr(node, name, None), list)]


def _write_in(tree: ast.AST, value: Callable[[ast.AST], bool | str | None]) -> bool:
    """Puts a value in place of each part of the code `value` gives one for, and says whether there was any."""
    wrote = False
    for parent in list(ast.walk(tree)):
        for name, held in ast.iter_fields(parent):
            for at, item in enumerate(held if isinstance(held, list) else [held]):
                told = value(item) if isinstance(item, ast.expr) else None
                if told is None:
                    continue
                wrote = True
                made = ast.copy_location(ast.Constant(told), item)
                made.settled = True  # type: ignore[attr-defined]  # By the command, not by the code (`_settled`).
                if isinstance(held, list):
                    held[at] = made
                else:
                    setattr(parent, name, made)
    return wrote


def _only_click(tree: ast.Module) -> bool:
    """Whether a script's commands are `click`'s or `typer`'s, and nothing else sets what they are given."""
    used = _names(tree)
    return bool(used & {"click", "typer"}) and not used & (_SETS_UNNAMED | _SETS_CLICK_FLAGS)


def _commands_not_run(tree: ast.Module, words: tuple[str, ...]) -> bool:
    """Empties the functions of the commands that the words don't name, or of all when they ask for help, and says whether there were any."""
    functions = [n for n in ast.walk(tree) if isinstance(n, FUNCTIONS)]
    named = [last_name(n) for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))]
    by = {id(f): [d for d in f.decorator_list if called_name(d) == "command" or last_name(d) == "command"] for f in functions}
    helps = any(w == "--help" and (not i or not words[i - 1].startswith("-")) for i, w in enumerate(words)) and "--" not in words
    groups = {f.name for f in functions if any(called_name(d) == "group" or last_name(d) == "group" for d in f.decorator_list)}
    apps = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and called_name(n.value) == "Typer" for t in n.targets if isinstance(t, ast.Name)}
    of = [last_name(d.func.value) for held in by.values() for d in held if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)]
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        started = call.func.value if isinstance(call.func, ast.Attribute) and call.func.attr == "main" else call.func
        if (call.args or call.keywords) and isinstance(started, ast.Name) and started.id in groups | apps | {f.name for f in functions if by[id(f)]}:
            return False  # `cli(["push"])` runs with words of the script's own.
    # A `typer` app with one command runs it without its name, and a group of another class may pick one its own way.
    groups = set() if any(k.arg == "cls" for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords) else groups | {a for a in apps if of.count(a) > 1}
    wrote = False
    for function in functions:
        for decorator in by[id(function)]:
            call = decorator if isinstance(decorator, ast.Call) else ast.Call(decorator, [], [])
            given = [*call.args, *(k.value for k in call.keywords if k.arg == "name")][:1]
            called = {str(given[0].value)} if given and isinstance(given[0], ast.Constant) else set() if given else _click_names(function.name)
            of_a_group = isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id in groups
            if helps or of_a_group and called and not called & set(words) and function.name not in named:
                function.body, wrote = [ast.copy_location(ast.Pass(), function.body[0])], True
    return wrote


def _click_names(function: str) -> set[str]:
    """What `click` may call a function's command: `push_all_cmd` is `push-all-cmd`, or `push-all` in newer ones."""
    name = function.lower().replace("_", "-")
    return {name, function, re.sub(r"-(?:command|cmd|group|grp)$", "", name)}


def _typer_flags(tree: ast.Module, words: tuple[str, ...]) -> dict[int, dict[str, bool | str]]:
    """For each function `typer` makes a command, by its id, its `apply: bool = False` parameters that the words don't turn on."""
    named = [last_name(n) for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))]
    started = [last_name(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "typer.run" and len(n.args) == 1]
    out: dict[int, dict[str, bool | str]] = {}
    for function in (n for n in ast.walk(tree) if isinstance(n, FUNCTIONS)):
        by = {called_name(d) or last_name(d) for d in function.decorator_list}
        if named.count(function.name) != started.count(function.name) or by != {"command"} and (by or function.name not in started):
            continue
        args = function.args
        pairs = [*zip(reversed([*args.posonlyargs, *args.args]), reversed(args.defaults), strict=False), *zip(args.kwonlyargs, args.kw_defaults, strict=True)]
        for arg, default in pairs:
            # `apply: bool = False`, `apply: bool = Option(False, "--apply")` or `apply: Annotated[bool, Option("--apply")] = False`.
            kind, off = arg.annotation, default
            option = default if isinstance(default, ast.Call) and called_name(default) == "Option" else None
            names = option.args[1:] if option is not None else []
            if option is not None:
                off = next(iter(option.args), None)
            elif isinstance(kind, ast.Subscript) and last_name(kind.value) == "Annotated" and isinstance(kind.slice, ast.Tuple) and len(kind.slice.elts) == 2:
                kind, held = kind.slice.elts
                option = held if isinstance(held, ast.Call) and called_name(held) == "Option" else None
                names = option.args if option is not None else [held]
            spelled = [a.value for a in names if isinstance(a, ast.Constant)]
            if last_name(kind) != "bool" or not isinstance(off, ast.Constant) or off.value is not False or len(spelled) != len(names) or (
                option is not None and not {k.arg for k in option.keywords} <= {"help", "show_default"}
            ):
                continue
            flags = [f for s in spelled for f in str(s).split("/")[0].split()] or [f"--{arg.arg.replace('_', '-')}"]
            if _given(words, flags, alone=False) is False:
                out.setdefault(id(function), {})[arg.arg] = False
    return out


def _click_flags(tree: ast.Module, words: tuple[str, ...]) -> dict[int, dict[str, bool | str]]:
    """For each function `click` makes a command, by its id, its on/off flags that `click` alone sets, and its addresses on this computer."""
    options = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and called_name(n) == "option"]
    spelled = [{a.value for a in o.args if isinstance(a, ast.Constant)} for o in options]
    named = [last_name(n) for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))]
    started = [called_name(n) for n in ast.walk(tree) if isinstance(n, ast.Call) and not n.args and not n.keywords]
    out: dict[int, dict[str, bool | str]] = {}
    for function in (n for n in ast.walk(tree) if isinstance(n, FUNCTIONS)):
        if not {called_name(d) or last_name(d) for d in function.decorator_list} <= _CLICK_DECORATORS or named.count(function.name) != started.count(function.name):
            continue
        for option in function.decorator_list:
            if not isinstance(option, ast.Call) or called_name(option) not in ("option", "argument"):
                continue
            flags = _plain_flag(option, on="is_flag")
            written = [a.value for a in option.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            told: bool | str | None = None
            if flags is not None:
                told = flags.told(words, alone=sum(bool(s & {*flags.on, *flags.off}) for s in spelled) == 1)
            elif len(written) == len(option.args) and {k.arg for k in option.keywords} <= {"default", "help", "required", "show_default"}:
                told = _address_given(words, written) if all(w.startswith("-") for w in written) or len(written) == 1 else None
            if told is not None:
                name = max(written, key=lambda f: f.startswith("--")).lstrip("-").replace("-", "_").lower()
                out.setdefault(id(function), {})[name] = told
    return out


def _settled(tree: ast.Module) -> bool:
    """Writes a variable that is only ever set to what the command settles, `dry_run = not args.apply`, where it is read."""
    stored: defaultdict[str, int] = defaultdict(int)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            stored[node.id] += 1
        elif isinstance(node, (ast.arg, ast.alias)):
            stored[node.arg if isinstance(node, ast.arg) else node.asname or node.name] += 1
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            stored[node.name] += 1
    told = {n.targets[0].id: value for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and stored[n.targets[0].id] == 1
            and (value := _told(n.value)) is not None and any(getattr(part, "settled", False) for part in ast.walk(n.value))}
    return "*" not in stored and _write_in(tree, lambda n: told.get(n.id) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) else None)


def _passed(tree: ast.Module) -> dict[int, dict[str, bool | str]]:
    """For each function every call of which gives a parameter the same on/off value, by its id, those parameters."""
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    named = [last_name(n) for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))]
    functions = [n for n in ast.walk(tree) if isinstance(n, FUNCTIONS)]
    out: dict[int, dict[str, bool | str]] = {}
    for function in functions:
        args = function.args
        own = [c for c in calls if isinstance(c.func, ast.Name) and c.func.id == function.name]
        places = [a.arg for a in (*args.posonlyargs, *args.args)]
        if (not own or named.count(function.name) != len(own) or function.decorator_list
                or any(isinstance(a, ast.Starred) for c in own for a in c.args) or any(k.arg is None for c in own for k in c.keywords)):
            continue
        defaults = dict(zip(reversed(places), reversed(args.defaults), strict=False))
        defaults |= {a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True) if d is not None}
        for name in [*places, *(a.arg for a in args.kwonlyargs)]:
            given = [dict(zip(places, c.args, strict=False)) | {k.arg: k.value for k in c.keywords} for c in own]
            told = {_told(value) if (value := g.get(name, defaults.get(name))) is not None else None for g in given}
            if len(told) == 1 and None not in told:
                out.setdefault(id(function), {})[name] = bool(told.pop())
    return out


def _with_parameters(tree: ast.Module, known: Mapping[int, Mapping[str, bool | str]]) -> bool:
    """Writes the parameters a run settles where their functions read them, and says whether it wrote any."""
    wrote = False
    for function in [n for n in ast.walk(tree) if id(n) in known]:
        inside = list(ast.walk(function))
        bound = [n.id for n in inside if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)]
        bound += [a.arg for n in inside if isinstance(n, ast.arguments) and n is not function.args for a in ast.walk(n)  # type: ignore[attr-defined]
                  if isinstance(a, ast.arg)]
        bound += [n.name for n in inside if n is not function and isinstance(n, (*FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs))
                  and n.name]
        bound += [a.asname or a.name for a in inside if isinstance(a, ast.alias)]
        here = {name: value for name, value in known[id(function)].items() if name not in bound}
        wrote |= _write_in(function, lambda n, here=here: here.get(n.id) if isinstance(n, ast.Name) else None)  # type: ignore[misc]
    return wrote


def _values_in(node: ast.AST) -> Iterator[ast.AST]:
    """An argument's parts, less the objects it only reads an attribute of: `args` isn't handed on in `f(args.send)`."""
    if isinstance(node, ast.Attribute):
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _values_in(child)


def _may_give(word: str, flag: str) -> bool:
    """Whether `argparse` may read a word as a flag: in full, shortened, or joined with others as `-vs` is."""
    if word.startswith("--") and flag.startswith("--"):
        return len(word) > 2 and flag.startswith(word.partition("=")[0])
    return word.startswith("-") and not word.startswith("--") and not flag.startswith("--") and flag[1:2] in word


def _told(test: ast.expr) -> bool | None:
    """What a test comes to by the flags filled in, or None."""
    if isinstance(test, ast.Constant) and isinstance(test.value, bool):
        return test.value
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        told = _told(test.operand)
        return None if told is None else not told
    if isinstance(test, ast.BoolOp):
        parts, ends = [_told(v) for v in test.values], isinstance(test.op, ast.Or)
        return ends if ends in parts else None if None in parts else not ends
    return None


def _ends(statement: ast.stmt) -> bool:
    return isinstance(statement, (ast.Return, ast.Raise, ast.Continue, ast.Break)) or (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        and ast.unparse(statement.value.func) == "sys.exit")


def _without_untaken(tree: ast.Module) -> None:
    """Leaves out each branch a flag rules out, and what follows in its block when the one taken ends it."""
    todo: list[ast.AST] = [tree]
    while todo:
        node = todo.pop()
        for name in _BLOCKS:
            block = getattr(node, name, None)
            if not isinstance(block, list):
                continue
            left, kept = list(reversed(block)), []
            while left:
                statement = left.pop()
                told = _told(statement.test) if isinstance(statement, ast.If) else None
                if isinstance(statement, ast.If) and told is not None:
                    left += reversed(statement.body if told else statement.orelse)
                    continue
                kept.append(statement)
                if _ends(statement):
                    break
            setattr(node, name, kept or ([ast.Pass()] if name == "body" else []))
        todo += ast.iter_child_nodes(node)


def settings_read(tree: ast.Module, local: Mapping[str, str]) -> Callable[[ast.AST], str | None] | None:
    """What gives, for a place the code reads a setting, the address on this computer that
    the command sets there; None when the code sets any itself."""
    for node in ast.walk(tree):
        at = ast.unparse(node.value) if isinstance(node, (ast.Subscript, ast.Attribute)) else ""
        changes = isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load) and at in _ENVIRONMENT
        changes = changes or isinstance(node, ast.AugAssign) and ast.unparse(node.target) in _ENVIRONMENT
        if changes or at in _ENVIRONMENT and isinstance(node, ast.Attribute) and node.attr in ("update", "pop", "clear"):
            return None
        if isinstance(node, ast.keyword) and node.arg == "override" or last_name(node) in ("putenv", "unsetenv", "setenv"):
            return None

    def address(node: ast.AST) -> str | None:
        key = None
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) in _ENVIRONMENT:
            key = node.slice
        elif isinstance(node, ast.Call) and node.args and ast.unparse(node.func) in _ENVIRONMENT_READS:
            key = node.args[0]
        return local.get(key.value) if isinstance(key, ast.Constant) and isinstance(key.value, str) else None

    return address


def _words_read(tree: ast.Module, words: Sequence[str]) -> Callable[[ast.AST], str | None]:
    """What `sys.argv[1]` is, where the command gives it an address on this computer and nothing changes the list."""
    read = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)}
    plain = all(id(n) in read or isinstance(n.ctx, ast.Load) and _only_counted(n, tree) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "argv")

    def word(node: ast.AST) -> str | None:
        at = node.slice.value if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "sys.argv" and isinstance(node.slice, ast.Constant) else None
        held = words[at - 1] if plain and isinstance(at, int) and 0 < at <= len(words) else ""
        return held if held and names_this_computer(held) else None

    return word


def _only_counted(argv: ast.Attribute, tree: ast.Module) -> bool:
    """Whether code asks a list only for its length: `len(sys.argv)`."""
    return any(isinstance(n, ast.Call) and called_name(n) == "len" and n.args == [argv] for n in ast.walk(tree))


def python_as_run(tree: ast.Module, run: ScriptRun) -> bool:
    """Leaves out of a Python script's tree what `run` proves it doesn't run, and says whether it changed anything."""
    address = settings_read(tree, run.local) if run.local else None
    changed = address is not None and _write_in(tree, address)
    if run.words is not None:
        flags = _Flags(tree, run.words)
        wrote = flags.fill() | _write_in(tree, _words_read(tree, run.words))
        if _only_click(tree):
            wrote |= _with_parameters(tree, _click_flags(tree, run.words)) | _with_parameters(tree, _typer_flags(tree, run.words))
            wrote |= _commands_not_run(tree, run.words)
        wrote |= flags.stop_for_help()
        changed = changed or wrote
        if wrote:
            _without_untaken(tree)
            for _ in range(_PASSES):
                if not _settled(tree) | _with_parameters(tree, _passed(tree)):
                    break
                _without_untaken(tree)
    return changed


def python_as_imported(tree: ast.Module) -> bool:
    """Leaves out of a Python module's tree what only running it runs, its
    `if __name__ == "__main__":`, and says whether it had one."""
    body: list[ast.stmt] = []
    for node in tree.body:
        only_run = isinstance(node, ast.If) and ast.unparse(node.test) in ("__name__ == '__main__'", "'__main__' == __name__")
        body += node.orelse if isinstance(node, ast.If) and only_run else [node]
    changed = len(body) != len(tree.body) or any(a is not b for a, b in zip(body, tree.body, strict=True))
    tree.body = body
    return changed


# ── Shell ─────────────────────────────────────────────────────────────────

#: A quoted stretch of a shell script, or a comment.
_SHELL_PART = re.compile(
    r"'[^']*'|\"(?:\\.|[^\"\\])*\"|(?<![^\s;&|(){}])#[^\n]*|[\n;&|(){}]+|(?:\\.|[^\s;&|(){}'\"\\])+", re.S)


def without_comments(text: str) -> str:
    """A shell script without its comments, whose quotes pair with nothing."""
    return _SHELL_PART.sub(lambda m: "" if m.group()[0] == "#" else m.group(), text)


# ── JavaScript and TypeScript ─────────────────────────────────────────────

_JS_SETTING = re.compile(r"process\.env(?:\.(\w+)|\[['\"](\w+)['\"]\])(?:\s*(?:\?\?|\|\|)\s*(['\"`])[^'\"`\n]*\3)?")


def js_as_run(text: str, run: ScriptRun) -> str:
    """A Node script's text with the addresses on this computer that the command sets in place."""
    local = run.local
    if not local or re.search(r"process\.env(?:\.\w+|\[[^\]]*\])?\s*(?:\?\?|\|\|)?=(?!=)|\boverride\b", text):
        return text
    return _JS_SETTING.sub(lambda m: repr(local[name]) if (name := m.group(1) or m.group(2)) in local else m.group(), text)
