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
from collections.abc import Callable, Iterable, Iterator, Mapping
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

    if depth > 12 or node is None:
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
        last = _last(node.func)
        given = [of(a) for a in node.args]
        if ast.unparse(node.func) in ("os.getcwd", "Path.cwd"):
            return "."
        if last == "join" and ast.unparse(node.func).endswith("path.join") or last == "joinpath" and isinstance(node.func, ast.Attribute):
            parts = [of(node.func.value), *given] if last == "joinpath" and isinstance(node.func, ast.Attribute) else given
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

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_Function = ast.FunctionDef | ast.AsyncFunctionDef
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


def _last(node: ast.AST | None) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _called(node: ast.AST | None) -> str:
    return _last(node.func) if isinstance(node, ast.Call) else ""


def _names(tree: ast.AST) -> set[str]:
    """Every name code uses: a variable, an attribute, an argument's name or an import."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.alias):
            out |= {node.name, node.asname or node.name}
        elif isinstance(node, ast.keyword):
            out.add(node.arg or "**")
        else:
            out.add(_last(node))
    return out


def _is_argv(node: ast.AST) -> bool:
    """`sys.argv[1:]`, which is what `parse_args()` reads itself."""
    return ast.unparse(node) == "sys.argv[1:]"


def _plain_flag(call: ast.Call, *, on: str) -> list[str] | None:
    """How an on/off flag that is off by default is spelled, or None for any other option.
    `on` is the keyword that makes it one: `action="store_true"`, `is_flag=True`."""
    words = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    given = {k.arg: k.value.value if isinstance(k.value, ast.Constant) else k.value for k in call.keywords}
    plain = given.get(on) in ("store_true", True) and given.get("default", False) is False
    if not plain or not set(given) <= {on, "default", "help", "dest", "show_default"} or len(words) != len(call.args):
        return None
    return words if words and all(w.startswith("-") for w in words) else None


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


class _Flags:
    """The on/off flags of a script that `argparse` alone sets, with what one command makes of each."""

    def __init__(self, tree: ast.Module, words: tuple[str, ...]) -> None:
        self.tree = tree
        self.words = words
        self.nodes = list(ast.walk(tree))
        self.calls = [n for n in self.nodes if isinstance(n, ast.Call)]
        self.functions = [n for n in self.nodes if isinstance(n, _FUNCTIONS)]
        # The functions with a parameter of the same name as the parsed flags, which may be something else there.
        self.shadowed: set[int] = set()
        self.held_in = self._namespace()
        self.values = self._values() if self.held_in else {}

    def _namespace(self) -> str:
        """The one variable that holds what `parse_args()` gives and nothing else, or ""."""
        used = _names(self.tree)
        parses = [n for n in self.nodes if isinstance(n, (ast.Assign, ast.AnnAssign)) and _called(n.value) == "parse_args"]
        if len(parses) != 1 or used & _SETS_UNNAMED:
            return ""
        targets = parses[0].targets if isinstance(parses[0], ast.Assign) else [parses[0].target]
        name = targets[0].id if len(targets) == 1 and isinstance(targets[0], ast.Name) else ""
        if not (name and self._reads_the_command(parses[0].value) and self._plain_parser(parses[0].value) and self._only(name, targets[0])):
            return ""
        return name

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
        if not made or not all(_makes_a_parser(value) or _called(value) in own for value in made):
            return False
        parsers = {given for given, value in assigned if given == name or _makes_a_parser(value) or _called(value) in makes}
        return all(self._stays_here(given) for given in parsers)

    def _stays_here(self, name: str) -> bool:
        """Whether a variable is only read, printed, or handed to this file's own functions."""
        own = {f.name for f in self.functions} | {"print", "ArgumentParser"}
        fine = {id(n.value) for n in self.nodes if isinstance(n, (ast.Attribute, ast.FormattedValue))}
        for call in self.calls:
            theirs = isinstance(call.func, ast.Attribute) and _last(call.func.value) != "self" and call.func.attr not in self._handler_keys()
            if _called(call) == "add_parser" or not theirs and (_called(call) in own or isinstance(call.func, ast.Attribute)):
                fine |= {id(a) for a in (*call.args, *(k.value for k in call.keywords), *(
                    held for a in call.args if isinstance(a, ast.List) for held in a.elts))}
                fine |= {id(held) for k in call.keywords if isinstance(k.value, ast.List) for held in k.value.elts}
        return all(id(n) in fine for n in self.nodes
                   if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load))

    def _handler_keys(self) -> set[str]:
        """The names `set_defaults(func=push)` keeps functions of this file under."""
        own = {f.name for f in self.functions}
        return {k.arg for c in self.calls if _called(c) == "set_defaults" for k in c.keywords if k.arg and _last(k.value) in own}

    def _reads_the_command(self, call: ast.expr | None) -> bool:
        """Whether `parse_args` reads the command's own words, which nothing in the script changes."""
        if not isinstance(call, ast.Call) or call.keywords or len(call.args) > 1:
            return False
        given = call.args[0] if call.args else None
        fine = [given] if given is not None and _is_argv(given) else []
        if isinstance(given, ast.Name):
            inside = [f for f in self.functions if any(n is call for n in ast.walk(f))]
            if not inside or not self._takes_no_words(inside[-1], given.id):
                return False
            fine = [a for c in self.calls if _last(c.func) == inside[-1].name for a in c.args]
        elif given is not None and not fine:
            return False
        kept = {id(n) for a in fine for n in ast.walk(a)}
        elsewhere = any(isinstance(n, ast.Attribute) and n.attr == "argv" and id(n) not in kept for n in self.nodes)
        return not elsewhere and not any(isinstance(n, ast.ImportFrom) and n.module == "sys" for n in self.nodes)

    def _takes_no_words(self, function: _Function, name: str) -> bool:
        """Whether a function's parameter for the words is None, or the command's own, on every call."""
        args = function.args
        if [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)] != [name] or args.vararg or args.kwarg:
            return False
        default = next(iter([*args.defaults, *args.kw_defaults]), None)
        if not isinstance(default, ast.Constant) or default.value is not None:
            return False
        stored = any(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) for n in ast.walk(function))
        calls = [c for c in self.calls if _last(c.func) == function.name]
        named = [n for n in self.nodes if isinstance(n, (ast.Name, ast.Attribute)) and _last(n) == function.name]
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
            if isinstance(node, (ast.ExceptHandler, ast.ClassDef, ast.MatchAs, ast.MatchStar, *_FUNCTIONS)) and node.name == name:
                return False
            if isinstance(node, ast.MatchMapping) and node.rest == name:
                return False
        takers = [f for f in self.functions if any(a.arg == name for a in ast.walk(f.args) if isinstance(a, ast.arg))]
        self.shadowed = {id(n) for f in takers if not self._always_gets(f, name) for n in ast.walk(f)}
        return self._stays_here(name)

    def _always_gets(self, function: _Function, name: str) -> bool:
        """Whether each call of a function passes the parsed flags for its parameter of that name."""
        places = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
        if name not in places or function.decorator_list or function.args.defaults:
            return False
        at, keys = places.index(name), self._handler_keys()
        kept = {id(n) for c in self.calls if _called(c) == "set_defaults" for k in c.keywords for n in ast.walk(k.value)}
        for call in self.calls:
            if _last(call.func) != function.name and not (isinstance(call.func, ast.Attribute) and call.func.attr in keys):
                continue
            kept.add(id(call.func))
            given = call.args[at] if len(call.args) > at else next((k.value for k in call.keywords if k.arg == name), None)
            if _last(given) != name or not isinstance(given, ast.Name) or any(isinstance(a, ast.Starred) for a in call.args):
                return False
        return not any(_last(n) == function.name and id(n) not in kept for n in self.nodes)

    def _values(self) -> dict[str, bool]:
        made: defaultdict[str, list[list[str] | None]] = defaultdict(list)
        for call in (c for c in self.calls if _called(c) == "add_argument"):
            if _takes_the_rest(call):
                return {}
            words = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            dest = next((k.value for k in call.keywords if k.arg == "dest"), None)
            if len(words) != len(call.args) or any(k.arg is None for k in call.keywords) or dest and not isinstance(dest, ast.Constant):
                return {}
            long = next((w for w in words if w.startswith("--")), words[0] if words else "")
            name = str(dest.value) if isinstance(dest, ast.Constant) else long.lstrip("-").replace("-", "_")
            made[name].append(_plain_flag(call, on="action"))
        changed = {n.attr for n in self.nodes if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load)}
        for call in (c for c in self.calls if _called(c) == "set_defaults"):
            changed |= {k.arg or "**" for k in call.keywords}
        if "**" in changed:
            return {}
        out: dict[str, bool] = {}
        for name, flags in made.items():
            spelled = [w for words in flags for w in words or ()]
            told = None if name in changed or None in flags else _given(self.words, spelled, alone=len(flags) == 1)
            out |= {} if told is None else {name: told}
        return out

    def fill(self) -> None:
        """Writes each flag's value where the code reads it."""
        _write_in(self.tree, lambda n: self.values.get(n.attr) if (
            isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == self.held_in
            and id(n) not in self.shadowed) else None)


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
                if isinstance(held, list):
                    held[at] = ast.copy_location(ast.Constant(told), item)
                else:
                    setattr(parent, name, ast.copy_location(ast.Constant(told), item))
    return wrote


def _click_flags(tree: ast.Module, words: tuple[str, ...]) -> dict[int, dict[str, bool]]:
    """For each function `click` makes a command, by its id, its on/off flags that `click` alone sets."""
    used = _names(tree)
    if "click" not in used or used & (_SETS_UNNAMED | _SETS_CLICK_FLAGS):
        return {}
    options = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _called(n) == "option"]
    spelled = [{a.value for a in o.args if isinstance(a, ast.Constant)} for o in options]
    named = [_last(n) for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))]
    started = [_called(n) for n in ast.walk(tree) if isinstance(n, ast.Call) and not n.args and not n.keywords]
    out: dict[int, dict[str, bool]] = {}
    for function in (n for n in ast.walk(tree) if isinstance(n, _FUNCTIONS)):
        if not {_called(d) or _last(d) for d in function.decorator_list} <= _CLICK_DECORATORS or named.count(function.name) != started.count(function.name):
            continue
        for option in function.decorator_list:
            flags = _plain_flag(option, on="is_flag") if isinstance(option, ast.Call) and _called(option) == "option" else None
            if flags is None:
                continue
            name = max(flags, key=lambda f: f.startswith("--")).lstrip("-").replace("-", "_").lower()
            told = _given(words, flags, alone=sum(bool(s & set(flags)) for s in spelled) == 1)
            if told is not None:
                out.setdefault(id(function), {})[name] = told
    return out


def _passed(tree: ast.Module) -> dict[int, dict[str, bool]]:
    """For each function every call of which gives a parameter the same on/off value, by its id, those parameters."""
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    named = [_last(n) for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.Attribute))]
    functions = [n for n in ast.walk(tree) if isinstance(n, _FUNCTIONS)]
    out: dict[int, dict[str, bool]] = {}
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


def _with_parameters(tree: ast.Module, known: Mapping[int, Mapping[str, bool]]) -> bool:
    """Writes the parameters a run settles where their functions read them, and says whether it wrote any."""
    wrote = False
    for function in [n for n in ast.walk(tree) if id(n) in known]:
        inside = list(ast.walk(function))
        bound = [n.id for n in inside if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)]
        bound += [a.arg for n in inside if isinstance(n, ast.arguments) and n is not function.args for a in ast.walk(n)  # type: ignore[attr-defined]
                  if isinstance(a, ast.arg)]
        bound += [n.name for n in inside if n is not function and isinstance(n, (*_FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs))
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
        if isinstance(node, ast.keyword) and node.arg == "override" or _last(node) in ("putenv", "unsetenv", "setenv"):
            return None

    def address(node: ast.AST) -> str | None:
        key = None
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) in _ENVIRONMENT:
            key = node.slice
        elif isinstance(node, ast.Call) and node.args and ast.unparse(node.func) in _ENVIRONMENT_READS:
            key = node.args[0]
        return local.get(key.value) if isinstance(key, ast.Constant) and isinstance(key.value, str) else None

    return address


def python_as_run(tree: ast.Module, run: ScriptRun) -> bool:
    """Leaves out of a Python script's tree what `run` proves it doesn't run, and says whether it changed anything."""
    address = settings_read(tree, run.local) if run.local else None
    changed = address is not None and _write_in(tree, address)
    if run.words is not None:
        flags = _Flags(tree, run.words)
        flags.fill()
        wrote = _with_parameters(tree, _click_flags(tree, run.words)) or bool(flags.values)
        changed = changed or wrote
        if wrote:
            _without_untaken(tree)
            for _ in range(_PASSES):
                if not _with_parameters(tree, _passed(tree)):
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
