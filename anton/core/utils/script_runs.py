"""A script's code as one command runs it.

`python report.py pull`, `bash smoke.sh --dry-run` and `node sync.mjs push`
each run a part of their script. The functions here give a script's code with
the parts its command rules out left out: a branch its words don't take, a
handler they don't pick, and a setting's own value in place of the read of it.

A word or a setting the check can't tell rules nothing out, so the code that
stays is always at least what the command runs.
"""

from __future__ import annotations

import ast
import collections
import enum
import fnmatch
import operator
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

#: What a shell, a cell or another script fills in as it runs.
_RUN_TIME = re.compile(r"[$`*?\x00-\x08\ue000\ue001]")
#: A value that stands in a shell line as it is, whatever quotes are around it.
_BARE = re.compile(r"[\w./:@%+=,&-]*")


class _Unknown(enum.Enum):
    UNKNOWN = "unknown"


UNKNOWN = _Unknown.UNKNOWN
Value = str | bool | int | None | tuple[str, ...] | _Unknown


@dataclass(frozen=True)
class ScriptRun:
    """How a command starts a script: the words after its name, None when
    the check has none of them, and the settings its shell hands it."""

    args: tuple[str, ...] | None = None
    env: Mapping[str, str] = field(default_factory=dict)

    @property
    def whole(self) -> bool:
        """Whether the check has every word, each as the script gets it."""
        return self.args is not None and not any(_RUN_TIME.search(a) for a in self.args)

    def word(self, at: int) -> Value:
        """The word at a place, counted from 1 as `$1` is; None when the command gives fewer."""
        if self.args is None or any(_RUN_TIME.search(a) for a in self.args[:at]):
            return UNKNOWN
        return self.args[at - 1] if at <= len(self.args) else None

    def gives(self, words: Iterable[str]) -> bool | _Unknown:
        """Whether the command gives one of `words`."""
        if any(word in (self.args or ()) for word in words):
            return True
        return False if self.whole else UNKNOWN

    def setting(self, name: str) -> Value:
        """What the command sets a variable to. One it doesn't set may still be set where it runs."""
        value = self.env.get(name)
        return UNKNOWN if value is None or _RUN_TIME.search(value) else value


# ── Python ────────────────────────────────────────────────────────────────

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPARES: dict[type[ast.cmpop], Callable[[object, object], bool]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,  # type: ignore[operator]
    ast.NotIn: lambda a, b: a not in b,  # type: ignore[operator]
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le,  # type: ignore[dict-item]
}
_ENVIRONMENT = frozenset({"os.environ", "environ"})
_ENVIRONMENT_READS = frozenset({"os.environ.get", "environ.get", "os.getenv", "getenv"})
#: What a table of functions is asked that only looks at its keys.
_KEY_READS = frozenset({"list", "sorted", "tuple", "set", "len", "join", "keys", "print"})
#: Decorators that make a function a command its script's words pick, or one that runs with any.
_COMMAND_DECORATORS = frozenset({"command", "callback", "default"})


def _last(node: ast.AST) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _called(node: ast.AST) -> str:
    return _last(node.func) if isinstance(node, ast.Call) else ""


def _constant(node: ast.AST | None) -> Value:
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (str, bool, int))):
        return node.value
    return UNKNOWN


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


def command_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The words that pick a function a decorator makes a command; empty when none does."""
    out: set[str] = set()
    for decorator in function.decorator_list:
        maker = decorator.func if isinstance(decorator, ast.Call) else decorator
        if _last(maker) not in _COMMAND_DECORATORS:
            continue
        given = _keyword(decorator, "name") or next(iter(decorator.args), None) if isinstance(decorator, ast.Call) else None
        name = _constant(given)
        plain = function.name.lower().replace("_", "-")
        out |= {name} if isinstance(name, str) else {plain, re.sub(r"-(command|cmd|group|grp)$", "", plain), function.name}
    return out


def picks_by_name(tree: ast.AST) -> bool:
    """Whether code calls a function by a name it makes as it runs, as
    `globals()[name]()`, `getattr(tool, name)()` and `fire.Fire()` do."""
    return any(
        _called(node) == "Fire" or isinstance(node, ast.Call) and (
            _called(node.func) == "getattr"
            or isinstance(node.func, ast.Subscript) and _called(node.func.value) in ("globals", "locals", "vars")
        ) for node in ast.walk(tree)
    )


class _PythonRun:
    """What one run of a Python script tells about the values in its code."""

    def __init__(self, tree: ast.Module, run: ScriptRun) -> None:
        self.tree = tree
        self.run = run
        self.calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.functions = {n.name: n for n in ast.walk(tree) if isinstance(n, _FUNCTIONS)}
        self.held = self._held()
        self.parser_words = [w for c in self.calls if _called(c) == "add_parser" for w in self._words_of(c)]
        self.options = self._options()

    def _held(self) -> dict[str, ast.expr]:
        """What each name bound once in the script holds, a parameter by the one call of its function."""
        times: collections.Counter[str] = collections.Counter()
        held: dict[str, ast.expr] = {}
        sites = collections.defaultdict(list)
        for call in self.calls:
            sites[_called(call)].append(call)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                times[node.id] += 1
            elif isinstance(node, _FUNCTIONS):
                times[node.name] += 1
                names = [a.arg for a in (*node.args.posonlyargs, *node.args.args)]
                times.update([*names, *(a.arg for a in node.args.kwonlyargs)])
                calls = sites[node.name]
                if len(calls) == 1 and not any(isinstance(a, ast.Starred) for a in calls[0].args):
                    held |= dict(zip(names, calls[0].args, strict=False))
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                held |= {t.id: node.value for t in targets if isinstance(t, ast.Name)}
            elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                held[node.target.id] = node.value
        return {name: value for name, value in held.items() if times[name] == 1}

    @staticmethod
    def _words_of(call: ast.Call) -> list[Value]:
        """The words that pick a subcommand `add_parser` makes."""
        aliases = _keyword(call, "aliases")
        others = aliases.elts if isinstance(aliases, (ast.List, ast.Tuple)) else [] if aliases is None else [aliases]
        return [_constant(node) for node in (*call.args[:1], *others)] or [UNKNOWN]

    def _options(self) -> dict[str, Value]:
        """What the script's own parser makes of the command's words, by the
        name the script reads each by; a click option's is written `name()`."""
        if any(_called(c) in ("parse_args", "parse_known_args") and c.args and isinstance(c.args[0], (ast.List, ast.Tuple))
               for c in self.calls):
            return {}
        out: dict[str, Value] = {}
        places = 0
        for call in self.calls:
            kind = _called(call)
            if kind == "add_subparsers":
                dest = _constant(_keyword(call, "dest"))
                if isinstance(dest, str):
                    out[dest] = self._first_of(self.parser_words) if dest not in out else UNKNOWN
                continue
            if kind not in ("add_argument", "option"):
                continue
            names = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            flags = [n for n in names if n.startswith("-")]
            long = next((n for n in flags if n.startswith("--")), None)
            if not flags and names:
                places += 1
                out[names[0]] = self._placed(call, first=places == 1) if names[0] not in out else UNKNOWN
            elif long is not None:
                dest = _constant(_keyword(call, "dest"))
                name = dest if isinstance(dest, str) else long.partition("/")[0].lstrip("-").replace("-", "_")
                key = name if kind == "add_argument" else f"{name}()"
                value = self._flag(call, flags)
                out[key] = value if out.get(key, value) == value else UNKNOWN
        return out

    def _first_of(self, words: Sequence[Value]) -> Value:
        """The first of the command's words that is one of `words`; None when it gives none of them."""
        if UNKNOWN in words:
            return UNKNOWN
        found = next((a for a in self.run.args or () if a in words), None)
        return found if found is not None or self.run.whole else UNKNOWN

    def _placed(self, call: ast.Call, *, first: bool) -> Value:
        """What an argument given by its place holds."""
        choices = _keyword(call, "choices")
        choices = self.held.get(choices.id, choices) if isinstance(choices, ast.Name) else choices
        if isinstance(choices, ast.Dict):
            named = [_constant(key) for key in choices.keys]
        elif isinstance(choices, (ast.List, ast.Tuple, ast.Set)):
            named = [_constant(item) for item in choices.elts]
        else:
            named = []
        if self.run.args == ():
            return _constant(_keyword(call, "default")) if _keyword(call, "default") is not None else None
        if named:
            found = self._first_of(named)
            return UNKNOWN if found is None else found
        word = self.run.word(1)
        plain = first and not self.parser_words and _keyword(call, "type") is None and _keyword(call, "nargs") is None
        return word if plain and isinstance(word, str) and not word.startswith("-") else UNKNOWN

    def _flag(self, call: ast.Call, flags: Sequence[str]) -> Value:
        """What an option given by its name holds."""
        action, default = _constant(_keyword(call, "action")), _keyword(call, "default")
        given = self.run.gives(flags)
        if action in ("store_true", "store_false") or _constant(_keyword(call, "is_flag")) is True:
            return given if given is UNKNOWN or action != "store_false" else not given
        if action is not UNKNOWN and action != "store" or any(_keyword(call, k) is not None for k in ("type", "nargs")):
            return UNKNOWN
        joined = next((a.partition("=")[2] for a in self.run.args or () if a.partition("=")[0] in flags and "=" in a), None)
        if joined is not None:
            return UNKNOWN if _RUN_TIME.search(joined) else joined
        if given is True:
            words = self.run.args or ()
            at = next(i for i, a in enumerate(words) if a in flags) + 1
            return words[at] if at < len(words) and not _RUN_TIME.search(words[at]) else UNKNOWN
        return UNKNOWN if given is UNKNOWN else None if default is None else _constant(default)

    # What a value holds

    def value(self, node: ast.AST | None, *, depth: int = 0) -> Value:
        if node is None or depth > 8:
            return UNKNOWN
        if isinstance(node, ast.Constant):
            return _constant(node)
        if isinstance(node, ast.Name):
            held = self.held.get(node.id)
            option = self.options.get(f"{node.id}()", UNKNOWN)
            return option if held is None else self.value(held, depth=depth + 1)
        if isinstance(node, ast.Attribute):
            if ast.unparse(node) == "sys.argv":
                return ("", *self.run.args) if self.run.whole and self.run.args is not None else UNKNOWN
            return self.options.get(node.attr, UNKNOWN) if isinstance(node.value, ast.Name) else UNKNOWN
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = [self.value(item, depth=depth + 1) for item in node.elts]
            return tuple(i for i in items if isinstance(i, str)) if all(isinstance(i, str) for i in items) else UNKNOWN
        if isinstance(node, ast.IfExp):
            told = self.told(node.test)
            return UNKNOWN if told is None else self.value(node.body if told else node.orelse, depth=depth + 1)
        if isinstance(node, ast.Subscript):
            return self._item(node, depth=depth)
        if isinstance(node, ast.Call):
            return self._answer(node, depth=depth)
        if isinstance(node, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
            told = self.told(node)
            return UNKNOWN if told is None else told
        return UNKNOWN

    def _item(self, node: ast.Subscript, *, depth: int) -> Value:
        if ast.unparse(node.value) in _ENVIRONMENT:
            name = self.value(node.slice, depth=depth + 1)
            return self.run.setting(name) if isinstance(name, str) else UNKNOWN
        if ast.unparse(node.value) == "sys.argv" and isinstance(at := _constant(node.slice), int) and at > 0:
            word = self.run.word(at)
            return UNKNOWN if word is None else word
        held = self.value(node.value, depth=depth + 1)
        if not isinstance(held, tuple):
            return UNKNOWN
        if isinstance(node.slice, ast.Slice):
            start = _constant(node.slice.lower)
            to_the_end = node.slice.upper is None and node.slice.step is None
            return held[start:] if isinstance(start, int) and to_the_end else UNKNOWN
        at = _constant(node.slice)
        return held[at] if isinstance(at, int) and -len(held) <= at < len(held) else UNKNOWN

    def _answer(self, node: ast.Call, *, depth: int) -> Value:
        name = ast.unparse(node.func)
        if name in _ENVIRONMENT_READS and node.args:
            setting = self.value(node.args[0], depth=depth + 1)
            return self.run.setting(setting) if isinstance(setting, str) else UNKNOWN
        if name == "len" and len(node.args) == 1:
            held = self.value(node.args[0], depth=depth + 1)
            return len(held) if isinstance(held, (tuple, str)) else UNKNOWN
        if name == "next" and len(node.args) == 2 and _called(node.args[0]) == "iter" and isinstance(node.args[0], ast.Call):
            held = self.value(node.args[0].args[0], depth=depth + 1) if node.args[0].args else UNKNOWN
            return UNKNOWN if not isinstance(held, tuple) else held[0] if held else self.value(node.args[1], depth=depth + 1)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("lower", "strip") and not node.args:
            held = self.value(node.func.value, depth=depth + 1)
            return getattr(held, node.func.attr)() if isinstance(held, str) else UNKNOWN
        return UNKNOWN

    def told(self, node: ast.AST) -> bool | None:
        """What a test says in this run; None when it asks something the command doesn't tell."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = self.told(node.operand)
            return None if inner is None else not inner
        if isinstance(node, ast.BoolOp):
            parts = [self.told(v) for v in node.values]
            decides = isinstance(node.op, ast.Or)
            return decides if decides in parts else None if None in parts else not decides
        if isinstance(node, ast.Compare):
            return self._compared(node)
        value = self.value(node)
        return None if value is UNKNOWN else bool(value)

    def _compared(self, node: ast.Compare) -> bool | None:
        if len(node.ops) != 1:
            return None
        if ast.unparse(node.left) == "__name__":
            return isinstance(node.ops[0], ast.Eq)
        left = self.value(node.left)
        if isinstance(node.ops[0], (ast.In, ast.NotIn)) and ast.unparse(node.comparators[0]).startswith("sys.argv"):
            given = self.run.gives((left,)) if isinstance(left, str) else UNKNOWN
            return None if given is UNKNOWN else given is isinstance(node.ops[0], ast.In)
        right = self.value(node.comparators[0])
        compare = _COMPARES.get(type(node.ops[0]))
        if UNKNOWN in (left, right) or compare is None:
            return None
        try:
            return bool(compare(left, right))
        except TypeError:
            return None


class _Settle(ast.NodeTransformer):
    """Puts in what the run tells: a setting's value for its read, and the
    function a word picks for the pick."""

    def __init__(self, told: _PythonRun) -> None:
        self.told = told
        self.takes_settings = not any(
            _called(c) in ("load_dotenv", "dotenv_values") and _constant(_keyword(c, "override")) is not UNKNOWN
            and _keyword(c, "override") is not None for c in told.calls
        )
        commands = {name: words for name, f in told.functions.items() if (words := command_names(f))}
        given = {name for name, words in commands.items() if words & set(told.run.args or ())}
        #: The commands the words pass over; none when they name none of them.
        self.passed_over = set(commands) - given if given and len(commands) > 1 else set()
        self.parsers = sorted(((n.targets[0].id, n.lineno, n.value) for n in ast.walk(told.tree)
                               if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                               and _called(n.value) == "add_parser"), key=lambda p: p[1])

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._function(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        if node.name in self.passed_over:
            node.decorator_list = []
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if not isinstance(node.ctx, ast.Load):
            return self.generic_visit(node)
        setting = self._setting(node)
        if setting is not None:
            return setting
        if _called(node.value) in ("globals", "locals", "vars"):
            name = self.told.value(node.slice)
            return ast.Name(name, ast.Load()) if isinstance(name, str) else self.generic_visit(node)
        picked = self._from_table(node.value, node.slice)
        return self.generic_visit(node) if picked is None else picked

    def visit_Call(self, node: ast.Call) -> ast.AST:
        setting = self._setting(node)
        if setting is not None:
            return setting
        kind = _called(node)
        if kind == "getattr" and len(node.args) >= 2 and isinstance(name := self.told.value(node.args[1]), str):
            return ast.Attribute(self.visit(node.args[0]), name, ast.Load())
        if kind == "get" and isinstance(node.func, ast.Attribute) and node.args:
            picked = self._from_table(node.func.value, node.args[0])
            if picked is not None:
                return picked
        if kind == "Fire" and isinstance(word := self.told.run.word(1), str):
            picked = self._from_table(node.args[0], ast.Constant(word)) if node.args else None
            name = word.replace("-", "_")
            if picked is not None or name in self.told.functions:
                return ast.Call(picked or ast.Name(name, ast.Load()), [], [])
        if kind == "add_command" and node.args and _last(node.args[0]) in self.passed_over:
            return ast.Constant(None)
        if kind == "set_defaults" and isinstance(node.func, ast.Attribute) and self._parser_passed_over(node):
            node.keywords = []
        return self.generic_visit(node)

    def _setting(self, node: ast.expr) -> ast.Constant | None:
        """The value of a setting the command gives, for the read of it."""
        read = ast.unparse(node.value) in _ENVIRONMENT if isinstance(node, ast.Subscript) else (
            isinstance(node, ast.Call) and ast.unparse(node.func) in _ENVIRONMENT_READS)
        value = self.told.value(node) if read and self.takes_settings else UNKNOWN
        return ast.Constant(value) if isinstance(value, str) else None

    def _from_table(self, table: ast.expr, key: ast.expr) -> ast.expr | None:
        """The entry of a table written out in the script that a word picks."""
        held = self.told.held.get(table.id) if isinstance(table, ast.Name) else table
        word = self.told.value(key) if isinstance(held, ast.Dict) else UNKNOWN
        if not isinstance(held, ast.Dict) or not isinstance(word, str):
            return None
        return next((value for k, value in zip(held.keys, held.values, strict=True) if _constant(k) == word), None)

    def _parser_passed_over(self, node: ast.Call) -> bool:
        """Whether a handler is set for a subcommand the words don't name."""
        assert isinstance(node.func, ast.Attribute)
        maker: ast.AST | None = node.func.value
        if isinstance(maker, ast.Name):
            name = maker.id
            maker = next((made for n, line, made in reversed(self.parsers) if n == name and line <= node.lineno), None)
        if not isinstance(maker, ast.Call) or _called(maker) != "add_parser":
            return False
        words = self.told._words_of(maker)
        return UNKNOWN not in words and self.told.run.gives(w for w in words if isinstance(w, str)) is False


class _Branches(ast.NodeTransformer):
    """Leaves out the branches the run doesn't take, with what follows one that ends it."""

    def __init__(self, told: _PythonRun) -> None:
        self.told = told

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for name in ("body", "orelse", "finalbody"):
            block = getattr(node, name, None)
            if isinstance(block, list):
                setattr(node, name, self.kept(block) or ([ast.Pass()] if name == "body" else []))
        return node

    def kept(self, block: Iterable[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for statement in block:
            taken = self._taken(statement)
            if taken is None:
                self.generic_visit(statement)
                out.append(statement)
            else:
                out += self.kept(taken)
            if out and (isinstance(out[-1], (ast.Return, ast.Raise)) or isinstance(out[-1], ast.Expr)
                        and _called(out[-1].value) in ("exit", "_exit")):
                break
        return out

    def _taken(self, statement: ast.stmt) -> list[ast.stmt] | None:
        """The block a statement runs when the run tells which; None when it doesn't."""
        if isinstance(statement, ast.If):
            told = self.told.told(statement.test)
            return None if told is None else statement.body if told else statement.orelse
        if isinstance(statement, ast.Match):
            subject = self.told.value(statement.subject)
            for case in statement.cases if subject is not UNKNOWN else ():
                fits = _fits(case.pattern, subject)
                if fits is None or fits and case.guard is not None:
                    return None
                if fits:
                    return case.body
            return None if subject is UNKNOWN else []
        return None


def _fits(pattern: ast.pattern, subject: Value) -> bool | None:
    if isinstance(pattern, ast.MatchValue):
        value = _constant(pattern.value)
        return None if value is UNKNOWN else value == subject
    if isinstance(pattern, ast.MatchOr):
        fits = [_fits(p, subject) for p in pattern.patterns]
        return True if True in fits else None if None in fits else False
    return True if isinstance(pattern, ast.MatchAs) and pattern.pattern is None else None


def _without_unpicked_tables(tree: ast.Module) -> None:
    """Empties a table of functions whose entries nothing reads any more, once the one a word picks is in place."""
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    loads = collections.defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loads[node.id].append(node)

    def only_keys(use: ast.Name) -> bool:
        at = parents[id(use)]
        if isinstance(at, ast.Attribute):
            return at.attr == "keys"
        return isinstance(at, ast.Compare) and use in at.comparators or _called(at) in _KEY_READS or (
            isinstance(at, ast.keyword) and at.arg == "choices")

    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict) and isinstance(node.targets[0], ast.Name)
                and all(only_keys(use) for use in loads[node.targets[0].id])):
            node.value.values = [ast.Constant(None) for _ in node.value.values]


def python_as_run(tree: ast.Module, run: ScriptRun) -> ast.Module:
    """A Python script's tree as `run` runs it. Changes `tree`."""
    told = _PythonRun(tree, run)
    settled = _Settle(told).visit(tree)
    kept = _Branches(told).visit(settled)
    if run.args is not None:
        _without_unpicked_tables(kept)
    return ast.fix_missing_locations(kept)


def runs_unnamed(tree: ast.Module, sending: AbstractSet[str]) -> bool:
    """Whether running a script may run one of its functions in `sending`
    that no call of it names: a command its words pick, or one it calls by
    a name it makes."""
    commands = any(n.name in sending and command_names(n) for n in ast.walk(tree) if isinstance(n, _FUNCTIONS))
    return commands or bool(sending) and picks_by_name(tree)


def python_as_imported(tree: ast.Module) -> ast.Module:
    """A Python module's tree as an import runs it, with no `if __name__ == "__main__":`. Changes `tree`."""
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and ast.unparse(n.test.left) == "__name__"
        and isinstance(n.test.ops[0], ast.Eq))]
    return tree


# ── Shell ─────────────────────────────────────────────────────────────────

_SHELL_FUNCTION = re.compile(
    r"^[ \t]*(?:function[ \t]+)?([\w-]+)[ \t]*(?:\(\))?[ \t]*\{[ \t]*(?:\n(.*?)^[ \t]*\}|([^\n]*)\})", re.M | re.S)
_SHELL_WORD = re.compile(r"\$\{(\w+)(:?[-=])([^}]*)\}|\$\{(\w+)\}|\$(\w)(?!\w)|\$([A-Za-z_]\w*)|\$(#)|\"\$@\"|\$[@*]")
_SHELL_SET = re.compile(r"(?:^|[;&\s])(?:export\s+|local\s+|readonly\s+)?([A-Za-z_]\w*)=(\"[^\"\n]*\"|'[^'\n]*'|[^\s;&|]*)")
_SHELL_SET_ALONE = re.compile(
    r"^[ \t]*(?:export[ \t]+|readonly[ \t]+)?([A-Za-z_]\w*)=(\"[^\"\n]*\"|'[^'\n]*'|[^\s;&|]*)[ \t]*(?=$|;|#)", re.M)
_SHELL_ARM = re.compile(r"\s*\(?([^()\n]+?)\)(.*?)(?:;;&?|;&|$)", re.S)
#: What a shell script is made of, as far as its `if` and `case` go: quoted text, comments, what ends a command, and words.
_SHELL_PART = re.compile(
    r"'[^']*'|\"(?:\\.|[^\"\\])*\"|(?<![^\s;&|(){}])#[^\n]*|[\n;&|(){}]+|(?:\\.|[^\s;&|(){}'\"\\])+", re.S)
_OPENS = {"if": "fi", "case": "esac", "do": "done"}
_BEFORE_A_COMMAND = frozenset({"if", "then", "elif", "else", "do", "while", "until", "!", "time"})
_SHELL_LOOP = re.compile(r"(?:^|[\n;])[ \t]*(?:for|while|until|select)\b")
_SHELL_TEST = re.compile(r"(?:\[\[?|test)[ \t]+(.*?)(?:[ \t]*\]\]?)?")
_NUMBER_TESTS: dict[str, Callable[[int, int], bool]] = {
    "-eq": operator.eq, "-ne": operator.ne, "-lt": operator.lt, "-le": operator.le, "-gt": operator.gt, "-ge": operator.ge,
}


def _outside(spans: Sequence[tuple[int, int]], at: int) -> bool:
    return not any(start <= at < end for start, end in spans)


def _unquoted(word: str) -> str | None:
    """A shell word's text, when it is all written out."""
    bare = word[1:-1] if len(word) > 1 and word[0] == word[-1] and word[0] in "\"'" else word
    return bare if _BARE.fullmatch(bare) else None


def _filled(text: str, run: ScriptRun) -> str:
    """A shell script with the command's words and settings in place, outside
    its functions, whose `$1` is their own."""
    spans = [m.span() for m in _SHELL_FUNCTION.finditer(text)]
    shift = re.search(r"(?<![\w-])(?:shift|set[ \t]+--|getopts)\b", text)
    loops = _SHELL_LOOP.search(text)
    # Past a `shift`, or in a loop that has one, a place's word is another one.
    until = len(text) if shift is None else 0 if loops is not None and loops.start() < shift.start() else shift.start()
    sets = {m.group(1) for m in _SHELL_SET.finditer(text) if not re.search(rf"\$\{{{m.group(1)}:?[-=]", m.group(2))}

    def value(found: re.Match[str]) -> str:
        whole, default = found.group(), found.group(3)
        name = found.group(1) or found.group(4) or found.group(5) or found.group(6)
        placed = found.start() < until and _outside(spans, found.start())
        if name is None and not found.group(7):
            words = " ".join(run.args or ())
            return words if placed and run.whole and all(_BARE.fullmatch(a) for a in run.args or ()) else whole
        if not placed and (found.group(7) or name is not None and name.isdigit()):
            return whole
        if found.group(7):
            return str(len(run.args or ())) if run.whole else whole
        assert name is not None
        if name.isdigit():
            word = run.word(int(name)) if name != "0" else UNKNOWN
            word = (default or "") if word is None or word == "" and default is not None else word
        else:
            word = UNKNOWN if name in sets else run.setting(name)
        return word if isinstance(word, str) and _BARE.fullmatch(word) else whole

    return _SHELL_WORD.sub(value, text)


def _shell_test(test: str) -> bool | None:
    """What a shell test on words that are all written out says."""
    found = _SHELL_TEST.fullmatch(test.strip().rstrip(";").strip())
    words = re.findall(r"\"[^\"]*\"|'[^']*'|[^\s]+", found.group(1)) if found else []
    negated = words[:1] == ["!"]
    words = words[1:] if negated else words
    said: bool | None = None
    if len(words) == 2 and words[0] in ("-z", "-n"):
        text = _unquoted(words[1])
        said = None if text is None else (text == "") is (words[0] == "-z")
    elif len(words) == 3:
        left, right = _unquoted(words[0]), _unquoted(words[2])
        if left is not None and right is not None:
            if words[1] in ("=", "==", "!="):
                said = (left == right) is (words[1] != "!=")
            elif words[1] in _NUMBER_TESTS and left.isdigit() and right.isdigit():
                said = _NUMBER_TESTS[words[1]](int(left), int(right))
    return None if said is None else said is not negated


def without_comments(text: str) -> str:
    """A shell script without its comments, whose quotes pair with nothing."""
    return _SHELL_PART.sub(lambda m: "" if m.group()[0] == "#" else m.group(), text)


@dataclass(frozen=True)
class _ShellBlock:
    """One `if`, `case` or loop's body in a shell script: where it is, where its own
    keywords are, and whether it stands outside every other block."""

    start: int
    end: int
    marks: tuple[tuple[str, int, int], ...]
    alone: bool


def _shell_blocks(text: str) -> Iterator[_ShellBlock]:
    """A shell script's blocks, an inner one before the one it is in."""
    functions = [m.span() for m in _SHELL_FUNCTION.finditer(text)]
    open_blocks: list[list[tuple[str, int, int]]] = []
    at_command = True
    for found in _SHELL_PART.finditer(text):
        part = found.group()
        if part[0] in "\n;&|(){}":
            at_command = True
            continue
        mark = (part, *found.span())
        if at_command and part in _OPENS:
            open_blocks.append([mark])
        elif at_command and open_blocks and part in ("then", "elif", "else"):
            open_blocks[-1].append(mark)
        elif at_command and open_blocks and part == _OPENS[open_blocks[-1][0][0]]:
            marks = (*open_blocks.pop(), mark)
            alone = not open_blocks and _outside(functions, found.start())
            yield _ShellBlock(marks[0][1], found.end(), marks, alone)
        at_command = part in _BEFORE_A_COMMAND and at_command


def _case_taken(body: str) -> str | None:
    """What the arm a `case` picks runs; None when its word isn't written out."""
    said = re.match(r"\s*(\S+)\s+in\b(.*)", body, re.S)
    word = _unquoted(said.group(1)) if said else None
    if said is None or word is None or re.search(r"(?<![\w-])case\s", said.group(2)):
        return None
    for arm in _SHELL_ARM.finditer(said.group(2)):
        patterns = [p.strip().strip("\"'") for p in arm.group(1).split("|")]
        if any("$" in p for p in patterns):
            return None
        if any(fnmatch.fnmatchcase(word, p) for p in patterns):
            return arm.group(2)
    return ""


def _if_taken(text: str, block: _ShellBlock, filled: Callable[[str], str]) -> str | None:
    """What the branch an `if` takes runs; None when its tests don't tell."""
    marks = block.marks
    for i in range(0, len(marks) - 1):
        kind, _, after = marks[i]
        inside = text[after:marks[i + 1][1]]
        if kind == "else":
            return inside
        if kind == "then":
            continue
        told = _shell_test(filled(inside)) if marks[i + 1][0] == "then" else None
        if told is None:
            return None
        if told:
            return text[marks[i + 1][2]:marks[i + 2][1]]
    return ""


def _once_set(text: str) -> dict[str, str]:
    """The variables a shell script surely gives one written-out value: set once, on a line of its own in no block."""
    spans = [m.span() for m in _SHELL_FUNCTION.finditer(text)] + [(b.start, b.end) for b in _shell_blocks(text)]
    times = collections.Counter(m.group(1) for m in _SHELL_SET.finditer(text))
    read = {name for m in re.finditer(r"(?<![\w-])(?:read|for|getopts|unset|mapfile)\b([^;&|\n<]*)", text)
            for name in re.findall(r"\w+", m.group(1))}
    return {name: value for m in _SHELL_SET_ALONE.finditer(text)
            if (value := _unquoted(m.group(2))) is not None and times[name := m.group(1)] == 1
            and name not in read and _outside(spans, m.start(1))}


def shell_as_run(text: str, run: ScriptRun) -> str:
    """A shell script's text as `run` runs it."""
    if "<<" in text:
        return _filled(text, ScriptRun(None, run.env))
    text = _filled(text, run)
    if run.args is None:
        return text
    held = _once_set(text)

    def with_held(words: str) -> str:
        return re.sub(r"\$\{?([A-Za-z_]\w*)\}?", lambda m: held.get(m.group(1), m.group()), words)

    for _ in range(200):
        for block in _shell_blocks(text):
            if block.marks[0][0] == "do":
                continue
            if block.marks[0][0] == "if":
                taken = _if_taken(text, block, with_held)
            else:
                head, _, rest = text[block.marks[0][2]:block.marks[-1][1]].partition(" in")
                taken = _case_taken(f"{with_held(head)} in{rest}")
            if taken is not None:
                stops = block.alone and re.search(r"(?:^|[;\n])[ \t]*exit\b[^\n;]*[;\s]*$", taken) is not None
                text = f"{text[:block.start]}\n{taken}\n{'' if stops else 'true' + text[block.end:]}"
                break
        else:
            break
    return without_unnamed_functions(text)


def without_unnamed_functions(text: str) -> str:
    """A shell script without the functions nothing in it names, when it calls none by a word it makes."""
    if re.search(r"(?:^|[;&|\n])[ \t]*\"?\$(?:[@*\w]|\{)", text) or re.search(r"(?<![\w-])eval\b", text):
        return text
    for _ in range(20):
        unnamed = next((m for m in _SHELL_FUNCTION.finditer(text) if not re.search(
            rf"(?<![\w-]){re.escape(m.group(1))}(?![\w-])", text[:m.start()] + text[m.end():])), None)
        if unnamed is None:
            break
        text = f"{text[:unnamed.start()]}\n{text[unnamed.end():]}"
    return text


# ── JavaScript and TypeScript ─────────────────────────────────────────────

_JS_NAMED = re.compile(r"\b(?:const|let|var)\s+(\w+)\s*(?::\s*[\w|\s]+)?=\s*([^;\n]+)")
_JS_LISTED = re.compile(r"\b(?:const|let|var)\s+\[([^\]]*)\]\s*=\s*process\.argv(?:\.slice\((\d)\))?")
_JS_ARGV = re.compile(
    r"process\.argv(?:\[(\d)\]|\.slice\(2\)\[(\d)\]|\.at\((\d)\))(?:\s*(?:\?\?|\|\|)\s*(['\"`])([\w-]*)\4)?")
_JS_SETTING = re.compile(r"process\.env(?:\.(\w+)|\[['\"](\w+)['\"]\])(?:\s*(?:\?\?|\|\|)\s*(['\"`])[^'\"`\n]*\3)?")
_JS_GIVES = re.compile(r"process\.argv(?:\.slice\(2\))?\.includes\((['\"`])([\w-]+)\1\)")
_JS_IF = re.compile(r"\bif\s*\(\s*(!?)\s*([^()=!&|]+?(?:\([^()]*\))?)\s*(?:(===?|!==?)\s*(['\"`])([\w-]*)\4\s*)?\)\s*\{")
_JS_SWITCH = re.compile(r"\bswitch\s*\(\s*([^()]+?)\s*\)\s*\{")
_JS_ARM = re.compile(r"\b(?:case\s+(['\"`])([\w-]+)\1|(default))\s*:")


_JS_BRACE = re.compile(
    r"//[^\n]*|/\*.*?\*/|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"|`(?:\\.|[^`\\])*`|[{}]", re.S)


def _block_end(text: str, at: int) -> int:
    """Where the brace opened before `at` closes, past strings and comments; -1 when it doesn't."""
    depth = 1
    for found in _JS_BRACE.finditer(text, at):
        if found.group() in "{}":
            depth += 1 if found.group() == "{" else -1
            if depth == 0:
                return found.start()
    return -1


class _JsRun:
    """What one run of a Node script tells about the names in its code."""

    def __init__(self, text: str, run: ScriptRun) -> None:
        self.run = run
        self.held: dict[str, Value] = {}
        for found in _JS_LISTED.finditer(text):
            skipped = int(found.group(2) or 0)
            for i, name in enumerate(found.group(1).split(",")):
                if skipped + i >= 2 and re.fullmatch(r"\s*\w+\s*", name):
                    self.held[name.strip()] = run.word(skipped + i - 1)
        for found in _JS_NAMED.finditer(text):
            value = self.value(found.group(2).strip())
            if value is not UNKNOWN:
                self.held[found.group(1)] = value
        for name in list(self.held):
            if re.search(rf"(?<![\w.]){name}\s*=(?!=)", re.sub(rf"\b(?:const|let|var)\s+{name}\b[^=\n]*=", "", text)):
                del self.held[name]

    def value(self, code: str) -> Value:
        if code in self.held:
            return self.held[code]
        gives = _JS_GIVES.fullmatch(code)
        if gives is not None:
            return self.run.gives((gives.group(2),))
        argv = _JS_ARGV.fullmatch(code)
        if argv is not None:
            place = int(argv.group(2)) + 1 if argv.group(2) else int(argv.group(1) or argv.group(3)) - 1
            word = self.run.word(place) if place > 0 else UNKNOWN
            return argv.group(5) if word is None else word
        return UNKNOWN


def js_as_run(text: str, run: ScriptRun) -> str:
    """A Node script's text as `run` runs it."""

    def setting(found: re.Match[str]) -> str:
        value = run.setting(found.group(1) or found.group(2))
        return f'"{value}"' if isinstance(value, str) and _BARE.fullmatch(value) else found.group()

    text = _JS_SETTING.sub(setting, text)
    if run.args is None:
        return text
    told = _JsRun(text, run)
    at = 0
    while found := _JS_IF.search(text, at):
        at = found.end()
        value = told.value(found.group(2).strip())
        end = _block_end(text, found.end())
        if value is UNKNOWN or end < 0:
            continue
        says = bool(value) if found.group(3) is None else (value == found.group(5)) is found.group(3).startswith("=")
        body = text[found.end():end]
        other = re.compile(r"\s*else\s*(\{|(?=if\b))").match(text, end + 1)
        if says is not (found.group(1) == "!"):
            rest = end + 1
            while other is not None:
                opened = text.find("{", other.start())
                rest = _block_end(text, opened + 1) + 1
                if rest <= 0:
                    break
                other = re.compile(r"\s*else\s*(\{|(?=if\b))").match(text, rest)
            if rest <= 0:
                continue
            text = f"{text[:found.start()]}{{{body}}}{text[rest:]}"
        else:
            follows = text[end + 1:] if other is None else text[other.end() - (1 if other.group(1) else 0):]
            text = f"{text[:found.start()]}{follows}"
            at = found.start()
    return _switches_taken(text, told)


def _switches_taken(text: str, told: _JsRun) -> str:
    at = 0
    while found := _JS_SWITCH.search(text, at):
        at = found.end()
        value, end = told.value(found.group(1).strip()), _block_end(text, found.end())
        if value is UNKNOWN or end < 0:
            continue
        body = text[found.end():end]
        arms = list(_JS_ARM.finditer(body))
        taken = next((i for i, a in enumerate(arms) if a.group(2) == value), None)
        taken = next((i for i, a in enumerate(arms) if a.group(3)), None) if taken is None else taken
        kept = ""
        for i in range(taken, len(arms)) if taken is not None else ():
            kept += body[arms[i].end():arms[i + 1].start() if i + 1 < len(arms) else len(body)]
            if re.search(r"\b(break|return)\b", kept):
                break
        text = f"{text[:found.start()]}{{{kept}}}{text[end + 1:]}"
        at = found.start() + 1
    return text


def js_function(text: str, name: str) -> str | None:
    """The code of a function a Node file defines, with that of the ones it calls there; None when it isn't found."""
    out: list[str] = []
    todo = [name]
    for wanted in todo:
        found = re.search(
            rf"\b(?:function\s*\*?\s*{re.escape(wanted)}\s*\(|(?:const|let|var)\s+{re.escape(wanted)}\s*=\s*(?:async\s*)?"
            rf"(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|\w+\s*=>))", text)
        opened = -1 if found is None else text.find("{", _past_arguments(text, found.end()))
        end = -1 if opened < 0 else _block_end(text, opened + 1)
        if found is None or end < 0:
            if wanted == name:
                return None
            continue
        out.append(text[found.start():end + 1])
        called = re.findall(r"(?<![\w$.])([\w$]+)\s*\(", text[opened:end])
        todo += [c for c in called if c not in todo and re.search(rf"\b(?:function\s+|const\s+){re.escape(c)}\b", text)]
    return "\n".join(out)


def _past_arguments(text: str, at: int) -> int:
    """Where a function's arguments end, when `at` is just past the parenthesis that opens them."""
    if text[at - 1] != "(":
        return at
    depth = 1
    while at < len(text) and depth:
        depth += {"(": 1, ")": -1}.get(text[at], 0)
        at += 1
    return at
