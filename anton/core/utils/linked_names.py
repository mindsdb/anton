"""What a project's Python file gets from the project's other files, written out.

The check reads one file at a time. In `from clients import slack` it can't
tell that `slack` is a Slack client, nor that `settings.API` is an address on
this computer. `written_out` finds the lines that make those values and gives
them as code that runs before the file, and the file's own text without the
imports it no longer needs, every line where it was.

Only values are written out: what a module sets, and its functions that give
something back. Classes, and functions that give nothing, stay imports, which
`project_reach` follows by name.
"""

from __future__ import annotations

import ast
import builtins
import copy
import functools
import posixpath
import re
from collections.abc import Callable, Iterator, Mapping, Sequence

from anton.core.utils.project_reach import FUNCTIONS, Loaded, last_name
from anton.core.utils.script_runs import ScriptRun, settings_read

Import = ast.Import | ast.ImportFrom
Find = Callable[[Import, str], Sequence[Loaded]]

#: The most statements written out for one file, and the longest one, in characters.
_MOST_STATEMENTS = 80
_LONGEST = 4_000
#: Decorators that leave a function what it is.
_PLAIN = frozenset({"cache", "lru_cache", "contextmanager", "asynccontextmanager", "wraps"})


def written_out(text: str, path: str, find: Find, *, env: Mapping[str, str]) -> tuple[str, str]:
    """The code that makes what the file at `path` imports from the project, and the
    file's text without those imports. `env` holds the settings its command hands it."""
    text = _with_settings(text, env)
    tree = _tree(text)
    if tree is None:
        return "", text
    writer = _Writer(find, env)
    lines = text.splitlines(keepends=True)
    modules: dict[str, Loaded] = {}
    for node in [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]:
        found = find(node, path)
        if not found:
            continue
        kept = []
        for alias in node.names:
            if isinstance(node, ast.ImportFrom) and writer.define(found, alias.name, alias.asname or alias.name, given=True):
                continue
            kept.append(alias)
            if (module := _module_of(found, alias.name)) is not None:
                modules[alias.asname or alias.name] = module
        if len(kept) < len(node.names) and lines[node.lineno - 1][:node.col_offset].strip() == "":
            _put(lines, node, kept)
    text = "".join(lines)
    for name, module in modules.items():
        called = rf"(?<![\w.]){re.escape(name)}\.(\w+)\b"
        for part in dict.fromkeys(re.findall(called, text)):
            whole = f"{name}.{part}".replace(".", "_")
            if not re.search(rf"\b{whole}\b", text) and writer.define([module], part, whole, given=True):
                text = re.sub(rf"(?<![\w.]){re.escape(name)}\.{part}\b", whole, text)
    return "\n".join(writer.out), text


def _with_settings(text: str, env: Mapping[str, str]) -> str:
    """A file's text with the addresses on this computer that its command sets where it
    reads them, every line where it was."""
    local = ScriptRun(env=env).local
    tree = _tree(text) if any(name in text for name in local) else None
    address = settings_read(tree, local) if tree is not None else None
    if tree is None or address is None:
        return text
    lines = text.encode().splitlines(keepends=True)  # In bytes, as Python counts where code starts and ends.
    told = [(n, a) for n in ast.walk(tree) if isinstance(n, ast.expr) and (a := address(n)) is not None and n.lineno == n.end_lineno]
    for node, held in sorted(told, key=lambda t: (t[0].lineno, t[0].col_offset), reverse=True):
        line = lines[node.lineno - 1]
        lines[node.lineno - 1] = line[:node.col_offset] + repr(held).encode() + line[node.end_col_offset:]
    return b"".join(lines).decode()


def _put(lines: list[str], node: Import, kept: list[ast.alias]) -> None:
    """Writes an import again with only the names in `kept`, on as many lines as it had."""
    start, end = node.lineno - 1, node.end_lineno or node.lineno
    # In bytes, as Python counts where a statement ends.
    after = lines[end - 1].encode()[node.end_col_offset:].decode(errors="replace")
    left = copy.copy(node)
    left.names = kept
    statement = ast.unparse(left) if kept else "pass"
    lines[start:end] = [f"{lines[start][:node.col_offset]}{statement}{after}", *["\n"] * (end - start - 1)]


@functools.lru_cache(maxsize=256)
def _tree(text: str) -> ast.Module | None:
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _module_of(found: Sequence[Loaded], name: str) -> Loaded | None:
    """The file among those an import loads that the name `name` stands for."""
    last = name.rpartition(".")[2]
    return next((m for m in reversed(found) if posixpath.basename(m.path) == f"{last}.py"
                 or m.path.endswith(f"/{last}/__init__.py") or m.path == f"{last}/__init__.py"), None)


def _own_statements(body: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """A module's own statements, with those in its `if`, `try` and `with`."""
    for node in body:
        yield node
        for part in ("body", "orelse", "finalbody") if isinstance(node, (ast.If, ast.Try, ast.With)) else ():
            yield from _own_statements(getattr(node, part, []))
        for handler in node.handlers if isinstance(node, ast.Try) else ():
            yield from _own_statements(handler.body)


def _root(node: ast.AST) -> str:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


@functools.lru_cache(maxsize=256)
def _bound(text: str) -> dict[str, list[ast.stmt]]:
    """What each name of a module's own is set by."""
    out: dict[str, list[ast.stmt]] = {}
    tree = _tree(text)
    for node in _own_statements(tree.body) if tree is not None else ():
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.asname or a.name.partition(".")[0] for a in node.names]
        elif isinstance(node, (ast.ClassDef, *FUNCTIONS)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            # `stripe.api_key = key` changes `stripe` too.
            names = [_root(t) for t in node.targets]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names = [_root(node.target)]
        else:
            names = []
        for name in filter(None, names):
            out.setdefault(name, []).append(node)
    return out


class _Writer:
    """Collects the statements that make some values, each after those it needs."""

    def __init__(self, find: Find, env: Mapping[str, str]) -> None:
        self.find, self.env = find, env
        self.out: list[str] = []
        self.names: dict[tuple[str, str, str], bool] = {}

    def bound(self, module: Loaded) -> dict[str, list[ast.stmt]]:
        return _bound(_with_settings(module.text or "", self.env))

    def define(self, found: Sequence[Loaded], name: str, called: str, *, given: bool = False) -> bool:
        """Writes out what makes a module's `name`, under the name `called`. With
        `given`, it is what the file imports, and only a value counts."""
        for module in found:
            made = self.bound(module).get(name, [])
            if not made:
                continue
            key = (module.path, name, called)
            if key in self.names:
                return self.names[key]
            self.names[key] = False
            if len(self.out) >= _MOST_STATEMENTS or any(isinstance(n, ast.ClassDef) for n in made) or given and any(
                isinstance(n, FUNCTIONS) and not _gives_something(n) for n in made
            ):
                return False
            self.names[key] = True
            written = [self._statement(node, module, name, called) for node in made]
            if None in written:
                self.names[key] = False
                return False
            self.out += [w for w in written if w]
            return True
        return False

    def _statement(self, node: ast.stmt, module: Loaded, name: str, called: str) -> str | None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            alias = next(a for a in node.names if (a.asname or a.name.partition(".")[0]) == name)
            inner = self.find(node, module.path)
            if inner:
                return "" if isinstance(node, ast.ImportFrom) and self.define(inner, alias.name, called) else None
            if isinstance(node, ast.ImportFrom) and node.level:
                return None
            left = copy.copy(node)
            left.names = [ast.alias(alias.name, called if alias.asname or "." not in alias.name else None)]
            return ast.unparse(left)
        renamed = _Renamed(self, module, name, called, local=_local_names(node) if isinstance(node, FUNCTIONS) else frozenset())
        made = renamed.visit(copy.deepcopy(node))
        if isinstance(made, FUNCTIONS):
            made.name = called
            made.decorator_list = [d for d in made.decorator_list if last_name(d.func if isinstance(d, ast.Call) else d) == "contextmanager"]
        text = ast.unparse(made)
        return text if len(text) <= _LONGEST else None


def _name_for(module: Loaded, name: str) -> str:
    """The name a module's own name is written out by, which no other module's is."""
    folder = re.sub(r"\W", "_", module.path.removesuffix(".py"))
    return f"{folder}__{name}"


def _gives_something(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    decorators = {last_name(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list}
    return decorators <= _PLAIN and any(
        isinstance(n, (ast.Return, ast.Yield)) and n.value is not None for n in ast.walk(node))


def _local_names(node: ast.AST) -> frozenset[str]:
    return frozenset(
        {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        | {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
        | {a.asname or a.name.partition(".")[0] for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names})


class _Renamed(ast.NodeTransformer):
    """A module's statement with each name of the module's own under the name it's written out by."""

    def __init__(self, writer: _Writer, module: Loaded, name: str, called: str, *, local: frozenset[str]) -> None:
        self.writer, self.module, self.name, self.called, self.local = writer, module, name, called, local

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.local or hasattr(builtins, node.id):
            return node
        if node.id == self.name:
            return ast.Name(self.called, node.ctx)
        mine = _name_for(self.module, node.id)
        return ast.Name(mine, node.ctx) if self.writer.define([self.module], node.id, mine) else node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        # `settings.DATABASE_URL`, where `settings` is another of the project's modules.
        if isinstance(node.value, ast.Name) and node.value.id not in self.local and isinstance(node.ctx, ast.Load):
            for made in self.writer.bound(self.module).get(node.value.id, []):
                if isinstance(made, (ast.Import, ast.ImportFrom)) and (found := self.writer.find(made, self.module.path)):
                    alias = next(a for a in made.names if (a.asname or a.name.partition(".")[0]) == node.value.id)
                    other = _module_of(found, alias.name)
                    if other is not None:
                        mine = _name_for(other, node.attr)
                        if self.writer.define([other], node.attr, mine):
                            return ast.Name(mine, node.ctx)
        self.generic_visit(node)
        return node
