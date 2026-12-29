"""Whether running or importing a project's Python can reach a send.

The search starts at the code that runs: a script's own, or what a module
runs as it is imported. It follows each name that code mentions to the
functions and classes that have it, in any file loaded so far, and loads a
file only when something it reached imports it. So each file is read once,
whatever its imports look like, and files that import each other are no
special case.

A name is enough. `pool.map(push, rows)`, `Thread(target=push)`, a table
`{"a": push}` and `push()` all reach `push`, because the search doesn't try
to tell which of them calls it.
"""

from __future__ import annotations

import ast
import builtins
import functools
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from anton.core.utils.script_runs import python_as_imported

Function = ast.FunctionDef | ast.AsyncFunctionDef
Definition = Function | ast.ClassDef
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFINITIONS = (*FUNCTIONS, ast.ClassDef)

#: How a string names a function for a library to call: `"jobs:push"`, `"jobs.push"`, `"push()"`.
_NAMES_A_FUNCTION = re.compile(r"[.:](\w+)$|\b(\w+)\s*\(")
#: What may call a function by a name made as the script runs.
_CALLS_UNNAMED = frozenset({
    "globals", "locals", "vars", "eval", "exec", "Fire", "getmembers", "methodcaller", "attrgetter", "unittest", "modules",
    "cmdloop", "onecmd", "__dict__", "__subclasses__", "__import__", "CLI", "auto_cli",
})
#: Methods that start an app whose functions were handed to it by a decorator, and programs that take one to start.
_STARTS = frozenset({"run", "main", "start", "serve", "serve_forever", "run_forever", "run_polling", "invoke", "cli", "run_app"})
#: Decorators that leave a function to be called by its name.
_PLAIN_DECORATORS = frozenset({
    "property", "staticmethod", "classmethod", "cached_property", "abstractmethod", "setter", "getter", "deleter", "overload",
    "lru_cache", "cache", "wraps", "contextmanager", "asynccontextmanager", "dataclass", "override", "final", "total_ordering",
})
#: Base classes that never call the methods a class of the project's own adds.
_PLAIN_BASES = frozenset({
    "object", "ABC", "Protocol", "Generic", "BaseModel", "BaseSettings", "Enum", "StrEnum", "IntEnum", "Exception",
    "RuntimeError", "ValueError", "ABCMeta", "EnumMeta", "NamedTuple", "TypedDict", "DeclarativeBase", "SQLModel", "Base", "dict", "list", "str",
    "Module", "Dataset", "IterableDataset",
})
#: A base class that calls one method by a name of its own: `net(x)` runs `forward`.
_CALLED_BY_BASE = {"Module": "forward"}
#: How a web server's code says which address runs a function: `@app.post("/pay")`. A request runs it, not the server's start.
_ROUTES = frozenset({"route", "get", "post", "put", "patch", "delete", "head", "options", "websocket", "api_route"})
#: What asks a server for one of its addresses with no server running.
_ASKS_IN_PLACE = frozenset({"TestClient", "test_client", "test_request_context", "ASGITransport", "WSGITransport"})


def is_a_display(node: ast.AST | None) -> bool:
    """Whether code writes out a dict, list, set or text: `{}`, `[x for x in y]`, `dict(a=1)`, `f"..."`."""
    return isinstance(node, (
        ast.Dict, ast.DictComp, ast.List, ast.ListComp, ast.Set, ast.SetComp, ast.JoinedStr, ast.Constant,
    )) or isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("dict", "list", "set", "str")


def _plain_names(tree: ast.Module) -> frozenset[str]:
    """The names a file gives only a dict, a list, a set or text it writes out."""
    names: defaultdict[str, int] = defaultdict(int)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names[node.id] += 1
        elif isinstance(node, ast.arg):
            names[node.arg] += 1
        elif isinstance(node, ast.alias):
            names[node.asname or node.name.partition(".")[0]] += 1
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets if is_a_display(getattr(node, "value", None)) else ():
            if isinstance(target, ast.Name):
                names[target.id] -= 1
    return frozenset(name for name, others in names.items() if others == 0)


def _is_a_route(decorator: ast.expr) -> bool:
    given = decorator.args[0] if isinstance(decorator, ast.Call) and decorator.args else None
    return (called_name(decorator) in _ROUTES and isinstance(given, ast.Constant)
            and isinstance(given.value, str) and (not given.value or given.value.startswith("/")))


def _answers(route: Definition, verb: str) -> bool:
    """Whether a function answers a request sent with `verb`, `"post"`, or with one the code picks, ``""``."""
    for decorator in filter(_is_a_route, route.decorator_list):
        name = called_name(decorator)
        methods = next((k.value for k in decorator.keywords if k.arg == "methods"), None)  # type: ignore[attr-defined]
        named = {e.value.lower() for e in ast.walk(methods) if isinstance(e, ast.Constant) and isinstance(e.value, str)} if methods else {"get"}
        if not verb or name == verb or name in ("route", "api_route") and verb in named:
            return True
    return False


def last_name(node: ast.AST | None) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def called_name(node: ast.AST | None) -> str:
    return last_name(node.func) if isinstance(node, ast.Call) else ""


def _root(node: ast.AST) -> str:
    """The name an attribute, a call or an item starts from: `app` in `app.command()`."""
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else ""


@dataclass(frozen=True)
class Loaded:
    """A project file as Python loads it. No text is one the check can't read whole."""

    path: str
    text: str | None


@dataclass(frozen=True)
class Sending:
    """The lines of a file that send by themselves. `shared` holds those that send only for
    some of the file's calls of the function they are in, as `_request(method, path)` does, with
    the lines of all those calls; the calls that do send are among `lines`."""

    lines: frozenset[int] = frozenset()
    shared: Mapping[int, frozenset[int]] = field(default_factory=dict)


@dataclass
class _File:
    path: str
    tree: ast.Module
    #: Whether it is the script that runs, not a module.
    runs: bool = False
    #: The names it gets from an installed package.
    installed: set[str] = field(default_factory=set)
    #: The names it gets from the project's files, with their own there.
    imported: dict[str, str] = field(default_factory=dict)
    #: Its functions and classes outside a class, by name, and the class each method is in.
    named: defaultdict[str, list[Definition]] = field(default_factory=lambda: defaultdict(list))
    of_class: dict[int, ast.ClassDef] = field(default_factory=dict)
    #: The variables its own code sets.
    variables: set[str] = field(default_factory=set)
    #: The names that only ever hold a dict, a list, a set or text.
    plain: frozenset[str] = frozenset()
    #: The functions and classes whose own lines send, by id; 0 is the file's own code.
    sending: set[int] = field(default_factory=set)
    #: The functions that send only for some calls, by id, with the code of this file whose calls are known.
    shared: dict[int, set[int]] = field(default_factory=dict)


def _owners(tree: ast.Module) -> dict[int, int]:
    """The function or class whose code each line is, by id. A parameter's
    default and a decorator are the code around the function's."""
    out: dict[int, int] = {}
    for node in ast.walk(tree):  # Outer before inner, so each line ends with the innermost.
        if isinstance(node, _DEFINITIONS):
            out |= dict.fromkeys(range(node.body[0].lineno, (node.end_lineno or node.lineno) + 1), id(node))
    return out


class Reach:
    """One search. `find` gives the project files an import loads, none for an
    installed package's; `sends` the lines of a file that send by
    themselves, None when it couldn't be read; and `starts` whether a call
    runs another of the project's files and that one sends, or the files whose
    code it loads by a name it makes."""

    def __init__(
        self, *, find: Callable[[ast.Import | ast.ImportFrom, str], Sequence[Loaded]],
        sends: Callable[[str, str], Sending | None],
        starts: Callable[[ast.Call, str], bool | Sequence[Loaded]] = lambda _call, _path: False,
        until: float = float("inf"),
    ) -> None:
        self.find, self.sends, self.starts, self.until = find, sends, starts, until
        #: Whether a file it reached couldn't be read, or there was no time to.
        self.unread = False
        self.files: dict[str, _File] = {}
        self.reached: set[int] = set()
        self.functions: defaultdict[str, list[tuple[_File, Definition]]] = defaultdict(list)
        self.methods: defaultdict[str, list[tuple[_File, Definition]]] = defaultdict(list)
        self.by_app: list[tuple[_File, Definition]] = []
        # What each file's own code mentions, which an app that starts may have been handed: `main.add_command(sync)`.
        self.handed: list[tuple[_File, str]] = []
        # The functions a web server runs for an address, and whether something here asks it for one.
        self.routes: list[tuple[_File, Definition]] = []
        self.asked_in_place = False
        self.renamed: defaultdict[str, set[str]] = defaultdict(set)
        # What was mentioned before the file or the class that has it was loaded or reached.
        self.wanted: set[str] = set()
        self.wanted_methods: set[str] = set()
        self.started = False
        # Whether an object of any class may be there already, as one an earlier step made is.
        self.any_class = False
        # The functions that send only for some calls, by name, and whether one it doesn't know calls one of them.
        self.shared: defaultdict[str, list[tuple[_File, int]]] = defaultdict(list)
        self.asks_to_send = False
        self.todo: list[tuple[_File, int, list[ast.AST]]] = []
        # The files' own code goes first, so that what a file imports is there when a function of it is read.
        self.loading: list[tuple[_File, int, list[ast.AST]]] = []

    # ── what a caller asks ───────────────────────────────────────────────

    def runs(self, path: str, text: str, tree: ast.Module) -> bool:
        """Whether running a script reaches a send."""
        self._add(path, text, tree, runs=True)
        return self._search() or self.unread

    def imports(self, loaded: Iterable[Loaded]) -> bool:
        """Whether importing files reaches a send."""
        for file in loaded:
            self._load(file)
        return self._search() or self.unread

    def calls(self, name: str, *, on_an_object: bool = False, to_read: bool = False) -> bool:
        """Whether calling something the files loaded so far name reaches a
        send, apart from what importing them sends. `on_an_object` leaves only methods.
        `to_read` says the call names a method that reads, `"GET"`. It can be
        asked about one name after another."""
        self._forget()
        self.any_class, self.started, self.asked_in_place = True, False, False
        self.asks_to_send = bool(self.shared.get(name)) and not to_read
        if not on_an_object:
            self._want(name)
        self._want_method(name)
        if on_an_object:
            return self._search() or self.unread and bool(self.reached)
        if name in _STARTS or not self.reached and any(name in f.variables for f in self.files.values()):
            self._start()
        return self._search() or self.unread

    def answers(self, verb: str) -> bool:
        """Whether an app the files loaded so far define sends as it answers a
        request that `verb` makes, as a test client asks it in place."""
        self._forget()
        self.any_class, self.started, self.asked_in_place = True, False, False
        for file, route in list(self.routes):
            if _answers(route, verb):
                self._reach(file, route)
        return self._search() or self.unread and bool(self.reached)

    def _forget(self) -> None:
        """Drops what an earlier question reached, and what loading the files sends."""
        while self._search():
            (self.loading or self.todo).pop()
        self.reached.clear()
        self.wanted.clear()
        self.wanted_methods.clear()

    # ── loading ──────────────────────────────────────────────────────────

    def _load(self, loaded: Loaded) -> None:
        if loaded.path in self.files or self.unread:
            return
        tree = module(loaded.text) if loaded.text is not None else None
        if tree is None:
            self.files[loaded.path] = _File(loaded.path, ast.Module([], []))
            self.unread = True
        else:
            self._add(loaded.path, loaded.text or "", tree, runs=False)

    def _add(self, path: str, text: str, tree: ast.Module, *, runs: bool) -> None:
        file = self.files[path] = _File(path, tree, runs=runs)
        found = self.sends(text, path) if time.monotonic() < self.until else None
        self.unread |= found is None
        if found is not None and (found.lines or found.shared):
            # Of the file's own code, only what this run or import has: not a module's `if __name__ == "__main__":`.
            owners = _owners(tree)
            own = {line for n in tree.body for line in range(n.lineno, (n.end_lineno or n.lineno) + 1)}
            file.sending = {owners.get(line, 0) for line in found.lines if line in own}
            for line, calls in found.shared.items():
                if line in owners:
                    file.shared.setdefault(owners[line], set()).update(owners.get(at, 0) for at in calls)
        file.plain = _plain_names(tree)
        file.variables = {t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
                          for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)}
        nodes = [n for n in ast.walk(tree) if isinstance(n, _DEFINITIONS)]
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                file.of_class |= {id(f): node for f in node.body if isinstance(f, FUNCTIONS)}
        for node in nodes:
            if id(node) in file.shared:
                self.shared[node.name].append((file, id(node)))
                self.asks_to_send |= node.name in self.wanted | self.wanted_methods
            if id(node) in file.of_class:
                self.methods[node.name].append((file, node))
                continue
            file.named[node.name].append(node)
            self.functions[node.name].append((file, node))
            if node.name in self.wanted:
                self._reach(file, node)
        self.loading.append((file, 0, tree.body))

    # ── the search ───────────────────────────────────────────────────────

    def _search(self) -> bool:
        while waiting := self.loading or self.todo:
            self.unread |= time.monotonic() > self.until
            if self.unread or self.asks_to_send:
                return True  # What it couldn't read may send, whatever the rest does.
            file, owner, code = waiting.pop()
            if owner in file.sending or self._read(file, owner, code):
                waiting.append((file, owner, code))  # So that it answers the same when asked again.
                return True
        return self.asks_to_send

    def _mention(self, file: _File, owner: int, name: str, *, to_read: bool = False) -> None:
        """Notes a call of a function that sends only for some calls, from code other than the calls it knows."""
        self.asks_to_send |= not to_read and any(
            held is not file or owner not in held.shared[at] for held, at in self.shared.get(name, ()))

    def _reach(self, file: _File, node: Definition) -> None:
        if id(node) in self.reached:
            return
        self.reached.add(id(node))
        self.todo.append((file, id(node), list(node.body)))
        if not isinstance(node, ast.ClassDef):
            return
        bases = [last_name(b.value if isinstance(b, ast.Subscript) else b) for b in node.bases]
        own = {b for b in bases if self.functions.get(b)} | _PLAIN_BASES
        called_by_base = any(b not in own for b in bases) or any(
            k.arg == "metaclass" and last_name(k.value) not in _PLAIN_BASES for k in node.keywords)
        for method in node.body:
            if isinstance(method, FUNCTIONS) and (
                called_by_base or method.name.startswith("__") or method.name in self.wanted_methods
                or method.name in {_CALLED_BY_BASE.get(b) for b in bases}
                or any(last_name(d.func if isinstance(d, ast.Call) else d) not in _PLAIN_DECORATORS for d in method.decorator_list)
            ):
                self._reach(file, method)

    def _want(self, name: str) -> None:
        """Reaches what has a name, in every file loaded so far and each one loaded later."""
        if name in self.wanted:
            return
        self.wanted.add(name)
        for file, node in list(self.functions.get(name, ())):
            self._reach(file, node)
        for own in list(self.renamed.get(name, ())):
            self._want(own)

    def _want_method(self, name: str) -> None:
        if name in self.wanted_methods:
            return
        self.wanted_methods.add(name)
        for file, node in list(self.methods.get(name, ())):
            if self.any_class or id(file.of_class[id(node)]) in self.reached:
                self._reach(file, node)

    def _start(self) -> None:
        """An app starts, which may call each function a decorator handed it."""
        self.started = True
        for file, node in self.by_app:
            self._reach(file, node)
        for file, name in list(self.handed):
            self._name(file, name)

    def _all_of(self, file: _File) -> None:
        for node in ast.walk(file.tree):
            if isinstance(node, _DEFINITIONS):
                self._reach(file, node)
                self.asks_to_send |= id(node) in file.shared

    def _import(self, file: _File, node: ast.Import | ast.ImportFrom) -> None:
        if self.unread:
            return
        if isinstance(node, ast.Import) and len(node.names) > 1:
            for alias in node.names:  # `import lib, shutil`: each is its own module.
                self._import(file, ast.Import([alias]))
            return
        found = self.find(node, file.path)
        for alias in node.names:
            name = alias.asname or alias.name.partition(".")[0]
            if not found:
                file.installed.add(name)
            elif isinstance(node, ast.ImportFrom):
                file.imported[name] = alias.name
                if name != alias.name:
                    self.renamed[name].add(alias.name)
                    if name in self.wanted:
                        self._want(alias.name)
            else:
                file.imported[name] = alias.name.rpartition(".")[2]
        for loaded in found:
            self._load(loaded)

    def _decorated(self, file: _File, node: Definition) -> None:
        """Reaches a function a decorator hands to something that calls it."""
        for decorator in node.decorator_list:
            if _is_a_route(decorator):
                self.routes.append((file, node))
                if self.asked_in_place:
                    self._reach(file, node)
                continue
            last = last_name(decorator.func if isinstance(decorator, ast.Call) else decorator)
            root = _root(decorator)
            if last in _PLAIN_DECORATORS and not file.runs:
                continue
            if file.runs or root == "atexit" or file.named.get(root) or self.functions.get(file.imported.get(root, "")):
                self._reach(file, node)
            elif root not in file.installed:
                self.by_app.append((file, node))
                if self.started:
                    self._reach(file, node)

    def _read(self, file: _File, owner: int, code: list[ast.AST]) -> bool:
        """Reaches what code mentions, and says whether it starts another file that sends."""
        nodes = list(_own_nodes(code))
        reads = {id(n.func) for n in nodes if isinstance(n, ast.Call) and asks_to_read(n)}
        if any(last_name(n) in _ASKS_IN_PLACE for n in nodes):
            self.asked_in_place = True
            for held, route in list(self.routes):
                self._reach(held, route)
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._import(file, node)
        if not owner:
            self.handed += [(file, name) for name in {n.id for n in nodes if isinstance(n, ast.Name)}]
        for node in nodes:
            if isinstance(node, _DEFINITIONS):
                self._decorated(file, node)
                if isinstance(node, ast.ClassDef) and file.runs and (node.bases or node.keywords or node.decorator_list):
                    self._reach(file, node)
            elif isinstance(node, ast.Name):
                self._name(file, node.id)
                self._mention(file, owner, file.imported.get(node.id, node.id), to_read=id(node) in reads)
            elif isinstance(node, ast.Attribute):
                self._attribute(file, node)
                self._mention(file, owner, node.attr, to_read=id(node) in reads)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
                for name in {n for found in _NAMES_A_FUNCTION.findall(node.value) for n in found if n}:
                    self._want(name)
                    self._want_method(name)
                    self._mention(file, owner, name)
            elif isinstance(node, ast.Call) and self._call(file, node):
                return True
        if file.runs and any(last_name(n) in _CALLS_UNNAMED for n in nodes) or file.runs and file.installed & _CALLS_UNNAMED:
            self._all_of(file)
        return False

    def _name(self, file: _File, name: str) -> None:
        if name in file.named:
            for node in file.named[name]:
                self._reach(file, node)
        elif name in file.imported or "*" in file.imported and name not in file.installed:
            self._want(file.imported.get(name, name))

    def _attribute(self, file: _File, node: ast.Attribute) -> None:
        root = _root(node)
        if root in file.installed or isinstance(node.value, ast.Name) and node.value.id in file.plain:
            return
        self._want_method(node.attr)
        if root in file.imported:
            self._want(node.attr)

    def _is_app(self, file: _File, name: str) -> bool:
        """Whether a name is an object the project's own code made, not a function or a class of it."""
        if name in file.imported:
            return not self.functions.get(file.imported[name])
        return name in file.variables and name not in file.named and not hasattr(builtins, name)

    def _call(self, file: _File, node: ast.Call) -> bool:
        last = called_name(node)
        if isinstance(node.func, ast.Name) and self._is_app(file, last) or last in _STARTS and isinstance(node.func, ast.Attribute) and (
            self._is_app(file, _root(node.func)) or any(isinstance(a, ast.Name) and self._is_app(file, a.id) for a in node.args)
        ):
            self._start()
        if last == "getattr" and len(node.args) > 1:
            name = node.args[1]
            if isinstance(name, ast.Constant):
                self._want_method(str(name.value))
                self._want(str(name.value))
            elif file.runs or _root(node.args[0]) in ("self", "cls"):
                self._all_of(file)
        named = last == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
        if last in ("getattr", "getmembers", "Fire", "vars") and not named:
            for given in node.args[:1]:
                stem = file.imported.get(_root(given))
                for other in [f for f in self.files.values() if stem and re.search(rf"(^|/){re.escape(stem)}(/__init__)?\.py$", f.path)]:
                    self._all_of(other)
        started = self.starts(node, file.path)
        if isinstance(started, bool):
            return started
        for loaded in started:
            self._load(loaded)
            self._all_of(self.files[loaded.path])
        return False


def asks_to_read(call: ast.Call) -> bool:
    """Whether a call names a request's method that only reads: `self._request("GET", path)`."""
    given = {a.value.upper() for a in (*call.args, *(k.value for k in call.keywords))
             if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return bool(given & {"GET", "HEAD", "OPTIONS"}) and not given & {"POST", "PUT", "PATCH", "DELETE"}


@functools.lru_cache(maxsize=512)
def module(text: str) -> ast.Module | None:
    """A module's code as an import runs it; None when it doesn't parse. Nothing changes the tree it gives."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    python_as_imported(tree)
    return tree


def _own_nodes(code: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """The nodes of code, with each function and class it defines but not
    what is inside, which runs only when something reaches it."""
    todo = list(code)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # What a docstring says runs nothing.
        yield node
        if isinstance(node, _DEFINITIONS):
            todo += node.decorator_list
            todo += [*node.args.defaults, *(d for d in node.args.kw_defaults if d)] if isinstance(node, FUNCTIONS) else [
                *node.bases, *(k.value for k in node.keywords)]
        elif isinstance(node, ast.If) and last_name(node.test) == "TYPE_CHECKING":
            todo += node.orelse
        else:
            todo += ast.iter_child_nodes(node)
