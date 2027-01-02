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

from anton.core.utils.script_runs import FUNCTIONS, Function, called_name, last_name, parsed, python_as_imported

Definition = Function | ast.ClassDef
_DEFINITIONS = (*FUNCTIONS, ast.ClassDef)

#: How a string names a function for a library to call: `"jobs:push"`, `"jobs.push"`, `"push()"`.
_NAMES_A_FUNCTION = re.compile(r"[.:](\w+)$|\b(\w+)\s*\(")
#: What may call a function by a name made as the script runs.
_CALLS_UNNAMED = frozenset({
    "globals", "locals", "vars", "eval", "exec", "Fire", "getmembers", "methodcaller", "attrgetter", "unittest", "modules",
    "cmdloop", "onecmd", "__dict__", "__subclasses__", "__import__", "CLI", "auto_cli",
})
#: How long a file may be for a card to show it whole, in characters.
_SHORT = 1_500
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
#: The same without a decorator: what is handed the function, and the classes whose methods answer, by the methods' names.
_TAKES_A_VIEW = frozenset({"add_url_rule", "add_route", "add_api_route", "Route", "APIRoute"})
_ANSWERING_BASES = frozenset({"BaseHTTPRequestHandler", "SimpleHTTPRequestHandler", "MethodView", "HTTPEndpoint", "RequestHandler", "Resource"})
_ANSWERS = re.compile(r"do_[A-Z]+|get|post|put|patch|delete|head|options")
#: The methods of a request that only read, and what a function calls the parameter it takes one by.
_READS = frozenset({"GET", "HEAD", "OPTIONS"})
_METHOD_PARAMETER = re.compile(r"(?:http_?|request_?)?(?:method|verb)", re.I)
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
    if not any(map(_is_a_route, route.decorator_list)):  # One that is named to the server, or a class's `do_POST`.
        return not verb or _ANSWERS.fullmatch(route.name) is None or route.name.lower().removeprefix("do_") == verb
    for decorator in filter(_is_a_route, route.decorator_list):
        name = called_name(decorator)
        methods = next((k.value for k in decorator.keywords if k.arg == "methods"), None)  # type: ignore[attr-defined]
        named = {e.value.lower() for e in ast.walk(methods) if isinstance(e, ast.Constant) and isinstance(e.value, str)} if methods else {"get"}
        if not verb or name == verb or name in ("route", "api_route") and verb in named:
            return True
    return False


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
    text: str = ""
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
    #: The functions and classes whose own lines send, by id, each with those lines; 0 is the file's own code.
    sending: dict[int, set[int]] = field(default_factory=dict)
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
    code it loads by a name it makes. A function the code picks as it runs may
    be one the search doesn't reach; with `strict`, for a Python that nothing
    guards, such code counts as a file it couldn't read."""

    def __init__(
        self, *, find: Callable[[ast.Import | ast.ImportFrom, str], Sequence[Loaded]],
        sends: Callable[[str, str], Sending | None],
        starts: Callable[[ast.Call, str], bool | Sequence[Loaded]] = lambda _call, _path: False,
        until: float = float("inf"), strict: bool = False,
    ) -> None:
        self.find, self.sends, self.starts, self.until, self.strict = find, sends, starts, until, strict
        #: Whether a file it reached couldn't be read, or there was no time to.
        self.unread = False
        #: The file it stopped at: one whose code sends, with that code, or the one it couldn't read.
        self.stopped_at: Loaded | None = None
        self.files: dict[str, _File] = {}
        self.reached: set[int] = set()
        self.functions: defaultdict[str, list[tuple[_File, Definition]]] = defaultdict(list)
        self.methods: defaultdict[str, list[tuple[_File, Definition]]] = defaultdict(list)
        self.by_app: list[tuple[_File, Definition]] = []
        # What each file's own code mentions, which an app that starts may have been handed: `main.add_command(sync)`.
        self.handed: list[tuple[_File, str]] = []
        # The functions a web server runs for an address, and the method something here asks it for one with, "" for any.
        self.routes: list[tuple[_File, Definition]] = []
        self.asked_with: str | None = None
        self.renamed: defaultdict[str, set[str]] = defaultdict(set)
        # What was mentioned before the file or the class that has it was loaded or reached.
        self.wanted: set[str] = set()
        self.wanted_methods: set[str] = set()
        self.started = False
        # Whether an object of any class may be there already, as one an earlier step made is.
        self.any_class = False
        # The functions that send only for some calls, by name, and whether one it doesn't know calls one of them.
        self.shared: defaultdict[str, list[tuple[_File, Definition]]] = defaultdict(list)
        self.asks_to_send = False
        self.todo: list[tuple[_File, int, list[ast.AST]]] = []
        # The classes reached, by id, each read for what its bases call once every file they are in is loaded.
        self.classes: dict[int, ast.ClassDef] = {}
        # The files' own code goes first, so that what a file imports is there when a function of it is read.
        self.loading: list[tuple[_File, int, list[ast.AST]]] = []

    # ── what a caller asks ───────────────────────────────────────────────

    def runs(self, path: str, text: str, tree: ast.Module, *, first: Iterable[Loaded] = ()) -> bool:
        """Whether running a script reaches a send. `first` holds what Python loads before it, as `-m` does its packages."""
        self._add(path, text, tree, runs=True)
        for loaded in first:
            self._load(loaded)
        return self._search() or self.unread

    def imports(self, loaded: Iterable[Loaded]) -> bool:
        """Whether importing files reaches a send."""
        for file in loaded:
            self._load(file)
        return self._search() or self.unread

    def calls(self, name: str, *, on_an_object: bool = False, to_read: bool = False, call: ast.Call | None = None) -> bool:
        """Whether calling something the files loaded so far name reaches a
        send, apart from what importing them sends. `on_an_object` leaves only methods.
        `to_read` says the call names a method that reads, `"GET"`, and `call` is
        the call itself, where there is one. It can be asked about one name after another."""
        self._forget()
        self.any_class, self.started, self.asked_with = True, False, None
        self.asks_to_send = not to_read and any(not _only_reads(call, held, function) for held, function in self.shared.get(name, ()))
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
        self.any_class, self.started = True, False
        self._ask(verb)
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
            self.unread, self.stopped_at = True, Loaded(loaded.path, None)
        else:
            self._add(loaded.path, loaded.text or "", tree, runs=False)

    def _add(self, path: str, text: str, tree: ast.Module, *, runs: bool) -> None:
        file = self.files[path] = _File(path, tree, text, runs=runs)
        found = self.sends(text, path) if time.thread_time() < self.until else None
        if found is None:
            self.unread, self.stopped_at = True, Loaded(path, None)
        if found is not None and (found.lines or found.shared):
            # Of the file's own code, only what this run or import has: not a module's `if __name__ == "__main__":`.
            owners = _owners(tree)
            own = {line for n in tree.body for line in range(n.lineno, (n.end_lineno or n.lineno) + 1)}
            for line in found.lines & own:
                file.sending.setdefault(owners.get(line, 0), set()).add(line)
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
                self.shared[node.name].append((file, node))
                self.asks_to_send |= node.name in self.wanted | self.wanted_methods
            if id(node) in file.of_class:
                self.methods[node.name].append((file, node))
                if {last_name(b) for b in file.of_class[id(node)].bases} & _ANSWERING_BASES and _ANSWERS.fullmatch(node.name):
                    self._route(file, node)
                continue
            file.named[node.name].append(node)
            self.functions[node.name].append((file, node))
            if node.name in self.wanted:
                self._reach(file, node)
        self.loading.append((file, 0, tree.body))

    # ── the search ───────────────────────────────────────────────────────

    def _search(self) -> bool:
        while waiting := self.loading or self.todo:
            self.unread |= time.thread_time() > self.until
            if self.unread or self.asks_to_send:
                return True  # What it couldn't read may send, whatever the rest does.
            file, owner, code = waiting.pop()
            if owner in self.classes:
                self._read_class(file, self.classes[owner])
            if self._read(file, owner, code) or owner in file.sending:
                waiting.append((file, owner, code))  # So that it answers the same when asked again.
                if owner in file.sending:
                    self.stopped_at = self._sender(file, file.sending[owner])
                return True
        return self.asks_to_send

    def _sender(self, file: _File, lines: set[int]) -> Loaded:
        """The code that some lines of a file send by: a function of another file that they call, or the lines' own."""
        for node in ast.walk(file.tree):
            if isinstance(node, ast.Call) and node.lineno in lines:
                name = last_name(node.func)
                for held, function in self.functions.get(file.imported.get(name, name), ()):
                    if held is not file:
                        return Loaded(held.path, _code_with(held, {function.lineno}))
        return Loaded(file.path, _code_with(file, lines))

    def _mention(self, file: _File, owner: int, name: str, call: ast.Call | None = None) -> None:
        """Notes a call of a function that sends only for some calls, from code other than the calls it knows and its own."""
        for held, function in self.shared.get(name, ()):
            if owner != id(function) and (held is not file or owner not in held.shared[id(function)]) and not _only_reads(call, held, function):
                self.asks_to_send, self.stopped_at = True, Loaded(held.path, _code_with(held, {function.lineno}))

    def _reach(self, file: _File, node: Definition) -> None:
        if id(node) in self.reached:
            return
        self.reached.add(id(node))
        self.todo.append((file, id(node), list(node.body)))
        if isinstance(node, ast.ClassDef):
            self.classes[id(node)] = node

    def _above(self, file: _File, node: ast.ClassDef) -> tuple[list[tuple[_File, ast.ClassDef]], set[str]]:
        """The project's classes above a class, and the names of the first bases outside the project."""
        above, outside = list[tuple[_File, ast.ClassDef]](), set[str]()
        todo, seen = [(file, node)], {id(node)}
        for held, one in todo:
            outside |= {last_name(k.value) for k in one.keywords if k.arg == "metaclass"}
            for base in one.bases:
                base = base.value if isinstance(base, ast.Subscript) else base
                name = held.imported.get(last_name(base), last_name(base))
                found = [] if _root(base) in held.installed else [(f, c) for f, c in self.functions.get(name, ()) if isinstance(c, ast.ClassDef)]
                if not found:
                    outside.add(name)
                todo += [(f, c) for f, c in found if id(c) not in seen]
                seen |= {id(c) for _, c in found}
        return [(f, c) for f, c in todo if c is not node], outside

    def _read_class(self, file: _File, node: ast.ClassDef) -> None:
        """Reaches the methods of a class that something other than the project's own code calls."""
        above, bases = self._above(file, node)
        called_by_base = bool(bases - _PLAIN_BASES)
        if called_by_base:  # `class Push(Sends, Thread)`: the thread runs what `Sends` gives it.
            for held, one in above:
                for method in one.body:
                    if isinstance(method, FUNCTIONS):
                        self._reach(held, method)
        for method in node.body:
            answers = isinstance(method, FUNCTIONS) and bool(bases & _ANSWERING_BASES) and _ANSWERS.fullmatch(method.name) is not None
            if isinstance(method, FUNCTIONS) and (
                called_by_base and not answers or method.name.startswith("__") or method.name in self.wanted_methods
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
                self._route(file, node)
                continue
            last = last_name(decorator.func if isinstance(decorator, ast.Call) else decorator)
            root = _root(decorator)
            if last in _PLAIN_DECORATORS and not file.runs:
                continue
            if file.runs or root == "atexit" or file.named.get(root) or self.functions.get(file.imported.get(root, "")):
                self._reach(file, node)
            elif root not in file.installed:
                self.unread |= self.strict
                self.by_app.append((file, node))
                if self.started:
                    self._reach(file, node)

    def _route(self, file: _File, node: Definition) -> None:
        """Notes a function that a web server runs for an address."""
        self.routes.append((file, node))
        if self.asked_with is not None and _answers(node, self.asked_with):
            self._reach(file, node)

    def _ask(self, verb: str) -> None:
        """Something asks a server for its addresses with no server running."""
        self.asked_with = verb
        for file, route in list(self.routes):
            if _answers(route, verb):
                self._reach(file, route)

    def _read(self, file: _File, owner: int, code: list[ast.AST]) -> bool:
        """Reaches what code mentions, and says whether it starts another file that sends."""
        nodes = list(_own_nodes(code))
        calls = {id(n.func): n for n in nodes if isinstance(n, ast.Call)}
        if any(last_name(n) in _ASKS_IN_PLACE for n in nodes):
            self._ask("")
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._import(file, node)
        # `app.add_url_rule("/pay", view_func=pay)`, `Route("/pay", Pay.as_view())`.
        views = {id(n): n for call in calls.values() if last_name(call.func) in _TAKES_A_VIEW
                 for a in (*call.args, *(k.value for k in call.keywords)) for n in ast.walk(a) if isinstance(n, (ast.Name, ast.Attribute))}
        for name in {last_name(n) for n in views.values()}:
            for held, view in ((file, v) for v in file.named.get(name, ())) if name in file.named else self.functions.get(file.imported.get(name, name), ()):
                self._route(held, view)
        nodes = [n for n in nodes if id(n) not in views]
        if not owner:
            self.handed += [(file, name) for name in {n.id for n in nodes if isinstance(n, ast.Name)}]
        for node in nodes:
            if isinstance(node, _DEFINITIONS):
                self._decorated(file, node)
                if isinstance(node, ast.ClassDef) and file.runs and (node.bases or node.keywords or node.decorator_list):
                    self._reach(file, node)
            elif isinstance(node, ast.Name):
                self._name(file, node.id)
                self._mention(file, owner, file.imported.get(node.id, node.id), calls.get(id(node)))
            elif isinstance(node, ast.Attribute):
                self._attribute(file, node)
                self._mention(file, owner, node.attr, calls.get(id(node)))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
                for name in {n for found in _NAMES_A_FUNCTION.findall(node.value) for n in found if n}:
                    self._want(name)
                    self._want_method(name)
                    self._mention(file, owner, name)
            elif isinstance(node, ast.Call) and self._call(file, node):
                return True
        unnamed = any(last_name(n) in _CALLS_UNNAMED for n in nodes)
        self.unread |= self.strict and (unnamed or any(self._sets_elsewhere(file, n) for n in nodes))
        if file.runs and (unnamed or file.installed & _CALLS_UNNAMED):
            self._all_of(file)
        return False

    def _sets_elsewhere(self, file: _File, node: ast.AST) -> bool:
        """Whether code changes a value that a function was read with: `settings.API = sys.argv[1]`, `global API`."""
        return isinstance(node, ast.Global) or last_name(node) == "setattr" or (
            isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and _root(node) in file.imported)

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
            else:
                self.unread |= self.strict
                if file.runs or _root(node.args[0]) in ("self", "cls"):
                    self._all_of(file)
        named = last == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
        if last in ("getattr", "getmembers", "Fire", "vars") and not named:
            for given in node.args[:1]:
                stem = file.imported.get(_root(given))
                for other in [f for f in self.files.values() if stem and re.search(rf"(^|/){re.escape(stem)}(/__init__)?\.py$", f.path)]:
                    self._all_of(other)
        if self.strict and isinstance(node.func, (ast.Subscript, ast.Call)):  # `COMMANDS[name]()`
            self.unread = True
        started = self.starts(node, file.path)
        if isinstance(started, bool):
            return started
        for loaded in started:
            self._load(loaded)
            self._all_of(self.files[loaded.path])
        return False


def _code_with(file: _File, lines: set[int]) -> str:
    """A file's text, or, of a long one, only its functions and statements that have some lines."""
    if len(file.text) <= _SHORT:
        return file.text
    parts = [m for n in file.tree.body for m in ([n, *n.body] if isinstance(n, ast.ClassDef) else [n])]
    held = [(min([n.lineno, *(d.lineno for d in getattr(n, "decorator_list", ()))]), n.end_lineno or n.lineno) for n in parts if not isinstance(n, ast.ClassDef)]
    said = file.text.splitlines(keepends=True)
    return "".join("".join(said[first - 1:last]) for first, last in held if any(first <= line <= last for line in lines))


def asks_to_read(call: ast.Call) -> bool:
    """Whether a call names a request's method that only reads: `self._request("GET", path)`."""
    given = {a.value.upper() for a in (*call.args, *(k.value for k in call.keywords))
             if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return bool(given & _READS) and not given & {"POST", "PUT", "PATCH", "DELETE"}


def method_parameter(function: Definition) -> str:
    """The parameter by which a function takes the method of the request it makes; "" for none."""
    given = [] if isinstance(function, ast.ClassDef) else [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]
    return next((a.arg for a in given if _METHOD_PARAMETER.fullmatch(a.arg)), "")


def _only_reads(call: ast.Call | None, file: _File, function: Definition) -> bool:
    """Whether a call of a function that sends for some calls only reads: it names a method that does, or leaves the
    one the function has by default, `api("/tickets")` for `def api(path, method="GET")`."""
    if call is None or asks_to_read(call):
        return call is not None
    name = method_parameter(function)
    if not name or isinstance(function, ast.ClassDef) or any(isinstance(a, ast.Starred) for a in call.args) or {name, None} & {k.arg for k in call.keywords}:
        return False
    by_place = [*function.args.posonlyargs, *function.args.args]
    defaults = dict(zip([a.arg for a in reversed(by_place)], reversed(function.args.defaults)))
    defaults |= {a.arg: d for a, d in zip(function.args.kwonlyargs, function.args.kw_defaults) if d is not None}
    in_a_class = id(function) in file.of_class and "staticmethod" not in map(last_name, function.decorator_list)
    given = {a.arg for a in by_place[:len(call.args) + in_a_class]}
    default = defaults.get(name)
    return name not in given and isinstance(default, ast.Constant) and str(default.value).upper() in _READS


@functools.lru_cache(maxsize=512)
def module(text: str) -> ast.Module | None:
    """A module's code as an import runs it; None when it doesn't parse. Nothing changes the tree it gives."""
    tree = parsed(text)
    if tree is not None:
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
