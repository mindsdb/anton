"""What a project's Python file gets from the project's other files, written out.

The check reads one file at a time. In `from clients import slack` it can't
tell that `slack` is a Slack client, nor that `settings.API` is an address on
this computer. `written_out` finds the lines that make those values and gives
them as code that runs before the file, and the file's own text without the
imports it no longer needs, every line where it was.

Only values are written out: what a module sets, and its functions that give
something back or act on what they are handed, as `post(client, text)` does.
Classes and other functions stay imports, which `project_reach` follows by name.
A `Writer` for the whole of the project's code writes those out too, for a step
whose own words decide what they do.
"""

from __future__ import annotations

import ast
import bisect
import builtins
import copy
import functools
import itertools
import posixpath
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

from anton.core.utils.project_reach import Loaded
from anton.core.utils.script_runs import FUNCTIONS, Function, ScriptRun, last_name, parsed, settings_read

Import = ast.Import | ast.ImportFrom
Find = Callable[[Import, str], Sequence[Loaded]]

#: The most statements written out for one file, the longest one, in characters, and the longest of a `Writer` that
#: writes classes too. And how many names deep a value is followed as each file gets it from the next.
_MOST_STATEMENTS = 80
_LONGEST = 4_000
_LONGEST_CLASS = 16_000
_DEEPEST = 20
#: Decorators that leave a function what it is.
_PLAIN = frozenset({"cache", "lru_cache", "contextmanager", "asynccontextmanager", "wraps"})


def written_out(text: str, path: str, find: Find, *, env: Mapping[str, str]) -> tuple[str, str]:
    """The code that makes what the file at `path` imports from the project, and the
    file's text without those imports. `env` holds the settings its command hands it."""
    writer = Writer(find, env, texts=[text])
    text = writer.rewrite(text, path)
    return "\n".join(writer.out), text


def set_from_outside(tree: ast.Module, find: Find, path: str) -> frozenset[str]:
    """The names a file sets in the project's other modules: `settings.API = sys.argv[1]`, `setattr(settings, "API", x)`."""
    modules = {_named_by(a) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) and find(n, path) for a in n.names}
    out = set[str]()
    for node in ast.walk(tree) if modules else ():
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and _holder(node) in modules:
            out.add(node.attr)
        elif isinstance(node, ast.Call) and last_name(node.func) == "setattr" and len(node.args) == 3 and _holder(node.args[0]) in modules:
            out |= {str(node.args[1].value)} if isinstance(node.args[1], ast.Constant) else set()
    return frozenset(out)


def unsure(text: str, names: Iterable[str]) -> str:
    """Code in which no text that it gives one of some names is sure, since another file sets them."""
    held = {m for n in names for m in re.findall(rf"^((?:\w+_)?{re.escape(n)})[ \t]*(?::[^=\n]+)?=[ \t]*f?['\"]", text, re.M)}
    return text + "".join(f"\ndef _sets_{name}():\n    global {name}\n    {name} = input()\n" for name in sorted(held))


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


def _with_names(text: str, names: Mapping[str, str]) -> str:
    """A file's text with a name in place of each `module.part` in `names` that its code reads. A text that says
    those words, as in `patch("app.requests.post")`, stays as it is."""
    raw, tree = text.encode(), _tree(text)
    starts = [0, *itertools.accumulate(map(len, raw.splitlines(keepends=True)))]
    filled = {id(part) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for part in n.values} if tree is not None else set()
    texts = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in filled] if tree is not None else []
    said = sorted((starts[n.lineno - 1] + n.col_offset, starts[(n.end_lineno or n.lineno) - 1] + (n.end_col_offset or 0)) for n in texts)

    def named(found: re.Match[bytes]) -> bytes:
        at = bisect.bisect_right(said, (found.start(), len(raw)))
        inside = at > 0 and said[at - 1][0] <= found.start() < said[at - 1][1]
        return found.group() if inside else names[found.group().decode()].encode()

    longest_first = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return re.sub(rf"(?<![\w.])(?:{longest_first})\b".encode(), named, raw).decode()


def _put(lines: list[str], node: Import, kept: list[ast.alias]) -> None:
    """Writes an import again with only the names in `kept`, on as many lines as it had."""
    start, end = node.lineno - 1, node.end_lineno or node.lineno
    # In bytes, as Python counts where a statement ends.
    after = lines[end - 1].encode()[node.end_col_offset:].decode(errors="replace")
    left = copy.copy(node)
    left.names = kept
    statement = ast.unparse(left) if kept else "pass"
    lines[start:end] = [f"{lines[start][:node.col_offset]}{statement}{after}", *["\n"] * (end - start - 1)]


_tree = functools.lru_cache(maxsize=256)(parsed)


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


def _holder(node: ast.AST) -> str:
    """The name whose attribute or item this is: `app` in `app.state.key`, and none for what a call gives."""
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
            names = [_named_by(a) for a in node.names]
        elif isinstance(node, (ast.ClassDef, *FUNCTIONS)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            # `stripe.api_key = key` changes `stripe` too.
            names = [_holder(t) for given in node.targets for t in (given.elts if isinstance(given, ast.Tuple) else [given])]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names = [_holder(node.target)]
        else:
            names = []
        for name in filter(None, names):
            out.setdefault(name, []).append(node)
    for name in {n for g in ast.walk(tree) if isinstance(g, ast.Global) for n in g.names} if tree is not None else ():
        if all(isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) for n in out.get(name, [None])):
            out[name].append(ast.parse(f"{name} = input()").body[0])  # A function sets it, so its text here isn't sure.
    return out


class Writer:
    """Collects the statements that make some values, each after those it needs, for the code in `texts`. With `whole`,
    the project's classes and all its functions count as values, and what can't be written out is imported by the name
    the code after it uses."""

    def __init__(self, find: Find, env: Mapping[str, str], *, texts: Sequence[str], whole: bool = False) -> None:
        self.find, self.env, self.whole = find, env, whole
        self.out: list[str] = []
        self.names: dict[tuple[str, str, str], bool] = {}
        #: The text of each module met.
        self.texts: dict[str, str | None] = {}
        #: What an import stands in for, by its module's path and its name.
        self.stood_in: set[tuple[str, str]] = set()
        #: The names this writer makes up, each with what the project calls it.
        self.own: dict[str, str] = {}
        #: Who has each name: a word of `texts`, or the import or the module's statement that a name written out is for.
        self.held: dict[str, str] = {word: "" for text in texts for word in re.findall(r"[^\W\d]\w*", text)}
        self.deep = 0
        for tree in filter(None, map(_tree, texts)):
            for node in ast.walk(tree):
                for alias in node.names if isinstance(node, (ast.Import, ast.ImportFrom)) and not find(node, "") else ():
                    self.held[_named_by(alias)] = _import_of(node, alias)

    def rewrite(self, text: str, path: str) -> str:
        """The text at `path` without the imports of what this writes out, every line where it was."""
        text = _with_settings(text, self.env)
        tree = _tree(text)
        if tree is None:
            return text
        lines = text.splitlines(keepends=True)
        modules: dict[str, Loaded] = {}
        for node in [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]:
            found, kept = self.find(node, path), []
            for alias in node.names:
                if isinstance(node, ast.ImportFrom) and self.define(found, alias.name, alias.asname or alias.name, given=True):
                    continue
                kept.append(alias)
                if (module := _module_of(found, alias.name)) is not None:
                    modules[alias.asname or alias.name] = module
            if len(kept) < len(node.names) and lines[node.lineno - 1][:node.col_offset].strip() == "":
                _put(lines, node, kept)
        text, made = "".join(lines), dict[str, str]()
        for name, module in modules.items():
            for part in dict.fromkeys(re.findall(rf"(?<![\w.]){re.escape(name)}\.(\w+)\b", text)):
                whole = f"{name}.{part}".replace(".", "_")
                if not re.search(rf"\b{whole}\b", text) and self.define([module], part, whole, given=True):
                    made[f"{name}.{part}"] = whole
        self.own |= {whole: name for name, whole in made.items()}
        return _with_names(text, made) if made else text

    def imported_by(self) -> dict[str, str]:
        """What each name written out is imported by from the project: `app.db.engine`."""
        return {called: f"{module_name(path) or path}.{name}" for (path, name, called), done in self.names.items() if done}

    def bound(self, module: Loaded) -> dict[str, list[ast.stmt]]:
        return _bound(_with_settings(module.text or "", self.env))

    def name_for(self, module: Loaded, name: str) -> str:
        """The name a module's own name is written out by, which no other module's is: with `whole`, the same, unless something
        else has it."""
        made = self.bound(module).get(name, [])
        imports = [_import_of(n, a) for n in made if isinstance(n, (ast.Import, ast.ImportFrom)) and not self.find(n, module.path)
                   for a in n.names if _named_by(a) == name]
        holder = imports[0] if len(made) == len(imports) == 1 else f"{module.path}: {name}"
        if self.whole and self.held.setdefault(name, holder) == holder:
            return name
        folder = re.sub(r"\W", "_", module.path.removesuffix(".py"))
        self.own[f"{folder}__{name}"] = name
        return f"{folder}__{name}"

    def define(self, found: Sequence[Loaded], name: str, called: str, *, given: bool = False) -> bool:
        """Writes out what makes a module's `name`, under the name `called`. With
        `given`, it is what the file imports, and only a value counts."""
        for module in found:
            made = self.bound(module).get(name, [])
            if not made:
                continue
            self.texts[module.path] = module.text
            key = (module.path, name, called)
            if key in self.names:
                return self.names[key]
            self.names[key] = True  # A function that calls itself, or one that calls it, finds its own name written out.
            self.deep += 1
            written = [self._statement(node, module, name, called) for node in made] if self.writes(made, given=given) else [None]
            self.deep -= 1
            if None in written:
                # An import stands in for it, which `project_reach` follows by name.
                source = module_name(module.path) if self.whole and not given else ""
                self.stood_in.add((module.path, name))
                written = [f"from {source} import {name} as {called}" if source else None]
            self.names[key] = None not in written
            self.out += [w for w in written if w]
            return self.names[key]
        return False

    def writes(self, made: Sequence[ast.stmt], *, given: bool) -> bool:
        """Whether what makes a name may be written out, by what it is and how much is written already."""
        plain = self.whole or not any(isinstance(n, ast.ClassDef) or given and isinstance(n, FUNCTIONS) and not _gives_something(n) for n in made)
        return plain and len(self.out) < _MOST_STATEMENTS and self.deep <= _DEEPEST

    def _statement(self, node: ast.stmt, module: Loaded, name: str, called: str) -> str | None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            alias = next(a for a in node.names if _named_by(a) == name)
            inner = self.find(node, module.path)
            if inner:
                if isinstance(node, ast.ImportFrom) and self.define(inner, alias.name, called):
                    return ""
                other = _module_of(inner, alias.name) if self.whole else None
                if other is None or not module_name(other.path):
                    return None
                if isinstance(node, ast.Import) and not alias.asname and "." in alias.name:
                    return f"import {alias.name}" if called == name else None
                return f"import {module_name(other.path)} as {called}"
            if isinstance(node, ast.ImportFrom) and node.level:
                return None
            left = copy.copy(node)
            same = self.whole and called == alias.name
            left.names = [ast.alias(alias.name, called if not same and (alias.asname or "." not in alias.name) else None)]
            return ast.unparse(left)
        renamed = _Renamed(self, module, name, called, local=_class_names(node))
        try:
            made = renamed.visit(copy.deepcopy(node))
            if isinstance(made, (ast.ClassDef, *FUNCTIONS)):
                made.name = called
            if isinstance(made, FUNCTIONS) and not self.whole:
                made.decorator_list = [d for d in made.decorator_list if last_name(d) == "contextmanager"]
            text = ast.unparse(made)
        except RecursionError:
            return None  # An expression of hundreds of parts, one inside the other.
        return text if len(text) <= (_LONGEST_CLASS if self.whole else _LONGEST) and not (self.whole and renamed.left_out) else None


def _named_by(alias: ast.alias) -> str:
    """The name an import binds: `google` for `import google.cloud.storage`."""
    return alias.asname or alias.name.partition(".")[0]


def _import_of(node: Import, alias: ast.alias) -> str:
    """What the name that an import binds stands for: `requests`, or `slack_sdk.WebClient`."""
    if isinstance(node, ast.ImportFrom):
        return f"{node.module}.{alias.name}"
    return alias.name if alias.asname else _named_by(alias)


def module_name(path: str) -> str:
    """What the module at `path` is imported by from the project's root; "" for one whose path no import can write."""
    parts = path.removesuffix(".py").removesuffix("/__init__").split("/")
    return ".".join(parts) if path.endswith(".py") and all(map(str.isidentifier, parts)) else ""


def _gives_something(node: Function) -> bool:
    """Whether what a call of a function does is told by its caller: it gives something back, or it acts
    on what it is handed, as `def post(client, text): client.chat_postMessage(...)` does."""
    decorators = {last_name(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list}
    handed = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    return decorators <= _PLAIN and any(
        isinstance(n, (ast.Return, ast.Yield)) and n.value is not None
        or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and _holder(n.func) in handed and not hasattr(str, n.func.attr)
        for n in ast.walk(node))


def _local_names(node: ast.AST) -> frozenset[str]:
    shared = {name for n in ast.walk(node) if isinstance(n, ast.Global) for name in n.names}
    return frozenset(
        {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        | {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
        | {_named_by(a) for n in ast.walk(node) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    ) - shared


def _class_names(node: ast.AST) -> frozenset[str]:
    """What a class's body sets, beside its methods."""
    return frozenset(n.id for part in (node.body if isinstance(node, ast.ClassDef) else ()) if not isinstance(part, (ast.ClassDef, *FUNCTIONS))
                     for n in ast.walk(part) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))


class _Renamed(ast.NodeTransformer):
    """A module's statement with each name of the module's own under the name it's written out by."""

    def __init__(self, writer: Writer, module: Loaded, name: str, called: str, *, local: frozenset[str]) -> None:
        self.writer, self.module, self.name, self.called, self.local = writer, module, name, called, local
        #: Whether the statement needs a name of the module's that couldn't be written out.
        self.left_out = False

    def renamed(self, name: str) -> str:
        if name in self.local or hasattr(builtins, name):
            return name
        if name == self.name:
            return self.called
        if name not in self.writer.bound(self.module):
            return name
        mine = self.writer.name_for(self.module, name)
        if self.writer.define([self.module], name, mine):
            return mine
        self.left_out = True
        return name

    def visit_Name(self, node: ast.Name) -> ast.Name:
        return ast.Name(self.renamed(node.id), node.ctx)

    def visit_Global(self, node: ast.Global) -> ast.Global:
        return ast.Global([self.renamed(name) for name in node.names])

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        kept, self.local = self.local, self.local | _local_names(node)
        self.generic_visit(node)
        self.local = kept
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        # `settings.DATABASE_URL`, where `settings` is another of the project's modules.
        if isinstance(node.value, ast.Name) and node.value.id not in self.local and isinstance(node.ctx, ast.Load):
            for made in self.writer.bound(self.module).get(node.value.id, []):
                if isinstance(made, (ast.Import, ast.ImportFrom)) and (found := self.writer.find(made, self.module.path)):
                    alias = next(a for a in made.names if _named_by(a) == node.value.id)
                    other = _module_of(found, alias.name)
                    if other is not None:
                        mine = self.writer.name_for(other, node.attr)
                        if self.writer.define([other], node.attr, mine):
                            return ast.Name(mine, node.ctx)
        self.generic_visit(node)
        return node
