"""The commands behind a task's name: a make target, a package script, a
`just` recipe, a Taskfile's task or a script `pyproject.toml` names.

Each function gives a task's commands as shell text, or the project's own
function that a name stands for. A variable the file doesn't settle stays as
`$NAME`, so the check asks where it matters.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import fnmatch
import itertools
import json
import os
import re
import shlex
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

MAKE_PROGRAMS = frozenset({"make", "gmake"})
PACKAGE_PROGRAMS = frozenset({"npm", "pnpm", "yarn", "bun"})
#: Programs that run one package script in many of a repository's packages: `turbo run build`.
WORKSPACE_PROGRAMS = frozenset({"turbo", "nx", "lerna"})
#: The flags that name the folder `make` or a package script runs in.
FOLDER_FLAGS = frozenset({"-C", "--directory", "--prefix", "--cwd", "--dir"})
#: The files a task runner reads, by the runner's name.
_TASK_FILES: dict[str, tuple[str, ...]] = {
    "task": ("Taskfile.yml", "Taskfile.yaml", "taskfile.yml", "taskfile.yaml"), "deno": ("deno.json", "deno.jsonc"),
    "mise": ("mise.toml", ".mise.toml"), "invoke": ("tasks.py",), "inv": ("tasks.py",), "nox": ("noxfile.py",),
    "doit": ("dodo.py",), "fab": ("fabfile.py",), "rake": ("Rakefile", "rakefile"), "pixi": ("pixi.toml", "pyproject.toml"),
    "poe": ("pyproject.toml",), "pdm": ("pyproject.toml",), "hatch": ("pyproject.toml", "hatch.toml"), "rye": ("pyproject.toml",),
    "pipenv": ("Pipfile",), "composer": ("composer.json",),
}
TASK_RUNNERS = frozenset(_TASK_FILES)
#: Where a name that is no program's may be a script of the project's own.
_NAMES_SCRIPTS = ("pyproject.toml", "Pipfile", "hatch.toml")
_FUNCTION = re.compile(r"([\w.]+):(\w+)(?:\(.*\))?")
#: Folders of installed packages, and the most files looked through for a pattern.
_INSTALLED_FOLDERS = frozenset({"node_modules", "venv", "site-packages", "__pycache__"})
_FILES_LOOKED_THROUGH = 20_000
_PATTERN_PARTS = re.compile(r"\*\*/|\*+|\?|[{},]|[^*?{},]+")


def files_under(root: Path) -> list[str]:
    """The files under a folder, by their paths from it, less installed packages' and hidden folders'."""
    out: list[str] = []
    for folder, folders, files in os.walk(root):
        folders[:] = sorted(f for f in folders if f not in _INSTALLED_FOLDERS and not f.startswith("."))
        under = os.path.relpath(folder, root).replace(os.sep, "/")
        out += files if under == "." else [f"{under}/{f}" for f in files]
        if len(out) > _FILES_LOOKED_THROUGH:
            break
    return out


def files_matching(files: Iterable[str], pattern: str) -> list[str]:
    """Those of `files` that a pattern names, such as `src/**/*.{js,ts}`."""
    if pattern.startswith("/") or ".." in pattern.split("/"):
        return []
    braces = pattern.count("{") == pattern.count("}")
    depth, made = 0, ""
    for part in _PATTERN_PARTS.findall(pattern.removeprefix("./")):
        if part in "{}" and braces:
            depth += 1 if part == "{" else -1
            made += "(?:" if part == "{" else ")"
        elif part == "," and depth > 0:
            made += "|"
        else:
            made += {"**/": "(?:.*/)?", "*": "[^/]*", "?": "[^/]"}.get(part) or (".*" if part.startswith("**") else re.escape(part))
    try:
        names = re.compile(made)
    except re.error:  # `}{`
        return []
    return sorted(f for f in files if names.fullmatch(f))
_FILLED_IN = re.compile(r"\$[\w{(]|`")
_MOST_TARGETS = 2000


@dataclass(frozen=True)
class Task:
    """What a task runs: commands in a folder, and functions of the project's
    own, each by its module's path without the end and its name."""

    commands: str = ""
    folder: str = ""
    functions: tuple[tuple[str, str], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.commands or self.functions)


def tasks(verb: str, args: Sequence[str], *, place: Path, env: Mapping[str, str]) -> list[Task]:
    """What a command that runs a task by its name runs, from the files in one folder."""
    names = [a for a in args if not a.startswith("-") and "=" not in a]
    try:
        if verb == "just":
            path = next((p for n in ("justfile", "Justfile", ".justfile") if (p := place / n).is_file()), None)
            return [] if path is None else [Task(_just_commands(path.read_text(encoding="utf-8"), names))]
        if verb in MAKE_PROGRAMS:
            return [Task(_from_makefile(args, names, place=place, env=env))]
        if verb in PACKAGE_PROGRAMS or verb in WORKSPACE_PROGRAMS:
            return _from_packages(verb, args, names, place=place)
        if verb in _TASK_FILES or verb not in ("", "."):
            return list(_named(verb, names, place=place))
    except (OSError, ValueError):
        pass
    return []


# ── Task runners, and scripts a project names ─────────────────────────────

def _named(verb: str, names: Sequence[str], *, place: Path) -> Iterator[Task]:
    runner = verb in _TASK_FILES
    wanted = [n.rpartition(":")[2] if verb == "hatch" else n for n in names if n not in ("run", "task", "tasks")] if runner else [
        verb, *([verb.partition(":")[2]] if ":" in verb else [])]  # `hatch run dev:sync` runs `sync`.
    for name in _TASK_FILES[verb] if runner else _NAMES_SCRIPTS:
        path = place / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if name.endswith(".py"):
            functions = [n.replace("-", "_") for n in wanted]
            yield Task("\n".join(_python_commands(text, functions)), functions=tuple((name.removesuffix(".py"), n) for n in functions))
        elif name in ("Rakefile", "rakefile"):
            yield Task("\n".join(_ruby_commands(text, wanted)))
        elif name.endswith((".yml", ".yaml")):
            yield Task("\n".join(_yaml_commands(text, wanted)))
        else:
            tree = tomllib.loads(text) if not name.endswith((".json", ".jsonc")) else json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
            given = list(_table_commands(tree, wanted))
            named = [m for g in given if (m := _FUNCTION.fullmatch(g.strip()))]
            yield Task("\n".join(g for g in given if not _FUNCTION.fullmatch(g.strip())),
                       functions=tuple((m.group(1).replace(".", "/"), m.group(2)) for m in named))


def _written(node: ast.expr) -> str:
    """What a part of a command says, or a variable's name for one the task makes as it runs."""
    return str(node.value) if isinstance(node, ast.Constant) else "$MADE_THERE"


def _python_commands(text: str, wanted: Sequence[str]) -> Iterator[str]:
    """The commands a Python task starts through what it is handed: `c.run("python x.py")`, `session.run("python", "x.py")`."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return
    for task in (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in wanted):
        for call in (n for n in ast.walk(task) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            if call.func.attr in ("run", "local", "sudo", "run_always"):  # type: ignore[attr-defined]
                words = ["".join(_written(part) for part in (a.values if isinstance(a, ast.JoinedStr) else [a])) for a in call.args]
                yield words[0] if len(words) == 1 else " ".join(w if _FILLED_IN.search(w) else shlex.quote(w) for w in words)


def _table_commands(tree: object, wanted: Iterable[str]) -> Iterator[str]:
    """The commands under a name in any table of tasks or scripts, with those of the tasks it names in turn."""
    tables = [t for t in _tables(tree)]
    todo, seen = list(wanted), set[str]()
    for name in todo:
        if name in seen:
            continue
        seen.add(name)
        for table in tables:
            for given in _strings(table.get(name)):
                if any(given in t for t in tables) and given not in seen:
                    todo.append(given)
                else:
                    yield given


def _tables(node: object, *, depth: int = 0) -> Iterator[dict[str, object]]:
    for key, held in node.items() if isinstance(node, dict) and depth < 8 else ():
        if key in ("tasks", "scripts") and isinstance(held, dict):
            yield held
        yield from _tables(held, depth=depth + 1)


def _strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, list):
        for held in node:
            yield from _strings(held)
    elif isinstance(node, dict):
        for key, held in node.items():
            if key not in ("help", "description", "desc", "env", "cwd", "dir"):
                yield from _strings(held)


def _yaml_commands(text: str, wanted: Iterable[str]) -> Iterator[str]:
    """The commands of a Taskfile's tasks, by how its lines are indented."""
    blocks = {m.group(2): f"{m.group(3)}\n{m.group(4)}" for m in re.finditer(
        r"^([ \t]+)['\"]?([\w:.-]+)['\"]?:[ \t]*([^\n]*)\n((?:\1[ \t]+[^\n]*(?:\n|$)|[ \t]*(?:\n|$))*)", text, re.M)}
    # A block inside another is found when the outer one's own text is read.
    for held in list(blocks.values()):
        blocks |= {m.group(2): m.group(4) for m in re.finditer(
            r"^([ \t]+)['\"]?([\w:.-]+)['\"]?:[ \t]*([^\n]*)\n((?:\1[ \t]+[^\n]*(?:\n|$)|[ \t]*(?:\n|$))*)", held, re.M)
            if m.group(2) not in ("cmds", "deps", "vars", "env", "sources", "generates", "status", "preconditions")}
    values = dict(re.findall(r"^[ \t]+([A-Za-z_]\w*):[ \t]*['\"]?([^'\"\n]+)", text, re.M))
    blocks = {name: re.sub(r"\{\{\s*\.(\w+)\s*\}\}", lambda m: values.get(m.group(1), f"${m.group(1)}"), held)
              for name, held in blocks.items()}
    todo, seen = list(wanted), set[str]()
    for name in todo:
        if name in seen or name not in blocks:
            continue
        seen.add(name)
        for line in blocks[name].splitlines():
            line = re.sub(r"^\s*(?:-\s+)?(?:(?:cmd|sh|defer|cmds):\s*)?", "", line).strip()
            todo += [w for w in re.findall(r"[\w:.-]+", line) if w in blocks and re.match(r"(?:task|deps):|[\w:.-]+$", line)]
            if line and not re.match(r"[\w-]+:(?:\s|$)", line):
                yield line[1:-1] if line[0] in "'\"" and line[-1] == line[0] else line


def _ruby_commands(text: str, wanted: Iterable[str]) -> Iterator[str]:
    """The commands of a Rakefile's tasks, with those of the tasks they need."""
    blocks = {m.group(1): m.group(0) for m in re.finditer(
        r"^[ \t]*task[ \t]+\(?[:'\"]?([\w-]+).*?(?=^[ \t]*(?:task|namespace|desc)\b|\Z)", text, re.M | re.S)}
    todo, seen = [n.rpartition(":")[2].partition("[")[0] for n in wanted], set[str]()
    for name in todo:
        if name in seen or name not in blocks:
            continue
        seen.add(name)
        todo += re.findall(r"[:'\"]([\w-]+)", blocks[name].partition("\n")[0])
        yield from (m.group(2) for m in re.finditer(r"\b(?:sh|system)\s*\(?\s*(['\"])((?:\\.|(?!\1).){0,4000})\1", blocks[name]))


# ── Package scripts ───────────────────────────────────────────────────────

_WORKSPACE_FLAGS = frozenset({"-w", "--workspace", "--filter", "-F"})
_ALL_WORKSPACES = frozenset({"-r", "--recursive", "--workspaces", "-ws"})


def _from_packages(verb: str, args: Sequence[str], names: Sequence[str], *, place: Path) -> list[Task]:
    """A package script's commands, from the folder it runs in or the packages of a repository it names."""
    if verb == "pnpm":  # Its `-w` is the repository's own package.
        args = [a for a in args if a not in ("-w", "--workspace-root")]
    flag = next((i for i, a in enumerate(args) if a.partition("=")[0] in _WORKSPACE_FLAGS), None)
    which = "" if flag is None else args[flag].partition("=")[2] or next(iter(args[flag + 1:flag + 2]), "")
    if verb == "yarn" and args[:1] == ["workspace"]:
        which, args = "".join(args[1:2]), args[2:]
    elif flag is not None:
        args = [*args[:flag], *args[flag + (1 if "=" in args[flag] else 2):]]
    many = verb in WORKSPACE_PROGRAMS or bool(_ALL_WORKSPACES & set(args)) or args[:2] == ["workspaces", "foreach"]
    names = [a for a in args if not a.startswith("-") and a not in ("workspaces", "foreach", "run-many")]
    if not which and not many:
        path = place / "package.json"
        return [Task(_package_commands(json.loads(path.read_text(encoding="utf-8")), names, args))] if path.is_file() else []
    if verb == "nx":
        names = [part for n in names for part in reversed(n.split(":"))]
    out: list[Task] = []
    for found in files_matching(files_under(place), "{*,*/*,*/*/*}/package.json"):
        package = json.loads((place / found).read_text(encoding="utf-8"))
        folder = found.removesuffix("/package.json")
        called = str(package.get("name", "")) if isinstance(package, dict) else ""
        plain = which.strip("./").replace("...", "")
        if many or fnmatch.fnmatch(called, plain) or called.rpartition("/")[2] == plain or fnmatch.fnmatch(folder, plain):
            out.append(Task(_package_commands(package, names, args), folder=folder))
    return out


def _package_commands(package: object, names: Sequence[str], args: Sequence[str]) -> str:
    """The commands a package script runs, with the words the command gives it at its end."""
    scripts = package.get("scripts") if isinstance(package, dict) else None
    if not isinstance(scripts, dict):
        return ""
    name = next((n for n in names if n not in ("run", "run-script")), "")
    given = [a for a in args[list(args).index(name) + 1:] if a != "--"] if name in args else []
    name = "test" if name == "t" and "run" not in names else name
    picked = [name] if name in scripts else fnmatch.filter(scripts, name.replace("**", "*")) if "*" in name else []
    words = "".join(f" {a if _FILLED_IN.search(a) else shlex.quote(a)}" for a in given)
    return "\n".join(f"{scripts[key]}{words if key == one else ''}" for one in picked
                     for key in (f"pre{one}", one, f"post{one}") if key in scripts)


# ── just ──────────────────────────────────────────────────────────────────

def _just_commands(text: str, names: Sequence[str]) -> str:
    """The commands of the recipes `just` runs, with those they depend on first."""
    values = dict(re.findall(r"^([\w-]+)[ \t]*:=[ \t]*['\"]?([^'\"\n]*)", text, re.M))
    recipes = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(
        r"^@?([\w-]+)(?:[ \t][^\n:]*)?:(?!=)([^\n]*)\n((?:[ \t]+[^\n]*\n?|[ \t]*\n)*)", text, re.M)}
    recipes |= {a: recipes[b] for a, b in re.findall(r"^alias[ \t]+([\w-]+)[ \t]*:=[ \t]*([\w-]+)", text, re.M) if b in recipes}
    todo = [n for n in names if n in recipes][:1] or list(recipes)[:1]
    out: list[str] = []
    for name in todo:
        needs, body = recipes[name]
        todo += [n for n in re.findall(r"[\w-]+", needs) if n in recipes and n not in todo]
        lines = body.splitlines()
        first = next((line.strip() for line in lines if line.strip()), "")
        if first.startswith("#!"):  # The whole recipe is one script, in the language its first line names.
            by = "python3" if "python" in first else next((p for p in ("node", "ruby", "bash", "zsh") if p in first), "sh")
            indent = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
            out.append("\n".join([f"{by} <<'RECIPE'", *(line[indent:] for line in lines), "RECIPE"]))
        else:
            out += [line.strip().lstrip("@-") for line in lines]
    filled = re.sub(r"\{\{\s*just_executable\(\)\s*\}\}", "just", "\n".join(out))
    return re.sub(r"\{\{\s*([\w-]+)\s*\}\}", lambda m: values.get(m.group(1), f"${m.group(1)}"), filled)


# ── make ──────────────────────────────────────────────────────────────────

_SETTING = re.compile(r"^(?:export[ \t]+)?([A-Za-z_][\w.-]*)[ \t]*(\?|:{1,3}|\+)?=[ \t]*(.*)$", re.M)
_ASSIGNED = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
_TARGET_SETTING = re.compile(r"[ \t]*(?:export[ \t]+|private[ \t]+)*([A-Za-z_][\w.-]*)[ \t]*(?:\?|:{1,3}|\+)?=[ \t]*(.*)")
_DEFINED = re.compile(r"^define[ \t]+([\w.-]+)[^\n]*\n(.*?)\n?^endef[^\n]*$", re.M | re.S)
_VALUE = re.compile(r"\$[({]([\w.-]+)[)}]")
_SUBST = re.compile(r"\$\(subst ([^,()]*),([^,()]*),([^()]*)\)")
_CALL = re.compile(r"\$[({]call[ \t]+([\w.-]+)((?:,[^(){}]*)?)[)}]")
#: The most ways a line's variables are read in.
_MOST_WAYS = 8
#: A line that picks one of two parts of a makefile. Both parts count.
_CONDITION = re.compile(r"^[ \t]*(?:ifn?(?:eq|def)\b|else\b(?=[ \t]*(?:$|if))|endif\b)[^\n]*$", re.M)
_INCLUDE = re.compile(r"^[-s]?include[ \t]+([^\n#]+)$", re.M)


def _from_makefile(args: Sequence[str], names: Sequence[str], *, place: Path, env: Mapping[str, str]) -> str:
    named = [b for a, b in zip(args, args[1:], strict=False) if a in ("-f", "--file", "--makefile")]
    path = next((p for n in (named or ["GNUmakefile", "makefile", "Makefile"]) if (p := place / n).is_file()), None)
    if path is None:
        return ""
    text = _with_included(path.read_text(encoding="utf-8"), place)
    return _make_commands(text, [n for n in names if n not in named], given=args, env=env)


def _with_included(text: str, folder: Path) -> str:
    """A makefile with each file it includes in its place."""
    def held(found: re.Match[str]) -> str:
        names = re.sub(r"\$\(wildcard[ \t]+([^()]*)\)", r"\1", found.group(1)).split()
        paths = [p for n in names if "$" not in n for p in ([folder / f for f in files_matching(files_under(folder), n)] if "*" in n else [folder / n])]
        texts = []
        for path in paths:
            with contextlib.suppress(OSError, UnicodeDecodeError):
                texts.append(path.read_text(encoding="utf-8"))
        return "\n".join(texts) or found.group()

    return _INCLUDE.sub(held, text)


def _make_values(text: str, given: Sequence[str], env: Mapping[str, str]) -> dict[str, str]:
    """A makefile's variables, as its text sets them and the command that runs
    it does. One it sets twice, as under an `ifdef`, may have either value."""
    found = list(_SETTING.finditer(text))
    times = collections.Counter(m.group(1) for m in found)
    set_there = {m.group(1): m.group(3).strip() for m in found if times[m.group(1)] == 1 and m.group(2) != "+"}
    set_there |= {m.group(1): env[m.group(1)] for m in found if m.group(2) == "?" and m.group(1) in env}
    return set_there | {m.group(1): m.group(2) for word in given if (m := _ASSIGNED.fullmatch(word))}


def _set_in_branches(text: str) -> dict[str, list[str]]:
    """The values of each variable a makefile sets more than once, as in both parts of an `ifdef`."""
    out: dict[str, list[str]] = {}
    grown = {m.group(1) for m in _SETTING.finditer(text) if m.group(2) == "+"}
    for found in _SETTING.finditer(text):
        if found.group(1) not in grown:
            out.setdefault(found.group(1), []).append(found.group(3).strip())
    return out


def _either(line: str, several: Mapping[str, list[str]]) -> Iterator[dict[str, str]]:
    """The values a line's variables may have together, or none when there are too many ways."""
    names = [n for n in dict.fromkeys(_VALUE.findall(line)) if n in several]
    ways = list(itertools.islice(itertools.product(*(several[n] for n in names)), _MOST_WAYS + 1))
    yield from (dict(zip(names, way, strict=True)) for way in ways) if len(ways) <= _MOST_WAYS else ({},)


def _make_line(line: str, values: Mapping[str, str]) -> str:
    """A recipe's line as its shell gets it. A variable the makefile doesn't set comes from the environment."""
    def called(found: re.Match[str]) -> str:
        body = values.get(found.group(1), f"${found.group(1)}")
        for at, given in enumerate(found.group(2).split(",")[1:], 1):
            body = re.sub(rf"\$[({{]{at}[)}}]|\${at}", lambda _, given=given: given.strip(), body)
        return body

    for _ in range(6):
        filled = _VALUE.sub(lambda m: values.get(m.group(1), f"${m.group(1)}"), _CALL.sub(called, line))
        filled = _SUBST.sub(lambda m: m.group(3).replace(m.group(1), m.group(2)), filled)
        if filled == line:
            break
        line = filled
    return line.replace("$$", "$")


def _make_commands(text: str, names: Sequence[str], *, given: Sequence[str], env: Mapping[str, str]) -> str:
    """The commands of the targets `make` builds, with those of the targets they need."""
    text = re.sub(r"\\\n[ \t]*", " ", text)
    defined = {m.group(1): m.group(2) for m in _DEFINED.finditer(text)}
    text = _CONDITION.sub("\t", _DEFINED.sub("", text))
    values = defined | _make_values(text, given, env)
    several = {name: held for name, held in _set_in_branches(text).items() if name not in values}
    # A rule's own line may end in a comment, such as the help text after `##`.
    rules = [(m.group(1).split(), re.sub(r"(^|[ \t])#.*", "", m.group(2)), m.group(3)) for m in re.finditer(
        r"^([\w.%/-][\w.%/ -]*):{1,2}(?![=:])([^\n]*)\n((?:\t[^\n]*\n?|[ \t]*\n)*)", text, re.M)]
    goal = values.get(".DEFAULT_GOAL") or next(iter(re.findall(r"^\.DEFAULT_GOAL[ \t]*:?=[ \t]*(\S+)", text, re.M)), None)
    first = goal or next((t for targets, _, _ in rules for t in targets if not t.startswith(".") and "%" not in t), None)
    todo = list(names) or ([first] if first else [])
    seen = set(todo)
    lines: list[str] = []
    for target in todo:
        if len(todo) > _MOST_TARGETS:
            break
        fits = [r for r in rules if target in r[0]] or [
            r for r in rules if any("%" in t and re.fullmatch(re.escape(t).replace("%", ".+"), target) for t in r[0])]
        own = {m.group(1): m.group(2).strip() for _, needs, _ in fits if (m := _TARGET_SETTING.fullmatch(needs))
               and not any(word.startswith(f"{m.group(1)}=") for word in given)}
        for _, needs, recipe in fits:
            needs, _, inline = ("", "", "") if _TARGET_SETTING.fullmatch(needs) else needs.partition(";")
            wanted = [name for name in needs.split() if name not in seen]
            todo += wanted
            seen |= set(wanted)
            for line in (inline, *recipe.splitlines()):
                for either in _either(line, several):
                    # A recipe's `@`, `-` and `+` are make's own.
                    filled = _make_line(line.strip().lstrip("@+-").strip(), {**values, **either, **own, "@": target})
                    lines += [part.strip().lstrip("@+-").strip() for part in filled.splitlines()]
    return "\n".join(lines)
