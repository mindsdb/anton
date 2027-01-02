"""The commands behind a task's name: a make target, a package script, a
`just` recipe, a Taskfile's task or a script `pyproject.toml` names.

Each function gives a task's commands as shell text, or the project's own
function that a name stands for. A variable the file doesn't settle stays as
`$NAME`, so the check asks where it matters. A task whose file isn't there, or
can't be read, says so, unless its name is one of a project's local work, such
as `build` or `lint`.
"""

from __future__ import annotations

import ast
import collections
import configparser
import contextlib
import fnmatch
import functools
import itertools
import json
import os
import posixpath
import re
import shlex
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from anton.core.utils.other_code import less_comments
from anton.core.utils.yaml_cache import safe_load_cached

MAKE_PROGRAMS = frozenset({"make", "gmake"})
PACKAGE_PROGRAMS = frozenset({"npm", "pnpm", "yarn", "bun"})
#: Programs that run one package script in many of a repository's packages: `turbo run build`.
WORKSPACE_PROGRAMS = frozenset({"turbo", "nx", "lerna"})
#: The files a task runner reads, by the runner's name.
_TASK_FILES: dict[str, tuple[str, ...]] = {
    "task": tuple(f"{name}{end}" for end in (".yml", ".yaml", ".dist.yml", ".dist.yaml") for name in ("Taskfile", "taskfile")),
    "deno": ("deno.json", "deno.jsonc"), "mise": ("mise.toml", ".mise.toml"), "invoke": ("tasks.py", "tasks/__init__.py"),
    "inv": ("tasks.py", "tasks/__init__.py"), "nox": ("noxfile.py",), "doit": ("dodo.py",), "fab": ("fabfile.py", "fabfile/__init__.py"),
    "rake": ("Rakefile", "rakefile", "Rakefile.rb", "rakefile.rb"), "pixi": ("pixi.toml", "pyproject.toml"), "poe": ("pyproject.toml", "poe_tasks.toml"),
    "pdm": ("pyproject.toml",), "hatch": ("pyproject.toml", "hatch.toml"), "rye": ("pyproject.toml",), "pipenv": ("Pipfile",),
    "composer": ("composer.json",), "tox": ("tox.ini", "tox.toml", "pyproject.toml"),
    **dict.fromkeys(("honcho", "foreman", "overmind"), ("Procfile",)),
}
TASK_RUNNERS = frozenset(_TASK_FILES)
#: The flags that name the folder a runner runs in, and those that name the file it reads.
_FOLDER_FLAGS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(MAKE_PROGRAMS, ("-C", "--directory")), "npm": ("-C", "--prefix"), "pnpm": ("-C", "--dir"), "yarn": ("--cwd",), "bun": ("--cwd",),
    "turbo": ("--cwd",), "just": ("-d", "--working-directory"), "task": ("-d", "--dir"), "poe": ("-C", "--directory", "--root"), "pdm": ("-p", "--project"),
    "composer": ("-d", "--working-dir"), "mise": ("-C", "--cd"), "deno": ("--cwd",), "doit": ("-d", "--dir"), "invoke": ("-r", "--search-root"),
    "inv": ("-r", "--search-root"), "fab": ("-r", "--search-root"),
}
_FILE_FLAGS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(MAKE_PROGRAMS, ("-f", "--file", "--makefile")), "just": ("-f", "--justfile"), "task": ("-t", "--taskfile"), "rake": ("-f", "--rakefile"),
    **dict.fromkeys(("honcho", "foreman", "overmind"), ("-f", "--procfile")), "nox": ("-f", "--noxfile"), "doit": ("-f", "--file"), "deno": ("-c", "--config"), "pixi": ("--manifest-path",), "tox": ("-c", "--conf"),
}
#: Other flags whose value is the next word, for the runners whose tasks are named after them.
_TAKES_A_WORD: dict[str, frozenset[str]] = {
    **dict.fromkeys(MAKE_PROGRAMS, frozenset({"-l", "-o", "-W", "-I", "--include-dir", "--old-file", "--what-if", "--new-file", "--assume-old"})),
    "npm": frozenset({"--workspace", "-w", "--registry", "--tag", "--access", "--otp", "--userconfig", "--loglevel", "--cache"}),
    "pnpm": frozenset({"--filter", "-F", "--registry", "--tag", "--access", "--otp", "--loglevel", "--reporter", "--workspace-concurrency"}),
    "yarn": frozenset({"--registry", "--cache-folder", "--include", "--exclude", "--from", "-j", "--jobs"}), "bun": frozenset({"--filter", "-F"}),
    "turbo": frozenset({"--filter", "-F", "--concurrency", "--env-mode", "--log-order", "--output-logs", "--cache-dir", "--token", "--team", "--api", "--log-prefix"}),
    "nx": frozenset({"-p", "--projects", "--project", "-c", "--configuration", "--base", "--head", "--exclude", "--runner", "--output-style"}),
    "lerna": frozenset({"--scope", "--ignore", "--concurrency", "--since", "--loglevel"}), "just": frozenset({"--shell", "--dotenv-path", "--dotenv-filename", "--color"}),
    "task": frozenset({"-o", "--output", "-C", "--concurrency", "-I", "--interval"}), "poe": frozenset({"-e", "--executor", "-X"}),
    "nox": frozenset({"-p", "--python", "--envdir", "-db", "--default-venv-backend", "-t", "--tags", "-k", "--keywords"}),
    "mise": frozenset({"-j", "--jobs", "-E", "--env"}), "fab": frozenset({"-H", "--hosts", "-i", "--identity"}), "pixi": frozenset({"-e", "--environment"}),
    "composer": frozenset({"--timeout"}), "hatch": frozenset({"-e", "--env"}), "tox": frozenset({"--workdir", "--root", "-p", "--parallel"}),
}
#: The flags with which a runner says what it would run, and runs nothing.
_SHOWS = frozenset({"--list", "--dry-run", "--help", "--version", "--summary"})
_SHOWS_WITH: dict[str, frozenset[str]] = {
    **dict.fromkeys(MAKE_PROGRAMS, frozenset({"-n", "--just-print", "--recon", "-q", "--question"})),
    "just": frozenset({"-n", "-l", "-s", "--show", "--dump", "--evaluate", "--variables", "--fmt", "--groups"}),
    "task": frozenset({"-n", "--dry", "-l", "-a", "--list-all", "--status", "--init"}), "rake": frozenset({"-n", "-T", "-P", "-W", "-D", "-A", "--tasks", "--prereqs"}),
    "turbo": frozenset({"--dry", "--graph"}), "nx": frozenset({"--graph"}), "poe": frozenset({"-d", "-h"}), "nox": frozenset({"-l", "--list-sessions"}),
    "invoke": frozenset({"-l", "-R", "--dry"}), "inv": frozenset({"-l", "-R", "--dry"}), "fab": frozenset({"-l", "-R", "--dry"}), "mise": frozenset({"-n"}),
    "tox": frozenset({"-l", "-a", "--listenvs", "--showconfig", "--notest"}), "pdm": frozenset({"-l"}), "composer": frozenset({"-l"}),
}
#: The words that come before a task's name, for the runners that have them, and the runners that run no task without one.
_RUN_WORDS: dict[str, frozenset[str]] = {
    **dict.fromkeys((*PACKAGE_PROGRAMS, "composer"), frozenset({"run", "run-script"})), "deno": frozenset({"task"}), "mise": frozenset({"run", "r", "tasks"}),
    **dict.fromkeys(("pdm", "hatch", "rye", "pixi", "pipenv", "turbo", "lerna", "tox"), frozenset({"run"})),
    "nx": frozenset({"run", "run-many", "affected"}), **dict.fromkeys(("honcho", "foreman", "overmind"), frozenset({"start", "run"})),
}
_NEEDS_A_WORD = frozenset({*PACKAGE_PROGRAMS, "composer", "deno", "mise", "lerna", "nx"})
#: Those whose task gets every word after its name.
_HANDS_WORDS_ON = frozenset({"just", *_TASK_FILES}) - {"task", "rake", "nox", "tox"}
#: Those that run any program too, so a name they have no task for says nothing.
RUNS_ANY_PROGRAM = frozenset({"pdm", "hatch", "rye", "pixi", "pipenv", "tox"})
#: The words of a task's name that say it works on this computer, and those that say it sends.
_LOCAL_WORK = frozenset(
    "all bench benchmark build bundle check clean codegen compile cov coverage dev dist doc docs e2e eslint fix fmt format gen generate help init install"
    " lint mypy prepare prettier preview pyright pytest ruff serve setup start storybook test tests tidy tsc type typecheck types typing unit validate"
    " verify vet watch".split())
_SENDS_WORK = frozenset(
    "announce apply create delete deploy live migrate notify post prod production promote publish push release seed send ship submit sync update upload".split())
_NOT_THERE = "The check can't find the task it runs."
_UNREADABLE = "The check can't read the file that says what this task runs."
#: Where a name that is no program's may be a script of the project's own.
_NAMES_SCRIPTS = ("pyproject.toml", "Pipfile", "hatch.toml")
_FUNCTION = re.compile(r"([\w.]+):(\w+)(?:\(.*\))?")
#: Folders of installed packages, and the most files looked through for a pattern.
_INSTALLED_FOLDERS = frozenset({"node_modules", "venv", "site-packages", "__pycache__"})
_FILES_LOOKED_THROUGH = 20_000
_PATTERN_PARTS = re.compile(r"\*\*/|\*+|\?|[{},]|[^*?{},]+")
#: A part of a command that its shell fills in.
FILLED_IN = re.compile(r"\$[\w{(@*]|`")
#: Words a task makes as it runs.
_MADE = "$MADE_THERE"
_MOST_TARGETS = 2000
#: The longest a line grows as its variables are filled in.
_LINE_CHARS = 20_000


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


@dataclass(frozen=True)
class Task:
    """What a task runs: commands in a folder, functions of the project's own,
    each by its module's path without the end and its name, and code in another
    language, each with the path of the file it is in. `unread` says what the
    check can't find or read of it."""

    commands: str = ""
    folder: str = ""
    functions: tuple[tuple[str, str], ...] = ()
    code: tuple[tuple[str, str], ...] = ()
    unread: str = ""

    def __bool__(self) -> bool:
        return bool(self.commands or self.functions or self.code or self.unread)


@dataclass(frozen=True)
class _Asked:
    """A runner's command line, less the flag that names its folder, and where it runs: the folder, the project's own and its settings."""

    verb: str
    args: tuple[str, ...]
    place: Path
    root: Path
    env: Mapping[str, str]

    @functools.cached_property
    def file(self) -> str:
        """The file its flags name."""
        return self._taken[0]

    @functools.cached_property
    def words(self) -> list[str]:
        """Its words, less the flag that names its file."""
        return self._taken[1]

    @functools.cached_property
    def _taken(self) -> tuple[str, list[str]]:
        return _less_flag(self.args, _FILE_FLAGS.get(self.verb, ()), verb=self.verb)

    @functools.cached_property
    def before(self) -> list[str]:
        """Its words up to `--`."""
        return list(itertools.takewhile(lambda w: w != "--", self.words))

    @property
    def rest(self) -> list[str]:
        """Its words after `--`."""
        return self.words[len(self.before) + 1:]

    @functools.cached_property
    def operands(self) -> list[str]:
        """Its words up to `--` that are neither flags nor a flag's value, nor `NAME=value`."""
        takes = _TAKES_A_WORD.get(self.verb, frozenset())
        return [w for i, w in enumerate(self.before) if not w.startswith("-") and not (i and self.before[i - 1] in takes) and not _ASSIGNED.fullmatch(w)]

    @functools.cached_property
    def names(self) -> list[str]:
        """The tasks it names, with what may be their arguments."""
        return list(itertools.dropwhile(lambda w: w in _RUN_WORDS.get(self.verb, ()), self.operands))

    def after(self, name: str) -> list[str]:
        """The words it gives a task, less the `--` before them."""
        given = self.words[self.words.index(name) + 1:] if name in self.words else []
        at = given.index("--") if "--" in given else len(given)
        return [*given[:at], *given[at + 1:]]

    @property
    def shows(self) -> bool:
        """Whether it only says what it would run. A flag after a package script's name says nothing: the script still runs."""
        before = self.before if self.verb not in _HANDS_WORDS_ON | PACKAGE_PROGRAMS else itertools.takewhile(lambda w: w not in self.names[:1], self.before)
        return any(w.partition("=")[0] in _SHOWS | _SHOWS_WITH.get(self.verb, frozenset()) for w in before)

    def nearest(self, *names: str) -> Path | None:
        """The first of some files that is in its folder, or in the nearest one above it within the project."""
        if self.file:
            return p if _is_file(p := self.place / self.file) else None
        for folder in (self.place, *self.place.parents):
            if (path := next((p for n in names if _is_file(p := folder / n)), None)) is not None:
                return path
            if folder == self.root or not folder.is_relative_to(self.root):
                break
        return None

    def folder_of(self, path: Path) -> str:
        """A path's folder, from the one the command runs in."""
        return self.folder(path.parent)

    def folder(self, path: Path) -> str:
        found = os.path.relpath(path, self.place).replace(os.sep, "/")
        return "" if found == "." else found


def _less_flag(args: Sequence[str], flags: Sequence[str], *, verb: str) -> tuple[str, list[str]]:
    """The value that the last of some of a runner's flags gives, as `-C x`, `-Cx` or `--directory=x`, and the words without it."""
    found, out, at = "", list[str](), 0
    while at < len(args):
        word = args[at]
        if word == "--" or verb in _HANDS_WORDS_ON and not word.startswith("-") and word not in _RUN_WORDS.get(verb, ()):
            break
        flag = next((f for f in flags if word == f or word.startswith(f"{f}=") or len(f) == 2 and word.startswith(f)), None)
        if flag is None:
            out.append(word)
        elif word == flag:
            at += 1
            found = "".join(args[at:at + 1])
        else:
            found = word[len(flag):].removeprefix("=")
        at += 1
    return found, [*out, *args[at:]]


def in_folder(verb: str, args: Sequence[str]) -> tuple[str, list[str]]:
    """The folder a runner's flags name, and its other words."""
    return _less_flag(args, _FOLDER_FLAGS.get(verb, ()), verb=verb)


def _is_local_work(name: str) -> bool:
    """Whether a task's name says that it works on this computer: `build`, `test:unit`, not `build-and-push`."""
    said = set(re.findall(r"[a-z0-9]+", name.lower()))
    return bool(said & _LOCAL_WORK) and not said & _SENDS_WORK


def is_own_check(verb: str, args: Sequence[str]) -> bool:
    """Whether a command runs only a project's own checks or its build: `npm test`, `make lint`."""
    asked = _Asked(verb, tuple(args), Path(), Path(), {})
    return verb in _READERS and bool(asked.names) and all(
        _is_local_work(name) and not {"start", "dev", "serve", "preview"} & set(re.findall(r"\w+", name)) for name in asked.names)


#: What the step leaves in a file before the command, one text or several, None for one the check can't work out; no list for a file it doesn't change.
LeftIn = Callable[[Path], "Sequence[str | None] | None"]
_left_in: ContextVar[LeftIn | None] = ContextVar("task_files_left_in", default=None)


def tasks(
    verb: str, args: Sequence[str], *, place: Path, env: Mapping[str, str], root: Path | None = None, left_in: LeftIn | None = None,
) -> list[Task]:
    """What a command that runs tasks by their names runs, from the files in the folder it runs in or,
    where the runner looks there, in the nearest one above it within the project (`root`)."""
    token = _left_in.set(left_in)
    try:
        return _tasks(verb, args, place=place, env=env, root=root)
    finally:
        _left_in.reset(token)


def _tasks(verb: str, args: Sequence[str], *, place: Path, env: Mapping[str, str], root: Path | None) -> list[Task]:
    folder, args = in_folder(verb, args)
    asked = _Asked(verb, tuple(args), Path(os.path.normpath(place / folder)), Path(os.path.normpath(root or place)), env)
    if not verb or verb == "." or asked.shows:
        return []
    known = verb in _READERS
    anywhere = known and FILLED_IN.search(os.path.relpath(asked.place, asked.root)) is not None
    try:
        found = _wherever(asked) if anywhere else list(_READERS.get(verb, _named_scripts)(asked))
        if not found and known and asked.names and (anywhere or not _has_file(asked)) and verb not in RUNS_ANY_PROGRAM and (
            verb not in _NEEDS_A_WORD or _RUN_WORDS[verb] & set(asked.operands)
        ):
            found = [Task(unread=_NOT_THERE)]
    except (OSError, ValueError, SyntaxError, yaml.YAMLError, configparser.Error, RecursionError):
        found = [Task(unread=_UNREADABLE)] if known else []
    if all(_is_local_work(name) for name in asked.names[:1]):
        found = [replace(t, unread="") for t in found]
    return [replace(t, folder=posixpath.join(folder, t.folder)) for t in found if t]


def _wherever(asked: _Asked) -> list[Task]:
    """What a task runs in a folder that the shell fills in, `cd "$dir" && npm run send`: that of each folder of the project that has a task by its name."""
    held = files_matching(files_under(asked.root), f"{{,*/,*/*/,*/*/*/}}{{{','.join(_files_of(asked.verb))}}}")
    out: list[Task] = []
    for folder in dict.fromkeys(posixpath.dirname(name) for name in held):
        here = replace(asked, place=asked.root / folder)
        out += [replace(t, folder=asked.folder(here.place / t.folder)) for t in _READERS[asked.verb](here) if t.unread != _NOT_THERE]
    return out


def _text(path: Path) -> str:
    """A file's text as the step leaves it before the runner reads it."""
    held = (_left_in.get() or (lambda _: None))(path)
    if held is not None and None in held:
        raise ValueError("a command changes this file in a way the check can't work out")
    return str(held[-1]) if held else path.read_text(encoding="utf-8")


def _is_file(path: Path) -> bool:
    return path.is_file() or bool((_left_in.get() or (lambda _: None))(path))


def _files_of(verb: str) -> tuple[str, ...]:
    """The files that name a runner's tasks."""
    return _TASK_FILES.get(verb) or (("GNUmakefile", "makefile", "Makefile") if verb in MAKE_PROGRAMS else _JUST_FILES if verb == "just" else ("package.json",))


def _has_file(asked: _Asked) -> bool:
    """Whether the file that would name a runner's tasks is there."""
    return asked.nearest(*_files_of(asked.verb)) is not None


def _quoted(words: Iterable[str]) -> str:
    """Words as a shell line gives them, with those it fills in left for it."""
    return " ".join(w if FILLED_IN.search(w) else shlex.quote(w) for w in words)


def _exports(env: object) -> str:
    """The lines that hand a task its settings."""
    return "".join(f"export {name}={_quoted([str(held)])}\n" for name, held in env.items()
                   if isinstance(held, (str, int, float))) if isinstance(env, dict) else ""


def _apart(lines: Iterable[str], *, folder: str, exports: str = "") -> Iterator[Task]:
    """A task's lines, each run by a shell of its own: one that changes folder doesn't change it for the next."""
    held: list[str] = []
    for line in lines:
        if re.search(r"\b(?:cd|pushd)\b", line):
            if held:
                yield Task(exports + "\n".join(held), folder)
            held = []
            yield Task(exports + line, folder)
        else:
            held.append(line)
    if held:
        yield Task(exports + "\n".join(held), folder)


def _json(text: str) -> object:
    """A JSON file's data, with comments and commas at the end of a list passed over."""
    with contextlib.suppress(ValueError):
        return json.loads(text)
    return json.loads(re.sub(r'("(?:\\.|[^"\\])*+")|,(?=\s*+[}\]])', lambda m: m.group(1) or "", less_comments(text)))


def _parsed(path: Path) -> dict[str, object]:
    text = _text(path)
    held = _json(text) if path.suffix in (".json", ".jsonc") else tomllib.loads(text)
    return held if isinstance(held, dict) else {}


def _under(tree: object, *keys: str) -> dict[str, object]:
    """The table that some keys lead to, or an empty one."""
    for key in keys:
        tree = tree.get(key) if isinstance(tree, dict) else None
    return tree if isinstance(tree, dict) else {}


def _list(held: object) -> list[object]:
    """What a setting that takes one value or a list of them holds."""
    return held if isinstance(held, list) else [] if held is None else [held]


# ── Runners with a table of tasks, and scripts a project names ────────────

#: The keys of a task's table that hold its own commands, those that hold commands or tasks it
#: runs in turn, and those that only name tasks.
_COMMAND_KEYS = ("cmd", "shell", "script", "call", "expr", "run", "command", "file")
_SET_KEYS = ("sequence", "composite", "chain", "switch", "ref", "parallel")
_NEEDS_KEYS = ("deps", "depends", "depends-on", "depends_on", "dependencies", "depends_post", "uses")
#: Runners that hand a list's words to each of its commands, and those that write one command as a list of words.
_OWN_TABLES = ("poe", "pdm", "rye", "hatch", "pixi")
_HANDS_TO_EACH = frozenset({"pdm", "composer"})
_LISTS_WORDS = frozenset({"rye"})
_PLACED = re.compile(r"\{args(?::([^{}]*))?\}")
_MADE_THERE = re.compile(r"\{\{[^{}]*\}\}")
_MISE_FOLDERS = ("mise-tasks", ".mise-tasks", "mise/tasks", ".mise/tasks", ".config/mise/tasks")


class _Tables:
    """The tables of tasks in one file, and what a task in them runs."""

    def __init__(self, tables: Sequence[Mapping[str, object]], *, runner: str, folder: str) -> None:
        self.tables, self.runner, self.folder = tables, runner, folder
        self.inside: set[str] = set()
        #: What has run, each task with its words, so that one that many others need is read once.
        self.done: set[tuple[str, tuple[str, ...]]] = set()

    def has(self, name: str) -> bool:
        return any(name in t for t in self.tables)

    def run(self, name: str, words: Sequence[str]) -> Iterator[Task]:
        """What a task runs with the words it is given, the tasks it needs included."""
        if name in self.inside or (name, tuple(words)) in self.done:
            return
        self.inside.add(name)
        self.done.add((name, tuple(words)))
        hooks = {"pdm": ("pre_", "post_"), "composer": ("pre-", "post-")}.get(self.runner, ())
        for one, given in ((name, words), *((f"{hook}{name}", ()) for hook in hooks)):
            for table in self.tables:
                if one in table:
                    yield from self._entry(table[one], given, folder=self.folder)
        self.inside.discard(name)

    def _entry(self, held: object, words: Sequence[str], *, folder: str, exports: str = "", appends: bool = True) -> Iterator[Task]:
        again = functools.partial(self._entry, folder=folder, exports=exports)
        if isinstance(held, str):
            yield from self._command(held, words, folder=folder, exports=exports, appends=appends)
        elif isinstance(held, list) and self.runner in _LISTS_WORDS:
            yield from again(_quoted(map(str, held)), words)
        elif isinstance(held, list):
            for i, one in enumerate(held):
                handed = self.runner in _HANDS_TO_EACH or self.runner == "mise" and i == len(held) - 1
                yield from again(one, words, appends=handed)
        elif isinstance(held, dict):
            place = next((str(held[k]) for k in ("cwd", "dir", "working_dir") if isinstance(held.get(k), str)), "")
            folder = posixpath.join(folder, _MADE_THERE.sub(_MADE, place).replace("${POE_ROOT}/", ""))
            again = functools.partial(self._entry, folder=folder, exports=exports + _exports(held.get("env")))
            for key in _NEEDS_KEYS:
                needs = held.get(key)
                for need in list(needs.values()) if isinstance(needs, dict) else _list(needs):
                    asked = need.get("task") if isinstance(need, dict) else need
                    named = list(map(str, asked)) if isinstance(asked, list) else str(asked or "").split()
                    if named:
                        yield from self.run(named[0], named[1:])
            for key in _COMMAND_KEYS:
                one = held.get(key)
                if key == "cmd" and isinstance(one, list):
                    one = _quoted(map(str, one))
                elif key == "file" and isinstance(one, str):
                    one = f"./{one.removeprefix('./')}"
                if one is not None:
                    yield from again(one, words, appends=not held.get("args"))
            for key in _SET_KEYS:
                for one in _list(held.get(key)):
                    yield from again(one, words, appends=self.runner in _HANDS_TO_EACH)

    def _command(self, held: str, words: Sequence[str], *, folder: str, exports: str, appends: bool) -> Iterator[Task]:
        """One command of a task, or the task that it names."""
        first, _, more = held.strip().removeprefix("- ").partition(" ")
        if self.runner == "composer" and first.startswith("@"):
            if first in ("@php", "@composer", "@putenv"):
                held = f"{'export' if first == '@putenv' else first[1:]} {more}"
            else:
                yield from self.run(first[1:], [*more.split(), *words])
                return
        elif self.has(first) and first not in self.inside and (not more or self.runner in ("hatch", "pixi")):
            yield from self.run(first, [*more.split(), *(words if appends else ())])
            return
        if (function := _FUNCTION.fullmatch(held.strip())) is not None:
            yield Task(folder=folder, functions=((function.group(1).replace(".", "/"), function.group(2)),))
        elif self.runner == "composer" and re.fullmatch(r"[\w\\]+::\w+", held.strip()):
            yield Task(unread=_UNREADABLE)
        else:
            text = _MADE_THERE.sub(_MADE, held) if self.runner in ("pixi", "mise") else held
            placed = _PLACED.sub(lambda m: _quoted(words) or m.group(1) or "", text)
            given = f" {_quoted(words)}" if words and appends and placed == text and self.runner != "hatch" else ""
            yield Task(f"{exports}{placed}{given}", folder)


def _tables(node: object, *, depth: int = 0) -> Iterator[dict[str, object]]:
    """Every table of tasks or scripts in a file."""
    for key, held in node.items() if isinstance(node, dict) and depth < 8 else ():
        if key in ("tasks", "scripts") and isinstance(held, dict):
            yield held
        yield from _tables(held, depth=depth + 1)


def _from_tables(asked: _Asked) -> Iterator[Task]:
    """What a runner whose tasks are in a TOML or JSON file runs."""
    names = [n.rpartition(":")[2] if asked.verb == "hatch" else n for n in asked.names[:1]]
    for name in names:
        words = asked.after(asked.names[0])
        for file in _TASK_FILES[asked.verb]:
            path = asked.nearest(file)
            tree = _parsed(path) if path is not None else {}
            own = _under(tree, "tool", asked.verb)
            files = [(own if path is not None and path.name == "pyproject.toml" and own else tree, asked.folder_of(path) if path is not None else "")]
            for more in _list(own.get("include") or tree.get("include")) if asked.verb == "poe" and path is not None else ():
                at = path.parent / str(more.get("path", "") if isinstance(more, dict) else more)
                if _is_file(at):
                    files.append((_parsed(at), asked.folder(path.parent / str(more["cwd"])) if isinstance(more, dict) and "cwd" in more else files[0][1]))
            for held, folder in files:
                tables = list(_tables(held))
                if asked.verb == "poe" and not any(name in t for t in tables):  # A file poe includes may have its tasks under `tool.poe`.
                    tables = [_under(held, "tasks") or _under(held, "tool", "poe", "tasks")]
                yield from _Tables(tables, runner=asked.verb, folder=folder).run(name, words)
        if asked.verb == "mise":
            for base in _MISE_FOLDERS:
                under, _, last = name.replace(":", "/").rpartition("/")
                for path in sorted((asked.place / base / under).glob(f"{last}*")) if re.fullmatch(r"[\w./-]+", name) else ():
                    if _is_file(path) and path.name.partition(".")[0] == last:
                        yield Task(f"./{asked.folder(path)} {_quoted(words)}")


def _named_scripts(asked: _Asked) -> Iterator[Task]:
    """What a name that is no program the check knows runs, when the project's own settings give it."""
    for file in _NAMES_SCRIPTS:
        tree = _parsed(path) if _is_file(path := asked.place / file) else {}
        tools = _under(tree, "tool")
        # Each runner has its own way with a task's words, and any other table names an installed program.
        read = [(runner, tools[runner]) for runner in _OWN_TABLES if runner in tools] or [("hatch" if file == "hatch.toml" else "", tree)]
        read += [("", tree.get("project")), ("", tools.get("poetry"))] if tools else []
        for runner, held in read:
            name = asked.verb.rpartition(":")[2] if runner == "hatch" else asked.verb  # `hatch run dev:sync` runs `sync`.
            yield from _Tables(list(_tables(held)), runner=runner, folder="").run(name, asked.words)


# ── Runners whose tasks are Python functions ──────────────────────────────

_RUNS_A_COMMAND = frozenset({"run", "local", "sudo", "run_always", "run_install"})


class _PythonTasks:
    """The tasks in a Python file: the functions, by each name a runner knows them by."""

    def __init__(self, text: str, *, path: str, posargs: Sequence[str]) -> None:
        self.module, self.posargs = path.removesuffix(".py").removesuffix("/__init__"), posargs
        self.tree = ast.parse(text)
        self.defined = {n.name: n for n in self.tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.constants = {t.id: n.value.value for n in self.tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                          for t in n.targets if isinstance(t, ast.Name)}
        self.named = dict(self.defined)
        for task in self.defined.values():
            for by in task.decorator_list:
                for setting in by.keywords if isinstance(by, ast.Call) else ():
                    if setting.arg in ("name", "aliases"):
                        self.named |= {str(c.value).replace("-", "_"): task for c in ast.walk(setting.value) if isinstance(c, ast.Constant)}

    def run(self, names: Iterable[str]) -> Iterator[Task]:
        """What some tasks run, with those they need."""
        todo, seen = [n.replace("-", "_") for n in names], set[str]()
        for name in todo:
            task = self.named.get(name)
            if task is None or task.name in seen:
                continue
            seen.add(task.name)
            todo += [n.id for by in task.decorator_list for n in ast.walk(by) if isinstance(n, ast.Name) and n.id in self.defined]
            todo += [str(c.args[0].value) for c in ast.walk(task) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                     and c.func.attr == "notify" and c.args and isinstance(c.args[0], ast.Constant)]
            yield Task("\n".join(self._commands(task.body, "")), functions=((self.module, task.name),))

    def _commands(self, body: Iterable[ast.AST], folder: str) -> Iterator[str]:
        """The commands a task starts through what it is handed: `c.run("python x.py")`, `session.run("python", "x.py")`."""
        for node in body:
            if isinstance(node, ast.With):
                entered = [i.context_expr for i in node.items if isinstance(i.context_expr, ast.Call) and isinstance(i.context_expr.func, ast.Attribute)
                           and i.context_expr.func.attr in ("cd", "chdir") and i.context_expr.args]
                inner = posixpath.join(folder, *(self._said(c.args[0]) for c in entered))
                yield from self._commands(node.body, inner)
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "chdir" and node.args:
                    yield f"cd {_quoted([self._said(node.args[0])])}"
                elif node.func.attr in _RUNS_A_COMMAND and node.args:
                    words = [w for a in node.args for w in self._word(a)]
                    command = words[0] if len(words) == 1 else _quoted(words)
                    yield f"(cd {_quoted([folder])} && {command})" if folder else command
            yield from self._commands(ast.iter_child_nodes(node), folder)

    def _word(self, node: ast.expr) -> list[str]:
        if isinstance(node, ast.Starred):
            return list(self.posargs) if isinstance(node.value, ast.Attribute) and node.value.attr == "posargs" else [_MADE]
        return [self._said(node)]

    def _said(self, node: ast.expr) -> str:
        """What a part of a command says, or a variable's name for one the task makes as it runs."""
        if isinstance(node, ast.JoinedStr):
            return "".join(map(self._said, node.values))
        if isinstance(node, ast.FormattedValue):
            return self._said(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._said(node.left) + self._said(node.right)
        if isinstance(node, ast.Name) and node.id in self.constants:
            return str(self.constants[node.id])
        return str(node.value) if isinstance(node, ast.Constant) else _MADE

    def sessions(self) -> list[str]:
        """The sessions nox runs when it is given no name: those its options list, or each that doesn't say otherwise."""
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "nox.options.sessions":
                return [str(c.value) for c in ast.walk(node.value) if isinstance(c, ast.Constant)]
        return [name for name, task in self.defined.items() if any("session" in ast.unparse(by) for by in task.decorator_list)
                and not any(k.arg == "default" and isinstance(k.value, ast.Constant) and k.value.value is False
                            for by in task.decorator_list if isinstance(by, ast.Call) for k in by.keywords)]

    def actions(self, names: Sequence[str]) -> Iterator[Task]:
        """What doit's tasks run: the `actions` that `task_x()` gives, commands and functions alike."""
        todo, seen = list(names) or [n.removeprefix("task_") for n in self.defined if n.startswith("task_")], set[str]()
        for name in todo:
            task = self.defined.get(f"task_{name.partition(':')[0].replace('-', '_')}")
            if task is None or task.name in seen:
                continue
            seen.add(task.name)
            for held in (n for n in ast.walk(task) if isinstance(n, ast.Dict)):
                given = {k.value: v for k, v in zip(held.keys, held.values, strict=True) if isinstance(k, ast.Constant)}
                todo += [str(c.value) for key in ("task_dep", "setup") if key in given for c in ast.walk(given[key]) if isinstance(c, ast.Constant)]
                actions = given.get("actions")
                for one in actions.elts if isinstance(actions, (ast.List, ast.Tuple)) else ():
                    called = one.elts[0] if isinstance(one, ast.Tuple) and one.elts else one
                    if isinstance(called, ast.Name) and called.id in self.defined:
                        yield Task(functions=((self.module, called.id),))
                    else:
                        yield Task(_quoted(map(self._said, one.elts)) if isinstance(one, ast.List) else self._said(one))


def _from_python(asked: _Asked) -> Iterator[Task]:
    """What invoke, fab, nox or doit runs."""
    path = asked.nearest(*_TASK_FILES[asked.verb])
    if path is None:
        return
    folder = asked.folder(path.parents[1] if path.name == "__init__.py" else path.parent)
    names = [n.partition("(")[0] for n in asked.names]
    paths = [path, *(p for p in sorted(path.parent.glob("*.py")) if p != path)] if path.name == "__init__.py" else [path]
    for one in paths:
        read = _PythonTasks(_text(one), path=f"{path.parent.name}/{one.name}" if len(paths) > 1 else one.name, posargs=asked.rest)
        wanted = [n.rpartition(".")[2] for n in names if len(paths) == 1 or "." not in n or n.split(".")[-2].replace("-", "_") in (one.stem, path.parent.name)]
        found = read.actions(names) if asked.verb == "doit" else read.run(wanted or (read.sessions() if asked.verb == "nox" and not names else ()))
        yield from (replace(t, folder=folder) for t in found)


# ── tox ───────────────────────────────────────────────────────────────────

def _from_tox(asked: _Asked) -> Iterator[Task]:
    """What the environments tox is told to run do."""
    wanted = [n for i, w in enumerate(asked.before) for n in (
        asked.before[i + 1:i + 2] if w == "-e" else [w.removeprefix("-e")] if w.startswith("-e") else [])]
    wanted = [n for one in wanted for n in one.split(",")] or [n for n in asked.names if n != "run"]
    path = next((p for n in ([asked.file] if asked.file else _TASK_FILES["tox"]) if (p := asked.nearest(n)) is not None), None)
    if path is None:
        return
    if path.suffix == ".toml":
        tree = _parsed(path)
        environments = _under(tree, "env") or _under(tree, "tool", "tox", "env")
        lines = [_quoted(map(str, words)) for name in wanted for words in _list(_under(environments, name).get("commands")) if isinstance(words, list)]
    else:
        held = configparser.ConfigParser(interpolation=None, strict=False)
        held.read_string(_text(path))
        lines = [line for name in wanted for line in held.get(f"testenv:{name}", "commands", fallback="").splitlines()]
    filled = (re.sub(r"\{posargs(?::([^{}]*))?\}", lambda m: _quoted(asked.rest) or m.group(1) or "", line) for line in lines)
    yield Task("\n".join(re.sub(r"\{[^{}]*\}", _MADE, line) for line in filled), asked.folder_of(path))


# ── Rake ──────────────────────────────────────────────────────────────────

_RAKE_TASK = re.compile(r"([ \t]*+)(?:multi)?task\b[ \t]*+(?:\([ \t]*+)?[:'\"]?([\w-]++)([^\n]*+)")
_RAKE_NAMESPACE = re.compile(r"([ \t]*+)namespace\b[ \t]*+(?:\([ \t]*+)?[:'\"]?([\w-]++)")
_RAKE_ENDS = re.compile(r"[ \t]*(?:desc|namespace|def)\b")
_RUBY_FUNCTION = re.compile(r"([ \t]*)def[ \t]+(?:self\.)?(\w+)")


def _rake_blocks(text: str) -> tuple[dict[str, list[tuple[str, str]]], dict[str, str]]:
    """A Rakefile's tasks, by their whole names, each as its first line and its code, and the functions it defines."""
    found, functions = dict[str, list[tuple[str, str]]](), dict[str, str]()
    spaces: list[tuple[int, str]] = []
    keep: Callable[[str], None] | None = None
    held: list[str] = []
    for line in [*text.splitlines(), "desc"]:
        task, space, function = _RAKE_TASK.match(line), _RAKE_NAMESPACE.match(line), _RUBY_FUNCTION.match(line)
        if task or space or _RAKE_ENDS.match(line):
            if keep is not None:
                keep("\n".join(held))
            keep, held = None, []
        if (opens := task or space) is not None:
            while spaces and spaces[-1][0] >= len(opens.group(1)):
                spaces.pop()
        if space is not None:
            spaces.append((len(space.group(1)), space.group(2)))
        elif task is not None:
            name = ":".join([*(s for _, s in spaces), task.group(2)])
            keep = functools.partial(lambda n, first, code: found.setdefault(n, []).append((first, code)), name, task.group(3))
        elif function is not None:
            keep = functools.partial(functions.__setitem__, function.group(2))
        held.append(line)
    return found, functions


def _from_rakefiles(asked: _Asked) -> Iterator[Task]:
    """What Rake's tasks run: the code in each, with that of the tasks they need and the functions they name."""
    path = asked.nearest(*_TASK_FILES["rake"])
    if path is None:
        return
    base = path.parent
    paths = [path, *(base / f for f in files_matching(files_under(base), "**/*.rake"))]
    found, functions = dict[str, list[tuple[str, str, str]]](), dict[str, str]()
    for one in paths:
        blocks, defined = _rake_blocks(_text(one))
        functions |= defined
        for name, held in blocks.items():
            found.setdefault(name, []).extend((os.path.relpath(one, base).replace(os.sep, "/"), first, code) for first, code in held)
    todo, seen = [n.partition("[")[0] for n in asked.names] or ["default"], set[str]()
    for name in todo:
        spaces = name.split(":")[:-1]
        for _, first, _ in found.get(name, ()) if name not in seen else ():
            needs = first.partition("=>")[2] or (first if first.startswith(":") else "")
            for need in re.findall(r"[:'\"]([\w-]+(?::[\w-]+)*)", needs):
                todo += [n for deep in range(len(spaces), -1, -1) if (n := ":".join([*spaces[:deep], need])) in found][:1]
        if name not in seen:
            for file, _, code in found.get(name, ()):
                words = set(re.findall(r"\w+", code))
                used = "\n".join(held for called, held in functions.items() if called in words)
                yield Task(folder=asked.folder(base), code=((f"{file.removesuffix('.rake')}.rb", f"{code}\n{used}"),))
        seen.add(name)


def _from_procfile(asked: _Asked) -> Iterator[Task]:
    """The programs a Procfile starts, all of them or those named: `honcho start web`."""
    path = asked.nearest("Procfile")
    for name, command in re.findall(r"^([\w-]+):[ \t]*(\S.*)$", _text(path), re.M) if path is not None else ():
        if not asked.names or name in asked.names:
            yield Task(command, folder=asked.folder(path.parent))


# ── Taskfiles ─────────────────────────────────────────────────────────────

_TEMPLATE = re.compile(
    r"\{\{(?:-?[ \t]*+\.([A-Za-z_]\w*+)[ \t]*+(?:\|[ \t]*+default[ \t]++(?:\"([^\"{}]*+)\"|'([^'{}]*+)'|([\w./:-]+?))[ \t]*+)?-?\}\}|[^{}]*+\}\})")
#: What a Taskfile's own names for a folder come to where it is read.
_TASK_PLACES = {"ROOT_DIR": ".", "TASKFILE_DIR": ".", "USER_WORKING_DIR": ".", "TASK_EXE": "task"}


@dataclass(frozen=True)
class _YamlTask:
    """One task of a Taskfile: what its file says of it, the folder it runs in, the names before its own and the values its file sets."""

    held: object
    folder: str
    space: str
    values: Mapping[str, str]
    exports: str


class _Taskfile:
    """A Taskfile's tasks, with those of the files it includes under the names it gives them."""

    def __init__(self, path: Path) -> None:
        self.tasks: dict[str, _YamlTask] = {}
        self.unread = False
        #: What has run, each task with the values it is given, so that one that many others need is read once.
        self.done: set[tuple[str, frozenset[tuple[str, str]]]] = set()
        self._read(path, space="", folder="", values={}, inside=())

    def _read(self, path: Path, *, space: str, folder: str, values: Mapping[str, str], inside: tuple[Path, ...]) -> None:
        tree = safe_load_cached(_text(path))
        if not isinstance(tree, dict):
            raise ValueError("a Taskfile holds a mapping")
        values = {**_task_values(tree.get("vars"), values), **values}
        exports = _exports(_task_values(tree.get("env"), values))
        for name, held in _under(tree, "tasks").items():
            task = _YamlTask(held, folder, space, values, exports)
            aliases = _list(held.get("aliases")) if isinstance(held, dict) else []
            self.tasks |= {f"{space}{one}": task for one in (name, *aliases)}
        for name, held in _under(tree, "includes").items():
            given = held if isinstance(held, dict) else {"taskfile": held}
            at = Path(os.path.normpath(path.parent / _filled(str(given.get("taskfile", "")), values)))
            found = at if _is_file(at) else next((p for n in _TASK_FILES["task"] if _is_file(p := at / n)), None)
            if found is None or found in inside:
                self.unread |= found is None and not given.get("optional")
                continue
            under = posixpath.join(folder, _filled(str(given.get("dir", "")), values))
            for one in ("",) if given.get("flatten") else (f"{name}:", *(f"{a}:" for a in _list(given.get("aliases")))):
                self._read(found, space=space + one, folder=under, values=_task_values(given.get("vars"), values), inside=(*inside, path))

    def run(self, name: str, given: Mapping[str, str], *, inside: tuple[str, ...] = ()) -> Iterator[Task]:
        """What a task runs, with the tasks it needs before its own commands."""
        task = self.tasks.get(name) or next((t for n, t in self.tasks.items() if "*" in n and fnmatch.fnmatch(name, n)), None)
        if task is None:
            if self.unread:
                yield Task(unread=_NOT_THERE)
            return
        if name in inside or (name, frozenset(given.items())) in self.done:
            return
        self.done.add((name, frozenset(given.items())))
        held = task.held if isinstance(task.held, dict) else {"cmds": task.held}
        values = {**task.values, **_TASK_PLACES, "TASK": name}
        values = {**_task_values(held.get("vars"), {**values, **given}), **{k: v for k, v in values.items() if k not in _under(held, "vars")}, **given}
        folder = posixpath.join(task.folder, _filled(str(held.get("dir") or ""), values))
        exports = task.exports + _exports(_task_values(held.get("env"), values))
        for one in (*_list(held.get("deps")), *_list(held.get("cmds")), *_list(held.get("cmd"))):
            is_need = one in _list(held.get("deps"))
            one = {"task": one} if is_need and isinstance(one, str) else one
            if isinstance(one, dict) and isinstance(one.get("defer"), dict):
                one = one["defer"]
            loop = one.get("for") if isinstance(one, dict) else None
            items = [str(i) for i in loop] if isinstance(loop, list) else [_MADE] if loop is not None else [""]
            for item in items:
                now = {**values, "ITEM": item} if item else values
                if isinstance(one, dict) and one.get("task"):
                    named = _filled(str(one["task"]), now)
                    called = named[1:] if named.startswith(":") else f"{task.space}{named}"
                    more = _task_values(one.get("vars"), now)
                    yield from self.run(called if called in self.tasks else named, {k: v for k, v in {**given, **more}.items() if k in more or k == "CLI_ARGS"},
                                        inside=(*inside, name))
                else:
                    said = one.get("cmd") or one.get("defer") if isinstance(one, dict) else one
                    yield from _apart([_filled(str(said), now)], folder=folder, exports=exports) if said else ()


def _task_values(held: object, known: Mapping[str, str]) -> dict[str, str]:
    """The values that a Taskfile's `vars` or `env` sets, with `$(...)` for one a command gives."""
    out: dict[str, str] = {}
    for name, value in held.items() if isinstance(held, dict) else ():
        command = value.get("sh") if isinstance(value, dict) else None
        if command is not None or not isinstance(value, (dict, list)):
            out[str(name)] = f"$({_filled(str(command), {**known, **out})})" if command is not None else _filled("" if value is None else str(value), {**known, **out})
    return out


def _filled(text: str, values: Mapping[str, str]) -> str:
    """A Taskfile's text with its values in place. Both parts of an `if` stay, and a value nothing sets stays as a variable."""
    def put(found: re.Match[str]) -> str:
        name = found.group(1)
        if name is None:
            return "" if re.match(r"\{\{-?[ \t]*(?:if|else|end|range|with)\b", found.group()) else _MADE
        default = next((g for g in found.groups()[1:] if g is not None), None)
        return values.get(name) or (default if default is not None else values.get(name, f"${name}"))

    return _TEMPLATE.sub(put, text)[:_LINE_CHARS]


def _from_taskfile(asked: _Asked) -> Iterator[Task]:
    path = asked.nearest(*_TASK_FILES["task"])
    if path is None:
        return
    given = {m.group(1): m.group(2) for w in asked.before if (m := _ASSIGNED.fullmatch(w))} | {"CLI_ARGS": _quoted(asked.rest)}
    read = _Taskfile(path)
    for name in asked.names or ["default"]:
        yield from (replace(t, folder=posixpath.join(asked.folder_of(path), t.folder)) for t in read.run(name, given))


# ── Package scripts ───────────────────────────────────────────────────────

_WORKSPACE_FLAGS = frozenset({"-w", "--workspace", "--filter", "-F", "--scope"})
_ALL_WORKSPACES = frozenset({"-r", "--recursive", "--workspaces", "-ws"})
#: The scripts that a package program's own commands run too.
_INSTALLS = ("preinstall", "install", "postinstall", "prepublish", "preprepare", "prepare", "postprepare")
_HOOKS = {"version": ("preversion", "version", "postversion"), "pack": ("prepack", "prepare", "postpack")}


def _from_packages(asked: _Asked) -> Iterator[Task]:
    """A package script's commands, from the folder it runs in or the packages of a repository it names."""
    # pnpm's `-w` is the repository's own package.
    args = [a for a in asked.words if asked.verb != "pnpm" or a not in ("-w", "--workspace-root")]
    flag = next((i for i, a in enumerate(args) if a.partition("=")[0] in _WORKSPACE_FLAGS), None)
    which = "" if flag is None else args[flag].partition("=")[2] or next(iter(args[flag + 1:flag + 2]), "")
    if asked.verb == "yarn" and args[:1] == ["workspace"]:
        which, args = "".join(args[1:2]), args[2:]
    elif flag is not None:
        args = [*args[:flag], *args[flag + (1 if "=" in args[flag] else 2):]]
    many = asked.verb in WORKSPACE_PROGRAMS or bool(_ALL_WORKSPACES & set(args)) or args[:1] == ["workspaces"]
    asked = replace(asked, args=tuple(a for a in args if a not in ("workspaces", "foreach")))
    if asked.verb == "lerna" and asked.operands[:1] == ["exec"]:
        yield from (Task(_quoted(asked.rest), folder) for folder, _ in _packages(asked.place, which))
        return
    if asked.verb == "nx":
        yield from _from_nx(asked)
        return
    if which or many:
        base = p.parent if asked.verb == "turbo" and (p := asked.nearest("turbo.json", "turbo.jsonc")) is not None else asked.place
        names = [n for name in asked.names for n in name.split(",")] if many and asked.verb in WORKSPACE_PROGRAMS else asked.names[:1]
        words = {n: asked.rest if asked.verb in WORKSPACE_PROGRAMS else asked.after(n) for n in names}
        needed = _needed_by(base, names)
        for folder, package in _packages(base, which):
            for name in needed:
                yield from _package_script(package, name, words.get(name, ()), folder=asked.folder(base / folder))
        if _is_file(path := base / "package.json"):  # Turbo runs the repository's own as `//#deploy`.
            for name in needed:
                if name.startswith("//#"):
                    yield from _package_script(_parsed(path), name[3:], (), folder=asked.folder(base))
        return
    path = asked.nearest("package.json")
    if path is None:
        return
    package, folder = _parsed(path), asked.folder_of(path)
    name = next(iter(asked.names), "")
    if name in ("", "install", "i", "ci") and len(asked.names) < 2 and not ({"--ignore-scripts"} & set(args)) and (name or asked.verb == "yarn"):
        yield from (Task(c, folder) for c in _scripts(package, _INSTALLS))
    elif name in _HOOKS and "run" not in asked.operands:
        yield from (Task(c, folder) for c in _scripts(package, _HOOKS[name]))
    else:
        yield from _package_script(package, "test" if name == "t" and "run" not in asked.operands else name, asked.after(name), folder=folder)


def _packages(base: Path, which: str) -> list[tuple[str, dict[str, object]]]:
    """A repository's packages, by their folders: those a filter names, or all of them when it names none here."""
    plain = which.strip("./").replace("...", "")
    found, wanted = list[tuple[str, dict[str, object]]](), list[tuple[str, dict[str, object]]]()
    for name in files_matching(files_under(base), "{*,*/*,*/*/*}/package.json"):
        package, folder = _parsed(base / name), name.removesuffix("/package.json")
        called = str(package.get("name", ""))
        found.append((folder, package))
        if plain and (fnmatch.fnmatch(called, plain) or called.rpartition("/")[2] == plain or fnmatch.fnmatch(folder, plain)):
            wanted.append((folder, package))
    return wanted or (found if not plain or re.search(r"[\[\]{}!^]|\.\.\.", which) else [])


def _needed_by(base: Path, names: Sequence[str]) -> list[str]:
    """Some tasks of a repository with those that `turbo.json` says they need."""
    tables = [held for file in ("turbo.json", "turbo.jsonc") if _is_file(base / file) for tree in [_parsed(base / file)]
              for held in (_under(tree, "tasks") or _under(tree, "pipeline"),)]
    todo = list(names)
    for name in todo:
        todo += [f"//#{name}" for t in tables if f"//#{name}" in t and f"//#{name}" not in todo]
        for table in tables:
            for key in (k for k in table if k == name or k.endswith(f"#{name}")):
                for need in map(str, _list(_under(table, key).get("dependsOn"))):
                    plain = need if need.startswith("//#") else need.lstrip("^").rpartition("#")[2]
                    todo += [plain] if plain not in todo and not plain.startswith("$") else []
    return todo


def _scripts(package: Mapping[str, object], names: Iterable[str]) -> Iterator[str]:
    """The commands of those of some scripts that a package has."""
    scripts = _under(package, "scripts")
    yield from (str(scripts[n]) for n in names if n in scripts)


def _package_script(package: Mapping[str, object], name: str, words: Sequence[str], *, folder: str) -> Iterator[Task]:
    """What a package script runs, with the words the command gives it at its end."""
    scripts = _under(package, "scripts")
    picked = [name] if name in scripts else fnmatch.filter(scripts, name.replace("**", "*")) if "*" in name else []
    given = f" {_quoted(words)}" if words else ""
    for one in picked:
        yield Task("\n".join(f"{scripts[key]}{given if key == one else ''}" for key in (f"pre{one}", one, f"post{one}") if key in scripts), folder)


def _from_nx(asked: _Asked) -> Iterator[Task]:
    """What Nx's targets run, from each project's `project.json` or its package scripts."""
    base = p.parent if (p := asked.nearest("nx.json")) is not None else asked.place
    how = next(iter(asked.operands), "")
    configured, which = "", ""
    if how in ("run-many", "affected"):
        targets, taken = list[str](), False
        for word in asked.before:
            flag, _, value = word.partition("=")
            taken = flag in ("-t", "--target", "--targets") and not value or taken and not word.startswith("-")
            targets += [value] if value and flag in ("-t", "--target", "--targets") else [word] if taken and not word.startswith("-") else []
        names, words = [n for t in targets for n in t.split(",") if n], asked.rest
    elif how == "run":
        spec = next(iter(asked.names), "")
        which, _, name = spec.partition(":")
        name, _, configured = name.partition(":")
        names, words = [name], asked.after(spec)
    else:
        names, which, words = asked.names[:1], "".join(asked.names[1:2]), asked.after(asked.names[-1]) if asked.names else []
    defaults = _under(_parsed(base / "nx.json"), "targetDefaults") if _is_file(base / "nx.json") else {}
    projects: dict[str, tuple[dict[str, object], dict[str, object]]] = {}
    for file in files_matching(files_under(base), "{,*/,*/*/,*/*/*/}{package,project}.json"):
        folder, _, kind = file.rpartition("/")
        projects.setdefault(folder, ({}, {}))[kind == "project.json"].update(_parsed(base / file))
    for folder, (package, project) in projects.items():
        called = str(project.get("name") or package.get("name") or posixpath.basename(folder))
        if which and which not in (called, called.rpartition("/")[2], folder):
            continue
        targets_here = _under(package, "nx", "targets") | _under(project, "targets")
        todo = list(names)
        for name in todo:
            given = _under(defaults, name) | _under(targets_here, name)
            for need in _list(given.get("dependsOn")):
                plain = str(need.get("target", "") if isinstance(need, dict) else need).lstrip("^").rpartition(":")[2]
                todo += [plain] if plain and plain not in todo else []
            handed = words if name in names else ()
            if name not in targets_here:
                yield from _package_script(package, name, handed, folder=asked.folder(base / folder))
                continue
            options = _under(given, "options") | _under(given, "configurations", configured or str(given.get("defaultConfiguration", "")))
            commands = [str(c.get("command", "") if isinstance(c, dict) else c) for key in ("command", "commands") for c in _list(options.get(key) or given.get(key))]
            fixed = " ".join(map(str, _list(options.get("args"))))
            root = folder or "."
            for command in commands:
                filled = re.sub(r"\{args\.[\w-]+\}", _MADE, command.replace("{projectRoot}", root).replace("{projectName}", called))
                yield Task(f"{_exports(options.get('env'))}{filled} {fixed} {_quoted(handed)}".strip(),
                           asked.folder(base / str(options.get("cwd") or "").replace("{projectRoot}", root)))
            if "script" in options or str(given.get("executor", "")) == "nx:run-script":
                yield from _package_script(package, str(options.get("script") or name), handed, folder=asked.folder(base / folder))
            elif not commands and given.get("executor") and not _is_local_work(name):
                yield Task(unread="The check can't tell what the program that this task names does.")


# ── just ──────────────────────────────────────────────────────────────────

_JUST_FILES = ("justfile", "Justfile", ".justfile", "JUSTFILE")
_JUST_STRING = r"'[^'\n]*'|\"(?:\\.|[^\"\\\n])*+\""
_JUST_RECIPE = re.compile(rf"^@?([\w-]+)((?:[ \t](?:[^\n:'\"]|{_JUST_STRING}|::)*+)?):(?!=)([^\n]*)\n((?:[ \t][^\n]*\n?|\n)*+)", re.M)
_JUST_VALUE = re.compile(r"^(export[ \t]+)?([\w-]+)[ \t]*:=[ \t]*([^\n]*)", re.M)
_JUST_IMPORT = re.compile(r"^import(\??)[ \t]+['\"]([^'\"\n]+)['\"][^\n]*$", re.M)
_JUST_MODULE = re.compile(r"^mod(\??)[ \t]+([\w-]+)(?:[ \t]+['\"]([^'\"\n]+)['\"])?", re.M)
_JUST_NEED = re.compile(rf"\(([\w:-]++)((?:[^()'\"]|{_JUST_STRING})*+)\)|([\w:-]+)")
_JUST_FOLDER = re.compile(r"^\[[^\]\n]*working-directory:[ \t]*['\"]([^'\"\n]+)['\"][^\]\n]*\][ \t]*\n(?:\[[^\n]*\n|#[^\n]*\n)*@?([\w-]+)", re.M)
_JUST_FILLED = re.compile(r"\{\{((?:[^{}'\"]|" + _JUST_STRING + r")*+)\}\}")
_JUST_PLACES = {"just_executable": "just", "justfile_directory": ".", "invocation_directory": ".", "source_directory": "."}


class _Justfile:
    """A justfile's recipes, with those of the files it imports."""

    def __init__(self, path: Path, *, settings: Mapping[str, str]) -> None:
        self.path, self.unread = path, False
        #: What has run, each recipe with its words, so that one that many others need is read once.
        self.done: set[tuple[str, tuple[str, ...]]] = set()
        text = self._with_imports(path, inside=())
        self.values: dict[str, str] = {}
        for _, name, held in _JUST_VALUE.findall(text):
            self.values[name] = settings.get(name, self.value(held))
        self.exports = _exports({name: self.values[name] for export, name, _ in _JUST_VALUE.findall(text) if export})
        self.recipes = {m.group(1): m for m in _JUST_RECIPE.finditer(text)}
        self.recipes |= {a: self.recipes[b] for a, b in re.findall(r"^alias[ \t]+([\w-]+)[ \t]*:=[ \t]*([\w-]+)", text, re.M) if b in self.recipes}
        self.folders = {name: folder for folder, name in _JUST_FOLDER.findall(text)}
        self.by_place = re.search(r"^set[ \t]+positional-arguments(?![ \t]*:=[ \t]*false)", text, re.M) is not None
        self.modules = {name: (at, optional) for optional, name, at in _JUST_MODULE.findall(text)}

    def _with_imports(self, path: Path, *, inside: tuple[Path, ...]) -> str:
        def held(found: re.Match[str]) -> str:
            at = Path(os.path.normpath(path.parent / found.group(2)))
            if _is_file(at) and at not in inside:
                return self._with_imports(at, inside=(*inside, path))
            self.unread |= not _is_file(at) and not found.group(1)
            return ""

        # A line that ends in a backslash goes on.
        return re.sub(r"\\\n[ \t]*", " ", _JUST_IMPORT.sub(held, _text(path)))

    def value(self, said: str, given: Mapping[str, str] | None = None) -> str:
        """What an expression comes to: texts and values joined by `+` or `/`, a command, or a variable for what `just` works out."""
        known, out = {**self.values, **(given or {})}, ""
        for found in re.finditer(rf"({_JUST_STRING})|`([^`\n]*)`|(/)|([A-Za-z_][\w-]*)([ \t]*\([^()\n]*\))?|#.*", said):
            string, command, slash, name, called = found.groups()
            if string:
                out += string[1:-1] if string[0] == "'" else re.sub(r"\\(.)", r"\1", string[1:-1])
            elif command is not None:
                out += f"$({command})"
            elif slash:
                out += "/"
            elif called and name.startswith("env"):
                out += f"${{{''.join(re.findall(r'[A-Za-z_]+', called)[:1])}}}"
            elif name:
                out += _JUST_PLACES.get(name, _MADE) if called else known.get(name, f"${name}")
        return out[:_LINE_CHARS]

    def module(self, name: str) -> Path | None:
        """The justfile of a module this one names."""
        if name not in self.modules:
            return None
        at, optional = self.modules[name]
        base = self.path.parent
        places = [base / at, *(base / at / n for n in ("mod.just", *_JUST_FILES))] if at else [base / f"{name}.just", *(base / name / n for n in ("mod.just", *_JUST_FILES))]
        found = next((p for p in places if _is_file(p)), None)
        self.unread |= found is None and not optional
        return found

    def run(self, name: str, words: Sequence[str], *, inside: tuple[str, ...] = ()) -> Iterator[Task]:
        """What a recipe runs with its arguments, after those it needs."""
        if name not in self.recipes or name in inside or (name, tuple(words)) in self.done:
            return
        self.done.add((name, tuple(words)))
        _, parameters, needs, body = self.recipes[name].groups()
        given = self._given(parameters, words)
        for need in _JUST_NEED.finditer(re.sub(r"(?:^|[ \t])#.*", "", needs)):
            handed = [self.value(m.group(), given) for m in re.finditer(rf"{_JUST_STRING}|[\w-]+", need.group(2) or "")]
            yield from self.run(need.group(1) or need.group(3), handed, inside=(*inside, name))
        text = _JUST_FILLED.sub(lambda m: self.value(m.group(1), given), body)
        if self.by_place:
            text = re.sub(r"\"\$@\"|\$@|\$\*", lambda _: _quoted(words), text)
            text = re.sub(r"\$(\d)", lambda m: words[int(m.group(1)) - 1] if 0 < int(m.group(1)) <= len(words) else "", text)
        exports = self.exports + _exports({p[1:]: given[p[1:]] for p in re.findall(r"\$[\w-]+", parameters) if p[1:] in given})
        lines, folder = text.splitlines(), self.folders.get(name, "")
        first = next((line.strip() for line in lines if line.strip()), "")
        if first.startswith("#!"):  # The whole recipe is one script, in the language its first line names.
            by = "python3" if "python" in first else next((p for p in ("node", "ruby", "bash", "zsh") if p in first), "sh")
            indent = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
            yield Task("\n".join([f"{exports}{by} <<'RECIPE'", *(line[indent:] for line in lines), "RECIPE"]), folder)
        else:
            yield from _apart((line.strip().lstrip("@-") for line in lines if line.strip()), folder=folder, exports=exports)

    def _given(self, parameters: str, words: Sequence[str]) -> dict[str, str]:
        """What each of a recipe's parameters holds."""
        out: dict[str, str] = {}
        for i, found in enumerate(re.finditer(rf"([*+]?)\$?([\w-]+)(?:[ \t]*=[ \t]*({_JUST_STRING}|`[^`\n]*`|\([^()\n]*\)|[^\s'\"]+))?", parameters)):
            star, name, default = found.groups()
            if words[i:]:
                out[name] = _quoted(words[i:]) if star else words[i]
            else:
                out[name] = self.value(default, out) if default else "" if star == "*" else f"${name}"
        return out

    def takes(self, name: str, words: Sequence[str]) -> int:
        """How many of the words after a recipe's name are its own."""
        parameters = self.recipes[name].group(2) if name in self.recipes else ""
        plain = re.sub(_JUST_STRING, "", parameters)
        return len(words) if re.search(r"[*+]", plain) else min(len(words), len(re.findall(r"(?:^|[ \t])\$?[\w-]+", plain)))


def _from_justfile(asked: _Asked) -> Iterator[Task]:
    words = [w for w in asked.words if w != "--"]
    settings = {m.group(1): m.group(2) for w in words if (m := _ASSIGNED.fullmatch(w))}
    for i, word in enumerate(words):
        settings |= {words[i + 1]: words[i + 2]} if word == "--set" and i + 2 < len(words) else {}
    # What follows the first recipe's name is a recipe's or its argument, whatever it looks like.
    first = next(iter(asked.names), "")
    words = words[words.index(first):] if first else []
    path = asked.nearest(*_JUST_FILES)
    if "/" in first and not asked.file:  # `just web/deploy` runs `deploy` from the folder `web`.
        folder, _, name = first.rpartition("/")
        path, words = next((p for n in _JUST_FILES if _is_file(p := asked.place / folder / n)), None), [name, *words[1:]] if name else words[1:]
    if path is None:
        if "/" in first:
            yield Task(unread=_NOT_THERE)
        return
    read = _Justfile(path, settings=settings)
    words = words or list(read.recipes)[:1]
    while words:
        name, words = words[0], words[1:]
        now = read
        for part in name.split("::")[:-1] if "::" in name else [name] if name not in read.recipes and name in read.modules else []:
            at = now.module(part)
            if at is None:
                break
            now = _Justfile(at, settings=settings)
            name, words = (name.partition("::")[2], words) if "::" in name else (words[0], words[1:]) if words else (next(iter(now.recipes), ""), [])
        if name not in now.recipes:
            if read.unread or now.unread:
                yield Task(unread=_NOT_THERE)
            return  # `just` runs nothing when a name isn't one of its recipes.
        taken = now.takes(name, words)
        yield from (replace(t, folder=posixpath.join(asked.folder_of(now.path), t.folder)) for t in now.run(name, words[:taken]))
        words = words[taken:]


# ── make ──────────────────────────────────────────────────────────────────

_SETTING = re.compile(r"^(export[ \t]+)?([A-Za-z_][\w.-]*)[ \t]*(\?|:{1,3}|\+)?=[ \t]*(.*)$", re.M)
_ASSIGNED = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
_TARGET_SETTING = re.compile(r"[ \t]*(?:(?:export|private)[ \t]+)*([A-Za-z_][\w.-]*)[ \t]*(?:\?|:{1,3}|\+)?=[ \t]*(.*)")
_DEFINED = re.compile(r"^define[ \t]+([\w.-]+)[^\n]*\n((?:(?!endef\b|define\b)[^\n]*\n)*+)endef\b[^\n]*$", re.M)
_VALUE = re.compile(r"\$[({]([\w.-]+)[)}]")
_SUBST = re.compile(r"\$\(subst ([^,()]*),([^,()]*),([^()]*)\)")
_CALL = re.compile(r"\$[({]call[ \t]+([\w.-]+)((?:,[^(){}]*)?)[)}]")
#: A program that make finds by asking a shell where it is, and any other command make runs.
_FOUND_BY_SHELL = re.compile(r"\$\(shell[ \t]+(?:which|command[ \t]+-v|type[ \t]+-p)[ \t]+([\w./-]++)[^()]*+\)")
_BY_SHELL = re.compile(r"\$\(shell[ \t]++([^()]*+)\)")
#: The most ways a line's variables are read in.
_MOST_WAYS = 8
#: A line that picks one of two parts of a makefile. Both parts count.
_CONDITION = re.compile(r"^[ \t]*(?:ifn?(?:eq|def)\b|else\b(?=[ \t]*(?:$|if))|endif\b)[^\n]*$", re.M)
_INCLUDE = re.compile(r"^([-s]?)include[ \t]+([^\n#]+)$", re.M)
_EXPORTS = re.compile(r"^export(?:[ \t]++([\w.-]++(?:[ \t]++[\w.-]++)*+))?[ \t]*+$", re.M)
#: What make itself sets, for a makefile that doesn't.
_MAKES_OWN = {"MAKE": "make", "CURDIR": ".", "PWD": ".", "SHELL": "sh", "CC": "cc", "CXX": "c++", "RM": "rm -f", "MAKEFLAGS": ""}


def _from_makefile(asked: _Asked) -> Iterator[Task]:
    path = next((p for n in ([asked.file] if asked.file else ["GNUmakefile", "makefile", "Makefile"]) if _is_file(p := asked.place / n)), None)
    if path is None:
        return
    missing: list[str] = []
    text = _with_included(_text(path), asked.place, given=asked.words, env=asked.env, missing=missing, read=set())
    names = [n for n in asked.operands if not n.isdigit()]
    yield from _make_commands(text, names, given=asked.words, env=asked.env, whole=not missing)


def _with_included(text: str, folder: Path, *, given: Sequence[str], env: Mapping[str, str], missing: list[str], read: set[Path]) -> str:
    """A makefile with each file it includes in its place, once (`read`), and those that aren't there or that it names as it runs in `missing`."""
    values = _make_values(text, given, env)

    def held(found: re.Match[str]) -> str:
        named = re.sub(r"\$\(wildcard[ \t]++([^()]*+)\)", r"\1", _make_line(found.group(2), values))
        texts = []
        for name in named.split():
            paths = [folder / f for f in files_matching(files_under(folder), name)] if "*" in name else [folder / name]
            for path in (p for p in paths if p not in read):
                read.add(path)
                try:
                    texts.append(_with_included(_text(path), folder, given=given, env=env, missing=missing, read=read))
                except (OSError, UnicodeDecodeError):
                    # A file for `.env` settings, or one a build makes, names no target.
                    missing.extend([name] if not found.group(1) and not re.search(r"\.(?:env|d|dep)\b|(?:^|/)\.", name) else [])
        return "\n".join(texts) or found.group()

    return _INCLUDE.sub(held, text)


def _make_values(text: str, given: Sequence[str], env: Mapping[str, str]) -> dict[str, str]:
    """A makefile's variables, as its text sets them and the command that runs
    it does. One it sets twice, as under an `ifdef`, may have either value."""
    found = list(_SETTING.finditer(text))
    times = collections.Counter(m.group(2) for m in found)
    set_there = {m.group(2): m.group(4).strip() for m in found if times[m.group(2)] == 1 and m.group(3) != "+"}
    set_there |= {m.group(2): env[m.group(2)] for m in found if m.group(3) == "?" and m.group(2) in env}
    return set_there | {m.group(1): m.group(2) for word in given if (m := _ASSIGNED.fullmatch(word))}


def _set_in_branches(text: str) -> dict[str, list[str]]:
    """The values of each variable a makefile sets more than once, as in both parts of an `ifdef`."""
    out: dict[str, list[str]] = {}
    grown = {m.group(2) for m in _SETTING.finditer(text) if m.group(3) == "+"}
    for found in _SETTING.finditer(text):
        if found.group(2) not in grown:
            out.setdefault(found.group(2), []).append(found.group(4).strip())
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
        filled = _VALUE.sub(lambda m: values.get(m.group(1), _MAKES_OWN.get(m.group(1), f"${m.group(1)}")), _CALL.sub(called, line))
        filled = _FOUND_BY_SHELL.sub(r"\1", _SUBST.sub(lambda m: m.group(3).replace(m.group(1), m.group(2)), filled))
        if filled == line or len(filled) > _LINE_CHARS:
            break
        line = filled
    return _BY_SHELL.sub(r"$(\1)", line).replace("$$", "$")


def _make_commands(text: str, names: Sequence[str], *, given: Sequence[str], env: Mapping[str, str], whole: bool) -> Iterator[Task]:
    """The commands of the targets `make` builds, with those of the targets they need."""
    text = re.sub(r"\\\n[ \t]*", " ", text)
    defined = {m.group(1): m.group(2).rstrip("\n") for m in _DEFINED.finditer(text)}
    text = _CONDITION.sub("\t", _DEFINED.sub("", text))
    values = defined | _make_values(text, given, env)
    several = {name: held for name, held in _set_in_branches(text).items() if name not in values}
    text = re.sub(r"^\$[({][\w.-]+[)}](?=[^\n:=]*:(?!=))", lambda m: _make_line(m.group(), values), text, flags=re.M)
    # A rule's own line may end in a comment, such as the help text after `##`, and one may stand among a recipe's lines.
    rules = [(m.group(1).split(), re.sub(r"(^|[ \t])#.*", "", m.group(2)), m.group(3)) for m in re.finditer(
        r"^([\w.%/-][\w.%/ -]*):{1,2}(?![=:])([^\n]*)\n((?:\t[^\n]*\n?|[ ]*\n|#[^\n]*\n)*+)", text, re.M)]
    goal = values.get(".DEFAULT_GOAL") or next(iter(re.findall(r"^\.DEFAULT_GOAL[ \t]*:?=[ \t]*(\S+)", text, re.M)), None)
    first = goal or next((t for targets, _, _ in rules for t in targets if not t.startswith(".") and "%" not in t), None)
    exports = _made_exports(text, values, given)
    todo = list(names) or ([first] if first else [])
    seen = set(todo)
    lines: list[str] = []
    for target in todo:
        if len(todo) > _MOST_TARGETS:
            yield Task(unread=_UNREADABLE)
            break
        fits = [r for r in rules if target in r[0]] or [
            r for r in rules if any("%" in t and re.fullmatch(re.escape(t).replace("%", ".+"), target) for t in r[0])]
        if not fits and target in names and (not whole or re.search(r"\$\(eval\b|^\$[({]", text, re.M)):
            yield Task(unread=_NOT_THERE)
        own = {m.group(1): m.group(2).strip() for _, needs, _ in fits if (m := _TARGET_SETTING.fullmatch(needs))
               and not any(word.startswith(f"{m.group(1)}=") for word in given)}
        for _, needs, recipe in fits:
            needs, _, inline = ("", "", "") if _TARGET_SETTING.fullmatch(needs) else needs.partition(";")
            wanted = [name for name in _make_line(needs, values).split() if name not in seen]
            todo += wanted
            seen |= set(wanted)
            for line in (inline, *(part for part in recipe.splitlines() if part.startswith("\t"))):
                for either in _either(line, several):
                    # A recipe's `@`, `-` and `+` are make's own.
                    filled = _make_line(line.strip().lstrip("@+-").strip(), {**values, **either, **own, "@": target})
                    lines += [part.strip().lstrip("@+-").strip() for part in filled.splitlines()]
    yield from _apart(filter(None, lines), folder="", exports=exports)


def _made_exports(text: str, values: Mapping[str, str], given: Sequence[str]) -> str:
    """The settings a makefile hands its recipes: those it exports, and those the command sets."""
    exported = [m.group(1) for m in _EXPORTS.finditer(text)]
    # A bare `export` hands on every setting.
    named = {m.group(2) for m in _SETTING.finditer(text) if m.group(1) or None in exported} | {m.group(1) for w in given if (m := _ASSIGNED.fullmatch(w))}
    named.update(*(names.split() for names in exported if names))
    return _exports({n: _make_line(values[n], values) for n in sorted(named) if n in values and re.fullmatch(r"[A-Za-z_]\w*", n)})


_READERS: dict[str, Callable[[_Asked], Iterator[Task]]] = {
    "just": _from_justfile, "task": _from_taskfile, "rake": _from_rakefiles, "tox": _from_tox,
    **dict.fromkeys(MAKE_PROGRAMS, _from_makefile), **dict.fromkeys(PACKAGE_PROGRAMS | WORKSPACE_PROGRAMS, _from_packages),
    **dict.fromkeys(("invoke", "inv", "fab", "nox", "doit"), _from_python),
    **dict.fromkeys(("honcho", "foreman", "overmind"), _from_procfile),
    **dict.fromkeys(("deno", "mise", "pixi", "poe", "pdm", "hatch", "rye", "pipenv", "composer"), _from_tables),
}
