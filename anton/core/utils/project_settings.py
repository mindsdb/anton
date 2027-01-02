"""What a project's own settings say of its database and its mail: whether
they stay on this computer.

`python manage.py migrate` and `db.session.commit()` name no server. Django's
settings, an `alembic.ini`, a `knexfile.js` or a `database.yml` does. A
setting that comes from the environment has the value the command gives it, or
its default, and one with neither is unknown.
"""

from __future__ import annotations

import ast
import functools
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

import yaml

from anton.core.utils.other_code import less_comments
from anton.core.utils.sender_programs import alembic_address, alembic_files, names_this_computer
from anton.core.utils.script_runs import called_name, last_name
from anton.core.utils.yaml_cache import safe_load_cached

#: Where a database is: here, elsewhere or unknown. None when the settings name none.
Address = str | None

_ENVIRONMENT_CALLS = frozenset({"get", "getenv", "env", "config", "str", "url", "db", "db_url", "Env"})
_FIXED_ADDRESS = re.compile(r"\b(?:[a-z]+(?:\+\w+)?)://[^\s'\"`,;)]+", re.I)
_FROM_THE_ENVIRONMENT = "FROM_THE_ENVIRONMENT"
_COMPOSE_FILES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")
#: Settings that say which database, by the name most projects give them.
_DATABASE_SETTING = re.compile(r"(?:\w+_)?(?:DATABASE|DB|PG|POSTGRES|MYSQL|SQL)\w*(?:URL|URI|DSN|HOST)|PGHOST|DATABASE_URL", re.I)

#: The commands of a web framework that change its database, by the program's name. A longer name is the same
#: command for one database, or a part of it: `db:migrate:redo`.
_FRAMEWORK_MIGRATIONS: dict[str, str] = {
    "flask": r"db (upgrade|downgrade|stamp)",
    "rails": r"(db:(migrate(?!:status)|rollback|forward|seed|reset|setup|prepare|create|drop|purge|truncate_all|environment:set"
             r"|(schema|structure|fixtures):load)|data:(migrate(?!:status)|rollback|forward|schema:load))(:[\w:]+)?",
    "sequelize": r"db:(migrate(?!:status)|seed|create|drop)(:[\w:]+)?",
    "django": r"migrate|flush|loaddata|createsuperuser|clearsessions|createcachetable",
    "artisan": r"migrate(:(fresh|refresh|reset|rollback|install))?|db:(seed|wipe)",
    "ef": r"database (update|drop)",
    "mix": r"ecto\.(migrate|rollback|create|drop|reset|setup|load)",
    "doctrine": r"doctrine:(migrations:(migrate|execute|rollup|version)|schema:(create|update|drop)|database:(create|drop)|fixtures:load)|d:m:m",
}
_FRAMEWORK_MIGRATIONS["rake"] = _FRAMEWORK_MIGRATIONS["rails"]
#: The frameworks whose commands another program starts, or whose own program has another name.
_STARTED_AS = {
    ("django-admin",): "django", ("manage.py",): "django", ("php", "artisan"): "artisan", ("dotnet", "ef"): "ef", ("dotnet-ef",): "ef",
    ("php", "bin/console"): "doctrine", ("symfony", "console"): "doctrine", ("console",): "doctrine",
}
#: What makes a migration only say what it would do, or write it to a file.
_ONLY_SAYS = frozenset({
    "--plan", "--check", "--sql", "--pretend", "--create-only", "-dryRunOutput", "--dry-run", "--dump-sql", "--help", "-h",
})
_KEEPS_MAIL_HERE = re.compile(r"\.(?:console|filebased|locmem|dummy)\.")
_MODEL_WRITES = frozenset({
    "create", "bulk_create", "get_or_create", "update_or_create", "bulk_update", "update", "delete", "acreate", "abulk_create", "aget_or_create",
    "aupdate_or_create", "abulk_update", "aupdate", "adelete",
})
_DJANGO_MAIL = frozenset({"send_mail", "send_mass_mail", "mail_admins", "mail_managers"})
_DJANGO_MESSAGES = frozenset({"EmailMessage", "EmailMultiAlternatives"})
_MENTIONS = re.compile(r"\.objects\b|\.session\b|django\.core\.mail|flask_mail|fastapi_mail|\.save\(")


@dataclass(frozen=True)
class ProjectFiles:
    """The project's files, as a check reads them: the text of one by its path, the paths a pattern names and
    the files an import in one loads, with the settings the command is handed."""

    text: Callable[[str], str | None]
    matching: Callable[[str], Sequence[str]]
    imported: Callable[[ast.ImportFrom, str], Iterable[tuple[str, str | None]]]
    env: Mapping[str, str] = field(default_factory=dict)
    #: What `database_is_here` said of each tool, since a project's every file may ask.
    known: dict[str, bool | None] = field(default_factory=dict)

    def is_here(self, address: Address) -> bool:
        """Whether a database's address is on this computer: a file, a socket, or a container a compose file starts."""
        if address is None:
            return False
        if address.startswith("/"):
            return address.startswith(("/var/run", "/run", "/tmp"))
        host = re.sub(r"^[\w+]+://(?:[^/@]*@)?|[:/].*$", "", address)
        return address == "" or names_this_computer(address) or "." not in host and any(
            re.search(rf"^[ \t]+{re.escape(host)}:[ \t]*$", self.text(name) or "", re.M) for name in _COMPOSE_FILES if re.fullmatch(r"[\w-]+", host))


# ── A value in a Python settings file ─────────────────────────────────────

#: What has a settings file take its environment from a file too, which the check doesn't read.
_LOADS_A_FILE = frozenset({"load_dotenv", "read_env", "read_dotenv", "dotenv_values"})


@dataclass(frozen=True)
class _Settings:
    """A Python settings file: the value each of its names last has, and the environment it reads. With
    `more_env`, a file of the person's may add to that, so a setting it lacks is unknown whatever its default."""

    tree: ast.Module
    env: Mapping[str, str]
    path: str = ""
    names: Mapping[str, ast.expr] = field(default_factory=dict)
    #: The files it takes everything from, by the line that does.
    takes: Mapping[int, Sequence[str]] = field(default_factory=dict)
    more_env: bool = False

    @classmethod
    def read(cls, text: str, env: Mapping[str, str], *, path: str = "") -> _Settings | None:
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            return None
        nodes = list(ast.walk(tree))
        return cls(tree, env, path, {name: value for node in nodes for name, value in _assigned(node)}, more_env=any(
            isinstance(n, ast.Call) and called_name(n) in _LOADS_A_FILE or isinstance(n, ast.ImportFrom) and n.module == "decouple" for n in nodes))

    def value(self, node: ast.AST | None, *, depth: int = 0) -> Address:
        """What a setting holds: its text, the environment's or its default, or None when nothing says."""
        if depth > 6 or node is None:
            return None
        if isinstance(node, ast.Constant):
            return str(node.value or "")
        if isinstance(node, ast.Name):
            return self.value(self.names.get(node.id), depth=depth + 1)
        if isinstance(node, ast.JoinedStr) and node.values:
            # `f"sqlite:///{path}"`, whose first part says enough.
            return self.value(node.values[0], depth=depth + 1) if isinstance(node.values[0], ast.Constant) else None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.value(node.left, depth=depth + 1)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            parts = node.values[:1] if self.more_env else node.values
            return next((v for part in parts if (v := self.value(part, depth=depth + 1))), None)
        if isinstance(node, ast.Subscript) and last_name(node.value) == "environ" and isinstance(node.slice, ast.Constant):
            return self.env.get(str(node.slice.value))
        if isinstance(node, ast.Call):
            if called_name(node) == "parse" and node.args:  # `dj_database_url.parse("postgres://...")`
                return self.value(node.args[0], depth=depth + 1)
            named = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else "DATABASE_URL"
            if called_name(node) in _ENVIRONMENT_CALLS:
                default = next((k.value for k in node.keywords if k.arg == "default"), node.args[1] if len(node.args) > 1 else None)
                return self.env.get(str(named)) or (None if self.more_env else self.value(default, depth=depth + 1))
        return None


def _assigned(node: ast.AST) -> list[tuple[str, ast.expr]]:
    """The names a statement sets, with their value: `HOST = "a"`, `HOST: str = "a"`."""
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
    return [(t.id, node.value) for t in targets if isinstance(t, ast.Name)]  # type: ignore[attr-defined]


# ── Django ────────────────────────────────────────────────────────────────

def _django_settings(files: ProjectFiles, args: Sequence[str]) -> list[_Settings]:
    """The project's settings file and those it takes everything from, nearest first."""
    named = next((a.partition("=")[2] for a in args if a.startswith("--settings=")), "") or dict(
        zip(args, args[1:], strict=False)).get("--settings") or files.env.get("DJANGO_SETTINGS_MODULE", "")
    if not named:
        found = re.search(r"DJANGO_SETTINGS_MODULE['\"]\s*,\s*['\"]([\w.]+)", files.text("manage.py") or "")
        named = found.group(1) if found is not None else ""
    path = named.replace(".", "/")
    places = [f"{path}.py", f"{path}/__init__.py", f"src/{path}.py"] if named else list(files.matching("**/settings.py"))[:1]
    todo = [(p, t) for p in places if (t := files.text(p)) is not None][:1]
    read = {p for p, _ in todo}
    out: list[_Settings] = []
    for at, text in todo:
        one = _Settings.read(text, files.env, path=at)
        if one is None:
            continue
        takes: dict[int, list[str]] = {}
        for node in ast.walk(one.tree):
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                more = [(p, t) for p, t in files.imported(node, at) if t is not None]
                takes[node.lineno] = [p for p, _ in more]
                todo += [(p, t) for p, t in more if p not in read]
                read.update(takes[node.lineno])
        out.append(replace(one, takes=takes))
    return [replace(one, more_env=True) for one in out] if any(one.more_env for one in out) else out


def _in_order(body: Sequence[ast.stmt], *, sure: bool = True) -> Iterator[tuple[ast.stmt, bool]]:
    """The statements a module runs as it loads, in order, each with whether it surely runs."""
    for node in body:
        yield node, sure
        for name in ("body", "handlers", "orelse", "finalbody") if isinstance(node, (ast.If, ast.Try, ast.With)) else ():
            for part in getattr(node, name, ()):
                yield from _in_order(part.body if name == "handlers" else [part], sure=sure and name != "handlers" and not isinstance(node, ast.If))


def _django_databases(files: ProjectFiles, args: Sequence[str]) -> list[Address] | None:
    """The addresses of the databases Django's settings end up with, or None when they name none."""
    modules = {one.path: one for one in _django_settings(files, args)}

    def held_by(path: str, *, depth: int = 0) -> list[Address]:
        one = modules.get(path)
        held: list[Address] = []
        for node, sure in _in_order(one.tree.body) if one is not None and depth < 6 else ():
            given: list[Address] = []
            if isinstance(node, ast.ImportFrom):
                given = next((g for p in reversed(one.takes.get(node.lineno, ())) if (g := held_by(p, depth=depth + 1))), [])
            elif (whole := dict(_assigned(node)).get("DATABASES")) is not None:
                given = _django_addresses(whole, one)
            else:
                given, sure = _django_changes(node, one), False
            if given:
                held = given if sure else [*held, *given]
        return held

    return held_by(next(iter(modules), "")) or None


def _django_changes(node: ast.stmt, one: _Settings) -> list[Address]:
    """What a statement puts in place in `DATABASES`: `DATABASES["default"]["HOST"] = "a"`, `DATABASES["default"].update(...)`."""
    target = node.targets[0] if isinstance(node, ast.Assign) else None
    if isinstance(target, ast.Subscript) and (ast.unparse(target.value) == "DATABASES" or ast.unparse(target.slice) == "'HOST'"):
        return [_django_address(node.value, one)]  # type: ignore[attr-defined]
    call = node.value if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) else None
    changed = ast.unparse(call.func) if call is not None else ""
    if call is None or not (changed.startswith("DATABASES") and changed.endswith(".update")):
        return []
    out = [address for given in call.args for address in (
        _django_addresses(given, one) if changed == "DATABASES.update" else [_django_address(given, one)])]
    return out + [one.value(k.value) for k in call.keywords if k.arg == "HOST"]


def _django_addresses(databases: ast.expr, one: _Settings) -> list[Address]:
    """The address of each database in the value of `DATABASES`."""
    return [_django_address(d, one) for d in (databases.values if isinstance(databases, ast.Dict) else [databases])]


def _django_address(given: ast.expr, one: _Settings) -> Address:
    if not isinstance(given, ast.Dict):
        return one.value(given)
    held = {k.value: v for k, v in zip(given.keys, given.values, strict=True) if isinstance(k, ast.Constant)}
    if "HOST" not in held or "sqlite" in (one.value(held.get("ENGINE")) or ""):
        return ""
    return one.value(held["HOST"])


# ── The others ────────────────────────────────────────────────────────────

def _given(files: ProjectFiles, name: str) -> list[Address] | None:
    """What the project's Python gives a setting of an app's, `app.config["MAIL_SERVER"] = "..."`, in any file."""
    out: list[Address] = []
    for path in files.matching("**/*.py"):
        text = files.text(path) or ""
        one = _Settings.read(text, files.env) if name in text else None
        if one is None:
            continue
        out += [one.value(n.value) for n in ast.walk(one.tree)
                if isinstance(n, ast.Assign) and name in ast.unparse(n.targets[0]) or isinstance(n, ast.keyword) and n.arg == name]
    return out or None


def _alembic_databases(files: ProjectFiles, args: Sequence[str]) -> list[Address]:
    """The address in `alembic.ini`, or that of the engine the project's `env.py` imports and connects by."""
    held = alembic_files(args, read_file=files.text)
    one = _Settings.read(held.env, files.env)
    body = one.tree.body if one is not None and "engine_from_config" not in held.env else []
    for node, name in [(n, a.name) for n in body if isinstance(n, ast.ImportFrom) for a in n.names if a.name.endswith("engine")]:
        for path, text in files.imported(node, held.env_path):
            module = _Settings.read(text or "", files.env, path=path)
            made = module.names.get(name) if module is not None else None
            if module is not None and isinstance(made, ast.Call) and called_name(made) in ("create_engine", "create_async_engine") and made.args:
                return [module.value(made.args[0])]
    return [alembic_address(held)]


def _node_databases(files: ProjectFiles, names: Iterable[str]) -> list[Address] | None:
    """The addresses in the settings file of a Node tool, `knexfile.js` or `drizzle.config.ts`."""
    text = next((t for n in names for end in ("ts", "js", "cjs", "mjs", "json") if (t := files.text(f"{n}.{end}")) is not None), None)
    if text is None:
        return None
    text = _block(less_comments(text), files.env.get("NODE_ENV", "development"))
    kinds = re.findall(r"\b(?:client|dialect|driver)['\"]?\s*:\s*['\"]([\w-]+)['\"]", text)
    if kinds and all(re.search(r"sqlite", kind) for kind in kinds):
        return [""]
    named: list[Address] = [said or None for said in re.findall(
        r"\b(?:host|url|uri|connectionString)['\"]?\s*:\s*(?:['\"`]([^'\"`\n]+)['\"`]|[^\s,}])", text)]
    return [*named, *_FIXED_ADDRESS.findall(text)] or None


def _block(text: str, name: str) -> str:
    """What a settings file says for one environment, `development: {...}`, or all of it when it has no such part."""
    start = re.search(rf"\b{re.escape(name)}['\"]?\s*:\s*\{{", text)
    depth = 0
    for mark in re.finditer(r"[{}]", text[start.end() - 1:]) if start is not None else ():
        depth += 1 if mark.group() == "{" else -1
        if not depth:
            return text[start.end():start.end() - 1 + mark.start()]  # type: ignore[union-attr]
    return text


def _prisma_databases(files: ProjectFiles) -> list[Address] | None:
    """The addresses in the project's Prisma schemas."""
    held = [m for path in files.matching("**/*.prisma") for m in re.findall(r"\bdatasource[ \t]+\w+[ \t]*\{([^}]*)\}", files.text(path) or "")]
    out: list[Address] = []
    for block in held:
        address = re.search(r"\burl[ \t]*=[ \t]*\"([^\"\n]+)\"", block)
        variable = re.search(r"\burl[ \t]*=[ \t]*env\(\"(\w+)\"\)", block)
        kind = re.search(r"\bprovider[ \t]*=[ \t]*\"(\w+)\"", block)
        if kind is not None and kind.group(1) == "sqlite":
            out.append("")
        elif address is not None:
            out.append(address.group(1))
        else:
            out.append(files.env.get(variable.group(1)) if variable is not None else None)
    return out or None


def _filled_in(found: re.Match[str], *, env: Mapping[str, str]) -> str:
    """What `<%= ENV.fetch("DB_HOST", "localhost") %>` leaves in a file: what the command is handed, its default, or
    a mark that nothing says."""
    words = [one or other for one, other in re.findall(r"\"([^\"\n]*)\"|'([^'\n]*)'", found.group())]
    return env.get(words[0] if words else "") or (words[1] if len(words) == 2 else _FROM_THE_ENVIRONMENT)


def _table_databases(files: ProjectFiles, path: str, name: str) -> list[Address] | None:
    """The address one environment of a `database.yml` or a `config.json` names."""
    text = files.text(path)
    if text is None:
        return None
    try:
        tree = json.loads(text) if path.endswith(".json") else safe_load_cached(
            re.sub(r"<%(?:[^%<]|%(?!>)|<(?!%))*+%>", functools.partial(_filled_in, env=files.env), text))
    except (ValueError, yaml.YAMLError):
        return None
    held = tree.get(name) if isinstance(tree, dict) else None
    if not isinstance(held, dict):
        return None
    many = [h for h in held.values() if isinstance(h, dict) and h.keys() & {"adapter", "host", "url", "database"}] or [held]
    out: list[Address] = []
    for one in many:
        said = str(one.get("url") or one.get("host") or "")
        kind = str(one.get("adapter") or one.get("dialect") or "")
        out.append("" if "sqlite" in kind else None if _FROM_THE_ENVIRONMENT in said or "use_env_variable" in one else said)
    return out


def _dotnet_databases(files: ProjectFiles, args: Sequence[str]) -> list[Address] | None:
    """The servers in the connection strings of a .NET project, those of its development settings where it has some."""
    given = dict(zip(args, args[1:], strict=False)).get("--connection")
    texts = [given] if given else []
    kind = files.env.get("ASPNETCORE_ENVIRONMENT") or files.env.get("DOTNET_ENVIRONMENT") or "Development"
    for path in (p for name in (f"appsettings.{kind}.json", "appsettings.json") for p in files.matching(f"**/{name}") if not texts):
        found = re.search(r"\"ConnectionStrings\"\s*:\s*\{([^}]*)\}", files.text(path) or "")
        texts += re.findall(r":\s*\"((?:[^\"\\]|\\.)*)\"", found.group(1)) if found is not None else []
    servers = [found.group(1).strip() if found is not None else None for found in (
        re.search(r"\b(?:server|host|data ?source|addr(?:ess)?)\s*=\s*(?:tcp:)?([^;,\\]*)", text, re.I) for text in texts)]
    # A name with no server is SQLite's file, and `.` is this computer's own SQL Server.
    return ["" if s is not None and re.fullmatch(r"\.|\((?:local|localdb)\)|.*\.(?:db|sqlite3?)|:memory:", s, re.I) else s for s in servers] or None


def _ecto_databases(files: ProjectFiles) -> list[Address] | None:
    """The servers an Elixir project's settings for its environment name."""
    text = re.sub(r"(?m)^\s*#.*$", "", files.text(f"config/{files.env.get('MIX_ENV', 'dev')}.exs") or "")
    return [said or None for said in re.findall(r"\b(?:hostname|url):\s*(?:\"([^\"\n]+)\"|(?=[A-Za-z_]))", text)] or None


def migration(verb: str, args: Sequence[str]) -> str | None:
    """The framework whose database a command changes, `python manage.py` as `django` and `php artisan` as `artisan`; None for any other."""
    ops = [a.removeprefix("./") for a in args if not a.startswith("-")]
    starter = next((words for words in ((verb,), (verb, *ops[:1])) if words in _STARTED_AS), None)
    tool, ops = (verb, ops) if starter is None else (_STARTED_AS[starter], ops[len(starter) - 1:])
    # `rails db:create db:migrate` runs both, and `flask --app web db upgrade` has a flag's value first.
    first = r"\A" if tool == "django" else r"(?<!\S)"
    changes = tool in _FRAMEWORK_MIGRATIONS and re.search(rf"{first}(?:{_FRAMEWORK_MIGRATIONS[tool]})(?=[\s\[]|\Z)", " ".join(ops)) is not None
    return tool if changes and not only_says(args) else None


def only_says(args: Sequence[str]) -> bool:
    """Whether a migration's flags make it change nothing: `alembic upgrade head --sql`."""
    return any(a.partition("=")[0] in _ONLY_SAYS for a in args)


#: The tools whose settings file the check reads.
READ_TOOLS = frozenset({"alembic", "knex", "drizzle-kit", "prisma", "sequelize-cli", "flyway"})


def database_is_here(tool: str, args: Sequence[str], files: ProjectFiles) -> bool | None:
    """Whether every database that a tool's settings name is on this computer, or None when they name none. One
    they don't write out is the one the command's own settings name."""
    key = " ".join((tool, *args))
    if key not in files.known:
        found = _databases(tool, args, files) or []
        named = [address for address in found if address is not None]
        if len(named) < max(len(found), 1):
            named += [value for name, value in files.env.items() if _DATABASE_SETTING.fullmatch(name)] or [None]  # type: ignore[list-item]
        files.known[key] = all(map(files.is_here, named)) if found or named != [None] else None
    return files.known[key]


def _databases(tool: str, args: Sequence[str], files: ProjectFiles) -> list[Address] | None:
    if tool == "django":
        return _django_databases(files, args)
    if tool == "alembic":
        return _alembic_databases(files, args)
    if tool == "flask":
        return _given(files, "SQLALCHEMY_DATABASE_URI")
    if tool == "prisma":
        return _prisma_databases(files)
    if tool in ("knex", "drizzle-kit"):
        return _node_databases(files, ("knexfile", "src/knexfile") if tool == "knex" else ("drizzle.config",))
    if tool in ("rails", "rake") and "DATABASE_URL" not in files.env:  # That one wins over the file.
        return _table_databases(files, "config/database.yml", files.env.get("RAILS_ENV", "development"))
    if tool == "ef":
        return _dotnet_databases(files, args)
    if tool == "mix":
        return _ecto_databases(files)
    if tool.startswith("sequelize"):
        return _table_databases(files, "config/config.json", files.env.get("NODE_ENV", "development"))
    return None


def _mail_is_here(files: ProjectFiles) -> bool:
    """Whether the mail a web framework sends stays here: printed, kept in a file, or handed to a server on this computer."""
    for one in _django_settings(files, ()):
        if "EMAIL_BACKEND" in one.names or "EMAIL_HOST" in one.names:
            backend = one.value(one.names.get("EMAIL_BACKEND")) or ""
            host = one.value(one.names["EMAIL_HOST"]) if "EMAIL_HOST" in one.names else ""
            return _KEEPS_MAIL_HERE.search(backend) is not None or files.is_here(host)
    servers = _given(files, "MAIL_SERVER")
    return servers is not None and all(map(files.is_here, servers))


def framework_writes(text: str, tree: ast.Module, files: ProjectFiles) -> set[int]:
    """The lines of a project's file that write through a web framework: Django's and Flask-SQLAlchemy's
    models, and the mail Django, Flask-Mail and fastapi-mail send."""
    if not _MENTIONS.search(text):
        return set()
    imports = {a.asname or a.name: node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for a in node.names}
    models = any(module == "django.db" or re.search(r"(?:^|\.)models$", module) for module in imports.values())
    made = {t.id: called_name(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    mailers = {name for name, by in made.items() if by in ("Mail", "FastMail")}
    databases, mails = dict[str, set[int]](), set[int]()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        last, held = last_name(node.func), node.func.value if isinstance(node.func, ast.Attribute) else None
        chain = ast.unparse(held) if held is not None else ""
        if last in _DJANGO_MAIL and (imports.get(last) == "django.core.mail" or chain == "mail"):
            mails.add(node.lineno)
        elif last in ("send", "send_message") and held is not None and (
            last_name(held) in mailers or imports.get(last_name(held)) and re.search(r"flask_mail|fastapi_mail", text) and last_name(held) in ("mail", "fm")
            or "django.core.mail" in text and (called_name(held) if isinstance(held, ast.Call) else made.get(last_name(held))) in _DJANGO_MESSAGES
        ):
            mails.add(node.lineno)
        elif last in _MODEL_WRITES and re.search(r"\.objects\b", chain) or last in ("save", "delete") and models and not node.args and held is not None:
            databases.setdefault("django", set()).add(node.lineno)
        elif last == "commit" and chain.endswith(".session"):
            databases.setdefault("flask", set()).add(node.lineno)
    out = {line for tool, lines in databases.items() if database_is_here(tool, (), files) is False for line in lines}
    return out | (mails if mails and not _mail_is_here(files) else set())
