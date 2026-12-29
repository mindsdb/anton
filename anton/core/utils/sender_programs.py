"""Which commands send something outside this computer, read from their words.

`command_sends` answers for one command: `curl -d ...`, `gh pr comment`,
`psql -c "UPDATE ..."`, `npm publish`. Reading a command's own scripts, files
and here-documents is `outside_sends`' work, which calls this for each command
it finds. A program neither table names isn't a sender here: the scratchpad
withholds the saved connections' credentials from it instead (`send_guard`).

git is never a sender. A push is the person's own setup to allow or refuse.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from anton.core.utils.known_reads import HOLE, SAFE_METHODS, BodyFields, graphql_only_reads, request_only_reads


@dataclass(frozen=True)
class CommandPart:
    """One argument of a command that sends. With `shown` false, its value
    comes from somewhere the words don't show, such as a file."""

    name: str
    text: str
    shown: bool = True


@dataclass(frozen=True)
class CommandSend:
    """What one command sends: a word on what it does, and its parts."""

    why: str
    parts: tuple[CommandPart, ...] = field(default=())


#: Whether SQL text only reads, as the caller reads SQL.
SqlReads = Callable[[str], bool]

_HELP = frozenset({"--help", "-h", "help", "--version", "version"})
_DRY_RUN = re.compile(r"--dry-?run(=(client|server|true))?$")

# ── Flags that take a value, so the value isn't read as the command's verb ──

_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "gh": frozenset({"-R", "--repo", "--hostname"}),
    "glab": frozenset({"-R", "--repo"}),
    "kubectl": frozenset({
        "-n", "--namespace", "--context", "--cluster", "--user", "--kubeconfig", "-s", "--server", "--token", "--as",
        "--as-group", "--request-timeout", "-v",
    }),
    "helm": frozenset({"-n", "--namespace", "--kube-context", "--kubeconfig", "--kube-apiserver", "--kube-token"}),
    "docker": frozenset({"-H", "--host", "-c", "--context", "--config", "-l", "--log-level"}),
    "podman": frozenset({"--url", "--connection", "-c", "--log-level"}),
    "aws": frozenset({"--profile", "--region", "--output", "--query", "--endpoint-url", "--color", "--ca-bundle",
                      "--cli-read-timeout", "--cli-connect-timeout"}),
    "gcloud": frozenset({"--project", "--account", "--configuration", "--format", "--filter", "--verbosity",
                         "--impersonate-service-account", "--region", "--zone"}),
    "az": frozenset({"--subscription", "-o", "--output", "--query", "-g", "--resource-group"}),
    "terraform": frozenset(),
    "tofu": frozenset(),
    "wrangler": frozenset({"-c", "--config", "-e", "--env", "--cwd"}),
    "vercel": frozenset({"-t", "--token", "-S", "--scope", "--cwd", "-A", "--local-config"}),
    "stripe": frozenset({"--api-key", "--project-name", "--config", "--color"}),
    "bq": frozenset({"--project_id", "--dataset_id", "--location", "--format", "--credential_file"}),
    "gsutil": frozenset({"-o", "-u", "-h"}),
}


def _operands(verb: str, args: Sequence[str]) -> list[str]:
    """A command's words that aren't flags or a flag's value, up to `--`."""
    takes, out, skip = _VALUE_FLAGS.get(verb, frozenset()), [], False
    for word in args:
        if skip:
            skip = False
        elif word == "--":
            break
        elif word.startswith("-"):
            skip = word in takes
        else:
            out.append(word)
    return out


def _value(args: Sequence[str], *flags: str) -> str | None:
    """The value the last of `flags` gives, as `-X POST`, `-XPOST` or `--request=POST`."""
    found = None
    for i, word in enumerate(args):
        for flag in flags:
            if word == flag:
                found = args[i + 1] if i + 1 < len(args) else ""
            elif flag.startswith("--") and word.startswith(f"{flag}="):
                found = word.partition("=")[2]
            elif len(flag) == 2 and word.startswith(flag) and len(word) > 2 and not word.startswith("--"):
                found = word[2:]
    return found


def _values(args: Sequence[str], *flags: str) -> list[tuple[str, str]]:
    """Every value one of `flags` gives, with the flag."""
    out = []
    for i, word in enumerate(args):
        name, eq, given = word.partition("=")
        if word in flags:
            out.append((word, args[i + 1] if i + 1 < len(args) else ""))
        elif eq and name in flags and name.startswith("--"):
            out.append((name, given))
    return out


def json_fields(text: str) -> BodyFields | None:
    """A JSON object's fields, for the known-reads table; None for anything else."""
    try:
        got = json.loads(text, strict=False)
    except ValueError:
        return None

    def read(value: object) -> str | BodyFields | None:
        if isinstance(value, dict):
            return {str(k): read(v) for k, v in value.items()}
        return value if isinstance(value, str) else None

    return {str(k): read(v) for k, v in got.items()} if isinstance(got, dict) else None


# ── HTTP programs ──

_SHELL_VARIABLE = re.compile(r"\$\{[^}]*\}|\$\w+|\$\([^)]*\)|`[^`]*`")
_CURL_DATA = ("-d", "--data", "--data-raw", "--data-binary", "--data-urlencode", "--data-ascii", "--json", "-F",
              "--form", "--form-string", "-T", "--upload-file")
_CURL_UPLOAD = frozenset({"-T", "--upload-file"})
_CURL_FORM = frozenset({"-F", "--form", "--form-string"})
_CURL_VALUE_FLAGS = frozenset({
    "-H", "--header", "-u", "--user", "-o", "--output", "-A", "--user-agent", "-e", "--referer", "-b", "--cookie",
    "-c", "--cookie-jar", "-m", "--max-time", "-w", "--write-out", "--retry", "--retry-delay", "-x", "--proxy",
    "--cacert", "--capath", "--cert", "--key", "--connect-timeout", "--resolve", "-r", "--range", "--oauth2-bearer",
    "--limit-rate", "-D", "--dump-header", "--url", "-X", "--request", "-K", "--config", *_CURL_DATA,
})


def _split_curl_flags(args: Sequence[str]) -> list[str]:
    """curl's words with a value joined to its short flag, or short flags run
    together, taken apart: `-sSd x` as `-s -S -d x`, `-XPOST` as `-X POST`."""
    out: list[str] = []
    for i, word in enumerate(args):
        if out and out[-1] in _CURL_VALUE_FLAGS and i and args[i - 1] != word or not re.match(r"-[a-zA-Z]{1}.+", word):
            out.append(word)
            continue
        rest = word[1:]
        while rest:
            flag, rest = f"-{rest[0]}", rest[1:]
            out.append(flag)
            if flag in _CURL_VALUE_FLAGS:
                if rest:
                    out.append(rest)
                break
    return out


def _http_send(method: str, url: str, *, body: BodyFields | None, parts: tuple[CommandPart, ...]) -> CommandSend | None:
    address = _SHELL_VARIABLE.sub(HOLE, url)
    if not re.match(r"[a-z][a-z0-9+.-]*://", address, re.I) and not address.startswith(HOLE):
        address = f"http://{address}"
    if request_only_reads(method, address, body=body):
        return None
    return CommandSend(why=method, parts=parts)


def _curl(args: Sequence[str]) -> CommandSend | None:
    words = _split_curl_flags(args)
    if _value(words, "-K", "--config") is not None:
        return CommandSend(why="reads its request from a file", parts=(CommandPart("--config", "a file", shown=False),))
    data = _values(words, *_CURL_DATA)
    operands, skip = [], False
    for word in words:
        if skip:
            skip = False
        elif word.startswith("-"):
            skip = word in _CURL_VALUE_FLAGS
        else:
            operands.append(word)
    urls = [value for _, value in _values(words, "--url")] + operands
    method = _value(words, "-X", "--request")
    if method is None:
        if "-I" in words or "--head" in words:
            method = "HEAD"
        elif "-G" in words or "--get" in words or not data:
            method = "GET"
        else:
            method = "PUT" if any(flag in _CURL_UPLOAD for flag, _ in data) else "POST"
    parts = tuple(
        CommandPart(flag, value, shown=not (value.startswith(("@", "<")) or flag in _CURL_UPLOAD
                                            or flag in _CURL_FORM and re.search(r"=[@<]", value) is not None))
        for flag, value in data
    )
    body = json_fields(_SHELL_VARIABLE.sub("x", data[0][1])) if len(data) == 1 and parts[0].shown else None
    return next((sent for url in urls or [HOLE]
                 if (sent := _http_send(method.upper(), url, body=body, parts=parts)) is not None), None)


def _wget(args: Sequence[str]) -> CommandSend | None:
    data = _values(args, "--post-data", "--body-data", "--post-file", "--body-file")
    method = (_value(args, "--method") or ("POST" if data else "GET")).upper()
    url = next((a for a in args if not a.startswith("-")), HOLE)
    parts = tuple(CommandPart(flag, value, shown=not flag.endswith("-file")) for flag, value in data)
    body = json_fields(data[0][1]) if len(data) == 1 and parts[0].shown else None
    return _http_send(method, url, body=body, parts=parts)


def _httpie(args: Sequence[str]) -> CommandSend | None:
    words = [a for a in args if not a.startswith("-")]
    method = words.pop(0) if words and words[0].isalpha() and words[0].isupper() else None
    url, items = (words[0], words[1:]) if words else (HOLE, [])
    data = [i for i in items if re.search(r"[^=:]=[^=]|:=|@", i)]
    parts = tuple(CommandPart("item", i, shown="@" not in i) for i in data)
    return _http_send((method or ("POST" if data else "GET")).upper(), url, body=None, parts=parts)


# ── Service programs ──

_GH_READS = frozenset({
    "view", "list", "status", "diff", "checks", "watch", "download", "clone", "checkout", "browse", "token", "verify",
    "get", "co", "ports", "logs",
})
_GH_LOCAL = frozenset({"search", "status", "browse", "auth", "config", "completion", "alias", "extension", "co"})


def _gh(verb: str, args: Sequence[str]) -> CommandSend | None:
    ops = _operands(verb, args)
    if ops[:1] == ["api"]:
        return _gh_api(args)
    if len(ops) < 2 or ops[0] in _GH_LOCAL or ops[1] in _GH_READS:
        return None
    text = _values(args, "-b", "--body", "-t", "--title", "-m", "--message", "-n", "--notes", "-s", "--subject",
                   "-c", "--comment")
    files = _values(args, "-F", "--body-file", "--notes-file")
    parts = [CommandPart(flag, value) for flag, value in text]
    parts += [CommandPart(flag, value, shown=False) for flag, value in files]
    parts += [CommandPart(flag, "the commits' text", shown=False)
              for flag in ("--fill", "--fill-first", "--fill-verbose", "--generate-notes") if flag in args]
    return CommandSend(why=" ".join(ops[:2]), parts=tuple(parts))


def _gh_api(args: Sequence[str]) -> CommandSend | None:
    fields = [value for _, value in _values(args, "-f", "-F", "--field", "--raw-field")]
    given = _value(args, "--input")
    parts = tuple(CommandPart("field", value, shown="=@" not in value) for value in fields)
    if given is not None:
        parts = (*parts, CommandPart("--input", given, shown=False))
    if "graphql" in args:
        queries = [value.partition("=")[2] for value in fields if value.startswith("query=")]
        if queries and all(graphql_only_reads(q) and not q.startswith("@") for q in queries):
            return None
        return CommandSend(why="GraphQL", parts=parts)
    method = (_value(args, "-X", "--method") or ("POST" if parts else "GET")).upper()
    return None if method in SAFE_METHODS else CommandSend(why=method, parts=parts)


_AWS_READS = re.compile(
    r"(describe|get|list|head|scan|query|batch-get|transact-get|filter|lookup|search|select|tail|wait|presign|test"
    r"|validate|simulate|estimate|help|login|start-query|decode|detect|ls)\b"
)


def _aws(args: Sequence[str]) -> CommandSend | None:
    ops = _operands("aws", args)
    if len(ops) < 2 or ops[0] in ("configure", "sso", "help"):
        return None
    if ops[0] == "s3" and ops[1] in ("cp", "sync"):
        # A download writes a file here; an upload, or a copy between buckets, writes there.
        return CommandSend(why=f"s3 {ops[1]}") if ops[-1].startswith("s3://") else None
    if ops[0] in ("bedrock-runtime", "sts") or _AWS_READS.match(ops[1]):
        return None
    return CommandSend(why=" ".join(ops[:2]))


#: Programs whose first word past their flags says what they do, with the
#: words that change something outside this computer. Every other word reads,
#: or changes this computer alone.
_WRITE_WORDS: dict[str, frozenset[str]] = {
    "kubectl": frozenset({
        "apply", "create", "delete", "edit", "patch", "replace", "scale", "autoscale", "set", "expose", "run", "label",
        "annotate", "taint", "drain", "cordon", "uncordon", "cp", "exec", "attach", "debug", "certificate",
    }),
    "helm": frozenset({"install", "upgrade", "uninstall", "delete", "rollback", "push", "test"}),
    "terraform": frozenset({"apply", "destroy", "import", "taint", "untaint", "refresh", "force-unlock"}),
    "docker": frozenset({"push"}),
    "podman": frozenset({"push"}),
    "wrangler": frozenset({"deploy", "publish", "delete", "rollback", "secret", "triggers", "versions"}),
    "netlify": frozenset({"deploy"}),
    "firebase": frozenset({"deploy", "hosting:clone", "hosting:disable", "database:set", "database:push",
                           "database:update", "database:remove", "firestore:delete", "functions:delete"}),
    "fly": frozenset({"deploy", "launch", "destroy", "secrets", "scale", "machine", "machines", "apps", "volumes"}),
    "railway": frozenset({"up", "deploy", "down", "delete", "redeploy", "variables"}),
    "gsutil": frozenset({"cp", "mv", "rm", "rsync", "mb", "rb", "acl", "iam", "setmeta", "rewrite", "compose"}),
    "rclone": frozenset({"copy", "copyto", "sync", "move", "moveto", "delete", "deletefile", "purge", "rmdir", "mkdir",
                         "bisync", "rcat"}),
}
_WRITE_WORDS["tofu"] = _WRITE_WORDS["terraform"]
_WRITE_WORDS["flyctl"] = _WRITE_WORDS["fly"]
#: A group whose own next word decides, with the ones that only read.
_READ_NEXT: dict[tuple[str, str], frozenset[str]] = {
    ("kubectl", "certificate"): frozenset(),
    ("wrangler", "secret"): frozenset({"list"}),
    ("wrangler", "versions"): frozenset({"list", "view"}),
    ("wrangler", "triggers"): frozenset(),
    ("fly", "secrets"): frozenset({"list"}),
    ("fly", "scale"): frozenset({"show"}),
    ("fly", "machine"): frozenset({"list", "status"}),
    ("fly", "machines"): frozenset({"list", "status"}),
    ("fly", "apps"): frozenset({"list", "releases"}),
    ("fly", "volumes"): frozenset({"list", "show"}),
}

#: Programs with deep command groups, whose words read in any place.
_CLOUD_WRITES = frozenset({
    "create", "delete", "update", "deploy", "set", "add", "remove", "import", "patch", "submit", "call", "publish",
    "send", "start", "stop", "restart", "enable", "disable", "undelete", "purge", "invoke", "execute", "resume",
    "suspend", "cancel", "move", "copy", "rename", "restore", "reset", "add-iam-policy-binding",
    "remove-iam-policy-binding", "set-iam-policy", "upload", "attach", "detach", "failover", "promote",
})
_CLOUD_LOCAL = frozenset({"config", "configure", "auth", "login", "logout", "components", "completion", "account"})

_PUBLISH: dict[str, frozenset[str]] = {
    "npm": frozenset({"publish", "unpublish", "deprecate", "dist-tag", "owner", "access"}),
    "pnpm": frozenset({"publish"}),
    "yarn": frozenset({"publish"}),
    "bun": frozenset({"publish"}),
    "uv": frozenset({"publish"}),
    "poetry": frozenset({"publish"}),
    "hatch": frozenset({"publish"}),
    "flit": frozenset({"publish"}),
    "cargo": frozenset({"publish", "yank", "owner"}),
    "gem": frozenset({"push", "yank", "owner"}),
    "twine": frozenset({"upload", "register"}),
}

#: Migration tools that change the database the project's own settings name.
_MIGRATIONS: dict[str, tuple[tuple[str, ...], ...]] = {
    "alembic": (("upgrade",), ("downgrade",), ("stamp",)),
    "prisma": (("migrate", "deploy"), ("migrate", "dev"), ("migrate", "reset"), ("migrate", "resolve"), ("db", "push"),
               ("db", "execute"), ("db", "seed")),
    "drizzle-kit": (("push",), ("migrate",)),
    "knex": (("migrate:latest",), ("migrate:up",), ("migrate:down",), ("migrate:rollback",), ("seed:run",)),
    "sequelize-cli": (("db:migrate",), ("db:migrate:undo",), ("db:seed",), ("db:seed:all",)),
    "typeorm": (("migration:run",), ("migration:revert",), ("schema:sync",), ("schema:drop",)),
    "dbmate": (("up",), ("down",), ("migrate",), ("rollback",), ("drop",)),
    "flyway": (("migrate",), ("clean",), ("repair",), ("undo",), ("baseline",)),
    "dbt": (("run",), ("build",), ("seed",), ("snapshot",), ("run-operation",)),
}

_SQL_FLAGS: dict[str, tuple[str, ...]] = {
    "psql": ("-c", "--command"), "mysql": ("-e", "--execute"), "mariadb": ("-e", "--execute"),
    "snowsql": ("-q", "--query"), "sqlcmd": ("-Q", "-q"), "clickhouse-client": ("-q", "--query"),
    "clickhouse": ("-q", "--query"), "trino": ("--execute",), "bq": (), "cqlsh": ("-e", "--execute"),
}
#: Programs that run SQL, or a database's own script, from their words or their input.
SQL_PROGRAMS = frozenset({*_SQL_FLAGS, "mongosh", "mongo", "redis-cli"})
_SQL_FILES = ("-f", "--file", "-i")
_SQL_HOSTS = ("-h", "--host")
_THIS_COMPUTER = frozenset({"localhost", "127.0.0.1", "::1"})
#: A connection's address or settings, given as one word, that name this computer.
_LOCAL_DATABASE = re.compile(r"^\w+://([^/@]*@)?(localhost|127\.0\.0\.1|\[::1\])([:/?]|$)|(^|\s)host=(localhost|127\.0\.0\.1)(\s|$)")

_MAIL_AND_SHELLS = frozenset({"ssh", "sftp", "ftp", "mail", "mailx", "sendmail", "mutt", "msmtp", "swaks", "telnet",
                              "nc", "ncat", "socat", "websocat", "grpcurl"})
_REDIS_READS = frozenset({
    "get", "mget", "keys", "scan", "ping", "info", "ttl", "pttl", "type", "exists", "strlen", "hget", "hgetall", "hkeys",
    "hlen", "hscan", "lrange", "llen", "smembers", "scard", "sismember", "sscan", "zrange", "zscore", "zcard", "zscan",
    "xrange", "xlen", "dbsize", "client", "time", "memory", "object",
})


#: Every program a table here knows: one of these that `command_sends` finds
#: nothing for only reads, so it may be handed a saved connection's credential.
KNOWN_PROGRAMS = frozenset({
    "curl", "wget", "wget2", "http", "https", "xh", "xhs", "gh", "glab", "aws", "vercel", "gcloud", "az", "heroku",
    "doctl", "stripe", "ibmcloud", "oci", "scp", "rsync", *_WRITE_WORDS, *_MAIL_AND_SHELLS, *SQL_PROGRAMS,
})


def _sql(verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads) -> CommandSend | None:
    if any(a in ("-l", "--list", "-V", "--version") for a in args):
        return None
    if _value(args, *_SQL_HOSTS) in _THIS_COMPUTER or any(_LOCAL_DATABASE.search(a) for a in args):
        return None
    if verb == "bq":
        ops = _operands(verb, args)
        if not ops or ops[0] in ("ls", "show", "head", "version", "wait"):
            return None
        said = [("query", ops[-1])] if ops[0] == "query" and len(ops) > 1 else []
    else:
        said = _values(args, *_SQL_FLAGS[verb])
        if not said and stdin is not None:
            said = [("input", stdin)]
    if said and all(sql_reads(text) or text.lstrip().startswith("\\d") for _, text in said):
        return None
    parts = tuple(CommandPart(flag, text) for flag, text in said)
    parts += tuple(CommandPart(flag, name, shown=False) for flag, name in _values(args, *_SQL_FILES))
    return CommandSend(why="SQL", parts=parts)


def _mongosh(args: Sequence[str]) -> CommandSend | None:
    text = _value(args, "--eval")
    if text is not None and not re.search(r"\.(insert|update|delete|drop|replace|remove|create|rename|bulk)\w*\(", text):
        return None
    return CommandSend(why="a database script", parts=() if text is None else (CommandPart("--eval", text),))


def command_sends(verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads) -> CommandSend | None:
    """What `verb`, a program's name, sends outside this computer given
    `args`, with the text its input gives it; None when it surely sends
    nothing, or when no table here knows the program."""
    if verb == "git" or any(a in _HELP for a in args[:1]) or "--help" in args:
        return None
    if verb == "curl":
        return _curl(args)
    if verb in ("wget", "wget2"):
        return _wget(args)
    if verb in ("http", "https", "xh", "xhs"):
        return _httpie(args)
    if any(_DRY_RUN.match(a) for a in args):
        return None
    if verb in ("gh", "glab"):
        return _gh(verb, args)
    if verb == "aws":
        return _aws(args)
    if verb in _SQL_FLAGS:
        return _sql(verb, args, stdin=stdin, sql_reads=sql_reads)
    if verb == "mongosh" or verb == "mongo":
        return _mongosh(args)
    ops = _operands(verb, args)
    if verb == "redis-cli":
        return None if any(o.lower() in _REDIS_READS for o in ops) else CommandSend(why="a Redis command")
    if ops and ops[0] in _PUBLISH.get(verb, frozenset()):
        return CommandSend(why=ops[0])
    if any(tuple(ops[:len(words)]) == words for words in _MIGRATIONS.get(verb, ())):
        return CommandSend(why="changes the database the project's settings name")
    if verb in _WRITE_WORDS:
        return _write_word(verb, ops, args)
    if verb == "vercel":
        return CommandSend(why="deploy") if not ops or ops[0] in ("deploy", "promote", "rollback", "rm", "remove") else None
    if verb in ("gcloud", "az", "heroku", "doctl", "stripe", "ibmcloud", "oci"):
        if ops[:1] and ops[0] in _CLOUD_LOCAL:
            return None
        words = {w for op in ops for w in (op, *re.split(r"[:]", op))}
        return CommandSend(why=" ".join(ops[:3])) if words & _CLOUD_WRITES else None
    if verb in _MAIL_AND_SHELLS:
        return CommandSend(why="opens a connection")
    if verb in ("scp", "rsync"):
        return CommandSend(why="upload") if ops and re.match(r"[^/\\]+:", ops[-1]) and not re.match(r"[A-Za-z]:\\", ops[-1]) else None
    return None


def _write_word(verb: str, ops: Sequence[str], args: Sequence[str]) -> CommandSend | None:
    if verb == "kubectl" and ops[:2] and ops[0] == "rollout":
        return None if ops[1:2] in (["status"], ["history"]) else CommandSend(why="rollout")
    if not ops or ops[0] not in _WRITE_WORDS[verb]:
        return None
    reads = _READ_NEXT.get(("fly" if verb == "flyctl" else verb, ops[0]))
    if reads is not None and ops[1:2] and ops[1] in reads:
        return None
    if verb in ("gsutil", "rclone") and ops[0] in ("cp", "rsync", "copy", "copyto", "sync") and len(ops) > 2:
        remote = r"gs://|s3://" if verb == "gsutil" else r"[\w-]+:"
        return CommandSend(why=ops[0]) if re.match(remote, ops[-1]) else None
    files = _values(args, "-f", "--filename", "-k", "--kustomize", "--values", "--var-file")
    return CommandSend(why=ops[0], parts=tuple(CommandPart(flag, name, shown=False) for flag, name in files))
