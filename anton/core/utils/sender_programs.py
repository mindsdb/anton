"""Which commands send something outside this computer, read from their words.

`command_sends` answers for one command: `curl -d ...`, `gh pr comment`,
`psql -c "UPDATE ..."`, `npm publish`. Reading a command's own scripts, files
and here-documents is `outside_sends`' work, which calls this for each command
it finds. A program neither table names isn't a sender here: the scratchpad
withholds the saved connections' credentials from it instead (`send_guard`).

git is never a sender. A push is the person's own setup to allow or refuse.
"""

from __future__ import annotations

import itertools
import json
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from urllib.parse import unquote_plus

from anton.core.utils.known_reads import (
    HOLE, SAFE_METHODS, BodyFields, graphql_only_reads, is_this_computer, request_only_reads,
)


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
#: The text of a file a command names; None when it isn't found or is too big.
ReadFile = Callable[[str], "str | None"]

_HELP = frozenset({"--help", "-h", "help", "--version", "version"})
_DRY_RUN = re.compile(r"--dry[-_]?run(=(client|server|true))?$")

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
                      "--cli-read-timeout", "--cli-connect-timeout", "--acl", "--cache-control", "--content-type",
                      "--content-disposition", "--content-encoding", "--content-language", "--expires", "--metadata",
                      "--metadata-directive", "--storage-class", "--sse", "--sse-kms-key-id", "--include", "--exclude",
                      "--grants", "--source-region", "--website-redirect", "--expected-size", "--checksum-algorithm"}),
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
    "npm": frozenset({"--prefix", "-C", "--workspace", "-w", "--registry", "--tag", "--access", "--otp", "--userconfig", "--loglevel"}),
    "pnpm": frozenset({"-C", "--dir", "--filter", "-F", "--registry", "--tag", "--access", "--otp"}),
    "yarn": frozenset({"--cwd"}), "bun": frozenset({"--cwd"}),
    "mongosh": frozenset({"--eval", "-f", "--file", "--host", "--port", "-u", "--username", "-p", "--password",
                          "--authenticationDatabase", "--authenticationMechanism"}),
    "redis-cli": frozenset({"-h", "-p", "-s", "-a", "--user", "--pass", "-u", "-n", "-r", "-i", "--pattern", "--count"}),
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
_CURL_READS_FILE = frozenset({"-d", "--data", "--data-binary", "--data-ascii", "--json"})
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


def _http_send(
    method: str, url: str, *, body: BodyFields | None, parts: tuple[CommandPart, ...], text: str | None = None,
) -> CommandSend | None:
    address = _SHELL_VARIABLE.sub(HOLE, url)
    if not re.match(r"[a-z][a-z0-9+.-]*://", address, re.I) and not address.startswith(HOLE):
        address = f"http://{address}"
    if request_only_reads(method, address, body=body, text=text):
        return None
    return CommandSend(why=method, parts=parts)


def _form_fields(data: Sequence[tuple[str, str]]) -> BodyFields | None:
    """The fields of the form curl's data flags make, `-d a=1 -d b=2`; None for anything else, or a name given twice."""
    out: dict[str, str] = {}
    for flag, value in data:
        encodes = flag == "--data-urlencode"  # It encodes the text itself; the others send it as it is written.
        for part in [value] if encodes else value.split("&"):
            name, given, held = part.partition("=")
            if not given or name in out or not re.fullmatch(r"[\w.\[\]-]+", name) or held.startswith("@"):
                return None
            out[name] = held if encodes else unquote_plus(held)
    return out


def _curl(args: Sequence[str], *, written: Mapping[str, str]) -> CommandSend | None:
    words = _split_curl_flags(args)
    if _value(words, "-K", "--config") is not None:
        return CommandSend(why="reads its request from a file", parts=(CommandPart("--config", "a file", shown=False),))
    # `-d @body.json`, where the same script writes `body.json` out, sends what it wrote.
    data = [(flag, written.get(value[1:], value) if value.startswith("@") and flag in _CURL_READS_FILE else value)
            for flag, value in _values(words, *_CURL_DATA)]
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
    if body is None and data and all(part.shown and flag not in _CURL_FORM for part, (flag, _) in zip(parts, data, strict=True)):
        body = _form_fields([(flag, _SHELL_VARIABLE.sub(HOLE, value)) for flag, value in data])
    text = _SHELL_VARIABLE.sub(HOLE, data[0][1]) if len(data) == 1 and parts[0].shown else None
    return next((sent for url in urls or [HOLE]
                 if (sent := _http_send(method.upper(), url, body=body, parts=parts, text=text)) is not None), None)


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
    if url.startswith(":"):  # HTTPie's short form of an address on this computer
        url = f"localhost{url if url[1:2].isdigit() else url[1:]}"
    data = [i for i in items if re.search(r"[^=:]=[^=]|:=|@", i)]
    parts = tuple(CommandPart("item", i, shown="@" not in i) for i in data)
    return _http_send((method or ("POST" if data else "GET")).upper(), url, body=None, parts=parts)


# ── Service programs ──

_GH_READS = frozenset({
    "view", "list", "status", "diff", "checks", "watch", "download", "clone", "checkout", "browse", "token", "verify",
    "get", "co", "ports", "logs", "ls", "show", "trace", "lint", "artifact", "export", "search", "contributors",
    "verify-asset",
})
_GH_LOCAL = frozenset({"search", "status", "browse", "auth", "config", "completion", "alias", "extension", "co", "help"})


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
    r"|validate|simulate|estimate|help|login|start-query|start-live-tail|decode|detect|ls|update-kubeconfig)\b"
)
#: The flags an AWS command gives the SQL it runs in.
_AWS_SQL = ("--query-string", "--sql", "--sqls", "--statement")


def _aws(args: Sequence[str], *, sql_reads: SqlReads) -> CommandSend | None:
    ops = _operands("aws", args)
    if len(ops) < 2 or ops[0] in ("configure", "sso", "help"):
        return None
    if ops[0] == "s3" and ops[1] in ("cp", "sync"):
        # A download writes a file here; an upload, or a copy between buckets, writes there.
        places = ops[2:4]
        if len(places) == 1 and places[0].startswith("s3://") and "-" in args[args.index(places[0]):]:
            return None  # `aws s3 cp s3://bucket/key -` prints the file.
        return None if len(places) == 2 and not places[1].startswith(("s3://", "$")) else CommandSend(why=f"s3 {ops[1]}")
    said = _values(args, *_AWS_SQL)
    if said and ops[0] != "logs" and re.search(r"(query|statement)(-execution)?$", ops[1]):
        reads = all(sql_reads(text) for _, text in said)
        return None if reads else CommandSend(why="SQL", parts=tuple(CommandPart(flag, text) for flag, text in said))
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
    "netlify": frozenset({"deploy"}),
    "firebase": frozenset({"deploy", "hosting:clone", "hosting:disable", "database:set", "database:push",
                           "database:update", "database:remove", "firestore:delete", "functions:delete"}),
    "fly": frozenset({"deploy", "launch", "destroy", "secrets", "scale", "machine", "machines", "apps", "volumes",
                      "ssh"}),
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
    ("fly", "secrets"): frozenset({"list"}),
    ("fly", "scale"): frozenset({"show"}),
    ("fly", "machine"): frozenset({"list", "status"}),
    ("fly", "machines"): frozenset({"list", "status"}),
    ("fly", "apps"): frozenset({"list", "releases"}),
    ("fly", "volumes"): frozenset({"list", "show"}),
}

#: A Kubernetes context a local cluster makes, by the name its tool gives it.
_LOCAL_CLUSTER = re.compile(r"(kind|k3d|k3s|minikube|colima|microk8s|crc)([-_].*)?|docker-desktop|docker-for-desktop"
                            r"|rancher-desktop|orbstack|podman-desktop")
#: The commands that make or start one, after which `kubectl` with no context acts on it.
_STARTS_CLUSTER = frozenset({("kind", "create"), ("minikube", "start"), ("k3d", "cluster"), ("colima", "start")})

#: Programs with deep command groups, whose words read in any place.
_CLOUD_WRITES = frozenset({
    "create", "delete", "update", "deploy", "set", "add", "remove", "import", "patch", "submit", "call", "publish",
    "send", "start", "stop", "restart", "enable", "disable", "undelete", "purge", "invoke", "execute", "resume",
    "suspend", "cancel", "move", "copy", "rename", "restore", "reset", "add-iam-policy-binding",
    "remove-iam-policy-binding", "set-iam-policy", "upload", "attach", "detach", "failover", "promote", "put", "post",
    "insert", "append", "replace", "rollback", "destroy", "edit", "assign", "approve", "reject", "close", "reopen",
    "merge", "comment", "reply", "archive", "trigger", "rerun", "retry", "scale", "grant", "revoke", "invite", "sync",
    "push", "write", "bulk", "terminate", "reboot", "drain", "pause", "transition", "notify", "run", "up", "down", "rm",
    "del", "redeploy", "finalize",
})
#: Programs whose first word is always a group, `run` in `gcloud run services list` among them.
_GROUP_FIRST = frozenset({"gcloud", "az", "doctl", "ibmcloud", "oci"})
#: Words that copy between places, where the last one says which way.
_COPIES = frozenset({"cp", "copy", "mv", "rsync"})
_REMOTE_PLACE = re.compile(r"(gs|s3|az|abfss?|dbfs|https?)://|dbfs:/|@")
_CLOUD_READS = frozenset({
    "list", "ls", "show", "get", "describe", "view", "read", "tail", "logs", "log", "status", "info", "search", "find",
    "query", "download", "export", "wait", "diff", "inspect", "history", "validate", "lint", "test", "whoami", "version",
    "help", "open", "preview", "plan", "count", "exists", "head", "cat", "check", "display", "print", "dev",
    "local", "synth", "build", "serve",
})
_CLOUD_LOCAL = frozenset({"config", "configure", "auth", "login", "logout", "components", "completion", "account"})
#: The ones clear enough to hand a saved credential to a program no table knows.
_SAYS_IT_READS = frozenset({
    "list", "ls", "show", "get", "describe", "view", "read", "tail", "logs", "status", "info", "search", "find", "query",
    "download", "export", "count", "whoami", "pull", "fetch", "diff", "check", "validate", "history",
})
#: Database tools that copy data out, and those that load it.
_DUMPS = frozenset({"pg_dump", "pg_dumpall", "pg_isready", "mysqldump", "mariadb-dump", "mongodump", "mongoexport"})
_LOADS = frozenset({"pg_restore", "mongorestore", "mongoimport", "mysqlimport"})
_CLOUD_PROGRAMS = frozenset({
    "gcloud", "az", "heroku", "doctl", "stripe", "ibmcloud", "oci", "wrangler", "sf", "sfdx", "databricks", "snow",
    "linear", "jira", "acli", "op", "sentry-cli", "circleci", "bk", "argocd", "pulumi", "cdk", "sam", "eb", "ecs-cli",
    "serverless", "sls", "copilot", "supabase", "neonctl", "pscale", "turso", "hf", "huggingface-cli", "twilio",
    "shopify", "launchdarkly", "ldcli", "wandb", "modal", "eas",
})
#: Programs that cut a release: push a tag, publish a package, post its notes. Any of the words, or any run at all.
_RELEASES: dict[str, frozenset[str]] = {
    "semantic-release": frozenset(), "release-it": frozenset(), "np": frozenset(), "release-please": frozenset(),
    "goreleaser": frozenset({"release", "publish", "continue"}), "release-plz": frozenset({"release", "release-pr"}),
    "auto": frozenset({"shipit", "release", "canary", "latest", "next"}),
}
#: What keeps a release on this computer.
_RELEASE_STAYS = frozenset({"--snapshot", "--skip-publish", "--skip=publish", "--print", "-d", "--noop"})
#: Commands that open a way from an address on this computer to another one's
#: server. What goes through it later looks as if it stays here, so opening it asks.
_OPENS_A_WAY = frozenset({
    ("kubectl", "port-forward"), ("kubectl", "proxy"), ("fly", "proxy"), ("flyctl", "proxy"), ("cloud-sql-proxy",),
    ("cloud_sql_proxy",), ("pscale", "connect"), ("heroku", "ps:forward"), ("tsh", "proxy"),
})
#: The one word that says a program no table knows sends. Any other word needs a group before it, as `issue create`.
_ONE_WORD_SENDS = frozenset({"deploy", "publish", "upload", "push"})
#: Service programs' commands that run on this computer.
_RUNS_HERE = frozenset({
    ("supabase", "start"), ("supabase", "stop"), ("supabase", "init"), ("supabase", "gen"), ("supabase", "migration"),
    ("supabase", "test"), ("supabase", "db", "reset"), ("supabase", "db", "start"), ("supabase", "functions", "serve"),
    ("sam", "local"), ("sam", "build"), ("sls", "offline"), ("serverless", "offline"), ("modal", "serve"),
})
#: Programs that build and run things on this computer, whatever their words say.
_LOCAL_PROGRAMS = frozenset({
    "npm", "pnpm", "yarn", "bun", "deno", "node", "uv", "pip", "pip3", "poetry", "pdm", "hatch", "conda", "mamba",
    "cargo", "go", "brew", "apt", "apt-get", "gem", "bundle", "rails", "rake", "mix", "composer", "php", "make", "gmake",
    "just", "task", "nx", "turbo", "docker", "docker-compose", "podman", "kind", "minikube", "colima", "k3d", "nerdctl",
    "systemctl", "launchctl", "pm2", "django-admin", "manage.py", "alembic", "prisma", "drizzle-kit", "knex", "typeorm",
    "sequelize-cli", "dbmate", "flyway", "dbt", "jupyter", "pre-commit", "tmux", "screen", "osascript", "defaults",
    "createdb", "dropdb", "pg_ctl", "initdb", "mysqladmin", "sqlite3", "duckdb", "asdf", "mise", "nvm", "pyenv", "direnv",
    "hg", "svn", "jj", "gt", "vagrant", "packer", "ansible-galaxy", "cmake", "ninja", "bazel", "gradle", "mvn", "dotnet",
    "swift", "xcodebuild", "xcrun", "pod", "flutter", "adb", "tar", "zip", "unzip", "openssl", "ssh-keygen", "gpg",
    # What takes a file or a pattern, which may be named for anything.
    "ls", "cat", "cp", "mv", "rm", "mkdir", "rmdir", "touch", "ln", "tree", "du", "df", "head", "tail", "wc", "sort",
    "uniq", "cut", "tr", "sed", "gsed", "awk", "gawk", "grep", "egrep", "fgrep", "rg", "ag", "ack", "fd", "find", "tee",
    "diff", "cmp", "patch", "file", "stat", "chmod", "chown", "which", "whereis", "type", "command", "man", "less",
    "more", "date", "sleep", "kill", "pkill", "killall", "ps", "top", "lsof", "open", "pbcopy", "printf", "echo", "read",
    "jq", "yq", "xmllint", "bat", "code", "vim", "vi", "nano", "ruby", "perl", "tsx", "ts-node", "time", "watch", "wait",
    "basename", "dirname", "realpath", "readlink", "seq", "xargs", "exit", "return", "trap", "source", ".", "local",
    "declare", "unset", "shift", "function", "for", "while", "if", "case", "python", "python3", "py", "pytest", "ruff",
    "mypy", "black", "eslint", "prettier", "tsc", "vitest", "jest", "playwright", "gt", "git-lfs", "shellcheck",
})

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
    "snow": ("-q", "--query"),
}
#: Programs that run SQL, or a database's own script, from their words or their input.
SQL_PROGRAMS = frozenset({*_SQL_FLAGS, "mongosh", "mongo", "redis-cli"})
_SQL_FILES = ("-f", "--file", "-i")
_SQL_HOSTS = ("-h", "--host")
_THIS_COMPUTER = frozenset({"localhost", "127.0.0.1", "::1"})
#: The flags that point a local program at a server elsewhere.
_SERVER_FLAGS: dict[str, tuple[str, ...]] = {
    "docker": ("-H", "--host"), "docker-compose": ("-H", "--host"), "podman": ("--url",), "systemctl": ("-H", "--host"),
    "mysqladmin": ("-h", "--host"), "createdb": ("-h", "--host"), "dropdb": ("-h", "--host"),
}
_SERVER_READS = frozenset({
    "ps", "images", "stats", "top", "events", "port", "is-active", "is-enabled", "list-units", "ping", "processlist",
    "extended-status", "variables",
})
#: The settings a migration tool or a client reads its server's address from.
_ADDRESS_SETTING = re.compile(r"(\w+_)?(URL|URI|DSN|HOST|ENDPOINT|CONNECTION_STRING)", re.I)
_NAMES_A_DATABASE = re.compile(r"DATABASE|DB|PG|POSTGRES|SQL|DSN|MONGO", re.I)
#: A connection's address or settings, given as one word, that name this computer.
_LOCAL_DATABASE = re.compile(r"^\w+://([^/@]*@)?(localhost|127\.0\.0\.1|\[::1\])([:/?]|$)|(^|\s)host=(localhost|127\.0\.0\.1)(\s|$)")

#: What a command on another computer may run and only look: these programs, and these words of the others.
_REMOTE_LOOKS = frozenset({
    "cat", "ls", "head", "tail", "grep", "egrep", "zgrep", "zcat", "less", "wc", "sort", "uniq", "cut", "tr", "df", "du",
    "free", "uptime", "ps", "top", "who", "w", "whoami", "id", "uname", "printenv", "echo",
    "printf", "stat", "file", "readlink", "realpath", "md5sum", "sha256sum", "journalctl", "dmesg", "lsof", "ss",
    "netstat", "vmstat", "iostat", "nproc", "lscpu", "lsblk", "pwd", "which", "test", "[", "true", "jq", "pgrep",
    "cd", "column",
})
_REMOTE_WORDS: dict[str, frozenset[str]] = {
    "systemctl": frozenset({"status", "show", "cat", "is-active", "is-enabled", "is-failed", "list-units", "list-timers"}),
    "docker": frozenset({"ps", "logs", "images", "stats", "inspect", "top", "version", "info"}),
    "git": frozenset({"status", "log", "diff", "show", "rev-parse", "branch", "describe"}),
    "supervisorctl": frozenset({"status", "tail"}),
    "pm2": frozenset({"list", "ls", "status", "logs", "show"}),
    "kubectl": frozenset({"get", "describe", "logs", "top", "version"}),
    "crontab": frozenset({"-l"}),
}
_SSH_VALUE_FLAGS = frozenset({
    "-B", "-b", "-c", "-D", "-E", "-e", "-F", "-I", "-i", "-J", "-L", "-l", "-m", "-O", "-o", "-p", "-Q", "-R", "-S",
    "-W", "-w",
})
#: What keeps a remote command from only looking: a file it writes, or a command made as it runs.
_REMOTE_WRITES = re.compile(r"(?<![0-9&])>(?!\s*(&|/dev/null))|[12&]>(?!\s*(&|/dev/null))|\$\(|`|<<")

_MAIL_AND_SHELLS = frozenset({"ssh", "sftp", "ftp", "mail", "mailx", "sendmail", "mutt", "msmtp", "swaks", "telnet",
                              "nc", "ncat", "socat", "websocat", "grpcurl"})
_REDIS_READS = frozenset({
    "get", "mget", "keys", "scan", "ping", "info", "ttl", "pttl", "type", "exists", "strlen", "hget", "hgetall", "hkeys",
    "hlen", "hscan", "lrange", "llen", "smembers", "scard", "sismember", "sscan", "zrange", "zscore", "zcard", "zscan",
    "xrange", "xlen", "dbsize", "client", "time", "memory", "object", "xinfo", "slowlog", "lindex", "hexists", "hmget",
    "zcount", "zrank", "zrevrange", "getrange", "bitcount", "pfcount", "randomkey", "lastsave", "role", "echo",
})
_REDIS_LOOKS = frozenset({"--scan", "--bigkeys", "--memkeys", "--hotkeys", "--stat", "--latency"})


#: Every program a table here knows: one of these that `command_sends` finds
#: nothing for only reads, so it may be handed a saved connection's credential.
KNOWN_PROGRAMS = frozenset({
    "curl", "wget", "wget2", "http", "https", "xh", "xhs", "gh", "glab", "aws", "vercel", "gcloud", "az", "heroku",
    "doctl", "stripe", "ibmcloud", "oci", "scp", "rsync", "ansible", "ansible-playbook", *_SERVER_FLAGS,
    *_CLOUD_PROGRAMS, *_WRITE_WORDS, *_MAIL_AND_SHELLS, *SQL_PROGRAMS, *_MIGRATIONS, *_DUMPS, *_LOADS,
})


def names_this_computer(text: str) -> bool:
    """Whether an address or a connection's settings name this computer, or a database file on it."""
    if _LOCAL_DATABASE.search(text) or text.startswith(("sqlite:", "duckdb:", "file:")):
        return True
    host = re.match(r"(?:[a-z][\w+.-]*://)?(?:[^/@]*@)?(\[[^\]]*\]|[^:/?]+)", text, re.I)
    return host is not None and is_this_computer(host.group(1).strip("[]"))


def _uses_a_local_server(env: Mapping[str, str]) -> bool:
    """Whether every server address the command is started with names this
    computer, a database's among them."""
    addresses = {name: value for name, value in env.items() if _ADDRESS_SETTING.fullmatch(name)}
    return any(_NAMES_A_DATABASE.search(name) for name in addresses) and all(
        names_this_computer(value) for value in addresses.values())


#: What psql does for itself, a line at a time: it describes, or sets how it prints.
_PSQL_LOOKS = re.compile(
    r"^[ \t]*\\(d\w*\+?|l\+?|z|conninfo|timing|x|pset|echo|q|a|t|H|c|connect|set|encoding|sf\+?|sv\+?|o(?![ \t]*\|))(?!\w)[^\n]*$",
    re.M | re.I)
#: What psql hands to a program, and the statements it makes of a query's rows.
_PSQL_RUNS = re.compile(r"\\(gexec\b|[og]\w*[ \t]*\|)", re.I)
#: A table or a query copied to a file here, or to the program's output.
_COPIES_OUT = re.compile(
    r"\\?\bcopy\s+(\(.*?\)|[\w.\"]+(\s*\([^)]*\))?)\s+to\s+stdout\b[^;\n]*"
    r"|^[ \t]*\\copy\s+(\([^\n]*\)|[\w.\"]+(\s*\([^)\n]*\))?)\s+to\b(?![^\n]*\bprogram\b)[^\n]*$", re.I | re.S | re.M)


def _statements_read(text: str, *, sql_reads: SqlReads) -> bool:
    """Whether what a SQL program is given only reads, psql's own commands and `COPY ... TO STDOUT` included."""
    text = re.sub(r"(?<=\s)\\\\(?=\s)", "\n", text)  # psql reads what follows `\\\\` as another line.
    if _PSQL_RUNS.search(text):
        return False
    copied = [m.group(1) or m.group(3) for m in _COPIES_OUT.finditer(text)]
    rest = _PSQL_LOOKS.sub("", _COPIES_OUT.sub("select 1", text))
    return (not rest.strip(" \t\n;") or sql_reads(rest)) and all(not c.startswith("(") or sql_reads(c[1:-1]) for c in copied)


def _sql(
    verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads, read_file: ReadFile,
) -> CommandSend | None:
    if any(a in ("-l", "--list", "-V", "--version") for a in args):
        return None
    if _value(args, *_SQL_HOSTS) in _THIS_COMPUTER or any(_LOCAL_DATABASE.search(a) for a in args):
        return None
    if verb == "bq":
        ops = _operands(verb, args)
        if not ops or ops[0] in ("ls", "show", "head", "version", "wait"):
            return None
        said = [("query", ops[-1])] if ops[0] == "query" and len(ops) > 1 else []
        if said and any(a.partition("=")[0].lstrip("-") in _BQ_KEEPS for a in args):
            return CommandSend(why="a table its query fills", parts=(CommandPart("query", ops[-1]),))
    else:
        said = _values(args, *_SQL_FLAGS[verb])
        if not said and stdin is not None:
            said = [("input", stdin)]
    files = [(flag, name, read_file(name)) for flag, name in _values(args, *_SQL_FILES)] if verb != "mysql" else []
    texts = [text for _, text in said] + [text for _, _, text in files]
    if texts and all(text is not None and _statements_read(text, sql_reads=sql_reads) for text in texts):
        return None
    parts = tuple(CommandPart(flag, text) for flag, text in said)
    parts += tuple(CommandPart(f"{flag} {name}", text or name, shown=text is not None) for flag, name, text in files)
    return CommandSend(why="SQL", parts=parts)


#: The flags that have a BigQuery query keep its answer in a table, or run again later.
_BQ_KEEPS = frozenset({"destination_table", "append_table", "replace", "schedule"})


def _mongosh(args: Sequence[str]) -> CommandSend | None:
    text = _value(args, "--eval")
    places = [*_operands("mongosh", args), *(value for _, value in _values(args, "--host"))]
    if text is not None and all(names_this_computer(p) or re.fullmatch(r"[\w-]+", p) for p in places) and (
        _value(args, "-f", "--file") is None and not re.search(r"\b(connect|Mongo|load)\(", text)
    ):
        return None  # With no address, or only a database's name, it goes to the server on this computer.
    if text is not None and not re.search(r"\.(insert|update|delete|drop|replace|remove|create|rename|bulk)\w*\(", text):
        return None
    return CommandSend(why="a database script", parts=() if text is None else (CommandPart("--eval", text),))


def _decisive_word(ops: Sequence[str], args: Sequence[str]) -> str | None:
    """The first of a command's words that says whether it writes, as `create`
    in `issue create`; None when a word that reads comes first, or none says.
    Words past the first flag are values as often as verbs, so they don't count."""
    before_flags = []
    for word in args[args.index(ops[0]):] if ops else ():
        if word.startswith("-"):
            break
        before_flags.append(word)
    for op in before_flags:
        for word in (op, *re.split(r"[:_-]", op)[:1], *re.split(r":", op)[1:], *op.split("-")[1:][-1:]):
            if word in _CLOUD_READS:
                return None
            if word in _CLOUD_WRITES:
                return op
    return None


def _past_first_flags(args: Sequence[str]) -> Sequence[str]:
    """The words past the flags a command starts with, each taken with the
    value after it: `tool --config f.json --api-key k push` starts at `push`."""
    at = 0
    while at < len(args) and args[at].startswith("-"):
        alone = "=" in args[at] or at + 1 < len(args) and (
            args[at + 1].startswith("-") or args[at + 1] in _CLOUD_WRITES | _CLOUD_READS
        )
        at += 1 if alone else 2
    return args[at:]


def says_it_reads(args: Sequence[str]) -> bool:
    """Whether the first word a program is given says it only reads, as `query` does."""
    words = _past_first_flags(args)
    return bool(words) and words[0] in _SAYS_IT_READS


def starts_local_cluster(verb: str, args: Sequence[str]) -> bool:
    """Whether a command makes or starts a Kubernetes cluster on this computer."""
    return (verb, *args[:1]) in _STARTS_CLUSTER


def _only_looks(args: Sequence[str], *, sql_reads: SqlReads) -> bool:
    """Whether what `ssh` runs on another computer only looks."""
    at = 0
    while at < len(args) and args[at].startswith("-"):
        at += 2 if args[at] in _SSH_VALUE_FLAGS else 1
    remote = " ".join(args[at + 1:])
    tunnels = any(a.startswith(("-L", "-R", "-D")) for a in args[:at])
    return bool(remote.strip()) and not tunnels and looks_only(remote, sql_reads=sql_reads)


def looks_only(text: str, *, sql_reads: SqlReads) -> bool:
    """Whether a command line run on another computer only looks: each
    command of it is one that prints something, and none writes a file."""
    if _REMOTE_WRITES.search(re.sub(r"'[^']*'|\"[^\"$`]*\"", " x ", text)):
        return False
    reader = shlex.shlex(text, posix=True, punctuation_chars="|&;\n")
    reader.whitespace, reader.whitespace_split, reader.commenters = " \t\r", True, ""
    commands: list[list[str]] = [[]]
    try:
        for word in reader:
            if word.strip("|&;\n"):
                commands[-1].append(word)
            else:
                commands.append([])
    except ValueError:
        return False
    return all(_words_look_only(words, sql_reads=sql_reads) for words in commands if words)


def _words_look_only(words: Sequence[str], *, sql_reads: SqlReads) -> bool:
    words = list(itertools.dropwhile(lambda w: re.fullmatch(r"\w+=\S*|sudo|2?>&?\S*", w), words))
    if not words:
        return True
    verb, rest = words[0].rpartition("/")[2], words[1:]
    if verb in ("sh", "bash", "ash") and len(rest) == 2 and re.fullmatch(r"-l?c", rest[0]):
        return looks_only(rest[1], sql_reads=sql_reads)
    if verb in ("psql", "mysql", "mariadb"):
        said = _values(rest, *_SQL_FLAGS[verb])
        return bool(said) and not _values(rest, *_SQL_FILES) and all(
            _statements_read(text, sql_reads=sql_reads) for _, text in said)
    if verb == "redis-cli":
        return any(w.lower() in _REDIS_READS for w in _operands(verb, rest)[:1])
    first = next((w for w in rest if not w.startswith("-") or verb == "crontab"), None)
    if verb == "docker" and first == "exec":
        inner = rest[rest.index("exec") + 1:]
        named = next((i for i, w in enumerate(inner) if not w.startswith("-")), len(inner))
        return _words_look_only(inner[named + 1:], sql_reads=sql_reads) and len(inner) > named + 1
    return verb in _REMOTE_LOOKS or words == ["env"] or first in _REMOTE_WORDS.get(verb, frozenset())


def _wrangler(ops: Sequence[str], args: Sequence[str], *, sql_reads: SqlReads) -> CommandSend | None:
    if ops[:2] == ["d1", "execute"]:
        text = _value(args, "--command")
        if "--remote" not in args or text is not None and sql_reads(text):
            return None
        return CommandSend(why="SQL", parts=() if text is None else (CommandPart("--command", text),))
    if "--local" in args or ops[:1] and ops[0] in ("dev", "types", "init", "build"):
        return None
    word = "secret" if ops[:1] == ["secret"] and ops[1:2] != ["list"] else _decisive_word(ops, args)
    return None if word is None else CommandSend(why=" ".join(ops[:3]))


def _copies_to_here(verb: str, ops: Sequence[str]) -> bool:
    """Whether a cloud program's copy brings a file here: `gcloud storage cp gs://bucket/key .`."""
    at = next((i for i, op in enumerate(ops[:4]) if op in _COPIES), None)
    return verb in _CLOUD_PROGRAMS and at is not None and len(ops) > at + 2 and not _REMOTE_PLACE.match(ops[-1])


def _another_service(verb: str, ops: Sequence[str], args: Sequence[str]) -> CommandSend | None:
    """A service's own program: its words say what it does as a method's name
    does. One no table knows counts when a group and a verb say it writes, as
    `issue create`, or one word does, as `deploy`."""
    if _copies_to_here(verb, ops):
        return None
    if ops[:1] and ops[0] in _CLOUD_LOCAL or "--local" in args or any((verb, *ops[:n]) in _RUNS_HERE for n in (1, 2)):
        return None
    if verb not in _CLOUD_PROGRAMS and args[:1] and args[0].startswith("-"):
        args = _past_first_flags(args)
        ops = _operands(verb, args)
    word = _decisive_word(ops[1:] if verb in _GROUP_FIRST else ops, args)
    if verb in _CLOUD_PROGRAMS:
        copies = next((op for op in ops[1:3] if op in _COPIES or op.startswith("upload")), None)
        word = word or copies or ("new" if verb == "sentry-cli" and "new" in ops[1:2] else None)
    if word is None or verb in _LOCAL_PROGRAMS or "/" in word or "." in word:
        return None
    one_word = word in _ONE_WORD_SENDS or word.rpartition("-")[2] in _ONE_WORD_SENDS
    if verb not in _CLOUD_PROGRAMS and not (one_word if word == ops[0] else word in _CLOUD_WRITES):
        return None
    return CommandSend(why=" ".join(ops[:3]))


def command_sends(
    verb: str, args: Sequence[str], *, stdin: str | None, sql_reads: SqlReads,
    read_file: ReadFile = lambda name: None, env: Mapping[str, str] = MappingProxyType({}),
    written: Mapping[str, str] = MappingProxyType({}),
) -> CommandSend | None:
    """What `verb`, a program's name, sends outside this computer given
    `args`, with the text its input gives it; None when it surely sends
    nothing, or when nothing here says it does. `read_file` gives a project
    file's text, `env` what the shell sets for the command, and `written` the
    text of each file the script around it writes out."""
    if verb == "git" or "--help" in args or len(args) == 1 and args[0] in _HELP:
        return None
    if verb == "curl":
        return _curl(args, written=written)
    if verb in ("wget", "wget2"):
        return _wget(args)
    if verb in ("http", "https", "xh", "xhs"):
        return _httpie(args)
    if any(_DRY_RUN.match(a) for a in args):
        return None
    if verb in ("gh", "glab"):
        return _gh(verb, args)
    if verb == "aws":
        endpoint = _value(args, "--endpoint-url") or env.get("AWS_ENDPOINT_URL")
        return None if endpoint and names_this_computer(endpoint) else _aws(args, sql_reads=sql_reads)
    if verb in _SQL_FLAGS and (verb != "snow" or "sql" in args):
        return _sql(verb, args, stdin=stdin, sql_reads=sql_reads, read_file=read_file)
    if verb == "mongosh" or verb == "mongo":
        return _mongosh(args)
    ops = _operands(verb, args)
    if verb == "redis-cli":
        address = _value(args, "-u") or _value(args, "-h")
        if address is None or names_this_computer(address):
            return None
        looks = any(a in _REDIS_LOOKS for a in args) or ops[:1] and ops[0].lower() in _REDIS_READS
        return None if looks else CommandSend(why="a Redis command")
    if ops and ops[0] in _PUBLISH.get(verb, frozenset()) or verb == "yarn" and ops[:2] == ["npm", "publish"]:
        return CommandSend(why=ops[0])
    server = _value(args, *_SERVER_FLAGS[verb]) if verb in _SERVER_FLAGS else None
    server = server or (env.get("DOCKER_HOST") if verb.startswith("docker") else None)
    if server and not names_this_computer(server) and not server.startswith(("unix:", "npipe:")):
        return None if ops[:1] and ops[0] in _CLOUD_READS | _SERVER_READS else CommandSend(why=f"on {server}")
    if verb in ("ansible", "ansible-playbook"):
        here = _value(args, "-c", "--connection") == "local" or any(a in ("--check", "-C", "--syntax-check") for a in args)
        return None if here or any(a.startswith("--list-") for a in args) else CommandSend(why="changes the hosts it names")
    if any(tuple(ops[:len(words)]) == words for words in _MIGRATIONS.get(verb, ())):
        return None if _uses_a_local_server(env) else CommandSend(why="changes the database the project's settings name")
    if verb in ("docker", "podman") and "push" in ops[:3] or verb in ("docker", "podman") and "build" in ops[:2] and any(
        a == "--push" or a.startswith("--output=type=registry") or a == "type=registry" for a in args
    ):
        return CommandSend(why="push")
    if verb in _DUMPS:
        return None
    if verb in _LOADS:
        address = _value(args, *_SQL_HOSTS, "-d", "--dbname", "--uri")
        here = address is not None and names_this_computer(address)
        return None if here or verb == "pg_restore" and address is None else CommandSend(why="loads a database")
    if verb in ("kubectl", "helm"):
        context = _value(args, "--context", "--kube-context")
        if context is not None and _LOCAL_CLUSTER.fullmatch(context):
            return None
    if (verb, *ops[:1]) in _OPENS_A_WAY or (verb,) in _OPENS_A_WAY or "start-iap-tunnel" in ops[:3]:
        return CommandSend(why="opens a way to another computer")
    if verb == "kubectl" and ops[:1] == ["exec"] and "--" in args:
        if _words_look_only(args[args.index("--") + 1:], sql_reads=sql_reads):
            return None
    if verb in ("fly", "flyctl") and ops[:1] == ["ssh"]:
        text = _value(args, "-C", "--command")
        if text is not None and looks_only(text, sql_reads=sql_reads):
            return None
    if verb == "kubectl" and ops[:1] == ["cp"] and len(ops) > 2 and ":" not in ops[-1]:
        return None
    if verb in _RELEASES and not _RELEASE_STAYS & set(args) and (not _RELEASES[verb] or set(ops[:1]) & _RELEASES[verb]):
        return CommandSend(why="cuts a release")
    if verb in _WRITE_WORDS:
        return _write_word(verb, ops, args)
    if verb == "vercel":
        if not ops or ops[0] in ("deploy", "redeploy", "promote", "rollback", "rm", "remove"):
            return CommandSend(why=ops[0] if ops else "deploy")
        word = None if ops[0] in ("dev", "build", "pull", "link", "logs", "inspect") else _decisive_word(ops[1:], args)
        return None if word is None else CommandSend(why=" ".join(ops[:2]))
    if verb == "wrangler":
        return _wrangler(ops, args, sql_reads=sql_reads)
    if verb == "ssh" and _only_looks(args, sql_reads=sql_reads):
        return None
    if verb in ("nc", "ncat") and any(re.fullmatch(r"-\w*z\w*", a) for a in args):
        return None  # `nc -z` looks whether a port answers.
    if verb in _MAIL_AND_SHELLS:
        return CommandSend(why="opens a connection")
    if verb == "rsync" and any(re.fullmatch(r"-[a-zA-Z]*n[a-zA-Z]*", a) for a in args):
        return None  # `-n` is its dry run.
    if verb in ("scp", "rsync"):
        return CommandSend(why="upload") if ops and re.match(r"[^/\\]+:", ops[-1]) and not re.match(r"[A-Za-z]:\\", ops[-1]) else None
    return _another_service(verb, ops, args)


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
