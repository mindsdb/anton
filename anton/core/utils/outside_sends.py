"""What a scratchpad cell sends outside this computer, read from its code.

`find_cell_writes` with scope "outside" asks `OutsideSends` two things of each
piece of code it reads: what that code sends (`sends`), and whether code the
check can't read holds the cell (`holds_unread`).

A request holds the cell unless `known_reads` knows it only reads. A program
holds it when `sender_programs` says its command sends. A library's method
holds it when its name says it writes, or when the check can't tell and the
call is handed a saved connection's credential. Changing a file here, running
tests, installing packages, git and a server on this computer never hold it.

What this module can't see, the scratchpad's own process still refuses or
withholds (`send_guard`).
"""

from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import copy
import functools
import glob
import json
import os
import posixpath
import re
import shlex
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from urllib.parse import urlsplit

from anton.core.utils import write_check as wc
from anton.core.utils.known_reads import HOLE, BodyFields, graphql_only_reads, is_this_computer, request_only_reads
from anton.core.utils.sender_programs import (
    KNOWN_PROGRAMS, SQL_PROGRAMS, CommandPart, command_sends, json_fields, names_this_computer, says_it_reads,
)
from anton.core.utils.write_check import OutsideSend, SendRoute, SentPart
from anton.utils.datasources import scrub_output

# ── The libraries a call can come from ────────────────────────────────────

_HTTP_LIBRARIES = frozenset({
    "requests", "httpx", "httpx2", "aiohttp", "urllib3", "urllib", "http", "curl_cffi", "requests_oauthlib",
    "google.auth.transport",
})
#: Service clients: a method that writes, or one the check can't tell, sends.
_SERVICE_LIBRARIES = frozenset({
    "boto3", "aioboto3", "slack_sdk", "slack", "slack_bolt", "hubspot", "stripe", "googleapiclient", "google.cloud",
    "gspread", "notion_client", "twilio", "sendgrid", "github", "gitlab", "jira", "atlassian", "simple_salesforce",
    "O365", "exchangelib", "tweepy", "discord", "telegram", "telebot", "pinecone", "qdrant_client", "weaviate",
    "neo4j", "firebase_admin", "supabase", "pyairtable", "asana", "trello", "zenpy", "intercom", "paramiko", "ftplib",
    "pysftp", "fabric", "kubernetes", "azure", "yagmail", "redmail", "resend", "postmarker", "praw", "shopify",
    "kafka", "confluent_kafka", "pika", "smtplib", "linear_sdk", "msgraph", "apprise", "mailchimp_marketing",
    "docker", "s3fs", "gcsfs", "elasticsearch", "xmlrpc", "imaplib", "databricks.sdk", "datadog", "datadog_api_client",
    "newrelic", "pagerduty", "pdpyras", "launchdarkly_api", "auth0", "okta", "cloudflare", "algoliasearch", "meilisearch",
    "typesense", "airflow_client", "huggingface_hub", "wandb", "mlflow", "dropbox", "boxsdk", "box_sdk_gen", "pydrive2",
    "vonage", "plivo", "messagebird", "mattermostdriver", "zulip", "facebook_business", "googleads", "square", "braintree",
    "paypalrestsdk", "docusign_esign", "hvac", "nats", "pulsar", "paho", "aiokafka", "aiosmtplib", "aioboto3",
    "opensearchpy", "chromadb", "pymilvus", "clickup", "todoist_api_python", "monday", "zendesk", "zdesk", "freshdesk",
    "googlemaps", "google_auth_oauthlib", "pygsheets", "ezsheets", "ghapi", "bitbucket", "tableauserverclient",
})
#: The ones that open a connection of their own, whose calls the pad's guard can't tell apart.
_OWN_TRANSPORT = frozenset({
    "paramiko", "pysftp", "fabric", "ftplib", "kafka", "confluent_kafka", "aiokafka", "pika", "nats", "pulsar", "paho",
    "smtplib", "aiosmtplib", "imaplib", "elasticsearch", "opensearchpy", "google.cloud", "googleads", "firebase_admin",
    "docker", "pinecone", "pymilvus", "neo4j",
})
#: Libraries that answer a request in this process, in place of the service it names.
_MOCKS = frozenset({
    "responses", "requests_mock", "respx", "moto", "pytest_httpx", "aioresponses", "werkzeug.test",
})
_MOCK_TRANSPORTS = frozenset({"MockTransport", "ASGITransport", "WSGITransport", "ASGIWebSocketTransport"})
#: Browsers a cell drives, and what it does on a page that may change something there.
_BROWSER_LIBRARIES = frozenset({"playwright", "patchright", "pyppeteer", "selenium"})
_BROWSER_ACTIONS = frozenset({
    "click", "dblclick", "tap", "press", "press_sequentially", "type", "fill", "check", "uncheck", "set_checked",
    "select_option", "set_input_files", "submit", "send_keys", "dispatch_event", "evaluate", "execute_script",
})
_BROWSER_VISITS = frozenset({"goto", "get"})
#: Model clients: an answer changes nothing the user owns, a stored file does.
_MODEL_LIBRARIES = frozenset({
    "openai", "anthropic", "google.genai", "google.generativeai", "groq", "mistralai", "cohere", "litellm",
})
_MODEL_STORES = frozenset({"files", "uploads", "batches", "fine_tuning", "vector_stores", "containers"})
#: Databases: `write_check` reads the SQL they run, so only text it can't read counts here.
_DATABASE_LIBRARIES = frozenset({
    "psycopg", "psycopg2", "pymysql", "mysql", "MySQLdb", "sqlalchemy", "snowflake", "databricks.sql",
    "databricks.sqlalchemy", "databricks.connect", "duckdb",
    "sqlite3", "pyodbc", "oracledb", "pymssql", "asyncpg", "clickhouse_connect", "clickhouse_driver", "trino",
    "prestodb", "redshift_connector", "vertica_python", "pymongo", "redis", "cassandra", "pandas", "polars", "ibis",
    "connectorx", "adbc_driver_postgresql", "sqlmodel",
})
#: Databases in the pad's own process, or whose writes `write_check` reads by method.
_OWN_READING = frozenset({"sqlite3", "duckdb", "pymongo", "redis"})
_BULK_LOADERS = frozenset({
    "clickhouse_connect", "clickhouse_driver", "asyncpg", "psycopg", "psycopg2", "snowflake", "adbc_driver_postgresql",
})
_BULK_LOADS = frozenset({
    "insert", "insert_df", "insert_arrow", "load", "copy", "copy_from", "copy_expert", "copy_records_to_table",
    "bulk_insert", "append",
})
#: Calls that write a frame or a file into a database's table, whatever client they hang off.
_TABLE_WRITERS = frozenset({
    "to_gbq", "write_pandas", "write_database", "save_as_table", "saveAsTable", "insertInto", "insert_into",
    "load_table_from_dataframe", "load_table_from_json", "load_table_from_file", "load_table_from_uri",
})
#: Modules that send nothing, whatever they are handed.
_LOCAL_LIBRARIES = frozenset({
    "os", "sys", "json", "base64", "hashlib", "hmac", "re", "logging", "urllib.parse", "pathlib", "time", "datetime",
    "pprint", "string", "textwrap", "copy", "itertools", "functools", "collections", "io", "csv", "tempfile", "shutil",
    "dotenv", "jwt", "typing", "dataclasses", "yaml", "tomllib", "secrets", "uuid", "shlex", "getpass",
    "configparser", "queue", "multiprocessing", "threading", "contextlib", "math", "statistics", "pydantic",
})
#: Frameworks whose `.post("/path")` declares a route or tests one in this process.
_SERVER_LIBRARIES = frozenset({
    "fastapi", "starlette", "flask", "django", "sanic", "bottle", "litestar", "aiohttp.web", "falcon", "quart",
})

# ── What a method's name says it does ─────────────────────────────────────

_READ_WORDS = frozenset(
    "get list read search find fetch query describe retrieve count head info history replies lookup download scan "
    "select filter iter paginate show view status test check exists members export load items all first page pages "
    "profile permalink ls stat fetchall fetchone peek poll receive tail watch validate estimate preview diff compare "
    "login connect authenticate auth whoami me uid noop listdir nlst mlsd retr retrbinary retrlines cwd pwd".split()
)
_WRITE_WORDS = frozenset(
    "create add append insert update upsert put post send delete remove publish upload write patch replace merge "
    "archive unarchive invite kick invoke trigger submit copy move rename share unshare grant revoke cancel refund "
    "charge pay transfer approve reject assign comment reply forward react modify trash untrash clear register "
    "subscribe transition sync push deploy terminate reboot tag untag associate attach schedule restore purge drop "
    "truncate notify alert message email mail dm tweet broadcast bulk ingest log track emit produce enqueue book order "
    "buy sell import stor storbinary storlines exec sendall set fire store expunge".split()
)
_READ_LEADS = frozenset({"get", "list", "search", "find", "fetch", "describe", "read", "download", "is", "has"})
#: Methods that open, close or shape, and say nothing about a write.
_NEUTRAL_METHODS = frozenset({
    "close", "connect", "login", "quit", "starttls", "ehlo", "commit", "rollback", "auth", "authenticate", "configure",
    "set_debuglevel", "disconnect", "strip", "split", "startswith", "endswith", "encode", "decode", "lower", "upper",
    "format", "join", "keys", "values", "items", "setdefault",
})

Verdict = Literal["read", "write", "unknown"]


def _name_verdict(name: str) -> Verdict:
    """What a method's name says it does, by its words."""
    if name[:1].isupper():
        return "unknown"
    words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)]
    if words and words[0] not in _READ_LEADS and any(w in _WRITE_WORDS for w in words):
        return "write"
    return "read" if words[:1] and (words[0] in _READ_LEADS or any(w in _READ_WORDS for w in words)) else "unknown"


def _credential_names(text: str) -> set[str]:
    """The saved connections' variables a text names."""
    return set(re.findall(r"\bDS_\w+", text))


def _comes_from(dotted: str, libraries: AbstractSet[str]) -> bool:
    return any(dotted == name or dotted.startswith(f"{name}.") for name in libraries)


# ── SQL ───────────────────────────────────────────────────────────────────

_SQL_LEAD = re.compile(
    r"\s*(--[^\n]*\n\s*|/\*.*?\*/\s*|\(\s*)*(select|with|show|describe|desc|explain|values|pragma|use|set|list|begin"
    r"|commit|rollback|start|declare|fetch|table)\b", re.I | re.S,
)
_SQL_RUNNERS = frozenset({
    "execute", "executemany", "executescript", "read_sql", "read_sql_query", "fetch", "fetchrow", "fetchval",
    "exec_driver_sql", "sql", "query", "query_df", "command",
})
_SQL_FILE_LIMIT = 400_000


def _sql_reads(text: str | None) -> bool:
    """Whether SQL a program or a request carries only reads, by `write_check`'s own reading of it."""
    return text is not None and _SQL_LEAD.match(text) is not None and not wc.write_statements(
        text.replace(HOLE, "x"), prose=False
    )


def _sql_file_reads(path: str) -> bool:
    files = glob.glob(path) if any(c in path for c in "*?[") else [path]
    return bool(files) and all(
        os.path.isfile(f) and os.path.getsize(f) < _SQL_FILE_LIMIT
        and not wc.write_statements(Path(f).read_text(encoding="utf-8", errors="replace"), prose=False)
        for f in files
    )


# ── Reading a value ───────────────────────────────────────────────────────

_PASS_THROUGH_CALLS = frozenset({
    "json.dumps", "orjson.dumps", "ujson.dumps", "bytes", "str", "dict", "gzip.compress", "zlib.compress",
    "textwrap.dedent", "urllib.parse.urlencode", "json.loads",
})
_PASS_THROUGH_METHODS = frozenset({"encode", "decode", "strip", "dedent"})
_LITERAL_NODES = (ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Set, ast.UnaryOp, ast.USub)
_ENVIRONMENT_READS = frozenset({"os.environ.get", "os.getenv", "os.environ.pop"})
_PLAIN_BUILTINS = frozenset({
    "print", "len", "bool", "isinstance", "type", "hash", "sorted", "any", "all", "repr", "id", "int", "float",
    "range", "min", "max", "sum",
})
#: Methods that hand a client its credential after it is made.
_SETS_ON = re.compile(r"update|login|auth\w*|set_\w+|connect|configure")
_MODEL_ADDRESSES = frozenset({"OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"})
#: Arguments the card leaves off: the address, shown on its own, and those that carry no content.
_QUIET_ARGUMENTS = frozenset({
    "url", "method", "headers", "timeout", "auth", "verify", "token", "cookies", "proxies", "cert", "ssl",
    "allow_redirects", "follow_redirects", "stream",
})
_PART_CHARS = 2000
#: The arguments a client takes its server's address by, and the clients that find one here with none given.
_ADDRESS_ARGUMENTS = frozenset({
    "host", "hosts", "hostname", "server", "endpoint_url", "base_url", "url", "uri", "dsn", "bootstrap_servers",
    "bootstrap.servers", "conninfo", "address",
})
_HERE_BY_DEFAULT = frozenset({"redis.Redis", "redis.StrictRedis", "pymongo.MongoClient"})


def _plain(text: str) -> str:
    """`write_check`'s numbered placeholders as the one `known_reads` reads."""
    return wc._NUMBERED_HOLE.sub(HOLE, text)


def _shown(text: str) -> str:
    """A command's text for the card: credentials scrubbed, a run-time part in braces."""
    return scrub_output(
        wc._NUMBERED_HOLE.sub("{...}", text).replace(wc._HOLE, "{...}").replace(wc._NOT_LITERAL, "{...}")
        .replace(HOLE, "{...}")
    )


def _call_chain(node: ast.AST) -> tuple[ast.AST, list[str]]:
    """What a call goes through, from its root: `svc.users().send` is `svc`, then `users` and `send`."""
    names: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, (ast.Subscript, ast.Await)):
            node = node.value
        else:
            return node, names[::-1]


def _chain_calls(node: ast.AST) -> Iterator[ast.Call]:
    """The calls a value goes through, the last first."""
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript, ast.Await)):
        if isinstance(node, ast.Call):
            yield node
            node = node.func
        else:
            node = node.value


class _Values:
    """Reads what a value in a cell holds, through the names that lead to it."""

    def __init__(self, reader: wc._Reader) -> None:
        self.reader = reader
        self._tracing: set[int] = set()

    def one(self, node: ast.AST) -> ast.AST:
        """What a name holds, when it surely holds one thing; else the name."""
        for _ in range(8):
            if not isinstance(node, ast.Name):
                break
            passed = self.reader.argument_of(node)
            if passed is not None:
                node = passed.node
                continue
            found = self.reader.bindings_of(node.id, node=node)
            if len(found) != 1 or found[0].how != "value" or self.reader.list_growth(name=node.id, binding=found[0]):
                break
            node = found[0].value
        return node

    def unwrap(self, node: ast.AST) -> ast.AST:
        """A value under the calls that only change how it is written, as `json.dumps(x).encode()` is `x`."""
        for _ in range(8):
            node = self.one(node)
            if isinstance(node, ast.Await):
                node = node.value
            elif isinstance(node, ast.Call) and node.args and self.reader.dotted(node.func) in _PASS_THROUGH_CALLS:
                node = node.args[0]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _PASS_THROUGH_METHODS):
                node = node.func.value
            else:
                break
        return node

    def text(self, node: ast.AST | None) -> str | None:
        """A value's text, `HOLE` where the code picks a part; None when none of it is written out."""
        if node is None:
            return None
        node = self.unwrap(node)
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            return node.value.decode("utf-8", errors="replace")
        text = _plain(wc._url_text(node, self.reader))
        if text.replace(HOLE, "").strip():
            return text
        built = wc._sql_text(node, self.reader)
        return None if built is None else _plain(built)

    def fields(self, node: ast.AST | None) -> dict[str, ast.AST] | None:
        """The keys a dict visibly holds, with their values; None when the check can't read them all."""
        if node is None:
            return None
        node = self.unwrap(node)
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                return None
            return {str(key.value): value for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant)}
        if isinstance(node, ast.Call) and self.reader.dotted(node.func) == "dict" and not node.args:
            return {k.arg: k.value for k in node.keywords if k.arg}
        return None

    def body(self, node: ast.AST | None, *, depth: int = 0) -> BodyFields | None:
        """A request's body as `known_reads` takes it."""
        if node is None:
            return None
        held = self.fields(node)
        if held is None:
            text = self.text(node)
            return None if text is None else json_fields(text)
        return {
            name: inner if depth < 4 and (inner := self.body(value, depth=depth + 1)) is not None else self.text(value)
            for name, value in held.items()
        }

    def library(self, node: ast.AST, *, depth: int = 0) -> str:
        """The dotted name a value comes from: `WebClient(token=t).chat` is `slack_sdk.WebClient.chat`."""
        if depth > 8:
            return ""
        root, names = _call_chain(node)
        if not isinstance(root, ast.Name):
            return ""
        module = self.reader.import_of(root)
        if module:
            return ".".join([module, *names])
        for binding in self.reader.bindings_of(root.id, node=root):
            if binding.how in ("value", "context"):
                values = [binding.value]
            elif binding.how == "param":
                values = [a.node for a in self.reader.args_for(binding.value, root.id) if a is not None]
            else:
                values = []
            for value in values:
                found = self.library(value, depth=depth + 1)
                if found:
                    return found
        return ""

    # This computer's own servers

    def stays_here(self, call: ast.Call) -> bool:
        """Whether a call acts on a server on this computer: the client it
        goes through, or the one it is handed, was made with this computer's
        address and no other."""
        root, _ = _call_chain(call.func)
        library_function = (isinstance(root, ast.Name) and self.reader.import_of(root) is not None
                            and len(list(_chain_calls(call))) == 1)
        if library_function or wc._last_name(call.func) in ("create_all", "drop_all"):
            # `execute_values(cursor, sql, rows)`, `metadata.create_all(engine)`: the handle is an argument.
            return self.made_here(*(a for a in (*call.args, *(k.value for k in call.keywords)) if isinstance(a, ast.Name)))
        return isinstance(call.func, ast.Attribute) and self.made_here(call.func.value)

    def made_here(self, *sources: ast.AST) -> bool:
        found = [here for source in sources for here in self._addresses(source)]
        return bool(found) and all(found)

    def _addresses(self, node: ast.AST, *, depth: int = 0) -> Iterator[bool]:
        """For each address a value's makers were given, whether it is this computer's."""
        if depth > 8:
            return
        root, _ = _call_chain(node)
        if isinstance(root, ast.Name) and self.reader.import_of(root) is not None:
            made = next((n for n in _chain_calls(node) if _call_chain(n.func)[0] is root), None)
            if made is not None and self.reader.dotted(made.func).startswith("os."):
                yield False  # `os.getenv("DATABASE_URL", "postgresql://localhost/app")`: the setting may name any server.
            elif made is not None:
                yield from self._given_addresses(made, depth=depth)
        elif isinstance(root, ast.Name):
            for binding in self.reader.bindings_of(root.id, node=root):
                if binding.how in ("value", "context"):
                    yield from self._addresses(binding.value, depth=depth + 1)
                elif binding.how == "param":
                    for given in self.reader.args_for(binding.value, root.id):
                        if given is not None:
                            yield from self._addresses(given.node, depth=depth + 1)

    def _given_addresses(self, made: ast.Call, *, depth: int) -> Iterator[bool]:
        """The addresses a library's own function was handed, as `connect("postgresql://localhost/app")` was."""
        given = [("", a) for a in made.args] + [(k.arg or "", k.value) for k in made.keywords]
        named = False
        for name, value in given:
            if isinstance(value, ast.Name) and self.reader.import_of(value) is None and not isinstance(
                self.one(value), (ast.Constant, ast.JoinedStr, ast.BinOp)
            ):
                yield from self._addresses(value, depth=depth + 1)
                continue
            text = self.text(value)
            # A positional argument may be the address. A named one that isn't, as a `redirect_uri`, says nothing.
            if name in _ADDRESS_ARGUMENTS or not name and (text is None or "://" in text or is_this_computer(text)):
                named = True
                yield text is not None and names_this_computer(text)
        if not named and self.reader.dotted(made.func) in _HERE_BY_DEFAULT and not given:
            yield True

    def built_on_model_address(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether an address starts from the model provider's own setting."""
        if node is None or depth > 6:
            return False
        for inner in ast.walk(node):
            if isinstance(inner, ast.Constant) and inner.value in _MODEL_ADDRESSES:
                return True
            if isinstance(inner, ast.Name):
                held = self.one(inner)
                if held is not inner and self.built_on_model_address(held, depth=depth + 1):
                    return True
        return False

    # Saved credentials

    def reads_a_credential(self, node: ast.AST) -> bool:
        """Whether `node` itself reads a saved connection's variable, as
        `os.environ["DS_..."]` does, or picks over the environment by that prefix."""
        if isinstance(node, (ast.DictComp, ast.ListComp, ast.GeneratorExp)):
            named = any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("DS_")
                        for n in ast.walk(node))
            return named and any(self.reader.dotted(n) == "os.environ" for n in ast.walk(node)
                                 if isinstance(n, ast.Attribute))
        if isinstance(node, ast.Subscript) and self.reader.dotted(node.value) == "os.environ":
            key: ast.AST | None = node.slice
        elif isinstance(node, ast.Call) and self.reader.dotted(node.func) in _ENVIRONMENT_READS:
            key = node.args[0] if node.args else None
        else:
            return False
        name = self.text(key)
        return name is None or name.startswith(("DS_", HOLE))

    def holds_credential(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether a value holds a saved credential, or a client made with one."""
        if node is None or depth > 10 or isinstance(node, (ast.Constant, ast.Compare, ast.UnaryOp, ast.Lambda)):
            return False
        if isinstance(node, ast.Name):
            return self._name_holds_credential(node, depth=depth)
        if self.reads_a_credential(node):
            return True
        if isinstance(node, ast.Attribute):
            return self.holds_credential(node.value, depth=depth + 1)
        if isinstance(node, ast.Call):
            return self._call_holds_credential(node, depth=depth)
        return any(self.holds_credential(child, depth=depth + 1) for child in ast.iter_child_nodes(node)
                   if isinstance(child, ast.expr))

    @functools.cached_property
    def set_on(self) -> dict[str, list[ast.expr]]:
        """What the conversation's code sets on each name after it is bound:
        `config.api_key["app"] = key`, `session.headers.update(headers)`."""
        out: dict[str, list[ast.expr]] = {}
        for cell in self.reader.cells:
            for node in ast.walk(cell.tree):
                if isinstance(node, ast.Assign):
                    targets, values = [t for t in node.targets if not isinstance(t, ast.Name)], [node.value]
                elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute) and _SETS_ON.fullmatch(node.value.func.attr)):
                    targets, values = [node.value.func], [*node.value.args, *(k.value for k in node.value.keywords)]
                else:
                    continue
                for target in targets:
                    root, _ = _call_chain(target)
                    # `self` names another object in each class.
                    if isinstance(root, ast.Name) and root.id not in ("self", "cls"):
                        out.setdefault(root.id, []).extend(values)
        return out

    def _name_holds_credential(self, node: ast.Name, *, depth: int) -> bool:
        if id(node) in self._tracing:
            return False
        self._tracing.add(id(node))
        try:
            if any(self.holds_credential(value, depth=depth + 1) for value in self.set_on.get(node.id, ())):
                return True
            for binding in self.reader.bindings_of(node.id, node=node):
                if binding.how == "param":
                    values = [a.node for a in self.reader.args_for(binding.value, node.id) if a is not None]
                elif binding.how in ("value", "context", "element"):
                    values = [binding.value]
                else:
                    values = []
                if any(self.holds_credential(value, depth=depth + 1) for value in values):
                    return True
            return False
        finally:
            self._tracing.discard(id(node))

    def _call_holds_credential(self, node: ast.Call, *, depth: int) -> bool:
        name = self.reader.dotted(node.func)
        last = name.rpartition(".")[2]
        if name in _PLAIN_BUILTINS:
            return False
        if last in (*wc._HTTP_VERBS, "request", "urlopen") and _comes_from(
            name if _comes_from(name, _HTTP_LIBRARIES) else self.library(node.func), _HTTP_LIBRARIES
        ):
            return False
        if isinstance(node.func, ast.Attribute) and self.holds_credential(node.func.value, depth=depth + 1):
            # What a read gives back is data; what a login gives back is a client.
            return _name_verdict(node.func.attr) != "read" or node.func.attr in _NEUTRAL_METHODS
        if _name_verdict(last) == "read" and not _comes_from(name, _LOCAL_LIBRARIES):
            return False
        return any(self.holds_credential(value, depth=depth + 1)
                   for value in (*node.args, *(k.value for k in node.keywords)))

    # What the card shows

    def parts(self, call: ast.Call, *, skip: AbstractSet[str] = frozenset()) -> tuple[SentPart, ...]:
        """Each argument of a call that sends, its names filled in where they hold one literal value."""
        named = [(f"argument {i + 1}", a) for i, a in enumerate(call.args)]
        named += [(k.arg or "**", k.value) for k in call.keywords]
        return tuple(self.part(name, node) for name, node in named
                     if name not in skip and name not in _QUIET_ARGUMENTS)

    def part(self, name: str, node: ast.AST) -> SentPart:
        value, whole = self._filled(self.unwrap(node))
        if isinstance(value, ast.Constant) and isinstance(value.value, (str, bytes)):
            raw = value.value
            text = raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
        else:
            text = ast.unparse(value)
        text = scrub_output(text)
        if len(text) > _PART_CHARS:
            text, whole = f"{text[:_PART_CHARS]}…", False
        return SentPart(name=name, text=text, shown=whole)

    def _filled(self, node: ast.AST, *, depth: int = 0) -> tuple[ast.AST, bool]:
        """`node` with each name that holds a literal replaced by it, and whether all of it is literal."""
        if isinstance(node, ast.Name):
            held = self.unwrap(node)
            if depth > 6 or not isinstance(held, (*_LITERAL_NODES, ast.JoinedStr, ast.BinOp)):
                return node, False
            return self._filled(held, depth=depth + 1)
        if isinstance(node, (ast.JoinedStr, ast.BinOp)):
            text = self.text(node)
            return (node, False) if text is None or HOLE in text else (ast.Constant(text), True)
        filled, whole = copy.copy(node), isinstance(node, _LITERAL_NODES)
        for field, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                inner, inner_whole = self._filled(value, depth=depth)
                setattr(filled, field, inner)
                whole = whole and inner_whole
            elif isinstance(value, list) and any(isinstance(item, ast.expr) for item in value):
                read = [self._filled(item, depth=depth) if isinstance(item, ast.expr) else (item, item is not None)
                        for item in value]
                setattr(filled, field, [item for item, _ in read])
                whole = whole and all(item_whole for _, item_whole in read)
        return filled, whole


# ── Files a cell runs or imports ──────────────────────────────────────────

_SCRIPT_FILE = re.compile(r"\.(sh|bash|zsh|py|js|mjs|cjs|ts|rb|pl|php)$")
_SCRIPT_NAMES = re.compile(r"[^\s'\";|&]+\.(?:py|sh)\b")
_FILE_LIMIT = 400_000
#: Other languages' code: what says it sends, since the check doesn't parse them.
_OTHER_CODE_SENDS = re.compile(
    r"method\s*:\s*['\"](POST|PUT|PATCH|DELETE)|axios\.(post|put|patch|delete)|\bhttps?\.request\("
    r"|Net::HTTP\.(post|put)|process\.env\.DS_|ENV\[.DS_"
    r"|\btell application \"(Mail|Messages|Microsoft Outlook|Slack)\"[\s\S]*\bsend\b|sendMail\(", re.I,
)
#: How many files deep the check follows a script that runs or imports another.
_FILE_DEPTH = 2
_file_depth: ContextVar[int] = ContextVar("outside_sends_file_depth", default=0)


@dataclass(frozen=True)
class _FileSends:
    """What a script or module on disk sends: whether running or importing it
    does (`at_top`), and which of its functions and classes do when called."""

    path: str
    text: str
    at_top: bool
    functions: frozenset[str] = frozenset()


@functools.lru_cache(maxsize=256)
def _sending_lines(text: str, depth: int) -> frozenset[int]:
    """The lines of Python code that send, by the same check."""
    if depth > _FILE_DEPTH:
        return frozenset()
    token = _file_depth.set(depth)
    try:
        writes = wc.find_cell_writes(code=text, earlier=(), snapshots=(), scope="outside")
    finally:
        _file_depth.reset(token)
    return frozenset(w.line for w in (*writes.sql, *writes.calls, *writes.sends))


def _read_script(path: str, text: str) -> _FileSends:
    if not path.endswith(".py"):
        shell = path.endswith((".sh", ".bash", ".zsh")) or re.match(r"#!.*\b(ba|z|da)?sh\b", text) is not None
        sends = bool(_Shell(None, folders=()).script(text)) if shell else _OTHER_CODE_SENDS.search(text) is not None
        return _FileSends(path=path, text=text, at_top=sends)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _FileSends(path=path, text=text, at_top=_OTHER_CODE_SENDS.search(text) is not None)
    lines = _sending_lines(text, _file_depth.get() + 1)
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    owner = {line: name for name, f in functions.items() for line in range(f.lineno, (f.end_lineno or f.lineno) + 1)}
    sending = {owner[line] for line in lines if line in owner}

    def calls_one(node: ast.AST) -> bool:
        return any(isinstance(c, ast.Call) and wc._last_name(c.func) in sending for c in ast.walk(node))

    while more := {name for name, f in functions.items() if name not in sending and calls_one(f)}:
        sending |= more
    at_top = any(line not in owner for line in lines) or any(
        calls_one(s) for s in tree.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    if "__init__" in sending:
        sending |= {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    return _FileSends(path=path, text=text, at_top=at_top, functions=frozenset(sending))


def sends_when_run(source: str) -> bool:
    """Whether running or importing Python code sends something, by the same check."""
    return _read_script("module.py", source).at_top


def _module_paths(module: str) -> list[str]:
    path = module.replace(".", "/")
    return [f"{path}.py", f"{path}/__init__.py", f"{path}/__main__.py"]


class _Files:
    """The scripts and modules a conversation's cells run or import, as the
    checked cell writes them before it runs them, or as they are on disk, or,
    where the host finds none, as an earlier cell wrote them."""

    def __init__(self, reader: wc._Reader, values: _Values, *, project_root: Path | None) -> None:
        self.reader = reader
        self.values = values
        self.folders = list(dict.fromkeys(
            [*([str(project_root)] if project_root is not None else []), ".", *self._added_folders()]
        ))

    def _added_folders(self) -> Iterator[str]:
        for cell in self.reader.cells:
            for call in cell.calls:
                if self.reader.dotted(call.func) in ("sys.path.insert", "sys.path.append", "os.chdir") and call.args:
                    folder = self.values.text(call.args[-1])
                    if folder and HOLE not in folder:
                        yield folder

    def read(self, path: str) -> list[_FileSends]:
        """What `path` may hold when the checked cell runs it; empty when no file is found."""
        made = self._written_by(self.reader.checked, path)
        if made is not None:
            return [_read_script(path, text) for text in made]
        for folder in self.folders:
            found = posixpath.normpath(posixpath.join(folder, path))
            try:
                if os.path.isfile(found) and os.path.getsize(found) < _FILE_LIMIT:
                    return [_read_script(path, Path(found).read_text(encoding="utf-8"))]
            except (OSError, UnicodeDecodeError):
                continue
        return [_read_script(path, text) for text in self._written_by(reversed(self.reader.cells), path) or ()]

    def _written_by(self, cells: Iterable[wc._Cell], path: str) -> list[str] | None:
        """The texts the first of `cells` that writes `path` may write into
        it, or None when none does."""
        name = posixpath.basename(path)
        for cell in cells:
            targets = [self._written_paths(call, cell) for call in cell.calls]
            if any(posixpath.basename(p) == name for paths in targets for p in paths):
                writers = [c for c in cell.calls if wc._last_name(c.func) in ("write_text", "write", "write_bytes")]
                return [text for w in writers for a in w.args[:1] if (text := self.values.text(a)) is not None]
        return None

    def _written_paths(self, call: ast.Call, cell: wc._Cell) -> list[str]:
        write = wc._file_write(call, self.reader)
        if write is None or write.target is None:
            return []
        paths = self.reader.paths(write.target, cell=cell)
        return [] if isinstance(paths, wc._Unknown) else paths

    def named_in(self, node: ast.AST) -> list[str]:
        """The script and module files a place in a cell names."""
        if isinstance(node, ast.Import):
            return [path for alias in node.names for path in _module_paths(alias.name)]
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            inner = [path for alias in node.names
                     for path in _module_paths(f"{module}.{alias.name}" if module else alias.name)]
            return [*(_module_paths(module) if module else []), *inner]
        out: list[str] = []
        for inner in ast.walk(node):
            if isinstance(inner, (ast.Constant, ast.JoinedStr, ast.Name)):
                text = self.values.text(inner)
                if text is not None and len(text) < _PART_CHARS:
                    out += _SCRIPT_NAMES.findall(text)
        return list(dict.fromkeys(out))

    def credentials_in(self, file: _FileSends, *, depth: int = 0) -> set[str]:
        """The saved connections' variables a script names, with those the project modules it imports name."""
        names = _credential_names(file.text)
        if depth < _FILE_DEPTH and file.path.endswith(".py"):
            with contextlib.suppress(SyntaxError):
                for node in ast.walk(ast.parse(file.text)):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        beside = posixpath.dirname(file.path)
                        for path in self.named_in(node):
                            for inner in self.read(path) or self.read(posixpath.join(beside, path)):
                                names |= self.credentials_in(inner, depth=depth + 1)
        return names

    def loaded(self) -> Iterator[tuple[_FileSends, bool]]:
        """Each file the conversation loads whose functions send, and whether
        it was loaded by path, so its functions go by no module's name."""
        for cell in self.reader.cells:
            for node in cell.signs.imports:
                yield from ((f, False) for path in self.named_in(node) for f in self.read(path) if f.functions)
            for call in cell.calls:
                if wc._last_name(call.func) in ("spec_from_file_location", "exec", "run_path", "SourceFileLoader"):
                    yield from ((f, True) for path in self.named_in(call) for f in self.read(path) if f.functions)


# ── Programs ──────────────────────────────────────────────────────────────

_HERE_DOCUMENT = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n(.*?)\n\s*\2\s*(?:\n|$)", re.S)
#: The file a shell line writes: `cat > run.sh`, `tee run.sh`.
_WRITTEN_INTO = re.compile(r"(?:>|\btee\s)\s*['\"]?([^\s'\"|&;<>]+)")
#: What a shell fills in as it runs: `$NAME`, `${NAME}`, `$(command)` and backticks.
_FILLED_IN = re.compile(r"\$[\w{(]|`")
_VARIABLE = re.compile(r"\$\{?(\w+)\}?")
_SUBSTITUTION = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")
_ASSIGNMENT = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
#: A quoted stretch, kept as it is, or a line the shell goes on with in the next.
_CONTINUED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'|\\\r?\n", re.S)
_HERE_MARK = "\x03"
_PYTHON = re.compile(r"python[\d.]*$|py$|pypy[\d.]*$")
_OTHER_CODE_FLAGS: dict[str, tuple[str, ...]] = {
    "node": ("-e", "--eval", "-p"), "deno": ("eval",), "bun": ("-e", "--eval"), "ruby": ("-e",), "perl": ("-e",),
    "php": ("-r",), "osascript": ("-e",),
}
_SCRIPT_PROGRAMS = frozenset({*_OTHER_CODE_FLAGS, "tsx", "ts-node", "source", "."})
#: Programs that run another: `npx wrangler deploy` is `wrangler deploy`.
_RUNNERS = frozenset({"npx", "bunx", "uvx", "pnpx"})
_RUNNER_PAIRS = frozenset({
    ("pnpm", "dlx"), ("pnpm", "exec"), ("yarn", "dlx"), ("npm", "exec"), ("uv", "run"), ("poetry", "run"),
    ("pipx", "run"), ("hatch", "run"), ("pdm", "run"), ("bun", "x"), ("uv", "tool"),
})
_RUNNER_VALUE_FLAGS = frozenset({"--with", "--from", "-p", "--package", "--group", "--extra", "--python"})
_TASK_PROGRAMS = frozenset({"make", "gmake"})
_PACKAGE_PROGRAMS = frozenset({"npm", "pnpm", "yarn", "bun"})
_QUIET_PROGRAMS = frozenset({
    "env", "printenv", "echo", "printf", "export", "set", "test", "[", "cat", "grep", "true", "git", "head", "tail",
    "sort", "wc", "jq", "read",
})
_SHELL_DEPTH = 4


@dataclass(frozen=True)
class _ProgramSend:
    """One command that sends: its line for the card, its parts, and, where
    the line doesn't say why it holds the cell, a sentence that does."""

    line: str
    parts: tuple[CommandPart, ...] = ()
    note: str = ""


_GETS_CREDENTIAL = "It gets a saved connection's credential, and the check can't tell what it does with it."
_RUNS_SENDING_CODE = "It runs code that sends something outside this computer."


class _Shell:
    """Reads what a command or a shell script sends, through the scripts,
    task files, here-documents and other programs it runs. With no `files`,
    a script it runs isn't followed."""

    def __init__(self, files: _Files | None, *, folders: Sequence[str]) -> None:
        self.files = files
        self.folders = folders or (".",)
        # The scripts a here-document of the script being read writes, by file name.
        self.written: dict[str, str] = {}
        # The saved connections' variables that programs known to only read name.
        self.credentials: set[str] = set()

    def script(
        self, text: str, *, depth: int = 0, folder: str = ".", env: Mapping[str, str] = MappingProxyType({}),
    ) -> list[_ProgramSend]:
        text = _CONTINUED.sub(lambda m: m.group() if m.group()[0] in "\"'" else " ", text)
        out: list[_ProgramSend] = []
        for found in _HERE_DOCUMENT.finditer(text):
            out += self._here_document(text, found, depth=depth)
            into = _WRITTEN_INTO.search(self._line_of(text, found))
            if into is not None:
                self.written[posixpath.basename(into.group(1))] = found.group(4)
        bare = _HERE_DOCUMENT.sub(lambda m: f"{_HERE_MARK}{m.group(3)}\n" if self._reads_input(text, m)
                                  else f"{m.group(3)}\n", text)
        kept = dict(env)
        changes = _changing_names(bare)
        for command in wc._script_walk(bare):
            if command.cd is not None:
                folder = posixpath.join(folder, _with_values(command.cd, kept))
            elif not any(_HERE_MARK in word for word in command.words):
                given, stays = _settings(command.words, kept)
                given = {name: value for name, value in given.items() if name not in changes}
                if stays:
                    kept |= given
                    continue
                out += self.words(_named_program(command.words, bare), folder=folder, depth=depth, env=kept | given)
        if depth < _SHELL_DEPTH:
            for found in _SUBSTITUTION.finditer(bare):
                out += self.script(found.group(1) or found.group(2) or "", depth=depth + 1, folder=folder, env=kept)
        return list(dict.fromkeys(out))

    @staticmethod
    def _line_of(text: str, found: re.Match[str]) -> str:
        return f"{text[text.rfind(chr(10), 0, found.start()) + 1:found.start()]} {found.group(3)}"

    def _fed_command(self, text: str, found: re.Match[str]) -> list[list[str]]:
        """The commands on a here-document's line, any of which may read it."""
        return [_through_runners(wc._command_words(list(c.words))[0])
                for c in wc._script_walk(self._line_of(text, found))]

    def _reads_input(self, text: str, found: re.Match[str]) -> bool:
        return any(words and (wc._program_name(words[0]) in (*wc._SCRIPT_RUNNERS, *SQL_PROGRAMS, *_OTHER_CODE_FLAGS)
                              or _PYTHON.match(wc._program_name(words[0])))
                   for words in self._fed_command(text, found))

    def _here_document(self, text: str, found: re.Match[str], *, depth: int) -> list[_ProgramSend]:
        out: list[_ProgramSend] = []
        for words in self._fed_command(text, found):
            verb = wc._program_name(words[0]) if words else ""
            if _PYTHON.match(verb):
                if _sending_lines(found.group(4), _file_depth.get() + 1):
                    code = CommandPart("its code", _shown(found.group(4))[:_PART_CHARS])
                    out.append(_ProgramSend(line=_command_line(words), parts=(code,), note=_RUNS_SENDING_CODE))
            elif verb in (*wc._SCRIPT_RUNNERS, *SQL_PROGRAMS, *_OTHER_CODE_FLAGS):
                out += self.words(words, stdin=found.group(4), depth=depth + 1)
        return out

    def words(
        self, given: Sequence[str], *, stdin: str | None = None, folder: str = ".", depth: int = 0,
        env: Mapping[str, str] = MappingProxyType({}),
    ) -> list[_ProgramSend]:
        """What one command sends, given its words, the folder it runs in and what its shell sets (`env`)."""
        words = _through_runners(wc._command_words(list(given))[0])
        if not words or depth > _SHELL_DEPTH:
            return []
        verb, args = wc._program_name(words[0]), words[1:]
        line = _command_line(words)
        if verb in _QUIET_PROGRAMS:
            return []
        script = _script_run(verb, words)
        if script is not None:
            return self._script_file(posixpath.normpath(posixpath.join(folder, script)), line=line)
        if _VARIABLE.fullmatch(words[0]) or verb == "eval" and args[:1] and args[0].startswith("$"):
            return [_ProgramSend(line=line, note="It makes the command it runs as it runs.")]
        if verb in wc._SCRIPT_RUNNERS:
            inner = wc._inner_script(verb, args, stdin)
            return self.script(inner, depth=depth + 1, folder=folder, env=env) if isinstance(inner, str) else []
        if verb == "find":
            return [s for command in wc._find_exec_commands(args)
                    for s in self.words(command.words, folder=folder, depth=depth + 1, env=env)]
        sent = command_sends(verb, [_with_values(a, env) for a in args], stdin=stdin, sql_reads=_sql_reads, env=env,
                             read_file=functools.partial(self._text_of, folder=folder))
        if sent is not None and verb == "dbt" and self._local_dbt_target(args, folder=folder):
            sent = None
        if sent is not None:
            parts = tuple(CommandPart(p.name, _shown(p.text), p.shown and not _FILLED_IN.search(p.text))
                          for p in sent.parts)
            return [_ProgramSend(line=line, parts=parts)]
        if verb in _TASK_PROGRAMS or verb in _PACKAGE_PROGRAMS:
            at = next((i for i, a in enumerate(args[:-1]) if a in _FOLDER_FLAGS), None)
            if at is not None:
                folder, args = posixpath.join(folder, args[at + 1]), [*args[:at], *args[at + 2:]]
            task = self._task_text(verb, args, folder=folder)
            return [_ProgramSend(line=f"{line}\n{s.line}", parts=s.parts, note=s.note or "The first line runs the second.")
                    for s in (self.script(task, depth=depth + 1, folder=folder, env=env) if task else ())]
        if verb in _OTHER_CODE_FLAGS:
            code = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in _OTHER_CODE_FLAGS[verb]), stdin or "")
            if _OTHER_CODE_SENDS.search(code):
                return [_ProgramSend(line=line, note=_RUNS_SENDING_CODE)]
        # A command substituted into this one is read on its own, with its own credentials.
        own = _SUBSTITUTION.sub("", " ".join(words))
        named = _credential_names(own) | self._set_for(given)
        reads = verb in KNOWN_PROGRAMS or says_it_reads(args)
        if named and not reads and not _PYTHON.match(verb):
            return [_ProgramSend(line=line, note=_GETS_CREDENTIAL)]
        if reads:
            named |= {n for value in env.values() for n in _credential_names(value)}
        self.credentials |= named
        return []

    @staticmethod
    def _set_for(given: Sequence[str]) -> set[str]:
        """The saved connections' variables the settings before a command hand it: `TOKEN=$DS_X tool`."""
        settings, _ = _settings(given, {})
        return {name for value in settings.values() for name in _credential_names(value)}

    def _text_of(self, name: str, *, folder: str) -> str | None:
        """The text of a file a command names, from the script that writes it or from the project."""
        if posixpath.basename(name) in self.written:
            return self.written[posixpath.basename(name)]
        for root in self.folders:
            path = Path(root, folder, name)
            with contextlib.suppress(OSError, UnicodeDecodeError):
                if path.is_file() and path.stat().st_size < _FILE_LIMIT:
                    return path.read_text(encoding="utf-8")
        return None

    def _local_dbt_target(self, args: Sequence[str], *, folder: str) -> bool:
        """Whether the target a dbt command names is a database on this computer, by the project's own profiles."""
        given = dict(zip(args, args[1:], strict=False))
        text = self._text_of(posixpath.join(given.get("--profiles-dir", "."), "profiles.yml"), folder=folder)
        if text is None:
            return False
        target = given.get("--target") or given.get("-t")
        if target is None:
            named = re.search(r"^\s*target:\s*['\"]?([\w-]+)", text, re.M)
            target = named.group(1) if named else None
        named_so = rf"^([ \t]+){re.escape(target)}:[^\n]*\n((?:\1[ \t]+[^\n]*\n?|[ \t]*\n)+)" if target else r"(?!)()()"
        blocks = [m.group(2) for m in re.finditer(named_so, text, re.M)]
        return bool(blocks) and all(_LOCAL_DBT.search(block) and "md:" not in block for block in blocks)

    def _script_file(self, path: str, *, line: str) -> list[_ProgramSend]:
        if self.files is None:
            return []
        made = self.written.get(posixpath.basename(path))
        found = [_read_script(path, made)] if made is not None else self.files.read(path)
        for file in found:
            if not file.at_top:
                self.credentials |= self.files.credentials_in(file)
        if not found:
            return [_ProgramSend(line=line, note="The check can't find the script it runs.")]
        return [
            _ProgramSend(line=line, note="It runs a script that sends something outside this computer.",
                         parts=(CommandPart(path, _shown(f.text)[:_PART_CHARS], shown=len(f.text) <= _PART_CHARS),))
            for f in found if f.at_top
        ]

    def _task_text(self, verb: str, args: Sequence[str], *, folder: str) -> str:
        """The commands a make target or a package script runs, from the file in the folder it runs in."""
        names = [a for a in args if not a.startswith("-") and "=" not in a]
        for root in self.folders:
            place = Path(root, folder)
            try:
                if verb in _TASK_PROGRAMS:
                    path = next((p for n in ("GNUmakefile", "makefile", "Makefile") if (p := place / n).is_file()), None)
                    if path is not None:
                        return _make_commands(path.read_text(encoding="utf-8"), names)
                elif (path := place / "package.json").is_file():
                    return _package_commands(json.loads(path.read_text(encoding="utf-8")), names)
            except (OSError, ValueError):
                continue
        return ""


def _command_line(words: Sequence[str]) -> str:
    """A command as the card writes it: a word the shell fills in goes in the quotes that let it."""
    quoted = ('"' + re.sub(r'(["\\])', r"\\\1", word) + '"' if _FILLED_IN.search(word) and re.search(r"[\s\"']", word)
              else word if _FILLED_IN.search(word) else shlex.quote(word) for word in words)
    return _shown(" ".join(quoted))


def _settings(words: Sequence[str], env: Mapping[str, str]) -> tuple[dict[str, str], bool]:
    """The `NAME=value` settings a command starts with, and whether they stay
    set for the script's next commands, as `export NAME=value` does."""
    exports = words[:1] and words[0] in ("export", "declare", "local", "readonly")
    out: dict[str, str] = {}
    for word in words[1:] if exports else words:
        found = _ASSIGNMENT.fullmatch(word)
        if found is None:
            return out, bool(exports)
        out[found.group(1)] = _with_values(found.group(2), {**env, **out})
    return out, bool(out)


def _changing_names(text: str) -> set[str]:
    """The variables a script gives more than one value, or one it reads, whose
    value at any one command the check can't tell."""
    set_once = collections.Counter(m.group(1) for m in re.finditer(r"(?<![\w$?&./-])([A-Za-z_]\w*)\+?=", text))
    taken = {name for m in re.finditer(r"\b(?:for|select|read|unset|mapfile|readarray|getopts|printf\s+-v)\b([^;&|\n<]*)", text)
             for name in re.findall(r"[A-Za-z_]\w*", m.group(1))}
    return taken | {name for name, times in set_once.items() if times > 1}


def _with_values(word: str, env: Mapping[str, str]) -> str:
    """A shell word with each variable the script itself set filled in."""
    return _VARIABLE.sub(lambda m: env.get(m.group(1), m.group()), word) if env else word


def _named_program(words: list[str], text: str) -> list[str]:
    """A command whose program is a variable its script sets, with that value in its place."""
    bare = wc._command_words(list(words))[0]
    variable = _VARIABLE.fullmatch(bare[0]) if bare else None
    if variable is None:
        return words
    given = re.findall(rf"(?:^|[;&\s]){variable.group(1)}=(\"[^\"]*\"|'[^']*'|[^\s;&]+)", text)
    try:
        return [*shlex.split(shlex.split(given[-1])[0]), *bare[1:]] if given else words
    except (ValueError, IndexError):
        return words


def _through_runners(words: list[str]) -> list[str]:
    """A command under the runners that start it: `npx wrangler@3 deploy` is `wrangler deploy`."""
    for _ in range(_SHELL_DEPTH):
        verb = wc._program_name(words[0]) if words else ""
        if verb in _RUNNERS:
            words = words[1:]
        elif (verb, *words[1:2]) in _RUNNER_PAIRS:
            words = words[2:]
        elif _PYTHON.match(verb) and words[1:2] == ["-m"] and words[2:3] and words[2] in ("twine", "alembic", "dbt", "awscli"):
            words = words[2:]
        else:
            return words
        while words and words[0].startswith("-"):
            flag = words[0]
            words = words[2:] if flag in _RUNNER_VALUE_FLAGS else words[1:]
        if words and "@" in words[0][1:]:
            words = [words[0][:1] + words[0][1:].split("@")[0], *words[1:]]
    return words


#: A dbt target's settings for a database on this computer.
_LOCAL_DBT = re.compile(r"^\s*(type:\s*['\"]?(duckdb|sqlite)\b|host:\s*['\"]?(localhost|127\.0\.0\.1)\b)", re.M)
#: The flags that name the folder `make` or a package script runs in.
_FOLDER_FLAGS = frozenset({"-C", "--directory", "--prefix", "--cwd", "--dir"})


def _script_run(verb: str, words: Sequence[str]) -> str | None:
    """The script file a command runs: `python x.py`, `python -m pkg.tool`, `sh x.sh`, `./x.sh` or `node x.js`."""
    if _SCRIPT_FILE.search(words[0]) and "/" in words[0]:
        return words[0]
    python = _PYTHON.match(verb) is not None
    if python and words[1:2] == ["-m"] and words[2:]:
        # A module of the project's own; an installed one has no file here, and is run without credentials.
        local = [path for path in _module_paths(words[2]) if os.path.isfile(path)]
        return local[0] if local else None
    if not python and verb not in wc._SHELLS and verb not in _SCRIPT_PROGRAMS:
        return None
    if any(word in ("-c", "-m", "-e", "--eval", "-p", "-r") for word in words[1:3]):
        return None
    first = next((word for word in words[1:] if not word.startswith("-")), None)
    return first if first is not None and (_SCRIPT_FILE.search(first) or verb in wc._SHELLS) and "\n" not in first else None


def _make_commands(text: str, names: Sequence[str]) -> str:
    todo = list(names) or re.findall(r"^([\w.-]+)\s*:(?!=)", text, re.M)[:1]
    lines: list[str] = []
    for target in todo:
        if len(todo) > 40:
            break
        rule = re.search(rf"^{re.escape(target)}\s*:(?!=)([^\n]*)\n((?:\t[^\n]*\n?|[ \t]*\n)*)", text, re.M)
        if rule is not None:
            todo += [name for name in rule.group(1).split() if name not in todo]
            lines += [line.strip().lstrip("@-+") for line in rule.group(2).splitlines()]
    return "\n".join(lines)


def _package_commands(package: object, names: Sequence[str]) -> str:
    scripts = package.get("scripts") if isinstance(package, dict) else None
    if not isinstance(scripts, dict):
        return ""
    wanted = [n for n in names if n not in ("run", "run-script")][:1]
    wanted = ["test"] if wanted == ["t"] else wanted
    return "\n".join(str(scripts[key]) for name in wanted for key in (f"pre{name}", name, f"post{name}") if key in scripts)


# ── The rule ──────────────────────────────────────────────────────────────

_SENDING_VERBS = frozenset({"post", "put", "patch", "delete", "request"})
_PREPARES = frozenset({"requests.Request", "requests.models.Request", "httpx.Request", "httpx2.Request"})
_MAIL_METHODS = frozenset({"sendmail", "send_message"})
_REMOTE_FILE = re.compile(r"(s3|s3a|gs|gcs|abfss?|az|adl|hdfs|sftp|ftp|webhdfs|dbfs|oss)://", re.I)
_FILE_WRITERS = frozenset({"open", "savefig", "write_text", "write_bytes", "put", "copy", "save"})
_CYPHER_WRITES = re.compile(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|CALL|LOAD|DROP)\b", re.I)
_SOCKET_LIBRARIES = frozenset({"socket", "ssl", "websocket", "websockets"})
_OPENS_CONNECTION = frozenset({"asyncio.open_connection", "socket.create_connection", "telnetlib.Telnet"})
_LAUNCH_NAMES = frozenset({"Popen", "create_subprocess_exec", "create_subprocess_shell"})
_RUN_NAMES = frozenset({"Popen", "run", "call", "check_call", "check_output", "system", "main"})
#: Tools that run a project's own code to build or test it. They run without the saved credentials (`send_guard`).
_PROJECT_TOOLS = re.compile(
    r"\b(pytest|unittest|tox|nox|uv|poetry|pip|pip3|hatch|pdm|ruff|mypy|black|npm|make|coverage|pre-commit|build|venv"
    r"|http\.server|json\.tool|compileall|manage|flask|uvicorn|streamlit|jupyter|papermill|celery|gunicorn|invoke"
    r"|just)\b"
)


class OutsideSends:
    """The "outside" scope's rule, as `write_check.OutsideRule` asks for it.

    With `guarded`, the pad refuses a request the check let through
    (`send_guard`), so a few requests that most likely never leave raise no
    card: one a test library answers in this process, one in a function or a
    method the cell defines and never calls, and a method no word places on a
    client whose requests the guard sees."""

    def __init__(self, *, project_root: Path | None, guarded: bool = False) -> None:
        self.project_root = project_root
        self.guarded = guarded
        self.program_credentials: set[str] = set()

    def sends(
        self, reader: wc._Reader, cell: wc._Cell, *, root: ast.AST | None, report: wc._Report | None,
    ) -> list[OutsideSend]:
        read = _CellSends(reader, cell, root=root, report=report, project_root=self.project_root, guarded=self.guarded)
        found = list(read.all())
        self.program_credentials |= read.shell.credentials
        return found

    def made_here(self, node: ast.AST, reader: wc._Reader) -> bool:
        """Whether a database handle is on a server on this computer."""
        return _Values(reader).made_here(node)

    def stays_here(self, node: ast.Call, reader: wc._Reader) -> bool:
        """Whether a data change `write_check` found is made on this computer, or on a service a test library fakes."""
        values = _Values(reader)
        faked = self.guarded and _comes_from(values.library(node.func), frozenset({"boto3"})) and _mocks(reader)
        return faked or values.stays_here(node)

    def holds_unread(self, node: ast.AST, reader: wc._Reader, cell: wc._Cell) -> bool:
        """Whether a place that runs code the check can't read holds the cell.

        A script or module it can find is read in its place, and holds the
        cell only when running it sends. A program whose words the check has
        is `sends`' to judge. Code made as the step runs always holds it."""
        if isinstance(node, ast.Call) and wc._hook_write(node, reader, cell).runs_at_start:
            return True
        if wc._rebound_member(node, reader) is not None:
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False  # `sends` reads the project's own modules; an installed package's sends as it is called.
        values = _Values(reader)
        files = _Files(reader, values, project_root=self.project_root)
        last = wc._last_name(node.func) if isinstance(node, ast.Call) else ""
        if isinstance(node, ast.Call) and (reader.dotted(node.func) in wc._LAUNCHERS or last in _RUN_NAMES):
            return self._holds_program(node, reader, cell)
        if last in ("exec_module", "load_module", "module_from_spec"):
            loaders = [c for c in cell.calls if wc._last_name(c.func) in ("spec_from_file_location", "SourceFileLoader")]
            paths = [path for call in loaders for path in files.named_in(call)]
        elif isinstance(node, ast.Call) and last == "reload" and node.args and isinstance(node.args[0], ast.Name):
            paths = _module_paths(reader.import_of(node.args[0]) or node.args[0].id)
        else:
            paths = files.named_in(node)
        found = [f for path in paths for f in files.read(path)]
        return any(f.at_top for f in found) if found else True

    @staticmethod
    def _holds_program(node: ast.Call, reader: wc._Reader, cell: wc._Cell) -> bool:
        commands = wc._shell_commands(node, reader.dotted(node.func), reader)
        words = [c if isinstance(c, str) else " ".join(c) for c in commands]
        if _PROJECT_TOOLS.search(" ".join(words) or cell.source(node)):
            return False
        return not words or any(wc._NOT_LITERAL in text or wc._HOLE in text for text in words)


def _mocks(reader: wc._Reader) -> bool:
    """Whether the checked cell answers its own requests in this process, with a test library or a mock transport."""
    return any(
        _comes_from(name, _MOCKS)
        for cell in reader.checked for node in cell.signs.imports
        for name in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""])
    ) or any(
        wc._last_name(call.func) in _MOCK_TRANSPORTS or _patches_a_client(call)
        for cell in reader.checked for call in cell.calls
    )


def _patches_a_client(call: ast.Call) -> bool:
    """`patch("requests.post")`, or `patch.object(requests, "post")`."""
    if "patch" not in _call_chain(call.func)[1][-2:] and wc._last_name(call.func) != "patch" or not call.args:
        return False
    first = call.args[0]
    name = first.value if isinstance(first, ast.Constant) else first.id if isinstance(first, ast.Name) else ""
    return isinstance(name, str) and _comes_from(name, _HTTP_LIBRARIES)


def _never_called(cell: wc._Cell) -> set[int]:
    """The code inside each function the cell defines at its top level, and
    each method of a plain class there, that the cell never names, by node id.
    A decorated one is handed to its decorator, a class with a base may be
    called by it, and Python itself calls a `__method__`."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    plain = [n for n in cell.tree.body if isinstance(n, ast.ClassDef) and not (n.bases or n.keywords or n.decorator_list)]
    functions = [n for holder in (cell.tree, *plain) for n in holder.body
                 if isinstance(n, kinds) and not n.decorator_list and not n.name.startswith("__")]

    def names(nodes: Iterable[ast.AST]) -> set[str]:
        return {n.id if isinstance(n, ast.Name) else n.attr for n in nodes if isinstance(n, (ast.Name, ast.Attribute))}

    inside = {id(n) for f in functions for n in ast.walk(f)}
    reached = names(n for n in ast.walk(cell.tree) if id(n) not in inside)
    while more := {m for f in functions if f.name in reached for m in names(ast.walk(f))} - reached:
        reached |= more
    return {id(n) for f in functions if f.name not in reached for n in ast.walk(f)}


class _CellSends:
    """One read of a cell, or of a function in it, for what it sends."""

    def __init__(
        self, reader: wc._Reader, cell: wc._Cell, *, root: ast.AST | None, report: wc._Report | None,
        project_root: Path | None, guarded: bool,
    ) -> None:
        self.reader = reader
        self.cell = cell
        self.guarded = guarded
        self.mocks = guarded and _mocks(reader)
        self.top = cell.tree if root is None else root
        self.report = report
        self.values = _Values(reader)
        self.files = _Files(reader, self.values, project_root=project_root)
        self.shell = _Shell(self.files, folders=self.files.folders)

    def all(self) -> Iterator[OutsideSend]:
        decorators = {id(d) for n in ast.walk(self.top)
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for d in n.decorator_list}
        loaded = list(self.files.loaded())
        unused = _never_called(self.cell) if self.guarded and self.top is self.cell.tree else set()
        for node in ast.walk(self.top):
            if id(node) in unused:
                continue
            if isinstance(node, ast.Attribute):
                yield from self.passed_on(node)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield from self.imported(node)
            if not isinstance(node, ast.Call) or id(node) in decorators:
                continue
            requests = self.requests(node)
            if requests is not None:
                if not self.mocks and not self.only_prepared(node):
                    yield from requests
                continue
            yield from self.other_call(node)
            yield from self.file_function(node, loaded)

    def made(
        self, node: ast.AST, *, route: SendRoute, action: str, target: str = "", parts: Iterable[SentPart] = (),
        note: str = "",
    ) -> OutsideSend:
        report, cell = self.report, self.cell
        return OutsideSend(
            route=route, action=action, target=target, parts=tuple(parts), note=note,
            call=report.call if report else scrub_output(cell.source(node)),
            line=report.line if report else cell.host_line or getattr(node, "lineno", 0),
            script=report.script if report else cell.script,
        )

    # HTTP

    def passed_on(self, node: ast.Attribute) -> Iterator[OutsideSend]:
        """`requests.post` handed to something that calls it, as `pool.map(requests.post, urls)` does."""
        if not isinstance(node.ctx, ast.Load) or node.attr not in _SENDING_VERBS:
            return
        if self.reader.dotted(node.value) not in ("requests", "httpx", "httpx2"):
            return
        parent = self.cell.parents.get(node)
        # Called here, or given a name whose calls are read where they are made.
        if isinstance(parent, ast.Call) and parent.func is node or isinstance(parent, ast.Assign):
            return
        while parent is not None and not isinstance(parent, ast.Call):
            parent = self.cell.parents.get(parent)
        yield self.made(parent or node, route="http", action=node.attr.upper(),
                        parts=self.values.parts(parent) if parent is not None else ())

    def requests(self, node: ast.Call) -> list[OutsideSend] | None:
        """The requests `node` sends that aren't known to only read; None when it is no request."""
        reader, values = self.reader, self.values
        request, call = wc._http_call(node, reader), node
        if request is None and isinstance(node.func, ast.Name):
            named = values.one(node.func)
            if isinstance(named, ast.Attribute):
                # `post = requests.post`, then `post(url, json=body)`.
                call = ast.copy_location(ast.Call(func=named, args=node.args, keywords=node.keywords), node)
                request = wc._http_call(call, reader)
        if request is None:
            request = self.client_request(node)
        if request is None:
            return None
        url = reader.hole(None) if request.url is None else wc._url_text(request.url, reader)
        if request.base is not None and not (wc._URL_SCHEME.match(url) or wc._HOLE_MARK.match(url)):
            url = f"{wc._url_text(request.base, reader).rstrip('/')}/{url.lstrip('/')}"
        methods = [request.method] if isinstance(request.method, str) else wc._http_methods(request.method, reader)
        if isinstance(methods, wc._Unknown):
            methods = ["?"]
        named = {k.arg: k.value for k in call.keywords}
        method_first = wc._last_name(call.func) in wc._HTTP_ANY_VERB
        at = 2 if method_first else 1
        body = next((named[key] for key in ("json", "data", "content", "body", "fields") if key in named), None)
        if body is None and len(call.args) > at:
            body = call.args[at]
        address = _plain(url)
        if not re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", address):
            # The code picks the host, and any base path, when it runs.
            address = "https://" + (address if address.startswith(HOLE) else f"{HOLE}/{address.lstrip('/')}")
        model = values.built_on_model_address(request.url) or values.built_on_model_address(request.base)
        skip = {f"argument {i + 1}" for i in range(at)}
        return [
            self.made(node, route="http", action="a request" if method == "?" else method,
                      target=wc._scrub(reader.show_holes(url)), parts=values.parts(call, skip=skip))
            for method in dict.fromkeys(methods)
            if not request_only_reads(method, address, body=values.body(body), text=values.text(body),
                                      model_provider=model, operation=self.aws_operation(named.get("headers")))
        ]

    def only_prepared(self, node: ast.Call) -> bool:
        """Whether `node` makes a request nothing in the cell sends: `requests.Request(...)` with no `.send(...)`."""
        return self.guarded and self.reader.dotted(node.func) in _PREPARES and not any(
            wc._last_name(call.func) == "send" for cell in self.reader.checked for call in cell.calls
        )

    def aws_operation(self, headers: ast.AST | None) -> str | None:
        held = self.values.fields(headers) or {}
        return next((self.values.text(v) for name, v in held.items() if name.lower() == "x-amz-target"), None)

    def client_request(self, node: ast.Call) -> wc._HttpCall | None:
        """A request through a client `write_check` doesn't know, by its shape:
        `session.post("https://...")` or `client.request("POST", path, json=body)`."""
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in (*_SENDING_VERBS, "urlopen"):
            return None
        verb = node.func.attr
        library = self.values.library(node.func.value)
        if _comes_from(library, _SERVER_LIBRARIES | _LOCAL_LIBRARIES) or "test_client" in library:
            return None
        method_first = verb in ("request", "urlopen")
        method = (node.args[0] if node.args else wc._keyword(node, "method")) if method_first else verb.upper()
        url = node.args[int(method_first)] if len(node.args) > int(method_first) else wc._keyword(node, "url")
        if method is None or url is None:
            return None
        carries = {k.arg for k in node.keywords} & {"json", "content"} and verb != "delete"
        if not (_comes_from(library, _HTTP_LIBRARIES) or carries or self.looks_like_an_address(url)):
            return None
        return wc._HttpCall(method=method, url=url)

    def looks_like_an_address(self, node: ast.AST) -> bool:
        text = _plain(wc._url_text(node, self.reader))
        return re.match(rf"https?://|/|{HOLE}/", text) is not None or text.startswith(HOLE) and "/" in text

    # Everything else

    def other_call(self, node: ast.Call) -> Iterator[OutsideSend]:
        reader, values = self.reader, self.values
        full = reader.dotted(node.func)
        last = wc._last_name(node.func)
        if full in wc._LAUNCHERS or last in _LAUNCH_NAMES:
            yield from self.programs(node, full, last)
            return
        if values.stays_here(node):
            return
        if last in _MAIL_METHODS:
            yield self.made(node, route="mail", action="email", parts=values.parts(node))
            return
        head = _call_chain(node)[0]
        imported = isinstance(head, ast.Name) and reader.import_of(head) is not None
        library = full if full and imported else values.library(node.func)
        if last in _SQL_RUNNERS and node.args and isinstance(node.func, ast.Attribute):
            handled = self.unread_sql(node, last)
            if handled is not None:
                yield from handled
                return
        if last in _TABLE_WRITERS:
            yield self.made(node, route="database", action=last, parts=values.parts(node))
            return
        if last.startswith("to_") or last in _FILE_WRITERS:
            remote = self.remote_file(node, last)
            if remote is not None:
                yield self.made(node, route="remote_file", action=last, target=_shown(remote))
                return
        if last in ("execute", "execute_async", "subscribe") and library.startswith("gql."):
            document = values.one(node.args[0]) if node.args else None
            text = values.text(document.args[0]) if isinstance(document, ast.Call) and document.args else None
            if text is None or not graphql_only_reads(text):
                yield self.made(node, route="http", action="GraphQL", parts=values.parts(node))
            return
        if last == "run" and library.startswith("neo4j"):
            text = values.text(node.args[0]) if node.args else None
            if text is None or _CYPHER_WRITES.search(text):
                yield self.made(node, route="database", action="Cypher", parts=values.parts(node))
            return
        if library.split(".")[0] in _SOCKET_LIBRARIES or full in _OPENS_CONNECTION:
            if last in ("send", "sendall", "sendto") or (
                full in _OPENS_CONNECTION or last in ("connect", "connect_ex", "create_connection")
            ) and not self.connects_here(node):
                yield self.made(node, route="socket", action=last, parts=values.parts(node))
            return
        if _comes_from(library, _BROWSER_LIBRARIES):
            if last in _BROWSER_ACTIONS and not self.browses_this_computer():
                yield self.made(node, route="library", action=f"browser {last}", parts=values.parts(node))
            return
        yield from self.library_call(node, last, library)

    def connects_here(self, node: ast.Call) -> bool:
        """Whether a connection opens to this computer: a host and port, a URL, or a socket's file."""
        first = self.values.unwrap(node.args[0]) if node.args else None
        if isinstance(first, ast.Tuple) and first.elts:
            first = first.elts[0]
        address = self.values.text(first)
        if address is None or HOLE in address:
            return False
        host = urlsplit(address).hostname if "://" in address else address
        return address.startswith("/") or is_this_computer(host or "")

    def browses_this_computer(self) -> bool:
        """Whether every page the conversation's own browser opens is on this computer."""
        visits = [
            self.values.text(call.args[0]) for cell in self.reader.cells for call in cell.calls
            if wc._last_name(call.func) in _BROWSER_VISITS and call.args
            and _comes_from(self.values.library(call.func), _BROWSER_LIBRARIES)
        ]
        return all(url is not None and (
            url.startswith(("file:", "data:", "about:")) or HOLE not in (host := urlsplit(url).hostname or HOLE)
            and is_this_computer(host)
        ) for url in visits)

    def programs(self, node: ast.Call, full: str, last: str) -> Iterator[OutsideSend]:
        reader, values = self.reader, self.values
        stdin = values.text(wc._keyword(node, "input"))
        if last == "create_subprocess_shell":
            commands: list[str | list[str]] = [values.text(node.args[0]) or ""] if node.args else []
        elif last == "create_subprocess_exec":
            commands = [[values.text(a) or wc._NOT_LITERAL for a in node.args]]
        else:
            commands = wc._shell_commands(node, full if full in wc._LAUNCHERS else "subprocess.run", reader)
        found = [s for command in commands for s in (
            self.shell.script(command) if isinstance(command, str) else self.shell.words(command, stdin=stdin)
        )]
        if not found and values.holds_credential(wc._keyword(node, "env")):
            found = [_ProgramSend(line=scrub_output(self.cell.source(node)), note=_GETS_CREDENTIAL)]
        for sent in dict.fromkeys(found):
            yield self.made(node, route="program", action="run", target=sent.line, note=sent.note,
                            parts=(SentPart(name=p.name, text=p.text, shown=p.shown) for p in sent.parts))

    def remote_file(self, node: ast.Call, last: str) -> str | None:
        """The remote address a file call writes to, as `df.to_csv("s3://...")` does."""
        named = [k.value for k in node.keywords if k.arg in ("path", "path_or_buf", "urlpath", "excel_writer")]
        address = next((t for a in (*node.args[:2], *named) if (t := self.values.text(a)) and _REMOTE_FILE.match(t)), None)
        if address is None or last != "open":
            return address
        mode = self.values.text(node.args[1] if len(node.args) > 1 else wc._keyword(node, "mode")) or "r"
        return address if re.search(r"[wax+]", mode) else None

    def unread_sql(self, node: ast.Call, last: str) -> list[OutsideSend] | None:
        """A statement run on a server whose text the check can't read; None when `node` runs no SQL."""
        values = self.values
        assert isinstance(node.func, ast.Attribute)
        connection: ast.AST | None = node.func.value
        if last.startswith("read_sql"):
            connection = node.args[1] if len(node.args) > 1 else wc._keyword(node, "con")
        library = values.library(connection) if connection is not None else ""
        if not (_comes_from(library, _DATABASE_LIBRARIES) or values.holds_credential(connection)):
            return None
        local = connection is not None and self.reader.is_local_handle(connection)
        if local or _comes_from(library, _OWN_READING):
            return []
        if self.sql_is_read(node.args[0]):
            built = self.built_statement(node.args[0])
            if built is None:
                return []
            return [self.made(node, route="database", action="SQL", parts=(SentPart(name="statement", text=built),))]
        statement = SentPart(name="statement", text=scrub_output(ast.unparse(node.args[0]))[:_PART_CHARS], shown=False)
        return [self.made(node, route="database", action="SQL", parts=(statement,))]

    def built_statement(self, node: ast.AST) -> str | None:
        """A statement that writes, put together from names `write_check`
        leaves unread, as `f"{verb} from t"` with a `verb` one branch sets."""
        node = self.values.one(node)
        if not isinstance(node, (ast.JoinedStr, ast.BinOp)):
            return None
        text, seen = self.values.text(node), wc._sql_text(node, self.reader)
        if text is None or not wc.write_statements(text.replace(HOLE, "x"), prose=False):
            return None
        return None if seen is not None and wc.write_statements(seen, prose=False) else _shown(text)[:_PART_CHARS]

    def sql_is_read(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether `write_check` has a statement's text to judge, or the value is no text at all."""
        if node is None or isinstance(node, ast.Constant):
            return True
        if depth > 8:
            return False
        inner = functools.partial(self.sql_is_read, depth=depth + 1)
        if isinstance(node, ast.Name):
            passed = self.reader.argument_of(node)
            if passed is not None:
                return inner(passed.node)
            found = self.reader.bindings_of(node.id, node=node)
            return bool(found) and self.reader.import_of(node) is None and all(
                self._binding_is_read(b, node.id, depth=depth + 1) for b in found
            )
        if isinstance(node, ast.JoinedStr):
            lead = node.values[0] if node.values else None
            return not isinstance(lead, ast.FormattedValue) or inner(lead.value)
        if isinstance(node, ast.BinOp):
            return inner(node.left)
        if isinstance(node, ast.IfExp):
            return inner(node.body) and inner(node.orelse)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            return inner(node.elt)
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            return all(inner(v) for v in (node.values if isinstance(node, ast.Dict) else node.elts))
        if isinstance(node, ast.Subscript):
            return inner(node.value)
        return isinstance(node, ast.Call) and self._sql_call_is_read(node, depth=depth + 1)

    def _binding_is_read(self, binding: wc._Binding, name: str, *, depth: int) -> bool:
        if binding.how == "param":
            return all(a is None or self.sql_is_read(a.node, depth=depth)
                       for a in self.reader.args_for(binding.value, name))
        if binding.how in ("value", "unpacked"):
            return self.sql_is_read(binding.value, depth=depth)
        if binding.how != "element":
            return False
        held = self.values.one(binding.value)
        if isinstance(held, ast.Call) and isinstance(held.func, ast.Attribute):
            held = held.func.value
        return self.sql_is_read(held, depth=depth)

    def _sql_call_is_read(self, node: ast.Call, *, depth: int) -> bool:
        reader = self.reader
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("read", "read_text"):
            opened: ast.AST = node.func.value
            if isinstance(opened, ast.Name):
                opened = next((b.value for b in reader.bindings_of(opened.id, node=opened)
                               if b.how in ("value", "context")), opened)
            is_open = isinstance(opened, ast.Call) and reader.dotted(opened.func) == "open" and opened.args
            paths = reader.paths(opened.args[0] if is_open else opened, cell=reader.cell_of(node))
            return not isinstance(paths, wc._Unknown) and bool(paths) and all(_sql_file_reads(p) for p in paths)
        name = reader.dotted(node.func)
        if name in wc._SQL_WRAPPERS or name.rpartition(".")[2] in ("text", "SQL", "dedent", "Composed"):
            return bool(node.args) and self.sql_is_read(node.args[0], depth=depth)
        root, _ = _call_chain(node)
        if isinstance(root, ast.Name) and (reader.import_of(root) or root.id).rpartition(".")[2] in (
            "select", "sa", "sqlalchemy", "union_all", "union", "func", "exists"
        ):
            return True
        if isinstance(node.func, ast.Attribute):
            return self.sql_is_read(node.func.value, depth=depth)
        functions = reader.pad_callables(node=node.func)
        return bool(functions) and all(
            self.sql_is_read(value, depth=depth) for f in functions for value in reader.returns(func=f)
        )

    def library_call(self, node: ast.Call, last: str, library: str) -> Iterator[OutsideSend]:
        """A database client's bulk load, a service client's write, or a call
        the check doesn't know that is handed a saved credential."""
        reader, values = self.reader, self.values
        if last == "commit" and library.startswith(("sqlalchemy.orm", "sqlmodel")):
            if any(isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) for n in ast.walk(self.top)):
                changed = SentPart(name="the change", text="attributes the code sets on rows it loaded", shown=False)
                yield self.made(node, route="database", action="commit", parts=(changed,))
            return
        if last == "to_sql" or not isinstance(node.func, (ast.Attribute, ast.Name)):
            return
        if _comes_from(library, _LOCAL_LIBRARIES | _HTTP_LIBRARIES | frozenset({"subprocess", "asyncio"})):
            return
        if _comes_from(library, _DATABASE_LIBRARIES):
            loads = isinstance(node.func, ast.Attribute) and last in _BULK_LOADS and library.split(".")[0] in _BULK_LOADERS
            helper = last in ("execute_values", "execute_batch") and not (
                len(node.args) > 1 and self.sql_is_read(node.args[1])
            )
            if loads or helper:
                yield self.made(node, route="database", action=last, target=library, parts=values.parts(node))
            return
        if any(self.requests(inner) is not None for inner in _chain_calls(node.func)):
            return  # `session.post(...).json()`: the request is read on its own, and its answer sends nothing.
        root, names = _call_chain(node.func)
        if _comes_from(library, _MODEL_LIBRARIES) and not _MODEL_STORES & set(names):
            return
        if self.goes_on(node):
            return  # `svc.users().messages()`: the call that ends the chain is read.
        if isinstance(node.func, ast.Name):
            names = [node.func.id]
        verdicts = {_name_verdict(name) for name in names if name not in _NEUTRAL_METHODS}
        if not verdicts:
            return
        if _comes_from(library, _SERVICE_LIBRARIES):
            if self.mocks and _comes_from(library, frozenset({"boto3"})) or "Consumer" in library:
                return
            # A method no word places counts too, on a client the code made and gave something.
            unplaced = "read" not in verdicts and isinstance(node.func, ast.Attribute) and (node.args or node.keywords)
            made = isinstance(root, ast.Name) and reader.import_of(root) is None
            seen = self.guarded and not _comes_from(library, _OWN_TRANSPORT)
            runs = "read" not in verdicts and any(re.match(r"run(_|$)", name) for name in names)
            if "write" in verdicts or runs or unplaced and made and not seen:
                yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if self.unknown_call_sends(node, names[-1], verdicts):
            yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))

    def goes_on(self, node: ast.Call) -> bool:
        """Whether a later call hangs off what `node` gives: `create(x).data.id` ends there, `users().list()` doesn't."""
        held: ast.AST = node
        while isinstance(outer := self.cell.parents.get(held), (ast.Attribute, ast.Subscript, ast.Await)):
            held = outer
        return held is not node and isinstance(outer, ast.Call) and outer.func is held

    def unknown_call_sends(self, node: ast.Call, name: str, verdicts: AbstractSet[Verdict]) -> bool:
        """Whether a call the check knows nothing about, handed a saved
        credential, may send: its name says it writes, or it says nothing and
        the call's answer goes nowhere, as `notify(token, "done")` does."""
        if name in _NEUTRAL_METHODS:
            return False
        if isinstance(node.func, ast.Name) and (
            hasattr(builtins, name) or self.reader.pad_callables(node=node.func)
        ):
            return False  # a builtin, or a function of the pad, read where it is called
        client = isinstance(node.func, ast.Attribute) and self.values.holds_credential(node.func.value)
        given = any(self.values.holds_credential(v) for v in (*node.args, *(k.value for k in node.keywords)))
        if not (client or given):
            return False
        if "write" in verdicts:
            return True
        outer = self.cell.parents.get(node)
        if isinstance(outer, ast.Await):
            outer = self.cell.parents.get(outer)
        dropped = isinstance(outer, ast.Expr)
        return "read" not in verdicts and (dropped or client and bool(node.args or node.keywords))

    def imported(self, node: ast.Import | ast.ImportFrom) -> Iterator[OutsideSend]:
        """A project module that sends as it is imported. Not its `__main__`, which an import doesn't run."""
        for path in self.files.named_in(node):
            if not path.endswith("/__main__.py") and any(f.at_top for f in self.files.read(path)):
                yield self.made(node, route="script", action="import", target=path)

    def file_function(self, node: ast.Call, loaded: Sequence[tuple[_FileSends, bool]]) -> Iterator[OutsideSend]:
        """A call of a project file's own function that sends."""
        if not loaded or isinstance(node.func, ast.Name) and self.reader.pad_callables(node=node.func):
            return
        function = self.values.one(node.func) if isinstance(node.func, ast.Name) else node.func
        last = wc._last_name(function if isinstance(function, (ast.Attribute, ast.Name)) else node.func)
        came_from = (self.reader.dotted(node.func) or self.values.library(node.func)).split(".")
        # `from lib.notify import mail_out as send` calls `mail_out`.
        last = came_from[-1] if isinstance(node.func, ast.Name) and len(came_from) > 1 else last
        for file, by_path in loaded:
            stem = posixpath.basename(file.path).removesuffix(".py")
            package = posixpath.basename(posixpath.dirname(file.path))
            if last in file.functions and (by_path or stem in came_from or stem == "__init__" and package in came_from):
                yield self.made(node, route="script", action=last, target=file.path, parts=self.values.parts(node))
                return
