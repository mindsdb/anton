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
import itertools
import json
import os
import posixpath
import re
import shlex
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlsplit

from anton.core.utils import write_check as wc
from anton.core.utils.known_reads import (
    HOLE, BodyFields, graphql_only_reads, is_this_computer, request_only_reads, slack_method_reads,
)
from anton.core.utils import other_code, task_files
from anton.core.utils.linked_names import written_out
from anton.core.utils.project_reach import Loaded, Reach, Sending, asks_to_read, is_a_display, module
from anton.core.utils.script_runs import (
    ScriptRun, folders_added, js_as_run, python_as_run, without_comments, written_path,
)
from anton.core.utils.sender_programs import (
    KNOWN_PROGRAMS, SQL_PROGRAMS, CommandPart, command_sends, json_fields, looks_only, names_this_computer,
    says_it_reads, starts_local_cluster,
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
    "googlemaps", "google_auth_oauthlib", "pygsheets", "ezsheets", "ghapi", "bitbucket", "tableauserverclient", "zeep",
    "suds", "plaid",
})
#: Clients that read by a name the words below take for a write, and what they read by.
_LIBRARY_READS: dict[str, re.Pattern[str]] = {
    "plaid": re.compile(r"\w+_(get|sync|search|refresh)"),
    "contentful": re.compile(r"\w+"),  # Its delivery client only reads; `contentful_management` is the one that writes.
    "wandb.Api": re.compile(r"runs?|artifacts?|sweeps?|projects?|history|scan_history|file|files|summary"),
}
#: Clients that write by a name that says nothing of it elsewhere, and what they write by.
_LIBRARY_WRITES: dict[str, re.Pattern[str]] = {
    "gspread": re.compile(
        r"(batch_)?format|resize|freeze|sort|(un)?hide|duplicate\w*|\w*auto_resize|\w*protect\w*|\w*group\w*"),
    "pygsheets": re.compile(r"apply_format|adjust_\w+|resize|frozen_\w+|sort_range"),
    "boto3": re.compile(r"start|stop"), "azure": re.compile(r"start|stop|begin_\w+"),
    "google.cloud": re.compile(r"start|stop"), "databricks.sdk": re.compile(r"(re)?start|stop"),
}
#: Libraries that carry a connection to another computer over an address on this one.
_TUNNELS = frozenset({"sshtunnel"})
#: The ones that open a connection of their own, whose calls the pad's guard can't tell apart.
_OWN_TRANSPORT = frozenset({
    "paramiko", "pysftp", "fabric", "ftplib", "kafka", "confluent_kafka", "aiokafka", "pika", "nats", "pulsar", "paho",
    "smtplib", "aiosmtplib", "imaplib", "elasticsearch", "opensearchpy", "google.cloud", "googleads", "firebase_admin",
    "docker", "pinecone", "pymilvus", "neo4j",
})
#: Stand-ins for a service that run in this process or in a container here.
_HERE_ALWAYS = frozenset({"fakeredis", "mongomock", "testcontainers", "pyfakefs", "aiosmtpd", "pytest_postgresql"})
#: Vector stores a client can keep in memory or in a folder here, and what makes such a client.
_FOLDER_STORES = frozenset({"qdrant_client", "pymilvus", "lancedb", "chromadb"})
_HERE_MAKERS = frozenset({"PersistentClient", "EphemeralClient", "connect_to_local", "connect_to_embedded"})
#: Libraries that keep what they log in a folder here until they are given a server's address.
_HERE_UNTIL_TOLD = frozenset({"mlflow"})
#: Libraries that answer a request in this process, in place of the service it names.
_MOCKS = frozenset({
    "responses", "requests_mock", "respx", "moto", "pytest_httpx", "aioresponses", "werkzeug.test", "vcr", "betamax",
    "httpretty", "pook", "mocket",
})
_APP_TRANSPORTS = frozenset({"ASGITransport", "WSGITransport"})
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
    "openai", "anthropic", "google.genai", "google.generativeai", "groq", "mistralai", "cohere", "litellm", "deepl",
    "voyageai", "ollama", "together", "replicate", "elevenlabs", "assemblyai", "deepgram", "google.cloud.translate",
    "google.cloud.translate_v2", "google.cloud.vision", "google.cloud.speech", "google.cloud.texttospeech",
    "google.cloud.language", "vertexai", "tavily", "exa_py", "firecrawl", "jina",
})
#: Redis commands that write and `write_check` doesn't name.
_REDIS_WRITES = frozenset(
    "unlink hincrby hincrbyfloat incrby incrbyfloat decr decrby setex setnx psetex mset msetnx getset getdel hmset hsetnx "
    "lpop rpop blpop brpop lrem ltrim lset linsert lpushx rpushx rpoplpush lmove spop smove sinterstore sunionstore "
    "sdiffstore zincrby zpopmin zpopmax zremrangebyscore zremrangebyrank zrangestore zunionstore xadd xdel xtrim xack "
    "xgroup_create xclaim publish rename renamenx persist pexpire expireat pexpireat append setrange setbit pfadd eval "
    "evalsha copy move restore swapdb flushdb_async execute_command geoadd".split()
)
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
    "fastapi", "starlette", "flask", "django", "sanic", "bottle", "litestar", "aiohttp.web", "aiohttp.test_utils", "falcon", "quart",
})

# ── What a method's name says it does ─────────────────────────────────────

_READ_WORDS = frozenset(
    "get list read search find fetch query describe retrieve count head info history replies lookup download scan "
    "select filter iter paginate show view status test check exists members export load items all first page pages "
    "profile permalink ls stat fetchall fetchone peek poll receive tail watch validate estimate preview diff compare "
    "login connect authenticate auth whoami me uid noop listdir nlst mlsd retr retrbinary retrlines cwd pwd translate "
    "transcribe detect classify embed summarize recognize analyze extract parse geocode directions synthesize "
    "cat health stats mget msearch knn aggregate indices ttl".split()
)
_WRITE_WORDS = frozenset(
    "create add append insert update upsert put post send delete remove publish upload write patch replace merge "
    "archive unarchive invite kick invoke trigger submit copy move rename share unshare grant revoke cancel refund "
    "charge pay transfer approve reject assign comment reply forward react modify trash untrash clear register "
    "subscribe transition sync push deploy terminate reboot tag untag associate attach schedule restore purge drop "
    "truncate notify alert message email mail dm tweet broadcast bulk ingest log track emit produce enqueue book order "
    "buy sell import stor storbinary storlines exec sendall set fire store expunge pushadd invalidate unlink edit".split()
)
_READ_LEADS = frozenset({"get", "list", "search", "find", "fetch", "describe", "read", "download", "is", "has"})
#: What a service's client changes a record with, where the same word on other objects changes nothing outside.
_SERVICE_WRITES = re.compile(
    r"(save|finalize|void|pause|resume|suspend|confirm|capture|reopen|resolve|accept|decline|dismiss|pin|unpin|mute|unmute"
    r"|lock|unlock|enable|disable|activate|deactivate|uninstall)(_(?!session\b)\w+)?")
#: The ones that save what they hold in a file here.
_SAVES_HERE = frozenset({"mlflow", "huggingface_hub", "discord", "docker", "zeep", "suds"})
#: Methods that open, close or shape, and say nothing about a write.
_NEUTRAL_METHODS = frozenset({
    "close", "connect", "login", "quit", "starttls", "ehlo", "commit", "rollback", "auth", "authenticate", "configure",
    "set_debuglevel", "disconnect", "strip", "split", "startswith", "endswith", "encode", "decode", "lower", "upper",
    "format", "join", "keys", "values", "items", "setdefault", "set_missing_host_key_policy", "load_host_keys",
    "load_system_host_keys", "from_transport", "open_sftp", "invoke_shell",
})
#: A library's own function that gives back a client, `create_client(url, key)`, where a client's method makes a record.
_MAKES_A_CLIENT = re.compile(r"(create|make|build|new|open|init)_(\w+_)?(client|connection|conn|engine|pool)")
#: Methods that turn a client's answer into data of the pad's own.
_GIVES_DATA = frozenset({
    "to_dataframe", "to_geodataframe", "to_pandas", "to_polars", "to_arrow", "to_dict", "to_list", "to_dicts", "to_json",
    "to_numpy", "tolist", "json", "model_dump", "model_dump_json", "as_dict", "readlines",
})
#: Methods a record a client gave back is changed by, with nothing else said.
_CHANGES_ITSELF = frozenset({
    "save", "publish", "unpublish", "delete", "destroy", "archive", "unarchive", "trash", "restore", "remove", "cancel",
    "close_issue", "merge", "submit", "send", "approve", "reject", "activate", "deactivate", "enable", "disable",
})
#: Methods that write by their name and that a list, a dict, text or a table of data has too.
_CHANGES_DATA_TOO = _CHANGES_ITSELF | frozenset({
    "append", "add", "insert", "update", "replace", "merge", "copy", "move", "drop", "clear", "assign", "truncate", "order", "log", "set",
    "add_prefix", "add_suffix", "drop_duplicates", "drop_nulls", "drop_vars", "set_index", "set_axis", "set_flags", "merge_asof",
})
_TEST_CLIENTS = frozenset({"test_client", "TestClient", "test_request_context"})
#: What a client is handed its connection's settings by, when another call makes them.
_CONNECTION_ARGUMENTS = frozenset({"", "parameters", "connection", "config", "bind"})
#: What a client's setting is called, as `set_token` sets: nothing leaves this computer by it.
_SETTINGS = frozenset(
    "token key config timeout header headers session credentials url uri host region endpoint logger level proxy "
    "options option experiment log debug version default".split()
)
#: What gets a token to sign in with.
_GETS_A_TOKEN = frozenset({"acquire", "refresh", "exchange", "request", "obtain", "generate"})

Verdict = Literal["read", "write", "unknown"]


def _written_out(node: ast.AST) -> str:
    """The node's code, with a text of several lines in triple quotes, so a person reads the message by its lines."""
    code = ast.unparse(node)
    for n in ast.walk(node):
        text = n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else ""
        # Python's own writing stays where it uses a backslash for more than the lines: a hidden character, or a quote.
        if "\n" in text and "\\" not in repr(text).replace("\\n", "") and "'''" not in text and not text.endswith("'"):
            code = code.replace(repr(text), f"'''{text}'''")
    return code


def _name_verdict(name: str) -> Verdict:
    """What a method's name says it does, by its words."""
    if name[:1].isupper():
        return "unknown"
    words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)]
    if words[:1] and (
        words[0] in _GETS_A_TOKEN and "token" in words or words[0] in ("set", "clear") and _SETTINGS & set(words[1:])
    ):
        return "read"
    if words[1:] == ["by"] and words[0] in ("order", "group", "sort"):
        return "read"  # `db.collection("a").order_by("b")`
    if any(joins in ("and", "or") and then in _WRITE_WORDS for joins, then in itertools.pairwise(words)):
        return "write"  # `find_one_and_update`, `get_or_create`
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
_HERE_BY_DEFAULT = frozenset({"redis.Redis", "redis.StrictRedis", "pymongo.MongoClient", "pika.ConnectionParameters"})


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


def _once(read: Callable[..., Any]) -> Callable[..., Any]:
    """A `_Values` method that follows a value back through names and calls, asked once about
    each value at each depth. Without it, a function that calls itself in five places is
    followed five times at every step. What a call passes is part of the question (`call_key`)."""
    @functools.wraps(read)
    def asked(self: _Values, node: ast.AST | None, *more: Any, depth: int = 0) -> Any:
        key = (read.__name__, self.reader.call_key(), id(node), more, depth)
        if key not in self.found:
            self.found[key] = (node, read(self, node, *more, depth=depth))  # The node keeps its id its own.
        return self.found[key][1]
    return asked


class _Values:
    """Reads what a value in a cell holds, through the names that lead to it."""

    def __init__(self, reader: wc._Reader) -> None:
        self.reader = reader
        self.found: dict[object, tuple[ast.AST | None, Any]] = {}

    @_once
    def one(self, node: ast.AST, *, depth: int = 0) -> ast.AST:
        """What a name holds, when it surely holds one thing; else the name."""
        for _ in range(8 - depth):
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

    @_once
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
        sources = [self.returned(node), self.set_on_self(node)]
        for binding in self.reader.bindings_of(root.id, node=root):
            if binding.how in ("value", "context"):
                sources.append([binding.value])
            elif binding.how == "param":
                sources.append([a.node for a in self.reader.args_for(binding.value, root.id) if a is not None])
        return next((found for values in sources for value in values
                     if (found := self.library(value, depth=depth + 1))), "")

    @functools.cached_property
    def _self_parts(self) -> dict[str, list[ast.expr]]:
        """What the conversation's classes keep on themselves, by the part's name: `self.session = requests.Session()`."""
        out: dict[str, list[ast.expr]] = {}
        for cell in self.reader.cells:
            for node in ast.walk(cell.tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                            out.setdefault(target.attr, []).append(node.value)
        return out

    def set_on_self(self, node: ast.AST) -> list[ast.expr]:
        """What a class keeps under the part of itself `node` starts from, as `self.session` in `self.session.post`."""
        root, names = _call_chain(node)
        return self._self_parts.get(names[0], []) if isinstance(root, ast.Name) and root.id == "self" and names else []

    @_once
    def goes_through(self, node: ast.AST, names: AbstractSet[str], *, depth: int = 0) -> bool:
        """Whether a value comes out of a call or a part that goes by one of
        `names`: `df.pivot()` through `to_dataframe`, after `df = query.to_dataframe()`."""
        root, chain = _call_chain(node)
        if names & set(chain):
            return True
        if depth > 6 or not isinstance(root, ast.Name):
            return False
        held = [b.value for b in self.reader.bindings_of(root.id, node=root) if b.how in ("value", "context", "element")]
        return any(self.goes_through(value, names, depth=depth + 1) for value in (*held, *self.set_on_self(node))
                   if value is not node)

    @_once
    def goes_to_an_app(self, node: ast.AST, *, depth: int = 0) -> bool:
        """Whether an HTTP client was made to ask an app in this process,
        `httpx.AsyncClient(transport=ASGITransport(app=app))`, not a server."""
        if any(isinstance(n, ast.Call) and wc._last_name(n.func) in _APP_TRANSPORTS
               for made in _chain_calls(node) for k in made.keywords if k.arg == "transport" for n in [self.one(k.value)]):
            return True
        root, _ = _call_chain(node)
        if depth > 6 or not isinstance(root, ast.Name):
            return False
        held = [b.value for b in self.reader.bindings_of(root.id, node=root) if b.how in ("value", "context")]
        return bool(held) and all(self.goes_to_an_app(value, depth=depth + 1) for value in held if value is not node)

    @_once
    def signed_in(self, node: ast.AST, *, depth: int = 0) -> bool:
        """Whether the library client a value was reached through was made
        with a saved credential, whatever was read on the way:
        `client.entries().find(id)` after `client = Client(token)`."""
        root, _ = _call_chain(node)
        if depth > 6 or not isinstance(root, ast.Name):
            return False
        if self.reader.import_of(root):
            return any(self.holds_credential(v) for made in _chain_calls(node)
                       for v in (*made.args, *(k.value for k in made.keywords)))
        held = [b.value for b in self.reader.bindings_of(root.id, node=root) if b.how in ("value", "context", "element")]
        return any(self.signed_in(value, depth=depth + 1) for value in (*held, *self.set_on_self(node)) if value is not node)

    def returned(self, node: ast.AST) -> list[ast.expr]:
        """What the pad's own function returns, when it is what `node` first calls."""
        first = next((n for n in _chain_calls(node) if isinstance(n.func, ast.Name)), None)
        functions = [] if first is None else self.reader.pad_callables(node=first.func)
        return [value for function in functions for value in self.reader.returns(func=function)]

    # This computer's own servers

    def told_nowhere(self, library: str) -> bool:
        """Whether a library that works in a folder here was never given a server's address."""
        if not _comes_from(library, _HERE_UNTIL_TOLD):
            return False
        given = [value for cell in self.reader.cells for call in cell.calls
                 if re.fullmatch(r"set_\w*(uri|url)", wc._last_name(call.func)) for value in call.args[:1]]
        texts = [self.text(value) for value in given]
        return all(text is not None and HOLE not in text and ("://" not in text or names_this_computer(text))
                   for text in texts) and not any(
            "MLFLOW_TRACKING_URI" in ast.unparse(cell.tree) for cell in self.reader.cells)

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

    @functools.cached_property
    def tunnels(self) -> bool:
        """Whether the conversation's code opens a tunnel, so an address on this computer may lead to another."""
        return any(_comes_from(name, _TUNNELS) for cell in self.reader.cells for name in cell.imports.values())

    def made_here(self, *sources: ast.AST) -> bool:
        if self.tunnels:
            return False
        found = [here for source in sources for here in self._addresses(source)]
        return bool(found) and all(found)

    @_once
    def _addresses(self, node: ast.AST, *, depth: int = 0) -> Iterable[bool]:
        """For each address a value's makers were given, whether it is this computer's."""
        # One of each is enough, and keeps a name bound in many places from being counted over and over.
        return () if depth > 8 else tuple(dict.fromkeys(self._read_addresses(node, depth=depth)))

    def _read_addresses(self, node: ast.AST, *, depth: int) -> Iterator[bool]:
        root, _ = _call_chain(node)
        module = self.reader.import_of(root) if isinstance(root, ast.Name) else None
        if module is not None:
            made = next((n for n in _chain_calls(node) if _call_chain(n.func)[0] is root), None)
            if _comes_from(module, _HERE_ALWAYS) or _HERE_MAKERS & set(_call_chain(node)[1]) or made is not None and (
                self._keeps_a_folder(made)
            ):
                yield True
            elif made is not None and self.reader.dotted(made.func).startswith("os."):
                yield False  # `os.getenv("DATABASE_URL", "postgresql://localhost/app")`: the setting may name any server.
            elif made is not None:
                yield from self._given_addresses(made, depth=depth)
        elif isinstance(root, ast.Name):
            # `sqs = local("sqs")`: the pad's own function makes the client.
            for value in self.returned(node):
                yield from self._addresses(value, depth=depth + 1)
            for value in self.set_on_self(node):
                yield from self._addresses(value, depth=depth + 1)
            for binding in self.reader.bindings_of(root.id, node=root):
                if binding.how in ("value", "context"):
                    yield from self._addresses(binding.value, depth=depth + 1)
                elif binding.how == "param":
                    for given in self.reader.args_for(binding.value, root.id):
                        if given is not None:
                            yield from self._addresses(given.node, depth=depth + 1)

    def _given_addresses(self, made: ast.Call, *, depth: int) -> Iterator[bool]:
        """The addresses a library's own function was handed, as `connect("postgresql://localhost/app")` was."""
        given = [("", a) for a in made.args]
        for k in made.keywords:
            spread = self.fields(k.value) if k.arg is None else None  # `client("sqs", **settings)`
            given += [(k.arg or "", k.value)] if spread is None else [(name, value) for name, value in spread.items() if isinstance(value, ast.expr)]
        named = False
        for name, value in given:
            if isinstance(value, ast.Name) and self.reader.import_of(value) is None and not isinstance(
                self.one(value), (ast.Constant, ast.JoinedStr, ast.BinOp)
            ):
                yield from self._addresses(value, depth=depth + 1)
                continue
            if name in _CONNECTION_ARGUMENTS and (made_there := self._made_elsewhere(value, depth=depth)):
                named = True
                yield from made_there
                continue
            if isinstance(value, ast.Call) and _comes_from(self.library(value), _HERE_ALWAYS):
                named = True
                yield True  # `create_engine(container.get_connection_url())`
                continue
            held = self.fields(value) if not name else None
            if held is not None:
                # `Producer({"bootstrap.servers": "localhost:9092"})`: the settings are one dict.
                for key in _ADDRESS_ARGUMENTS & set(held):
                    named, text = True, self.text(held[key])
                    yield text is not None and names_this_computer(text)
                continue
            text = self.text(value)
            # A positional argument may be the address. A named one that isn't, as a `redirect_uri`, says nothing.
            if name in _ADDRESS_ARGUMENTS or not name and (text is None or "://" in text or is_this_computer(text)):
                named = True
                yield text is not None and names_this_computer(text)
        if not named and self.reader.dotted(made.func) in _HERE_BY_DEFAULT and not given:
            yield True

    def _keeps_a_folder(self, made: ast.Call) -> bool:
        """Whether a client works in memory or in files here: `sqlite3.connect("a.db")`, `QdrantClient(":memory:")`."""
        maker = self.reader.dotted(made.func)
        if maker in ("sqlite3.connect", "duckdb.connect"):
            return maker == "sqlite3.connect" or not self.reader.attaches and "md:" not in ast.unparse(made)
        if not _comes_from(maker, _FOLDER_STORES):
            return False
        first = self.text(made.args[0]) if made.args else self.text(wc._keyword(made, "uri"))
        return first is not None and (first == ":memory:" or "://" not in first and first.endswith(".db")) or any(
            k.arg == "path" for k in made.keywords)

    def _made_elsewhere(self, value: ast.AST, *, depth: int) -> list[bool]:
        """The addresses behind a client's settings that another call makes,
        `pika.ConnectionParameters("localhost")`, or a project module holds,
        as the `engine` of `from app.db import engine` is."""
        root, _ = _call_chain(value)
        module = self.reader.import_of(root) if isinstance(root, ast.Name) else None
        if module is None or _comes_from(module, _LOCAL_LIBRARIES):
            return []
        if isinstance(value, ast.Name):
            return self._held_in_project(module)
        return list(self._addresses(value, depth=depth + 1)) if isinstance(value, ast.Call) else []

    def _held_in_project(self, dotted: str) -> list[bool]:
        """For each address a project module writes out to make a value it holds, whether it is this computer's."""
        module, _, name = dotted.rpartition(".")
        folders = dict.fromkeys((str(self.reader.project_root or "."), "."))
        env = (_reading.get() or _Reading()).env
        for path in (Path(folder, file) for folder in folders for file in _module_paths(module)):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
                python_as_run(tree, ScriptRun(env=env))
            except (OSError, SyntaxError, ValueError):
                continue
            held = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
            made = held.get(name)
            given = [held.get(a.id, a) if isinstance(a, ast.Name) else a for a in made.args[:1]] if isinstance(made, ast.Call) else []
            return [isinstance(a, ast.Constant) and isinstance(a.value, str) and names_this_computer(a.value) for a in given]
        return []

    @_once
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

    @_once
    def holds_credential(self, node: ast.AST | None, *, depth: int = 0) -> bool:
        """Whether a value holds a saved credential, or a client made with one."""
        if node is None or depth > 10 or isinstance(node, (ast.Constant, ast.Compare, ast.UnaryOp, ast.Lambda)):
            return False
        if isinstance(node, ast.Name):
            return self._name_holds_credential(node, depth=depth)
        if self.reads_a_credential(node):
            return True
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            kept = self.set_on_self(node) if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) else []
            return any(self.holds_credential(value, depth=depth + 1) for value in (node.value, *kept))
        if isinstance(node, ast.Call):
            return self._call_holds_credential(node, depth=depth)
        return any(self.holds_credential(child, depth=depth + 1) for child in ast.iter_child_nodes(node)
                   if isinstance(child, ast.expr))

    def is_plain_data(self, node: ast.expr) -> bool:
        """Whether a value can only be a dict, list, set or text the code makes itself."""
        if isinstance(node, ast.Name):
            bindings = self.reader.bindings_of(node.id, node=node)
            return bool(bindings) and all(b.how == "value" and is_a_display(b.value) for b in bindings)
        return is_a_display(node)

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
            text = _written_out(value)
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
        for name, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                inner, inner_whole = self._filled(value, depth=depth)
                setattr(filled, name, inner)
                whole = whole and inner_whole
            elif isinstance(value, list) and any(isinstance(item, ast.expr) for item in value):
                read = [self._filled(item, depth=depth) if isinstance(item, ast.expr) else (item, item is not None)
                        for item in value]
                setattr(filled, name, [item for item, _ in read])
                whole = whole and all(item_whole for _, item_whole in read)
        return filled, whole


# ── Files a cell runs or imports ──────────────────────────────────────────

_SCRIPT_FILE = re.compile(r"\.(sh|bash|zsh|py|ipynb|[cm]?[jt]s|[jt]sx|rb|pl|php)$")
_SCRIPT_NAMES = re.compile(r"[^\s'\";|&]+\.(?:py|sh)\b")
_FILE_LIMIT = 400_000
_OTHER_CODE_FILE = re.compile(r"\.[cm]?[jt]sx?$")
#: The files a Node script leads to that the check reads.
_LOADED_FILES = 300
#: How many scripts deep the check follows one that runs another. One further down counts as one that sends.
_FILE_DEPTH = 12
#: How long one check reads a project's Python for, in seconds. A script it had no time to read counts as one that sends.
_READING_TIME = 4.0
#: A file longer than this is read a part at a time.
_PART_OF_FILE = 24_000


@dataclass
class _Seen:
    """What one check has read of the project's files, so it reads each once.

    `cuts` counts the scripts that led back to one still being read. What a
    script sends is kept for the rest of the check only when none did inside
    it, and otherwise until the outermost one is read."""

    files: dict[object, _FileSends] = field(default_factory=dict)
    calls: dict[object, bool] = field(default_factory=dict)
    lines: dict[object, Sending] = field(default_factory=dict)
    modules: dict[str, list[Loaded]] = field(default_factory=dict)
    reaches: dict[tuple[str, str], Reach] = field(default_factory=dict)
    listed: dict[str | Path, list[str]] = field(default_factory=dict)
    unsure: set[object] = field(default_factory=set)
    cuts: int = 0
    until: float = 0.0

    def settle(self) -> None:
        for key in self.unsure:
            self.files.pop(key, None)
        self.unsure.clear()

    def deadline(self) -> float:
        self.until = self.until or time.monotonic() + _READING_TIME
        return self.until


@dataclass(frozen=True)
class _Reading:
    """Where one check stands in the files it follows: the scripts it is
    inside with their words, the folders Python looks for a module in, the
    settings the script being read was handed, and what it has read. With
    `alone`, it reads one file by itself, and not the ones it imports."""

    paths: frozenset[tuple[str, tuple[str, ...] | None]] = frozenset()
    folders: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    alone: bool = False
    #: With `alone`, the lines that send only for some calls of their function (`Sending.shared`).
    shared: dict[int, set[int]] = field(default_factory=dict)
    seen: _Seen = field(default_factory=_Seen)


_reading: ContextVar[_Reading | None] = ContextVar("outside_sends_reading", default=None)


@dataclass(frozen=True)
class _FileSends:
    """Whether running or importing a script or module on disk sends."""

    path: str
    text: str
    at_top: bool
    #: The saved connections' variables that the scripts it runs name.
    credentials: frozenset[str] = frozenset()


def _sending_lines(text: str, path: str = "", *, files: _Files | None = None) -> Sending | None:
    """The lines of one Python file that send, by the same check, whatever the
    files it imports do; None when there is no time to read it. What it finds
    is kept for this check only, since the check reads other files too."""
    reading = _reading.get() or _Reading()
    seen, key = reading.seen, (text, path, reading.folders, frozenset(reading.env.items()))
    if key in seen.lines:
        return seen.lines[key]
    until = seen.deadline()
    made, text = written_out(text, path, files.imported_by, env=reading.env) if files is not None else ("", text)
    alone = replace(reading, alone=True, shared={})
    token = _reading.set(alone)
    try:
        out: set[int] = set()
        for part in _parts_of_file(text):
            if time.monotonic() > until:
                return None
            writes = wc.find_cell_writes(
                code=part, earlier=(wc.EarlierCell(code=made),) if made else (), snapshots=(), scope="outside",
                project_root=files.root if files is not None else None)
            out |= {w.line for w in (*writes.sql, *writes.calls, *writes.sends)}
    finally:
        _reading.reset(token)
    seen.lines[key] = Sending(frozenset(out), {line: frozenset(calls) for line, calls in alone.shared.items()})
    return seen.lines[key]


def _parts_of_file(text: str) -> list[str]:
    """A long file as several, each with the file's own code and some of its
    functions, every line where it was. The check's time grows with the square of a cell's length."""
    if len(text) <= _PART_OF_FILE:
        return [text]
    tree = _parsed(text)
    if tree is None:
        return [text]
    units = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for held in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        methods = [n for n in held.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        units += methods if len(methods) < len(held.body) else [held]
    lines = text.splitlines(keepends=True)
    spans = [(min([n.lineno, *(d.lineno for d in n.decorator_list)]) - 1, n.end_lineno or n.lineno) for n in units]
    sizes = [sum(map(len, lines[a:b])) for a, b in spans]
    parts: list[list[int]] = [[]]
    for i, size in enumerate(sizes):
        if parts[-1] and sum(sizes[k] for k in parts[-1]) + size > _PART_OF_FILE // 2:
            parts.append([])
        parts[-1].append(i)
    out: list[str] = []
    for part in parts:
        left_out = {line for i, (a, b) in enumerate(spans) if i not in part for line in range(a, b)}
        out.append("".join("\n" if n in left_out else line for n, line in enumerate(lines)))
    return out


def _other_code_sends(text: str, *, files: _Files | None = None, path: str = "", credential: bool = False) -> bool:
    """Whether code in a language the check doesn't parse says it sends,
    itself, by a command it starts or in a project file it loads, whichever
    of that file's functions it uses. With `credential`, its command hands it
    a saved connection's."""
    texts, read = [(path, text)], {path}
    for at, held in texts:  # Grows as it goes, so each file is read once, whatever loads it.
        for name in other_code.loads(held) if files is not None else ():
            if len(texts) >= _LOADED_FILES:
                return True
            texts += [(place, t) for place, t in _loaded_files(name, files=files, path=at, read=read)]
    if other_code.sends([t for _, t in texts], name_says=_method_says, credential=credential, writes_sql=_is_a_sql_write,
                        prisma_here=files is not None and files.prisma_here):
        return True
    shell = _Shell(files, folders=files.folders if files is not None else (), whole=False)
    return any(shell.script(command) for _, held in texts for command in other_code.commands(held))


def _method_says(name: str) -> Verdict:
    return "read" if name in _NEUTRAL_METHODS else _name_verdict(name)


def _is_a_sql_write(text: str) -> bool:
    return bool(wc.write_statements(text, prose=False)) and re.match(r"\s*\w+\s", text) is not None


def _loaded_files(name: str, *, files: _Files, path: str, read: set[str]) -> Iterator[tuple[str, str]]:
    """The project files a Node script loads by a name, with their texts, less those in `read`, which it adds them to."""
    ends = ("", ".js", ".mjs", ".ts", ".cjs", ".mts", ".tsx", ".jsx", "/index.js", "/index.mjs", "/index.ts", "/index.tsx")
    for base in _node_places(name, files=files, path=path):
        typed = re.sub(r"\.([cm]?)js$", r".\1ts", base)
        places = [f"{b}{end}" for b in dict.fromkeys((base, typed)) for end in ends]
        if "*" in base:
            places = files.matching(f"{{{','.join(places)}}}")
        for place in places:
            if place in read:
                return
            if _OTHER_CODE_FILE.search(place) and (texts := files.texts(place)):
                read.add(place)
                yield from ((place, t) for t in texts)
                if "*" not in base:
                    return


def _node_places(name: str, *, files: _Files, path: str) -> list[str]:
    """Where a name a Node script loads may lead: beside it, by a short name
    its settings give a folder, or in another package of the repository."""
    if name.startswith("."):
        return [posixpath.normpath(posixpath.join(posixpath.dirname(path), name))]
    out: list[str] = []
    for settings in ("tsconfig.json", "jsconfig.json", "package.json"):
        for short, folder in re.findall(r"\"([^\"\s*]*)\*\"\s*:\s*\[?\s*\"([^\"\s*]+)\*\"", "".join(files.texts(settings))):
            if short and name.startswith(short):
                out.append(posixpath.normpath(f"{folder}{name.removeprefix(short)}"))
    if name.startswith(("@/", "~/", "#")):
        plain = name.lstrip("@~#").lstrip("/")
        return [*out, f"src/{plain}", plain, f"app/{plain}"]
    scope = "/".join(name.split("/")[:2 if name.startswith("@") else 1])
    for package in files.matching("*/package.json") + files.matching("*/*/package.json"):
        text = "".join(files.texts(package))
        if re.search(rf"\"name\"\s*:\s*\"{re.escape(scope)}\"", text):
            folder, rest = posixpath.dirname(package), name.removeprefix(scope).strip("/")
            main = re.search(r"\"(?:main|module|source)\"\s*:\s*\"([^\"]+)\"", text)
            out += [posixpath.normpath(posixpath.join(folder, at)) for at in (
                [rest, f"src/{rest}"] if rest else [*([main.group(1)] if main else []), "src/index", "index"])]
    return out


def _shell_for(files: _Files | None) -> _Shell:
    return _Shell(files, folders=files.folders if files is not None else ())


def _parsed(text: str) -> ast.Module | None:
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


#: The calls that start a program.
_LAUNCHES = frozenset({
    "run", "call", "check_call", "check_output", "Popen", "system", "popen", "create_subprocess_exec", "create_subprocess_shell",
    "execv", "execve", "execvp", "execl", "execlp", "spawnv", "spawnl", "getoutput", "getstatusoutput",
})


def _module_folders(env: Mapping[str, str]) -> list[str]:
    """The folders a command's settings have Python look for modules in, from the one it runs in."""
    named = [re.sub(r"^\$(PWD\b|\{PWD\})", ".", f) for f in env.get("PYTHONPATH", "").split(":") if f]
    return [f for f in named if "$" not in f]


def _read_script(
    path: str, text: str, run: ScriptRun | None = None, *, files: _Files | None = None, credential: bool = False,
) -> _FileSends:
    """What a file's code sends when `run` runs it, or when code imports it."""
    if path.endswith(".ipynb"):
        text = _notebook_code(text)
    first, plain = text.partition("\n")[0], not _SCRIPT_FILE.search(path)
    named = path.endswith((".py", ".ipynb")) or re.match(r"#!.*\b(python|uv run|pipx run)", first) is not None
    tree = _parsed(text) if named or plain and not first.startswith("#!") else None
    if tree is None and named:
        return _FileSends(path=path, text=text, at_top=True)  # Python the check can't read may send.
    if tree is None:
        started = run or ScriptRun()
        if path.endswith((".sh", ".bash", ".zsh")) or re.match(r"#!.*\b(ba|z|da)?sh\b", first):
            shell = _shell_for(files)
            whole = shell.with_sourced(_from_its_folder(text, path))
            sends = bool(shell.script(whole, env=started.env))
            return _FileSends(path=path, text=text, at_top=sends, credentials=frozenset(shell.credentials))
        sends = _other_code_sends(js_as_run(text, started), files=files, path=path, credential=credential)
        return _FileSends(path=path, text=text, at_top=sends)
    if files is None:
        found = _sending_lines(text)
        return _FileSends(path=path, text=text, at_top=found is None or bool(found.lines))
    reach = files.reach()
    if run is None:
        return _FileSends(path=path, text=text, at_top=reach.imports([Loaded(path, text)]))
    code, left = text, files.as_its_modules_leave(run, tree, path=path)
    if python_as_run(tree, left):
        code = ast.unparse(tree)  # Written out again, so each line is the one the check of it names.
        tree = ast.parse(code)
    token = _reading.set(replace(_reading.get() or _Reading(), env=left.env))
    try:
        return _FileSends(path=path, text=text, at_top=reach.runs(path, code, tree))
    finally:
        _reading.reset(token)


def _notebook_code(text: str) -> str:
    """A notebook's code cells as one script, less the lines only a notebook runs, whose `!` commands become calls."""
    try:
        cells = json.loads(text).get("cells", [])
        sources = ["".join(c.get("source", "")) for c in cells if c.get("cell_type") == "code"]
    except (ValueError, AttributeError, TypeError):
        return "("  # Nothing the check can read, so it counts as code that sends.
    sql_here = any(re.search(r"^%sql\s+(?:sqlite|duckdb):", source, re.M) for source in sources)
    return "\n".join(_as_plain_python(source, sql_here=sql_here) for source in sources)


def _as_plain_python(source: str, *, sql_here: bool) -> str:
    """One notebook cell with what only a notebook runs, `!ls`, `%run x.py`, `%%bash`, as the calls that do the same.
    `sql_here` says the notebook's `%sql` reaches a database file."""
    magic = re.match(r"\s*%%(\w+)[^\n]*\n?", source)
    kind, rest = (magic.group(1), source[magic.end():]) if magic is not None else ("", source)
    if kind in ("bash", "sh"):
        return f"__import__('os').system({rest!r})"
    if kind == "sql":
        return "pass" if sql_here or not _is_a_sql_write(rest.strip()) else "("
    if kind in ("html", "HTML", "javascript", "js", "latex", "markdown", "svg", "writefile"):
        return "pass"
    if kind and kind not in ("time", "timeit", "capture", "prun"):
        return "("  # Another language, or a tool's own.
    return "\n".join(_plain_line(line, sql_here=sql_here) for line in rest.splitlines())


def _plain_line(line: str, *, sql_here: bool) -> str:
    found = re.fullmatch(r"(\s*)((?:[\w, ]+=\s*)?)(!!?|%)(.*)", line)
    if found is None:
        return re.sub(r"\S.*", "pass", line) if re.fullmatch(r"\s*(?:\?{1,2}[\w.]+|[\w.]+\?{1,2})\s*", line) else line
    indent, name, mark, said = found.groups()
    word, _, given = said.partition(" ")
    if mark != "%":
        return f"{indent}{name}__import__('os').{'popen' if name else 'system'}({said!r})"
    if word == "run" and given.strip():
        return f"{indent}__import__('os').system({'python ' + given!r})"
    if word in ("time", "timeit") and given.strip():
        return f"{indent}{name}{given}"
    if word == "sql" and not sql_here and _is_a_sql_write(given.strip()):
        return "("
    return f"{indent}{name}None" if name else f"{indent}pass"


#: The ways a shell script names the folder it is in.
_OWN_FOLDER = re.compile(
    r"\$\(\s*cd\s+(?:--\s+)?\"?\$\(dirname\s+[^()]*\)\"?((?:/\.\.)*)\"?[^()]*pwd[^()]*\)|\$\(dirname\s+(?:--\s+)?[^()]*\)"
    r"|\$\{(?:0|BASH_SOURCE(?:\[0\])?)%/\*\}")


def _from_its_folder(text: str, path: str) -> str:
    """A shell script with the folder it is in written out where it asks for it."""
    return _OWN_FOLDER.sub(lambda m: (posixpath.dirname(path) or ".") + (m.group(1) or ""), text)


def sends_when_run(source: str) -> bool:
    """Whether running Python code sends something, by the same check."""
    return _read_script("module.py", source, ScriptRun()).at_top


#: A module that changes the words a script was started with, or its settings.
_CHANGES_WORDS = re.compile(r"\bargv\s*(?:\[[^\]\n]*\]\s*)?\+?=(?!=)|\bargv\.(?:append|extend|insert|remove|pop|clear)\b")
_CHANGES_SETTINGS = re.compile(
    r"\benviron\s*(?:\[[^\]\n]*\]\s*)?\|?=(?!=)|\benviron\.(?:update|setdefault|pop|clear)\b|\boverride\s*=\s*True|\bputenv\b")


def _module_paths(module: str) -> list[str]:
    path = module.replace(".", "/")
    return [f"{path}.py", f"{path}/__init__.py"]


class _Files:
    """The scripts and modules a conversation's cells run or import, as the
    checked cell writes them before it runs them, or as they are on disk, or,
    where the host finds none, as an earlier cell wrote them."""

    def __init__(self, reader: wc._Reader, values: _Values, *, project_root: Path | None) -> None:
        self.reader = reader
        self.values = values
        self.root = project_root
        self.folders = list(dict.fromkeys(
            [*([str(project_root)] if project_root is not None else []), ".", *self._added_folders()]
        ))
        self.large: set[str] = set()
        self._written_names: dict[int, frozenset[str]] = {}

    def _added_folders(self) -> Iterator[str]:
        for cell in self.reader.cells:
            for call in cell.calls:
                if self.reader.dotted(call.func) in ("sys.path.insert", "sys.path.append", "os.chdir") and call.args:
                    folder = self.values.text(call.args[-1])
                    if folder and HOLE not in folder:
                        yield folder

    def sends(self, path: str, text: str, run: ScriptRun | None, *, credential: bool = False) -> _FileSends:
        """What a file's text sends. A script that leads back to itself adds nothing the second time."""
        reading = _reading.get() or _Reading()
        seen, words = reading.seen, None if run is None else run.args
        folders = reading.folders
        if run is not None:
            # Python looks in the script's folder first, then in those the command names.
            named = [posixpath.normpath(posixpath.join(run.folder, f)) for f in _module_folders(run.env)]
            added = folders_added(tree, path) if path.endswith(".py") and "sys.path" in text and (tree := module(text)) is not None else ()
            own = run.folder if run.as_module else posixpath.dirname(path)
            folders = tuple(dict.fromkeys((own, *named, *added, *folders)))
        inside = replace(reading, paths=reading.paths | {(path, words)}, folders=folders, alone=False,
                         env=reading.env if run is None else run.env)
        key = (path, text, run is None, words, credential, folders, frozenset(inside.env.items()))
        if key in seen.files:
            return seen.files[key]
        if (path, words) in reading.paths or len(reading.paths) >= _FILE_DEPTH:
            seen.cuts += 1
            return _FileSends(path=path, text=text, at_top=run is not None and (path, words) not in reading.paths)
        cuts = seen.cuts
        token = _reading.set(inside)
        try:
            seen.files[key] = found = _read_script(path, text, run, files=self, credential=credential)
        finally:
            _reading.reset(token)
        if seen.cuts != cuts:
            seen.unsure.add(key)
        if not reading.paths:
            seen.settle()
        return found

    def reach(self) -> Reach:
        """A search of what running or importing the project's Python can reach."""
        seen = (_reading.get() or _Reading()).seen
        return Reach(find=self.imported_by, sends=functools.partial(_sending_lines, files=self), starts=self.starts,
                     until=seen.deadline())

    def call_sends(self, path: str, text: str, name: str, *, on_an_object: bool = False, to_read: bool = False) -> bool:
        """Whether calling something by its name in a module, or in one it imports,
        sends. `on_an_object` leaves only the methods of its classes."""
        seen = (_reading.get() or _Reading()).seen
        key = (path, text, name, on_an_object, to_read)
        if key not in seen.calls:
            seen.calls[key] = self._loaded_reach(path, text).calls(name, on_an_object=on_an_object, to_read=to_read)
        return seen.calls[key]

    def answer_sends(self, path: str, text: str, verb: str) -> bool:
        """Whether an app a module defines, or one it imports, sends as it answers a request made with `verb`."""
        return self._loaded_reach(path, text).answers(verb)

    def _loaded_reach(self, path: str, text: str) -> Reach:
        """The search through a module and what it imports, kept for the check, since loading them is the slow part."""
        seen = (_reading.get() or _Reading()).seen
        if (path, text) not in seen.reaches:
            seen.reaches[path, text] = self.reach()
            seen.reaches[path, text].imports([Loaded(path, text)])
        return seen.reaches[path, text]

    def read(self, path: str, run: ScriptRun | None = None, *, credential: bool = False) -> list[_FileSends]:
        """What `path` may hold when the checked cell imports it, or when
        `run` runs it; empty when no file is found."""
        return [self.sends(path, text, run, credential=credential) for text in self.texts(path)]

    def texts(self, path: str) -> list[str]:
        """What `path` may hold when the checked cell reaches it."""
        made = self._written_by(self.reader.checked, path)
        if made is not None:
            return made
        path = posixpath.expanduser(re.sub(r"^\$(HOME\b|\{HOME\})", "~", path))
        for folder in self.folders:
            found = posixpath.normpath(posixpath.join(folder, path))
            try:
                if os.path.isfile(found):
                    if os.path.getsize(found) < _FILE_LIMIT:
                        return [Path(found).read_text(encoding="utf-8-sig")]
                    self.large.add(path)
                    return []
            except (OSError, UnicodeDecodeError):
                continue
        return self._written_by(reversed(self.reader.cells), path) or []

    def _written_by(self, cells: Iterable[wc._Cell], path: str) -> list[str] | None:
        """The texts the first of `cells` that writes `path` may write into
        it, or None when none does."""
        name = posixpath.basename(path)
        for cell in cells:
            if name in self._names_written(cell):
                writers = [c for c in cell.calls if wc._last_name(c.func) in ("write_text", "write", "write_bytes")]
                return [text for w in writers for a in w.args[:1] if (text := self.values.text(a)) is not None]
        return None

    def matching(self, pattern: str) -> list[str]:
        """The project's files a pattern names, less installed packages'."""
        listed = (_reading.get() or _Reading()).seen.listed
        for folder in self.folders[:2]:
            if folder not in listed:
                listed[folder] = task_files.files_under(Path(folder))
        return sorted({p for folder in self.folders[:2] for p in task_files.files_matching(listed[folder], pattern)})

    def as_its_modules_leave(self, run: ScriptRun, tree: ast.Module, *, path: str) -> ScriptRun:
        """How a command starts a script, less the words and settings that a
        project module the script imports may change first."""
        if not run.args and not run.local and run.args is None:
            return run
        todo, read = [(path, tree)], {path}
        words, env = run.args, run.env
        for at, held in todo:
            if words is None and not env:
                break
            for node in ast.walk(held):
                for m in self.imported_by(node, at) if isinstance(node, (ast.Import, ast.ImportFrom)) else ():
                    if m.path in read:
                        continue
                    read.add(m.path)
                    if m.text is None or len(read) > _LOADED_FILES:
                        return ScriptRun()
                    words = None if _CHANGES_WORDS.search(m.text) else words
                    env = {} if _CHANGES_SETTINGS.search(m.text) else env
                    if (inner := module(m.text)) is not None:
                        todo.append((m.path, inner))
        return ScriptRun(words, env)

    def _names_written(self, cell: wc._Cell) -> frozenset[str]:
        """The names of the files a cell writes."""
        if self.reader.reads_one_call:
            return frozenset(posixpath.basename(p) for call in cell.calls for p in self._written_paths(call, cell))
        if id(cell) not in self._written_names:
            self._written_names[id(cell)] = frozenset(
                posixpath.basename(p) for call in cell.calls for p in self._written_paths(call, cell))
        return self._written_names[id(cell)]

    def _written_paths(self, call: ast.Call, cell: wc._Cell) -> list[str]:
        write = wc._file_write(call, self.reader)
        if write is None or write.target is None:
            return []
        paths = self.reader.paths(write.target, cell=cell)
        return [] if isinstance(paths, wc._Unknown) else paths

    def imported_by(self, node: ast.Import | ast.ImportFrom, path: str) -> list[Loaded]:
        """The project files an import in the file at `path` loads, a package's
        own first; none for an installed package's."""
        added = (_reading.get() or _Reading()).folders
        folders: Sequence[str] = [*added, *(f for f in ("", "src", *self.packages) if f not in added)]
        modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
        inner = [a.name for a in node.names if a.name != "*"] if isinstance(node, ast.ImportFrom) else []
        if isinstance(node, ast.ImportFrom) and node.level:
            folders = [posixpath.join(posixpath.dirname(path), *[".."] * (node.level - 1))]
        out: dict[str, Loaded] = {}
        for module in modules:
            parts = [p for p in module.split(".") if p]
            for folder in folders:
                base = posixpath.join(folder, *parts)
                found = [*self._module(base)] if parts else []
                found += [m for name in inner for m in self._module(posixpath.join(base, name))]
                if found:
                    above = [m for i in range(1, len(parts)) for m in self._module(posixpath.join(folder, *parts[:i]))]
                    out |= {m.path: m for m in (*above, *found)}
                    break
        return list(out.values())

    @functools.cached_property
    def prisma_here(self) -> bool:
        """Whether the database the project's Prisma schema names is a file of its own."""
        held = [t for p in self.matching("**/*.prisma") for t in self.texts(p)]
        named = [m for text in held for m in re.findall(r"^\s*datasource\s+\w+\s*\{[^}]*?\bprovider\s*=\s*\"(\w+)\"", text, re.M)]
        return set(named) == {"sqlite"}

    @functools.cached_property
    def packages(self) -> list[str]:
        """The folders of the other packages in a repository that has several, where Python finds each one's modules."""
        held = [posixpath.dirname(p) for p in self.matching("{*,*/*}/pyproject.toml")]
        return [f"{folder}{inside}" for folder in held for inside in ("/src", "")]

    def _module(self, base: str) -> list[Loaded]:
        """The file of a module, by its path without the end."""
        found = (_reading.get() or _Reading()).seen.modules
        if base not in found:
            found[base] = self._module_at(base)
        return found[base]

    def _module_at(self, base: str) -> list[Loaded]:
        for path in (f"{posixpath.normpath(base)}{end}" for end in (".py", "/__init__.py")):
            if texts := self.texts(path):
                return [Loaded(path, text) for text in texts]
            if path in self.large:
                return [Loaded(path, None)]
        return []

    def named_in(self, node: ast.AST) -> list[str]:
        """The script files a place in a cell names."""
        out: list[str] = []
        for inner in ast.walk(node):
            if isinstance(inner, (ast.Constant, ast.JoinedStr, ast.Name)):
                text = self.values.text(inner)
                if text is not None and len(text) < _PART_CHARS:
                    out += _SCRIPT_NAMES.findall(text)
        return list(dict.fromkeys(out))

    def starts(self, call: ast.Call, path: str) -> bool | list[Loaded]:
        """Whether a call in the file at `path` runs another of the project's
        files and that one sends, or the modules it loads by a name."""
        last = wc._last_name(call.func)
        if last in _LAUNCHES and call.args:
            return self._launches(call, path)
        if last in ("run_path", "spec_from_file_location", "SourceFileLoader") and call.args:
            named = self._scripts_named(call, path)
            return any(f.at_top for f in named) if named else last == "run_path"
        if last == "exec" and isinstance(call.func, ast.Name):
            return any(f.at_top for f in self._scripts_named(call, path))
        if last not in ("run_module", "import_module", "__import__") or not call.args:
            return False
        name = self.values.text(call.args[0]) if isinstance(call.args[0], ast.Constant) else None
        if name is not None:
            return self.imported_by(ast.Import([ast.alias(name)]), path)
        return self._modules_like(call.args[0]) or True

    def _launches(self, call: ast.Call, path: str) -> bool:
        """Whether a program a script starts, by words it makes as it runs, sends:
        `[sys.executable, str(HERE / "push.py")]`, or a script it can't name. One whose
        words are all written out in the call is read where the check reads commands."""
        given = call.args[0]
        whole = given.elts if isinstance(given, (ast.List, ast.Tuple)) else call.args
        tree = next((t for text in self.texts(path) if (t := module(text)) is not None), None)
        if tree is None:
            return False
        folder = next((f for k in call.keywords if k.arg == "cwd" and (f := written_path(k.value, path, tree)) is not None), ".")
        if folder == "." and all(isinstance(w, ast.Constant) for w in whole):
            return False
        shell = _Shell(self, folders=self.folders)
        text = written_path(given, path, tree)
        if text is not None and re.search(r"\s", text):
            return bool(shell.script(text, folder=folder))
        words = _words_of(given, tree) or list(whole)
        if not words:
            return False
        said = [written_path(w, path, tree) for w in words]
        runs_python = said[0] is not None and _PYTHON.match(posixpath.basename(said[0])) is not None
        unnamed = said.index(None) if runs_python and None in said else 0
        if unnamed and all(w is not None and w.startswith("-") for w in said[1:unnamed]):
            # `for name in ("a.py", "b.py"): run([sys.executable, name])`, or a name the check can't tell.
            named = self._scripts_named(ast.Call(func=call.func, args=[words[unnamed]], keywords=[]), path)
            held = [] if named else _held_by(words[unnamed], tree)
            if not named and (not held or None in held):
                return True
            named += [f for h in held if h is not None for f in self._scripts_named(ast.Call(func=call.func, args=[h], keywords=[]), path)]
            return any(f.at_top for f in named)
        if said[0] is None:
            return any(f.at_top for f in self._scripts_named(call, path))
        return bool(shell.words([w if w is not None else "$MADE_THERE" for w in said], folder=folder))

    def _scripts_named(self, call: ast.Call, path: str) -> list[_FileSends]:
        """What each script a call names sends when it runs with words the check
        doesn't have, found beside the file at `path` or from the project's root."""
        names = [n for a in (*call.args, *(k.value for k in call.keywords)) for c in ast.walk(a)
                 if isinstance(c, ast.Constant) and isinstance(c.value, str) and len(c.value) < _PART_CHARS
                 for n in re.findall(r"[^\s'\";|&]+", c.value) if _SCRIPT_FILE.search(n)]
        beside = posixpath.dirname(path)
        out = [f for n in names for f in self.read(posixpath.normpath(posixpath.join(beside, n)), ScriptRun())
               or self.read(posixpath.normpath(n), ScriptRun())]
        if any(isinstance(n, ast.Name) and n.id == "__file__" for a in call.args for n in _whole_parts(a)):
            out += self.read(path, ScriptRun())
        return out

    def _modules_like(self, name: ast.expr) -> list[Loaded]:
        """The project's modules a name made as the script runs may be, by the folder it starts with."""
        parts = name.values if isinstance(name, ast.JoinedStr) else [name.left] if isinstance(name, ast.BinOp) else []
        starts = parts[0].value if parts and isinstance(parts[0], ast.Constant) else ""
        folder = str(starts).rpartition(".")[0].replace(".", "/")
        found = {posixpath.join(folder, p.name) for root in self.folders if folder for p in Path(root, folder).glob("*.py")}
        return [Loaded(path, text) for path in sorted(found) for text in self.texts(path)]

    def credentials_in(self, file: _FileSends) -> set[str]:
        """The saved connections' variables a script names, with those the project modules it imports name."""
        names: set[str] = set()
        todo, read = [file], {file.path}
        for at in todo:
            names |= _credential_names(at.text) | at.credentials
            tree = _parsed(at.text) if at.path.endswith(".py") and len(todo) < _LOADED_FILES else None
            for node in ast.walk(tree) if tree is not None else ():
                for m in self.imported_by(node, at.path) if isinstance(node, (ast.Import, ast.ImportFrom)) else ():
                    if m.path not in read:
                        read.add(m.path)
                        todo.append(_FileSends(path=m.path, text=m.text or "", at_top=False))
        return names

    def loaded(self) -> Iterator[tuple[Loaded, bool]]:
        """Each project file the conversation loads itself, and whether it was
        loaded by path, so its functions go by no module's name."""
        if (_reading.get() or _Reading()).alone:
            return
        for cell in self.reader.cells:
            for node in cell.signs.imports:
                yield from ((m, False) for m in self.imported_by(node, ""))
            for call in cell.calls:
                if wc._last_name(call.func) in ("spec_from_file_location", "exec", "run_path", "SourceFileLoader"):
                    yield from ((Loaded(path, t), True) for path in self.named_in(call) for t in self.texts(path))


def _words_of(given: ast.expr, tree: ast.Module) -> list[ast.expr]:
    """The words of a command a script keeps in a name, `cmd = ["python", path]`, with those it adds
    later: `cmd.append(x)`, `cmd += [y]`. None of them when it's set in more than one way."""
    if isinstance(given, (ast.List, ast.Tuple)):
        return [e.value if isinstance(e, ast.Starred) else e for e in given.elts]
    if not isinstance(given, ast.Name):
        return []
    made = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == given.id for t in n.targets)]
    if len(made) != 1 or not isinstance(made[0], (ast.List, ast.Tuple)):
        return []
    out = _words_of(made[0], tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == given.id:
            out += _words_of(node.value, tree) if isinstance(node.value, ast.List) else [node.value]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and (
            node.func.value.id == given.id and node.func.attr in ("append", "extend")
        ):
            out += _words_of(node.args[0], tree) if isinstance(node.args[0], ast.List) else [node.args[0]]
    return out


#: What a path is made with, and holds no script's name of its own.
_MAKES_A_PATH = frozenset({"str", "Path", "os", "sys", "__file__", "join", "fspath", "resolve", "absolute"})


def _held_by(word: ast.expr, tree: ast.Module | None, *, depth: int = 0) -> list[ast.expr | None]:
    """The values written out in a file that a word made of its names may hold, a loop's
    `for name in ("a.py", "b.py")` among them, with None for one that isn't written out."""
    if tree is None or depth > 3:
        return [None]
    if any(isinstance(n, ast.Constant) for n in ast.walk(word)):
        whole = all(isinstance(n, (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.expr_context)) for n in ast.walk(word))
        return [word if whole else None]
    if any(isinstance(n, ast.Call) and wc._last_name(n.func) not in _MAKES_A_PATH for n in ast.walk(word)):
        return [None]
    out: list[ast.expr | None] = []
    for name in {n.id for n in _whole_parts(word) if isinstance(n, ast.Name)} - _MAKES_A_PATH:
        values: list[ast.expr | None] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                bound, value = [node.target], node.iter
            elif isinstance(node, ast.Assign):
                bound, value = node.targets, node.value
            else:
                bound, value = [node] if isinstance(node, ast.arg) and node.arg == name else [], None
            if any(isinstance(n, ast.arg) or isinstance(n, ast.Name) and n.id == name for b in bound for n in ast.walk(b)):
                values.append(value)
        stored = sum(isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) for n in ast.walk(tree))
        grows = any(isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.value, ast.Name) and n.value.id == name for n in ast.walk(tree))
        if not values or None in values or stored != len(values) or grows:
            return [None]
        for value in values:
            # A folder the scripts are in, `HERE = Path(__file__).parent`.
            if value is not None and not _is_its_own_folder(value):
                out += _held_by(value, tree, depth=depth + 1)
    return out


def _is_its_own_folder(value: ast.expr) -> bool:
    """Whether a value is only the folder of the file it's in, or one above it."""
    names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
    return "__file__" in names and names <= _MAKES_A_PATH and not any(isinstance(n, ast.Constant) for n in ast.walk(value))


def _whole_parts(node: ast.AST) -> Iterator[ast.AST]:
    """A value's parts, less what is only read for its folder: `__file__` isn't named in `Path(__file__).parent / "b.py"`."""
    if isinstance(node, ast.Attribute) and node.attr == "parent" or isinstance(node, ast.Call) and wc._last_name(node.func) == "dirname":
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _whole_parts(child)


# ── Programs ──────────────────────────────────────────────────────────────

_HERE_DOCUMENT = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n(.*?)\n\s*\2\s*(?:\n|$)", re.S)
#: The file a shell line writes: `cat > run.sh`, `tee run.sh`.
_WRITTEN_INTO = re.compile(r"(?:>|\btee\s)\s*['\"]?([^\s'\"|&;<>]+)")
#: What a shell fills in as it runs: `$NAME`, `${NAME}`, `$(command)` and backticks.
_FILLED_IN = re.compile(r"\$[\w{(]|`")
_VARIABLE = re.compile(r"\$(?:(\w+)|\{(\w+)(?::?-[^${}]*)?\})")
#: What stands in a script for a command substituted into another (`_set_apart`).
_SET_APART = re.compile(r"\$\{SUBSTITUTED_(\d+)\}")
_ASSIGNMENT = re.compile(r"([A-Za-z_]\w*)=(.*)", re.S)
#: A quoted stretch, kept as it is, or a line the shell goes on with in the next.
_CONTINUED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'|\\\r?\n", re.S)
_HERE_MARK = "\x03"
_PYTHON = re.compile(r"python[\d.]*$|py$|pypy[\d.]*$")
_OTHER_CODE_FLAGS: dict[str, tuple[str, ...]] = {
    "node": ("-e", "--eval", "-p", "--print", "-pe"), "deno": ("eval",), "bun": ("-e", "--eval"), "ruby": ("-e",), "perl": ("-e",),
    "php": ("-r",), "osascript": ("-e",), "tsx": ("-e", "--eval", "-p"), "ts-node": ("-e", "--eval", "-p", "-pe"),
}
#: Programs that run a script they are given in their own way: `coverage run x.py`, `papermill x.ipynb out.ipynb`.
_RUNS_FILES = frozenset({
    "coverage", "ipython", "ipython3", "cProfile", "profile", "trace", "pdb", "ipdb", "IPython", "kernprof", "pyinstrument",
    "scalene", "viztracer", "memray", "papermill", "jupyter", "nodemon", "vite-node", "zx", "ts-node-esm", "ts-node-dev", "tsnd",
    "esno", "jiti", "babel-node",
})
#: Programs that run each command they are given as one word: `concurrently "node a.mjs" "npm:b"`.
_RUNS_COMMANDS = frozenset({"concurrently", "watchexec", "hyperfine", "start-server-and-test"})
#: Programs that take another's name as a text to look for or a thing to install.
_LOOKS_THROUGH_TEXT = frozenset({
    "rg", "ag", "ack", "sed", "awk", "fd", "which", "type", "man", "brew", "apt", "apt-get", "apk", "pip", "pip3", "ls", "diff", "code",
    "vim", "open", "chmod", "cp", "mv", "rm", "touch", "mkdir", "ruff", "black", "mypy", "pyright", "pylint", "flake8", "eslint",
    "prettier", "tsc", "pkill", "pgrep", "ps", "asdf", "pyenv", "nvm", "volta",
})
_SCRIPT_PROGRAMS = frozenset({*_OTHER_CODE_FLAGS, "source", "."})
#: Programs that run another: `npx wrangler deploy` is `wrangler deploy`.
_RUNNERS = frozenset({"npx", "bunx", "uvx", "pnpx"})
_RUNNER_PAIRS = frozenset({
    ("pnpm", "dlx"), ("pnpm", "exec"), ("yarn", "dlx"), ("npm", "exec"), ("uv", "run"), ("poetry", "run"),
    ("pipx", "run"), ("hatch", "run"), ("pdm", "run"), ("bun", "x"), ("uv", "tool"),
})
_RUNNER_VALUE_FLAGS = frozenset({
    "--with", "--from", "-p", "--package", "--group", "--extra", "--python", "--env-file", "--project", "--directory",
    "--with-requirements", "--with-editable", "--index-url", "--default-index", "--extra-index-url", "--index", "--only-group",
    "--no-group", "--env", "--env-name", "-e", "--color", "--cache-dir", "--config-file", "-C",
})
_TASK_PROGRAMS = frozenset({*task_files.MAKE_PROGRAMS, "just"})
#: The scripts that fetch and start a project's own build tool, and the folders installed programs are in.
_BUILD_WRAPPERS = frozenset({"gradlew", "mvnw"})
_INSTALLED = re.compile(
    r"(^|/)(node_modules|\.?venv|site-packages)/|^/(usr/(local/)?|nix/.*/|opt/homebrew/|opt/local/|home/linuxbrew/.*/)?s?bin/"
    r"|^(~|\$\{?HOME\}?|/Users/[^/]+|/home/[^/]+|/root)/\.[\w.-]+/(.*/)?(bin|shims)/")
#: Programs whose databases are files here, or in a container on this computer.
_RUNS_SQL_HERE = frozenset({"docker", "docker-compose", "podman", "sqlite3", "duckdb"})
#: Where a project's build puts the programs it makes.
_BUILT_FOLDERS = frozenset({"dist", "build", "out", "target", ".next", ".output"})
_STARTS_CODE = frozenset({
    *wc._SHELLS, *_OTHER_CODE_FLAGS, *_RUNNERS, *_TASK_PROGRAMS, *task_files.PACKAGE_PROGRAMS, *task_files.TASK_RUNNERS, "uv", "poetry",
}) - {"task"}
#: Programs that run several of a package's scripts: `run-s build push:*`.
_PACKAGE_SETS = frozenset({"run-s", "run-p", "npm-run-all", "npm-run-all2"})
_QUIET_PROGRAMS = frozenset({
    "env", "printenv", "echo", "printf", "export", "set", "test", "[", "cat", "grep", "true", "git", "head", "tail",
    "sort", "wc", "jq", "read",
})
#: A file a shell script reads into itself.
_SOURCED = re.compile(
    r"(^|[;&|\n][ \t]*)(?:source|\.)[ \t]+['\"]?([\w./~$-]+\.(?:sh|bash))['\"]?(?=[ \t]*(?:$|[;&|\n]))", re.M)
#: Programs that read their code, or their SQL, from their input.
_READS_CODE = frozenset({*wc._SCRIPT_RUNNERS, *SQL_PROGRAMS, *_OTHER_CODE_FLAGS})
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
    a script it runs isn't followed. Without `whole`, some words of its
    commands may be missing, as they are where another program makes them."""

    def __init__(self, files: _Files | None, *, folders: Sequence[str], whole: bool = True) -> None:
        self.files = files
        self.whole = whole
        self.folders = folders or (".",)
        # The scripts a here-document of the script being read writes, by file name.
        self.written: dict[str, str] = {}
        # Those it writes once and otherwise only hands to a request, `curl -d @body.json`.
        self.handed_over: dict[str, str] = {}
        # The saved connections' variables that programs known to only read name.
        self.credentials: set[str] = set()
        # Whether a command made a Kubernetes cluster on this computer, which later ones then act on.
        self.cluster_here = False

    def script(
        self, text: str, *, depth: int = 0, folder: str = ".", env: Mapping[str, str] = MappingProxyType({}),
    ) -> list[_ProgramSend]:
        """What a script sends, with the settings its shell is handed (`env`)."""
        text = _READS_INPUT.sub("python ", self.with_sourced(text, folder=folder))
        text = _ECHOED_INTO.sub(_fed_what_it_echoes, _RUNS_A_FILE.sub(_runs_file, text))
        text = _CONTINUED.sub(lambda m: m.group() if m.group()[0] in "\"'" else " ", text)
        out: list[_ProgramSend] = []
        made: dict[str, str] = {}
        for found in _HERE_DOCUMENT.finditer(text):
            out += self._here_document(text, found, depth=depth, folder=folder, env=env)
            into = _WRITTEN_INTO.search(self._line_of(text, found))
            if into is not None:
                name = posixpath.basename(into.group(1))
                filled = name.endswith(".py") and not found.group(1)
                self.written[name] = _as_python(found.group(4), env) if filled else found.group(4)
                made[into.group(1)] = self.written[name]
        bare = _HERE_DOCUMENT.sub(lambda m: f"{_HERE_MARK}{m.group(3)}\n" if self._reads_input(text, m)
                                  else f"{m.group(3)}\n", text)
        bare, inner = _set_apart(without_comments(bare))
        bare = _SHELL_TEST.sub(r"\1true", bare)
        for path, held in made.items():
            named = re.findall(rf"(@?)(?:[^\s'\"@=]*/)?(?<![\w.-]){re.escape(posixpath.basename(path))}(?![\w-])", bare)
            if named.count("") == 1:
                self.handed_over[path] = held
        functions = _shell_functions(bare)
        # A file it sources that isn't here may set any of them.
        kept = {} if _SOURCES_UNSEEN.search(bare) else dict(env)
        exported = set(kept)
        changes = _changing_names(bare, env) | _set_in_a_branch(bare)
        kept = {name: value for name, value in kept.items() if name not in changes}
        ready: set[str] = set()
        for command in wc._script_walk(bare):
            if command.cd is not None:
                folder = posixpath.join(folder, _with_values(command.cd, kept))
            elif (made_ready := _sets_up_a_shell(command.words, inner)) is not None:
                ready.add(made_ready)
                if _SETS_VARIABLES.search(made_ready):
                    kept, exported = {}, set()
            elif not any(_HERE_MARK in word for word in command.words):
                given, stays = _settings(command.words, kept)
                if stays:
                    # One set before a single command holds for that command, wherever else it changes.
                    given = {name: value for name, value in given.items() if name not in changes}
                    kept |= given
                    exported |= _exported(command.words)
                    continue
                handed = {name: value for name, value in kept.items() if name in exported} | given
                for words in _through_functions(command.words, functions):
                    out += self.words(_named_program(words, bare), folder=folder, depth=depth, env=kept | given, handed=handed)
                if _reads_settings(command.words):
                    kept, exported = {}, set()
        if depth < _SHELL_DEPTH:
            for command in inner:
                if command.strip() not in ready:
                    out += self.script(command, depth=depth + 1, folder=folder, env=kept)

        def whole(shown: str) -> str:
            return _SET_APART.sub(lambda m: f"$({_shown(inner[int(m.group(1))])})", shown)

        return list(dict.fromkeys(_ProgramSend(
            line=whole(s.line), parts=tuple(CommandPart(p.name, whole(p.text), p.shown) for p in s.parts), note=s.note,
        ) for s in out))

    def with_sourced(self, text: str, *, folder: str = ".") -> str:
        """A script with each project file it sources in its place."""
        if self.files is None:
            return text
        files = self.files

        def inline(found: re.Match[str]) -> str:
            if _SHELL_SET_UP_FILES.search(found.group(2)):
                return found.group()
            held = files.texts(posixpath.normpath(posixpath.join(folder, found.group(2))))
            return f"{found.group(1)}\n{held[0]}\n" if held else found.group()

        return _SOURCED.sub(inline, text)

    @staticmethod
    def _line_of(text: str, found: re.Match[str]) -> str:
        return f"{text[text.rfind(chr(10), 0, found.start()) + 1:found.start()]} {found.group(3)}"

    def _fed_command(self, text: str, found: re.Match[str]) -> list[list[str]]:
        """The commands on a here-document's line, any of which may read it, with the settings before each."""
        return [list(c.words) for c in wc._script_walk(self._line_of(text, found))]

    def _reads_input(self, text: str, found: re.Match[str]) -> bool:
        verbs = [wc._program_name(words[0]) for given in self._fed_command(text, found)
                 if (words := _through_runners(wc._command_words(given)[0]))]
        return any(verb in _READS_CODE or _PYTHON.match(verb) for verb in verbs)

    def _here_document(
        self, text: str, found: re.Match[str], *, depth: int, folder: str, env: Mapping[str, str],
    ) -> list[_ProgramSend]:
        out: list[_ProgramSend] = []
        for given in self._fed_command(text, found):
            words = _through_runners(wc._command_words(list(given))[0])
            verb = wc._program_name(words[0]) if words else ""
            handed = {**env, **_settings(given, env)[0]}
            if _PYTHON.match(verb):
                run = ScriptRun(tuple(a for a in words[1:] if a != "-") if self.whole else None, handed)
                if _read_script("its input.py", _as_python(found.group(4), handed), run, files=self.files).at_top:
                    code = CommandPart("its code", _shown(found.group(4))[:_PART_CHARS])
                    out.append(_ProgramSend(line=_command_line(words), parts=(code,), note=_RUNS_SENDING_CODE))
            elif verb in _READS_CODE:
                out += self.words(given, stdin=found.group(4), folder=folder, depth=depth + 1, env=handed)
        return out

    def words(
        self, given: Sequence[str], *, stdin: str | None = None, folder: str = ".", depth: int = 0,
        env: Mapping[str, str] = MappingProxyType({}), handed: Mapping[str, str] | None = None,
    ) -> list[_ProgramSend]:
        """What one command sends, given its words, the folder it runs in,
        what its shell sets (`env`) and which of that the command itself is
        handed: all of it, unless `handed` says."""
        handed = env if handed is None else handed
        words = _through_runners(wc._command_words(list(given))[0])
        if not words or depth > _SHELL_DEPTH:
            return []
        if ":::" in words[1:]:  # `parallel python ::: a.py b.py` runs the command once for each.
            made, given_each = " ".join(words[:words.index(":::")]), words[words.index(":::") + 1:]
            return [s for one in given_each for s in self.script(
                made.replace("{}", one) if "{}" in made else f"{made} {one}", depth=depth + 1, folder=folder, env=handed)]
        verb, args = wc._program_name(words[0]), words[1:]
        line = _command_line(words)
        first_flags = list(itertools.takewhile(lambda a: a.startswith("-"), args))
        if verb in _QUIET_PROGRAMS or verb in ("node", "tsx") and "--test" in first_flags:
            return []
        if verb in wc._SHELLS and any(re.fullmatch(r"-[a-z]*n[a-z]*", a) for a in first_flags):
            return []  # `bash -n` reads a script and runs none of it.
        raw = words
        words = [words[0], *(_with_values(w, env) for w in words[1:])] if verb not in SQL_PROGRAMS else words
        args = words[1:]
        if _picks_its_script(verb, words, given):
            return [_ProgramSend(line=line, note="The check can't tell which script it runs.")]
        at = args.index("-c") + 1 if _PYTHON.match(verb) and "-c" in args[:-1] else 0
        # Code with nothing to fill in is read with the cell's own, unless it runs in another folder.
        if at and (_FILLED_IN.search(raw[at + 1]) or folder not in ("", ".") and self.files is not None):
            run = ScriptRun(None if not self.whole else tuple(args[at + 1:]), handed, folder)
            code, place = _as_python(raw[at + 1], env), posixpath.join(folder, "its code.py")
            if (_read_script(place, code, run) if self.files is None else self.files.sends(place, code, run)).at_top:
                return [_ProgramSend(line=line, note=_RUNS_SENDING_CODE)]
        script, after = self._script_run(verb, words, folder=folder, env=handed)
        if script is not None:
            # A variable with several words in it may be any of them, quoted or not.
            split = any("$" in was and re.search(r"\s", now) for was, now in zip(raw, words, strict=True))
            fed = split or not self.whole or any(wc._program_name(w) in ("xargs", "parallel") for w in given[:-1])
            as_module = any(w.startswith("-m") for w in words[1:after]) and _PYTHON.match(verb) is not None
            run = ScriptRun(None if fed else tuple(words[after:]), handed, folder, as_module)
            return self._script_file(script, folder=folder, line=line, run=run, credential=bool(self._set_for(given)))
        if verb == "flask" and self.files is not None and any(self.files.call_sends(*c) for c in self._flask_commands(args)):
            return [_ProgramSend(line=line, note="It runs a script that sends something outside this computer.")]
        if (handed_on := _handed_on(verb, args)) is not None:
            return [s for command in handed_on for s in self.script(command, depth=depth + 1, folder=folder, env=handed)]
        self.cluster_here = self.cluster_here or starts_local_cluster(verb, args)
        if self.cluster_here and verb in ("kubectl", "helm") and "KUBECONFIG" not in env and not any(
            re.match(r"--(kube-?)?(context|config)\b", a) for a in args
        ):
            return []
        named_as_it_runs = _VARIABLE.fullmatch(words[0]) and not _SET_APART.fullmatch(words[0])
        if named_as_it_runs or verb == "eval" and args[:1] and args[0].startswith("$"):
            return [_ProgramSend(line=line, note="It makes the command it runs as it runs.")]
        if verb in wc._SCRIPT_RUNNERS:
            inner = wc._inner_script(verb, args, stdin)
            return self.script(inner, depth=depth + 1, folder=folder, env=handed) if isinstance(inner, str) else []
        if verb == "trap":
            return self.script(args[0], depth=depth + 1, folder=folder, env=env) if args else []
        if verb == "find":
            return [s for command in wc._find_exec_commands(args)
                    for s in self.words(command.words, folder=folder, depth=depth + 1, env=env, handed=handed)]
        sent = command_sends(verb, [_with_values(a, env) for a in args], stdin=stdin, sql_reads=_sql_reads, env=env,
                             read_file=functools.partial(self._text_of, folder=folder), written=self.handed_over)
        if sent is not None and verb == "dbt" and self._local_dbt_target(args, folder=folder):
            sent = None
        if sent is not None and verb == "prisma" and self.files is not None and self.files.prisma_here:
            return [s for command in self._prisma_seeds(folder) for s in self.script(command, depth=depth + 1, folder=folder, env=handed)]
        if sent is not None:
            parts = tuple(CommandPart(p.name, _shown(p.text), p.shown and not _FILLED_IN.search(p.text))
                          for p in sent.parts)
            return [_ProgramSend(line=line, parts=parts)]
        if verb in _TASK_PROGRAMS and any(a in ("-n", "--dry-run", "--just-print", "--recon") for a in args):
            return []
        again = functools.partial(self.words, folder=folder, depth=depth + 1, env=env, handed=handed)
        if verb in _PACKAGE_SETS:
            return [s for name in args if not name.startswith("-") for s in again(["npm", "run", name.removeprefix("npm:")])]
        if verb in _RUNS_COMMANDS:
            return [s for arg in args for s in (
                again(["npm", "run", arg.removeprefix("npm:")]) if re.fullmatch(r"(?:npm:)?[\w:*-]+", arg)
                else self.script(arg, depth=depth + 1, folder=folder, env=handed) if " " in arg else [])]
        code_flags = _OTHER_CODE_FLAGS.get(verb, ())
        if verb in task_files.PACKAGE_PROGRAMS | task_files.WORKSPACE_PROGRAMS | _TASK_PROGRAMS and not set(args) & set(code_flags):
            at = next((i for i, a in enumerate(args[:-1]) if a in task_files.FOLDER_FLAGS), None)
            if at is not None:
                folder, args = posixpath.join(folder, args[at + 1]), [*args[:at], *args[at + 2:]]
            sent_by = self._task_sends(verb, args, line=line, folder=folder, depth=depth, env=handed)
            if sent_by or verb not in task_files.PACKAGE_PROGRAMS or self._tasks(verb, args, folder=folder, env=handed):
                return sent_by
            # `pnpm tsx x.ts` runs an installed program where no script has the name.
            return again(list(itertools.dropwhile(lambda a: a.startswith("-") or a == "run", args)))
        if code_flags:
            code = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in code_flags), stdin or "")
            saved = self._set_for(given)
            if _other_code_sends(js_as_run(code, ScriptRun(env=handed)), files=self.files, credential=bool(saved)):
                return [_ProgramSend(line=line, note=_RUNS_SENDING_CODE)]
            if code and verb == "node":
                self.credentials |= saved | _credential_names(code)
                return []
        if verb in _RUNS_SQL_HERE or verb not in KNOWN_PROGRAMS and verb not in _LOOKS_THROUGH_TEXT:
            sent_by = self._task_sends(verb, args, line=line, folder=folder, depth=depth, env=handed)
            # `doppler run -- python x.py`: a program the check doesn't know starts one it does.
            at = next((i for i, a in enumerate(args[:-1]) if _starts_code(wc._program_name(a))), None)
            sent_by = sent_by or ([] if at is None else [
                replace(s, line=line) if s.line == _command_line(args[at:]) else s for s in again(args[at:])])
            if sent_by:
                return sent_by
        # A command substituted into this one is read on its own, with its own credentials.
        named = _credential_names(" ".join(words)) | self._set_for(given)
        reads = verb in KNOWN_PROGRAMS or says_it_reads(args)
        if named and not reads and not _PYTHON.match(verb):
            return [_ProgramSend(line=line, note=_GETS_CREDENTIAL)]
        if reads:
            named |= {n for value in env.values() for n in _credential_names(value)}
        self.credentials |= named
        return []

    def _script_run(
        self, verb: str, words: Sequence[str], *, folder: str, env: Mapping[str, str],
    ) -> tuple[str | None, int]:
        """The script file a command runs, and where its own words start: `python x.py`,
        `python -m pkg.tool`, `sh x.sh`, `./x.sh`, `./x` or `node x.js`."""
        if "/" in words[0] and (_SCRIPT_FILE.search(words[0]) or self._is_a_script(words[0], folder=folder)):
            return words[0], 1
        if verb in _RUNS_FILES:
            if verb == "jupyter" and "--execute" not in words:
                return None, 0
            module = words.index("-m") if "-m" in words[:-1] else 0
            at = module + 1 if module else next((i for i, w in enumerate(words) if i and _SCRIPT_FILE.search(w)), 0)
            return (self._module_file(words[at], folder=folder, env=env) if module else words[at] if at else None), at + 1
        python, shell = _PYTHON.match(verb) is not None, verb in wc._SHELLS
        if not python and not shell and verb not in _SCRIPT_PROGRAMS:
            return None, 0
        code = ("-c",) if python else _OTHER_CODE_FLAGS.get(verb, ())
        takes = _INTERPRETER_VALUES.get("python" if python else "sh" if shell else verb, _NODE_VALUES)
        at = 1
        while at < len(words):
            word = words[at]
            if python and word.startswith("-m"):
                # A module of the project's own; an installed one has no file here, and is run without credentials.
                name = word[2:] or "".join(words[at + 1:at + 2])
                return self._module_file(name, folder=folder, env=env), at + (1 if word[2:] else 2)
            if word in code or shell and re.fullmatch(r"-[a-zA-Z]*c", word) or word in _ONLY_CHECKS.get(verb, ()):
                return None, 0
            if word.startswith("-"):
                at += 2 if word in takes else 1
            elif verb in ("deno", "bun", "tsx") and word in ("run", "watch"):
                at += 1
            else:
                if python and self._text_of(posixpath.join(word, "__main__.py"), folder=folder) is not None:
                    return posixpath.join(word, "__main__.py"), at + 1
                is_file = _SCRIPT_FILE.search(word) or shell or self._text_of(word, folder=folder) is not None
                return word if is_file and "\n" not in word else None, at + 1
        return None, 0

    def _module_file(self, module: str, *, folder: str, env: Mapping[str, str]) -> str | None:
        """The project file `python -m` runs, from the folder it runs in or one its settings name."""
        path = module.replace(".", "/")
        folders = ["", *_module_folders(env), "src"]
        places = [posixpath.normpath(posixpath.join(base, f"{path}{end}")) for base in folders for end in (".py", "/__main__.py")]
        return next((p for p in places if path and self.files is not None
                     and self.files.texts(posixpath.normpath(posixpath.join(folder, p)))), None)

    def _prisma_seeds(self, folder: str) -> list[str]:
        """The command that fills the project's Prisma database, as its settings name it."""
        package = self._text_of("package.json", folder=folder) or ""
        held = [*re.findall(r"\"prisma\"\s*:\s*\{[^{}]*\}", package), self._text_of("prisma.config.ts", folder=folder) or ""]
        return [m for text in held for m in re.findall(r"\bseed['\"]?\s*:\s*['\"]([^'\"\n]+)", text)]

    def _flask_commands(self, args: Sequence[str]) -> Iterator[tuple[str, str, str]]:
        """The functions behind the project's own flask commands, `@app.cli.command("sync")`, each with its file and text."""
        names = {a.replace("-", "_") for a in args}
        for path in self.files.matching("**/*.py") if self.files is not None else ():
            for text in self.files.texts(path):
                tree = module(text) if re.search(r"\bcli\.command\(|\bAppGroup\(", text) else None
                for node in ast.walk(tree) if tree is not None else ():
                    for by in node.decorator_list if isinstance(node, ast.FunctionDef) else ():
                        if isinstance(by, ast.Call) and wc._last_name(by.func) == "command":
                            called = next((a.value for a in by.args if isinstance(a, ast.Constant)), node.name)  # type: ignore[union-attr]
                            if str(called).replace("-", "_") in names:
                                yield path, text, node.name  # type: ignore[union-attr]

    def _is_a_script(self, name: str, *, folder: str) -> bool:
        """Whether a program is a script of the project's own, by its first line."""
        if posixpath.basename(name) in _BUILD_WRAPPERS or _INSTALLED.search(name) or self.files is None:
            return False
        return (self._text_of(name, folder=folder) or "").startswith("#!")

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

    def _script_file(
        self, script: str, *, folder: str, line: str, run: ScriptRun, credential: bool = False,
    ) -> list[_ProgramSend]:
        """What a script a command runs sends, found from the folder the command runs in or from the project's own."""
        if self.files is None:
            return []
        path = posixpath.normpath(posixpath.join(folder, script))
        if posixpath.basename(path) == "manage.py" and run.args and run.args[0] == "shell":
            code = next((b for a, b in itertools.pairwise(run.args) if a in ("-c", "--command")), "")
            sends = self.files.sends(posixpath.join(folder, "its code.py"), code, replace(run, args=None)).at_top
            return [_ProgramSend(line=line, note=_RUNS_SENDING_CODE)] if sends else []
        if posixpath.basename(path) == "manage.py" and run.args:
            for end in (f"{'*/' * deep}management/commands/{run.args[0]}.py" for deep in range(1, 4)):
                for command in self.files.matching(end) if re.fullmatch(r"\w+", run.args[0]) else ():
                    if any(self.files.call_sends(command, text, "handle") for text in self.files.texts(command)):
                        return [_ProgramSend(line=line, note="It runs a script that sends something outside this computer.")]
        made = self.written.get(posixpath.basename(path))
        found = [self.files.sends(path, made, run, credential=credential)] if made is not None else (
            self.files.read(path, run, credential=credential)
            or self.files.read(posixpath.normpath(script), run, credential=credential))
        for file in found:
            if not file.at_top:
                self.credentials |= self.files.credentials_in(file)
        if not found:
            # What a build made is the project's own program, as `go run .` is.
            built = path.partition("/")[0] in _BUILT_FOLDERS and not _credential_names(line)
            return [] if built else [_ProgramSend(line=line, note="The check can't find the script it runs.")]
        return [
            _ProgramSend(line=line, note="It runs a script that sends something outside this computer.",
                         parts=(CommandPart(path, _shown(f.text)[:_PART_CHARS], shown=len(f.text) <= _PART_CHARS),))
            for f in found if f.at_top
        ]

    def _tasks(self, verb: str, args: Sequence[str], *, folder: str, env: Mapping[str, str]) -> list[task_files.Task]:
        """What a command that runs a task by its name runs, from the files in the folder it runs in."""
        for root in self.folders:
            if found := [t for t in task_files.tasks(verb, args, place=Path(root, folder), env=env) if t]:
                return found
        return []

    def _task_sends(
        self, verb: str, args: Sequence[str], *, line: str, folder: str, depth: int, env: Mapping[str, str],
    ) -> list[_ProgramSend]:
        """What a make target, a package script or another task sends."""
        out: list[_ProgramSend] = []
        for task in self._tasks(verb, args, folder=folder, env=env):
            out += self.script(task.commands, depth=depth + 1, folder=posixpath.join(folder, task.folder), env=env)
            for module, name in task.functions if self.files is not None else ():
                places = [posixpath.normpath(posixpath.join(folder, base, f"{module}{end}"))
                          for base in ("", "src") for end in (".py", "/__init__.py")]
                held = next(((p, t) for p in places for t in self.files.texts(p)), None)  # type: ignore[union-attr]
                if held is not None and self.files.call_sends(*held, name):  # type: ignore[union-attr]
                    out.append(_ProgramSend(line=f"{module}.{name}()", note=_RUNS_SENDING_CODE))
        return [_ProgramSend(line=f"{line}\n{s.line}", parts=s.parts, note=s.note or "The first line runs the second.")
                for s in out]


def _set_apart(text: str, *, quotes: bool = True) -> tuple[str, list[str]]:
    """A script with each command substituted into another taken out, as
    `$(...)` and backticks write them, and those commands. What a double
    quote holds then reads as one word, whatever quotes the command has.
    Without `quotes`, a single quote is a character like any other, as it is
    in a here-document."""
    out: list[str] = []
    inner: list[str] = []
    at, quoted = 0, False
    while at < len(text):
        char = text[at]
        if char == "\\":
            out.append(text[at:at + 2])
            at += 2
            continue
        if char == "'" and not quoted and quotes:
            end = text.find("'", at + 1)
            end = len(text) if end < 0 else end + 1
            out.append(text[at:end])
            at = end
            continue
        if char == '"':
            quoted = not quoted
        opens = text.startswith("$(", at) and not text.startswith("$((", at)
        if opens or char == "`":
            end = _closing_paren(text, at + 2) if opens else text.find("`", at + 1)
            if end > 0:
                out.append(f"${{SUBSTITUTED_{len(inner)}}}")
                inner.append(text[at + (2 if opens else 1):end])
                at = end + 1
                continue
        out.append(char)
        at += 1
    return "".join(out), inner


def _closing_paren(text: str, at: int) -> int:
    """Where the parenthesis opened before `at` closes, past the quotes and parentheses between; -1 when it doesn't."""
    depth, quote = 1, ""
    while at < len(text):
        char = text[at]
        if char == "\\" and quote != "'":
            at += 1
        elif quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in "()":
            depth += 1 if char == "(" else -1
            if depth == 0:
                return at
        at += 1
    return -1


def _command_line(words: Sequence[str]) -> str:
    """A command as the card writes it: a word the shell fills in goes in the quotes that let it."""
    quoted = ('"' + re.sub(r'(["\\])', r"\\\1", word) + '"' if _FILLED_IN.search(word) and (re.search(r"[\s\"']", word) or _SET_APART.search(word))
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


def _exported(words: Sequence[str]) -> set[str]:
    """The variables a line hands to the programs its script starts after it: `export NAME=value`, `export NAME`."""
    return {word.partition("=")[0] for word in words[1:]} if words[:1] == ["export"] else set()


#: A file a script reads its settings from that the check doesn't have, or a line it makes as it runs.
_SOURCES_UNSEEN = re.compile(r"(?:^|[;&|\n(]|\bthen\b|\bdo\b)[ \t]*(?:(?:source|\.)[ \t]+(?![^\s;&|]*/activate\b)|eval\b)", re.M)


def _changing_names(text: str, env: Mapping[str, str]) -> set[str]:
    """The variables a script gives more than one value, or one it reads, whose
    value at any one command the check can't tell. What the script is handed (`env`) is one."""
    # `X="${X:-...}"` and `${X:=...}` change nothing the script was handed.
    text = re.sub(r"(?<![\w$?&./-])([A-Za-z_]\w*)=\"?\$\{\1:?[-=][^${}]*\}\"?", lambda m: "" if env.get(m.group(1)) else m.group(), text)
    set_once = collections.Counter(m.group(1) for m in re.finditer(r"(?<![\w$?&./-])([A-Za-z_]\w*)\+?=", text))
    set_once.update(name for name in re.findall(r"\$\{(\w+):?=", text) if not env.get(name))
    taken = {name for m in re.finditer(r"\b(?:for|select|read|unset|mapfile|readarray|getopts|printf\s+-v|let)\b([^;&|\n<]*)", text)
             for name in re.findall(r"[A-Za-z_]\w*", m.group(1))}
    taken |= {name for m in re.finditer(r"\(\(([^()]*)\)\)", text) for name in re.findall(r"[A-Za-z_]\w*", m.group(1))}
    return taken | {name for name, times in set_once.items() if times > 1 or name in env}


def _with_values(word: str, env: Mapping[str, str]) -> str:
    """A shell word with each variable the script itself set filled in."""
    return _VARIABLE.sub(lambda m: env.get(m.group(1) or m.group(2)) or m.group(), word) if env else word


def _as_python(code: str, env: Mapping[str, str]) -> str:
    """Python code a shell fills in, with a name in place of each part the check can't tell."""
    code, _ = _set_apart(_with_values(code, env), quotes=False)
    code = _VARIABLE.sub(lambda m: f"SHELL_{m.group(1) or m.group(2)}", code)
    return re.sub(r"\$\(\([^()]*(?:\([^()]*\)[^()]*)*\)\)|\$\{[^{}]*\}", "SHELL_PART", code)


def _starts_code(name: str) -> bool:
    """Whether a program is one that runs code, a script or a task the check can read."""
    return _PYTHON.match(name) is not None or name in _STARTS_CODE


#: What makes a shell ready to use a tool: `eval "$(pyenv init -)"`, `. ~/.nvm/nvm.sh`.
_SHELL_SET_UP = re.compile(
    r"(?:[\w./~-]*/)?(?:pyenv|rbenv|nodenv|goenv|jenv|fnm|mise|asdf|direnv|brew|conda|mamba|micromamba|ssh-agent|starship|zoxide|opam|dircolors"
    r"|register-python-argcomplete|rustup|thefuck|atuin)\b[^;&|\n]*")
_SHELL_SET_UP_FILES = re.compile(
    r"(?:^|/)(?:activate|nvm\.sh|conda\.sh|mamba\.sh|asdf\.sh|sdkman-init\.sh|\.cargo/env|\.(?:bash|zsh)rc|\.(?:bash_)?profile|bash_completion)$")

#: Those of them that set a project's or a person's own variables too.
_SETS_VARIABLES = re.compile(r"\b(?:direnv|mise)\b|(?:rc|profile)$")


def _sets_up_a_shell(words: Sequence[str], inner: Sequence[str]) -> str | None:
    """The file or command that makes the shell ready for a tool, when that's all this command
    does, or None. `inner` holds the commands substituted into the script's."""
    if words[:1] in (["source"], ["."]):
        file = "".join(words[1:2])
        return file if _SHELL_SET_UP_FILES.search(file) else None
    made = _SET_APART.fullmatch("".join(words[1:])) if words[:1] == ["eval"] else None
    command = inner[int(made.group(1))].strip() if made is not None else ""
    return command if _SHELL_SET_UP.fullmatch(command) else None


def _reads_settings(words: Sequence[str]) -> bool:
    """Whether a command sets variables the check can't see: a file it sources, or a line it makes as it runs."""
    return words[:1] in (["source"], ["."], ["eval"])


#: Where a shell script's branches, loops and functions start and end, and the variables it sets.
_BRANCHES = re.compile(
    r"(?P<open>(?<![\w$.\-/])(?:if|while|until|for|case|select)(?=\s)|\)\s*\{(?=\s)|\bfunction\s+[\w-]+\s*\{)"
    r"|(?P<close>(?:^|[;\n&])[ \t]*(?:fi|done|esac|\})(?=[\s;&|)<>]|$))"
    r"|(?P<after>&&|\|\|)\s*(?:export\s+)?(?P<then>[A-Za-z_]\w*)\+?="
    r"|(?<![\w$?&./={-])(?P<name>[A-Za-z_]\w*)\+?=")


def _set_in_a_branch(text: str) -> set[str]:
    """The variables a shell script sets only sometimes: in an `if`, a loop, a function, or after `&&`."""
    out: set[str] = set()
    depth = 0
    for found in _BRANCHES.finditer(re.sub(r"'[^']*'", "''", text)):
        depth = max(0, depth + bool(found["open"]) - bool(found["close"]))
        if found["then"] or found["name"] and depth:
            out.add(found["then"] or found["name"])
    return out


#: `[[ -f x && $a != b ]]`, which only looks, and whose `&&` starts no command.
_SHELL_TEST = re.compile(
    r"((?:^|[;&|\n({]|\b(?:if|elif|while|until|then|do|else)\b|!)[ \t]*)\[\[\s(?:\"[^\"]*\"|'[^']*'|[^;\"'\n])*?\s\]\](?=[\s;&|)]|$)")
_FUNCTION_STARTS = re.compile(r"(?:^|(?<=[;&|\n{}]))[ \t]*(?:function[ \t]+([\w:.-]+)[ \t]*(?:\(\))?|([\w:.-]+)[ \t]*\(\))\s*\{")
#: All the words a function is called with, or those from one on: `"$@"`, `$*`, `"${@:2}"`.
_CALLED_WITH = re.compile(r"\$(?:[@*]|\{[@*](?::[ ]*(\d+))?\})")


def _shell_functions(text: str) -> dict[str, str]:
    """The functions a shell script defines, by name, with what each holds."""
    out: dict[str, str] = {}
    for found in _FUNCTION_STARTS.finditer(text):
        rest = text[found.end():]
        line = rest.partition("\n")[0]
        end = re.search(r"[;&][ \t]*\}", line) or re.search(r"\n\}", rest)
        name = found.group(1) or found.group(2)
        out[name] = f"{out.get(name, '')}\n{rest[:end.start()] if end else rest}"
    return out


def _through_functions(words: list[str], functions: Mapping[str, str], *, depth: int = 0) -> Iterator[list[str]]:
    """What a command runs, given the script's own functions: itself, or for a call of one,
    each command in it that takes all the call's words, `"$@"`. The rest of a function is
    read where it's written."""
    bare = wc._command_words(list(words))[0]
    held = functions.get(bare[0]) if bare else None
    if held is None or depth > _SHELL_DEPTH:
        yield words
        return
    settings, given = words[:len(words) - len(bare)], bare[1:]
    dropped = sum(int(n or 1) for n in re.findall(r"\bshift\b[ \t]*(\d*)", held))
    for command in wc._script_walk(held):
        at = next(((i, m) for i, w in enumerate(command.words) if (m := _CALLED_WITH.fullmatch(w))), None)
        if at is None:
            continue
        i, all_of_them = at
        before = [w for w in command.words[:i] if not re.match(r"\$\{\w+\[[@*]\]\+", w)]
        for start in {0, dropped, int(all_of_them.group(1) or 1) - 1}:
            made = [*settings, *before, *given[max(start, 0):], *command.words[i + 1:]]
            if made != words:
                yield from _through_functions(made, functions, depth=depth + 1)


def _named_program(words: list[str], text: str) -> list[str]:
    """A command whose program is a variable its script sets, with that value in its place."""
    bare = wc._command_words(list(words))[0]
    variable = _VARIABLE.fullmatch(bare[0]) if bare else None
    if variable is None:
        return words
    given = re.findall(rf"(?:^|[;&\s]){variable.group(1) or variable.group(2)}=(\"[^\"]*\"|'[^']*'|[^\s;&]+)", text)
    try:
        return [*shlex.split(shlex.split(given[-1])[0]), *bare[1:]] if given else words
    except (ValueError, IndexError):
        return words


#: Programs that hand a command on to a shell or another program, after which of their own words.
_HANDS_ON = {
    "railway": ("run",), "sops": ("exec-env", "exec-file"),
    "tmux": ("new", "new-session", "neww", "new-window", "splitw", "split-window", "send", "send-keys"),
}


def _handed_on(verb: str, args: Sequence[str]) -> list[str] | None:
    """The commands a program hands on: `tmux new -d "python x.py"`. None for any other."""
    if not set(args[:1]) & set(_HANDS_ON.get(verb, ())):
        return None
    at = next((i for i, a in enumerate(args) if _starts_code(wc._program_name(a))), len(args))
    return [*(a for a in args[1:at] if " " in a), shlex.join(args[at:])]


def _through_runners(words: list[str]) -> list[str]:
    """A command under the runners that start it: `npx wrangler@3 deploy` is `wrangler deploy`."""
    for _ in range(_SHELL_DEPTH):
        verb = wc._program_name(words[0]) if words else ""
        if verb in _RUNNERS:
            words = words[1:]
        elif (verb, *words[1:2]) in _RUNNER_PAIRS:
            words = words[2:]
        elif _PYTHON.match(verb) and words[1:2] == ["-m"] and words[2:3] and words[2] in (
            "twine", "alembic", "dbt", "awscli", "flask", *_RUNS_FILES, *task_files.TASK_RUNNERS,
        ):
            words = words[2:]
        elif verb == "bundle" and words[1:2] == ["exec"]:
            words = words[2:]
        elif verb == "node" and words[1:2] == ["--run"]:
            words = ["npm", "run", *words[2:]]
        else:
            return words
        while words and words[0].startswith("-"):
            flag = words[0]
            if flag in ("-m", "--module"):
                return ["python", "-m", *words[1:]]
            if flag in ("-c", "--call") and verb in ("npx", "npm"):
                return ["sh", "-c", *words[1:]]
            words = words[2:] if flag in _RUNNER_VALUE_FLAGS else words[1:]
        if words and words[0].endswith(".py"):
            return ["python", *words]
        if words and "@" in words[0][1:]:
            words = [words[0][:1] + words[0][1:].split("@")[0], *words[1:]]
    return words


#: A dbt target's settings for a database on this computer.
_LOCAL_DBT = re.compile(r"^\s*(type:\s*['\"]?(duckdb|sqlite)\b|host:\s*['\"]?(localhost|127\.0\.0\.1)\b)", re.M)
#: What runs a file's code as its input or its argument, written as the plain run of the file it is.
_RUNS_A_FILE = re.compile(
    r"\bcat\s+(?P<piped>[\w./-]+)\s*\|\s*(?P<by>python[\d.]*|bash|sh|zsh|node|ruby)\b"
    r"(?:[ \t]+-s?(?=\s|$)(?:[ \t]+--(?=\s))?(?P<words>[^;&|\n)]*))?(?=\s*(?:$|[;&|\n)]))"
    r"|\b(?P<fed_to>python[\d.]*|bash|sh|zsh|node|ruby)(?:\s+-s?(?=[\s<])(?P<fed_words>[^<;&|\n]*))?\s*(?<!<)<\s*(?P<fed>[\w./-]+)"
    r"|\b(?P<given_to>python[\d.]*|bash|sh|zsh)\s+-c\s+\"\$\((?:cat\s+|<\s*)(?P<given>[\w./-]+)\)\"")


#: A command given to a shell or an interpreter as text: `echo 'curl ...' | bash`.
_ECHOED_INTO = re.compile(
    r"\b(?P<say>echo|printf)[ \t]+(?P<flags>(?:-[neE]+[ \t]+)*)(?P<text>\"(?:\\.|[^\"\\])*\"|'[^']*')[ \t]*\|[ \t]*"
    r"(?P<by>(?:python[\d.]*|bash|sh|zsh|node|ruby)(?:[ \t]+-s?)?)(?=[ \t]*(?:$|[;&|\n)]))(?P<rest>[^\n]*)", re.M)


def _fed_what_it_echoes(found: re.Match[str]) -> str:
    """The same command with the text in a here-document."""
    text = found["text"][1:-1]
    if found["text"][0] == '"':
        text = re.sub(r"\\([\"\\$`])", r"\1", text)
    if found["say"] == "printf" or "e" in found["flags"]:
        text = text.replace("\\n", "\n")
    mark = "'ECHOED'" if found["text"][0] == "'" else "ECHOED"
    return f"{found['by']} <<{mark}{found['rest']}\n{text}\nECHOED\n"


#: Python under the program that starts it, given its code as input: `uv run - < s.py`, `python manage.py shell < s.py`.
_READS_INPUT = re.compile(
    r"\b(?:uv|poetry|pdm)[ \t]+run[ \t]+(?:--with[= \t]+\S+[ \t]+)*(?:python[\d.]*[ \t]+)?(?=-(?:\s|$))"
    r"|\bpython[\d.]*[ \t]+(?:[\w./-]*/)?manage\.py[ \t]+shell(?:_plus)?[ \t]*(?=$|[<;&|\n])")


def _runs_file(found: re.Match[str]) -> str:
    program = found["by"] or found["fed_to"] or found["given_to"]
    return f"{program} {found['piped'] or found['fed'] or found['given']}{found['words'] or found['fed_words'] or ''}"


#: The flags of an interpreter that take the next word, and those that only check a script.
_NODE_VALUES = frozenset({
    "-r", "--require", "--import", "--loader", "--experimental-loader", "--env-file", "--env-file-if-exists", "--tsconfig",
    "--config", "-c", "--inspect-port", "-C", "--conditions", "-P", "--project", "--title",
})
_INTERPRETER_VALUES: dict[str, frozenset[str]] = {
    "python": frozenset({"-W", "-X", "--check-hash-based-pycs"}), "sh": frozenset({"-o", "-O", "--rcfile", "--init-file"}),
    "node": _NODE_VALUES - {"-c"}, "ruby": frozenset({"-I", "-r", "-C"}), "perl": frozenset({"-I"}), "php": frozenset({"-c", "-d"}),
}
_ONLY_CHECKS: dict[str, frozenset[str]] = {
    "node": frozenset({"--check", "-c"}), "ruby": frozenset({"-c"}), "perl": frozenset({"-c"}), "php": frozenset({"-l"}),
}


def _picks_its_script(verb: str, words: Sequence[str], given: Sequence[str]) -> bool:
    """Whether an interpreter runs a script the check can't name: `python "$file"`,
    `find ... -exec python {} ;`, `xargs python`."""
    if not _PYTHON.match(verb) and verb not in wc._SHELLS and verb not in _OTHER_CODE_FLAGS:
        return False
    first = next((w for w in words[1:]), None)
    if first is None:
        return any(wc._program_name(w) == "xargs" for w in given[:-1])
    return first == "{}" or _VARIABLE.fullmatch(first) is not None and not _SET_APART.fullmatch(first)


# ── The rule ──────────────────────────────────────────────────────────────

_SENDING_VERBS = frozenset({"post", "put", "patch", "delete", "request"})
_PREPARES = frozenset({"requests.Request", "requests.models.Request", "httpx.Request", "httpx2.Request"})
_MAIL_METHODS = frozenset({"sendmail", "send_message"})
#: How many calls up, and from how many places, a function's body is read with what its callers pass.
_CALL_LEVELS = 3
_CALL_SITES = 24
#: The parameter a helper's dry run goes by.
_DRY = re.compile(r"dry(_?run)?|noop|simulate|preview(_only)?")
#: Names of functions that hand something to the server whose address they are given.
_HANDS_OVER = re.compile(r"push|publish|send|post|upload|notify|submit|trigger|deploy|pushadd")
_REMOTE_ADDRESS = re.compile(r"(https?|wss?|amqps?|mqtts?|nats|smtps?|s?ftp)://|[\w-]+(\.[\w-]+)+:\d+$", re.I)
_REMOTE_FILE = re.compile(r"(s3|s3a|gs|gcs|abfss?|az|adl|hdfs|sftp|ftp|webhdfs|dbfs|oss)://", re.I)
_FILE_WRITERS = frozenset({"open", "savefig", "write_text", "write_bytes", "put", "copy", "save"})
_CYPHER_WRITES = re.compile(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|CALL|LOAD|DROP)\b", re.I)
_SOCKET_LIBRARIES = frozenset({"socket", "ssl", "websocket", "websockets"})
_OPENS_CONNECTION = frozenset({"asyncio.open_connection", "socket.create_connection", "telnetlib.Telnet"})
_WRITES_A_STREAM = frozenset({
    "send", "sendall", "sendto", "sendfile", "sendmsg", "write", "writelines", "makefile", "fileno", "detach",
})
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
        self.reading = _reading.get() or _Reading()

    def sends(
        self, reader: wc._Reader, cell: wc._Cell, *, root: ast.AST | None, report: wc._Report | None,
    ) -> list[OutsideSend]:
        read = _CellSends(reader, cell, root=root, report=report, project_root=self.project_root, guarded=self.guarded)
        with self._reading_files():
            found = list(read.all())
        self.program_credentials |= read.shell.credentials
        return found

    @contextlib.contextmanager
    def _reading_files(self) -> Iterator[None]:
        """Shares what this check has read of the project's files between its calls."""
        token = _reading.set(self.reading)
        try:
            yield
        finally:
            _reading.reset(token)

    def made_here(self, node: ast.AST, reader: wc._Reader) -> bool:
        """Whether a database handle is on a server on this computer."""
        return _Values(reader).made_here(node)

    def stays_here(self, node: ast.Call, reader: wc._Reader) -> bool:
        """Whether a data change `write_check` found is made on this computer, or on a service a test library fakes."""
        values = _Values(reader)
        if reader.dotted(node.func) in wc._LAUNCHERS or wc._last_name(node.func) in _LAUNCH_NAMES:
            return _names_only_sql_programs(node, reader)
        faked = self.guarded and _comes_from(values.library(node.func), frozenset({"boto3"})) and bool(_faked(reader))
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
        if isinstance(node, ast.Call) and reader.exec_builtin(node.func) == "compile" and isinstance(cell.parents.get(node), ast.Expr):
            return False  # `compile(text, path, "exec")` on its own only checks that the text parses.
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
        run = ScriptRun() if last in ("run_path", "run_module") else None
        with self._reading_files():
            found = [f for path in paths for f in files.read(path, run)]
        # A module loaded again is an import, which holds nothing where its file isn't the project's.
        return any(f.at_top for f in found) if found else last != "reload"

    @staticmethod
    def _holds_program(node: ast.Call, reader: wc._Reader, cell: wc._Cell) -> bool:
        commands = wc._shell_commands(node, reader.dotted(node.func), reader)
        words = [c if isinstance(c, str) else " ".join(c) for c in commands]
        if _PROJECT_TOOLS.search(" ".join(words) or cell.source(node)):
            return False
        return not words or any(wc._NOT_LITERAL in text or wc._HOLE in text for text in words)


def _names_only_sql_programs(node: ast.Call, reader: wc._Reader) -> bool:
    """Whether each program a call starts is one whose SQL `sends` judges by
    its words, or one that keeps it on this computer: `docker compose exec db psql`."""
    verbs: list[str] = []
    for command in wc._shell_commands(node, reader.dotted(node.func), reader):
        bare = _HERE_DOCUMENT.sub(lambda m: f"{m.group(3)}\n", command) if isinstance(command, str) else None
        walked = [c.words for c in wc._script_walk(bare)] if bare is not None else [command]
        for given in walked:
            words = _through_runners(wc._command_words(list(given))[0]) if given else []
            verbs += [wc._program_name(words[0])] if words else []
    return bool(set(verbs) - _QUIET_PROGRAMS) and set(verbs) <= _QUIET_PROGRAMS | SQL_PROGRAMS | _RUNS_SQL_HERE


def _faked(reader: wc._Reader) -> frozenset[str]:
    """What the checked cell answers in this process in place of the service:
    each test library it uses, and the dotted name of what it patches."""
    out: set[str] = set()
    for cell in reader.checked:
        for node in cell.signs.imports:
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            out |= {name for name in names if _comes_from(name, _MOCKS)}
        out |= {name for name in (wc._last_name(call.func) for call in cell.calls) if name in _MOCK_TRANSPORTS}
        out |= {name for call in cell.calls if (name := _patched(call, reader))}
        out |= {name for node in ast.walk(cell.tree) if isinstance(node, ast.Assign) for target in node.targets
                if isinstance(target, ast.Attribute) and isinstance(node.value, (ast.Name, ast.Lambda, ast.Call))
                and _comes_from(name := reader.dotted(target), _HTTP_LIBRARIES | _SERVICE_LIBRARIES)}
    return frozenset(out)


def _patched(call: ast.Call, reader: wc._Reader) -> str:
    """What `patch("requests.post")`, `patch.object(stripe.Refund, "create")`
    or `monkeypatch.setattr(httpx, "post", fake)` puts a stand-in for; "" for
    a call that patches nothing, or something that sends nothing."""
    # Never by the last name alone: `requests.patch(url)` sends.
    if _PATCHES.fullmatch(reader.dotted(call.func)) is None or not call.args:
        return ""
    first = call.args[0]
    text = first.value if isinstance(first, ast.Constant) else reader.dotted(first)
    named = isinstance(text, str) and re.fullmatch(r"[A-Za-z_][\w.]*", text) is not None
    return text if named and not _comes_from(text, _LOCAL_LIBRARIES | _PLAIN_BUILTINS) else ""


#: What puts a stand-in for something: `unittest.mock`'s `patch`, and pytest's `mocker` and `monkeypatch`.
_PATCHES = re.compile(r"((unittest\.)?mock\.|mocker\.)patch(\.object)?|(monkeypatch|mp)\.setattr")

#: Decorators that hand a function or class back as it is, and bases that call no method of it.
_PLAIN_DECORATORS = frozenset({
    "dataclass", "staticmethod", "classmethod", "property", "cached_property", "cache", "lru_cache", "wraps",
    "contextmanager", "asynccontextmanager", "abstractmethod", "override", "retry", "dataclass_transform",
})
_PLAIN_BASES = frozenset({"object", "ABC", "Protocol", "BaseModel", "Exception", "NamedTuple", "TypedDict", "Generic"})


def _is_plain(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether nothing but the cell's own calls runs a function, or a class's methods."""
    decorators = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
    bases = [b.value if isinstance(b, ast.Subscript) else b for b in node.bases] if isinstance(node, ast.ClassDef) else []
    return (all(wc._last_name(d) in _PLAIN_DECORATORS for d in decorators)
            and all(wc._last_name(b) in _PLAIN_BASES for b in bases))


def _never_called(cell: wc._Cell) -> set[int]:
    """The code inside each function the cell defines at its top level, and
    each method of a plain class there, that the cell never names, by node id.
    A decorator or a base may call what it is given (`_is_plain`), and Python
    itself calls a `__method__`."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    plain = [n for n in cell.tree.body if isinstance(n, ast.ClassDef) and _is_plain(n)]
    functions = [n for holder in (cell.tree, *plain) for n in holder.body
                 if isinstance(n, kinds) and _is_plain(n) and not n.name.startswith("__")]

    def names(nodes: Iterable[ast.AST]) -> set[str]:
        return {n.id if isinstance(n, ast.Name) else n.attr for n in nodes if isinstance(n, (ast.Name, ast.Attribute))}

    inside = {id(n) for f in functions for n in ast.walk(f)}
    reached = names(n for n in ast.walk(cell.tree) if id(n) not in inside)
    while more := {m for f in functions if f.name in reached for m in names(ast.walk(f))} - reached:
        reached |= more
    return {id(n) for f in functions if f.name not in reached for n in ast.walk(f)}


def _dry_in(function: ast.FunctionDef | ast.AsyncFunctionDef, call: str) -> bool:
    """Whether a call of a function, by its text, leaves the function's dry run on."""
    given = function.args
    pairs = [*zip(reversed(given.args), reversed(given.defaults), strict=False),
             *zip(given.kwonlyargs, given.kw_defaults, strict=True)]
    said = {a.arg: ast.unparse(d) for a, d in pairs if d is not None and _DRY.fullmatch(a.arg)}
    said |= {m.group(1): m.group(2) for m in re.finditer(r"\b(\w+)\s*=\s*(\w+)", call) if m.group(1) in said}
    return "True" in said.values()


def _only_dry(cell: wc._Cell) -> set[int]:
    """The code inside each function of the cell that the cell only calls with its dry run on, by node id."""
    out: set[int] = set()
    for function in (n for n in cell.tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        calls = [c for c in cell.calls if isinstance(c.func, ast.Name) and c.func.id == function.name]
        named = [n for n in ast.walk(cell.tree) if isinstance(n, ast.Name) and n.id == function.name]
        if calls and len(calls) == len(named) and all(_dry_in(function, ast.unparse(c)) for c in calls):
            out |= {id(n) for n in ast.walk(function)}
    return out


class _CellSends:
    """One read of a cell, or of a function in it, for what it sends."""

    def __init__(
        self, reader: wc._Reader, cell: wc._Cell, *, root: ast.AST | None, report: wc._Report | None,
        project_root: Path | None, guarded: bool,
    ) -> None:
        self.reader = reader
        self.cell = cell
        self.guarded = guarded
        self.faked = _faked(reader) if guarded else frozenset()
        self.top = cell.tree if root is None else root
        self.report = report
        # A request a test library answers, or a helper told to run dry most likely never leaves.
        self.stays = bool(self.faked) or guarded and self.runs_dry()
        self.values = _Values(reader)
        self.files = _Files(reader, self.values, project_root=project_root)
        self.shell = _Shell(self.files, folders=self.files.folders)

    def all(self) -> Iterator[OutsideSend]:
        decorators = {id(d) for n in ast.walk(self.top)
                      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for d in n.decorator_list}
        loaded = list(self.files.loaded())
        unused = _never_called(self.cell) | _only_dry(self.cell) if self.guarded and self.top is self.cell.tree else set()
        for node in ast.walk(self.top):
            if id(node) in unused:
                continue
            if isinstance(node, ast.Attribute):
                yield from self.passed_on(node)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield from self.imported(node)
            if not isinstance(node, ast.Call) or id(node) in decorators:
                continue
            yield from self.at_each_call(node, functools.partial(self.one_call, node, loaded))

    def one_call(self, node: ast.Call, loaded: Sequence[tuple[Loaded, bool]]) -> list[OutsideSend]:
        """What one call sends."""
        verb = self.asks_in_place(node)
        if verb is not None:
            return [self.made(node, route="script", action=verb or "request", target=file.path, parts=self.values.parts(node))
                    for file, _ in loaded if file.text is not None and self.files.answer_sends(file.path, file.text, verb)][:1]
        requests = self.requests(node)
        if requests is not None:
            return [] if self.stays or self.only_prepared(node) else requests
        if self.stays:
            return list(self.other_call(node))
        handed = [a for a in (*node.args, *(k.value for k in node.keywords)) if isinstance(a, (ast.Name, ast.Attribute))]
        return [*self.other_call(node), *self.file_function(node, node.func, loaded),
                *(send for a in handed if loaded for send in self.file_function(node, a, loaded))]

    def at_each_call(self, inside: ast.AST, read: Callable[[], list[OutsideSend]], *, depth: int = 0) -> list[OutsideSend]:
        """What `read` finds in a function's body, read again with what each
        call of that function passes when it finds something:
        `ask("query { me { id } }")` only reads, whatever `ask` posts."""
        found = read()
        called = self.calls_into(inside) if found and depth < _CALL_LEVELS else None
        if called is None:
            return found
        function, sites = called
        each: list[tuple[ast.Call, list[OutsideSend]]] = []
        for site, bound in sites:
            with self.reader.calling(function, site, bound=bound):
                each.append((site, self.at_each_call(site, read, depth=depth + 1)))
        reading = _reading.get() or _Reading()
        if reading.alone and self.reader.cell_of(inside) is self.cell and all(self.reader.cell_of(site) is self.cell for site, _ in each):
            here = {send.line for send in found}
            if any(not sends or any(s.line not in here for s in sends) for _, sends in each):
                # It sends only for some calls, so those calls are what sends.
                reading.shared.setdefault(getattr(inside, "lineno", 0), set()).update(site.lineno for site, _ in each)
                each = [(site, [s.model_copy(update={"line": site.lineno}) if s.line in here else s for s in sends]) for site, sends in each]
        return list(dict.fromkeys(send for _, sends in each for send in sends))

    def calls_into(
        self, inside: ast.AST,
    ) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, list[tuple[ast.Call, ast.AST | None]]] | None:
        """The function `inside` is in, with each call of it and the object a
        method is called on. None when it is in none, when nothing calls it, or
        when the code hands the function itself on, whose calls can't be seen."""
        parents = self.reader.cell_of(inside).parents
        function = parents.get(inside)
        while function is not None and not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = parents.get(function)
        if function is None or self.reader.given(function, next((a.arg for a in function.args.args), "")):
            return None
        method = isinstance(parents.get(function), ast.ClassDef)
        static = any(isinstance(d, ast.Name) and d.id in ("staticmethod", "property") for d in function.decorator_list)
        sites: list[tuple[ast.Call, ast.AST | None]] = []
        for cell in self.reader.cells:
            for name in ast.walk(cell.tree):
                held = name.attr if method and isinstance(name, ast.Attribute) else (
                    name.id if not method and isinstance(name, ast.Name) else None)
                if held != function.name or not isinstance(getattr(name, "ctx", None), ast.Load):
                    continue
                site = cell.parents.get(name)
                if not isinstance(site, ast.Call) or site.func is not name:
                    return None
                sites.append((site, name.value if isinstance(name, ast.Attribute) and not static else None))
        return (function, sites) if 0 < len(sites) <= _CALL_SITES else None

    def runs_dry(self) -> bool:
        """Whether the pad's function being read was called with its dry run
        on: `send(body, dry=True)`, or a `dry_run=True` default left as it is."""
        return (self.report is not None and isinstance(self.top, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _dry_in(self.top, self.report.call))

    def is_faked(self, library: str) -> bool:
        """Whether a library's calls are answered here. One that opens its own
        connection is only where the cell patches that library itself."""
        root = library.split(".")[0]
        if _comes_from(library, _OWN_TRANSPORT) and root != "smtplib":
            return any(name.split(".")[0] == root or f".{root}." in f".{name}." for name in self.faked)
        return self.stays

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
        if isinstance(methods, wc._Unknown) or not methods:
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

    def asks_in_place(self, node: ast.Call) -> str | None:
        """The verb of a request a test client makes to an app in this
        process, `TestClient(app).post("/pay")`, "" where the code picks it,
        or None for any other call. The app's own functions do what it does."""
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in (*wc._HTTP_VERBS, "request", "open"):
            return None
        client = node.func.value
        if not (_TEST_CLIENTS & set(self.values.library(client).split(".")) or self.values.goes_through(client, _TEST_CLIENTS)
                or self.values.goes_to_an_app(client)):
            return None
        if node.func.attr not in ("request", "open"):
            return node.func.attr
        method = node.args[0] if node.func.attr == "request" and node.args else wc._keyword(node, "method")
        return (self.values.text(method) or "").lower().replace(HOLE, "") if method is not None else ""

    def client_request(self, node: ast.Call) -> wc._HttpCall | None:
        """A request through a client `write_check` doesn't know, by its shape:
        `session.post("https://...")` or `client.request("POST", path, json=body)`."""
        if not isinstance(node.func, ast.Attribute) or node.func.attr not in (*_SENDING_VERBS, "urlopen"):
            return None
        verb = node.func.attr
        library = self.values.library(node.func.value)
        if _comes_from(library, _SERVER_LIBRARIES | _LOCAL_LIBRARIES):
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
        head = _call_chain(node)[0]
        imported = isinstance(head, ast.Name) and reader.import_of(head) is not None
        library = full if full and imported else values.library(node.func)
        if self.is_faked(library) or self.guarded and values.told_nowhere(library):
            return
        if last in _MAIL_METHODS:
            yield self.made(node, route="mail", action="email", parts=values.parts(node))
            return
        if last in ("execute", "execute_async", "subscribe") and library.startswith("gql."):
            document = values.one(node.args[0]) if node.args else None
            text = values.text(document.args[0]) if isinstance(document, ast.Call) and document.args else None
            if text is None or not graphql_only_reads(text):
                yield self.made(node, route="http", action="GraphQL", parts=values.parts(node))
            return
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
        # `write_check` finds the plain ones on a client a name holds, not on one a class keeps.
        kept = bool(values.set_on_self(node.func))
        if _comes_from(library, frozenset({"redis"})) and (last in _REDIS_WRITES or kept and last in wc._REDIS_WRITES):
            yield self.made(node, route="database", action=last, target=library, parts=values.parts(node))
            return
        if last in ("run", "execute_query") and library.startswith("neo4j"):
            text = values.text(node.args[0]) if node.args else None
            if text is None or _CYPHER_WRITES.search(text):
                yield self.made(node, route="database", action="Cypher", parts=values.parts(node))
            return
        if library.split(".")[0] in _SOCKET_LIBRARIES or full in _OPENS_CONNECTION:
            if last in ("send", "sendall", "sendto") and not self.only_connects_here or (
                full in _OPENS_CONNECTION or last in ("connect", "connect_ex", "create_connection")
            ) and self.writes_to_a_socket and not self.connects_here(node):
                yield self.made(node, route="socket", action=last, parts=values.parts(node))
            return
        if _comes_from(library, _BROWSER_LIBRARIES):
            if last in _BROWSER_ACTIONS and not self.browses_this_computer():
                yield self.made(node, route="library", action=f"browser {last}", parts=values.parts(node))
            return
        yield from self.library_call(node, last, library)

    @functools.cached_property
    def only_connects_here(self) -> bool:
        """Whether every connection the conversation's code opens itself is to this computer."""
        opened = [call for cell in self.reader.cells for call in cell.calls if call.args
                  and wc._last_name(call.func) in ("connect", "connect_ex", "create_connection", "open_connection")]
        return bool(opened) and all(self.connects_here(call) for call in opened)

    @functools.cached_property
    def writes_to_a_socket(self) -> bool:
        """Whether the checked code may write to a connection it opens, as one that only looks at a certificate doesn't."""
        return any(wc._last_name(call.func) in _WRITES_A_STREAM for cell in self.reader.checked for call in cell.calls)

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
        env = self.settings_for(node)
        found = [s for command in commands for s in (
            self.shell.script(command, env=env) if isinstance(command, str)
            else self.shell.words(command, stdin=stdin, env=env)
        )]
        if not found and values.holds_credential(wc._keyword(node, "env")):
            found = [_ProgramSend(line=scrub_output(self.cell.source(node)), note=_GETS_CREDENTIAL)]
        for sent in dict.fromkeys(found):
            yield self.made(node, route="program", action="run", target=sent.line, note=sent.note,
                            parts=(SentPart(name=p.name, text=p.text, shown=p.shown) for p in sent.parts))

    def settings_for(self, node: ast.Call) -> dict[str, str]:
        """The settings a program is started with that the code writes out: in
        `env={**os.environ, "DATABASE_URL": url}`, or on `os.environ` before it."""
        given: list[tuple[ast.AST | None, ast.AST]] = []
        for cell in self.reader.cells:
            for place in ast.walk(cell.tree):
                if isinstance(place, ast.Assign) and isinstance(place.targets[0], ast.Subscript) and self.reader.dotted(
                    place.targets[0].value
                ) == "os.environ":
                    given.append((place.targets[0].slice, place.value))
        env = wc._keyword(node, "env")
        held = self.values.unwrap(env) if env is not None else None
        if isinstance(held, ast.Dict):
            given += zip(held.keys, held.values, strict=True)
        elif isinstance(held, ast.Call) and self.reader.dotted(held.func) == "dict":
            given += [(ast.Constant(k.arg), k.value) for k in held.keywords if k.arg]
        out: dict[str, str] = {}
        for key, value in given:
            name = self.values.text(key)
            if name is None or HOLE in name:
                continue
            text = self.values.text(value)
            if text is None or HOLE in text:
                text = "localhost" if self.values.made_here(value) else None
            if text is not None:
                out[name] = text
        return out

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
        if _comes_from(library, _SERVICE_LIBRARIES | _HTTP_LIBRARIES) and not _comes_from(library, _DATABASE_LIBRARIES):
            return None  # `mailbox.fetch(...)`: another server's own word, not SQL.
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
        if last == "aggregate" and library.startswith("pymongo") and any(
            isinstance(n, ast.Constant) and n.value in ("$out", "$merge")
            for given in (*node.args[:1], *(k.value for k in node.keywords)) for n in ast.walk(values.one(given))
        ):
            yield self.made(node, route="database", action=last, target=library, parts=values.parts(node))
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
        if isinstance(node.func, ast.Attribute) and (
            values.goes_through(node.func.value, _GIVES_DATA) or last == "replace" and len(node.args) == 2
            and not node.keywords and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args)
        ):
            return  # `query.to_dataframe().replace(...)`, `answer.text.replace("a", "b")`: data of the pad's own.
        if _comes_from(library, _MODEL_LIBRARIES):
            stores = _MODEL_STORES & set(names) and _name_verdict(names[-1]) == "write"
            if stores and not self.goes_on(node):
                yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if self.goes_on(node):
            return  # `svc.users().messages()`: the call that ends the chain is read.
        if isinstance(node.func, ast.Name):
            names = [node.func.id]
        if any(_comes_from(library, frozenset({client})) and reads.fullmatch(names[-1])
               for client, reads in _LIBRARY_READS.items()):
            return
        if last == "api_call" and library.startswith("slack"):
            method = values.text(node.args[0] if node.args else wc._keyword(node, "api_method"))
            if method is None or not slack_method_reads(method):
                yield self.made(node, route="library", action=last, target=library, parts=values.parts(node))
            return
        if any(_comes_from(library, frozenset({client})) and writes.fullmatch(names[-1])
               for client, writes in _LIBRARY_WRITES.items()):
            yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if re.search(r"Client(Sync|Async)?\.create$", library) and not isinstance(self.cell.parents.get(node), ast.Expr):
            return  # `hubspot.Client.create(access_token=...)` makes the client.
        if "run" in names[:-1] and library.startswith("neo4j"):
            return  # `session.run(query).single()`: the query was read on its own, and the rest takes its answer apart.
        if library.startswith("docker") and "push" not in names and not self.talks_to_another_docker():
            return  # Like the `docker` program: it builds and runs on this computer.
        if last in ("exec_command", "run", "sudo") and library.startswith(("paramiko", "fabric")):
            text = values.text(node.args[0]) if node.args else None
            if text is not None and HOLE not in text and looks_only(text, sql_reads=_sql_reads):
                return
        if last in ("execute_kw", "execute") and library.startswith("xmlrpc"):
            # Odoo's calls name the model's method in an argument, `write` or `search_read`.
            named = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                     and a.value.isidentifier()]
            if not named or _name_verdict(named[-1]) != "read":
                yield self.made(node, route="library", action=last, target=library, parts=values.parts(node))
            return
        if "service" in names and library.startswith(("zeep", "suds")):
            names = [f"{name[:1].lower()}{name[1:]}" for name in names]
        for call in _chain_calls(node):
            if wc._last_name(call.func) == "rpc" and call.args and (text := values.text(call.args[0])) is not None:
                # `db.rpc("close_month").execute()` runs a function of the database's, which only its name describes.
                names = [*names, "select" if other_code.database_function_reads(text, _name_verdict) else "write"]
        if values.goes_through(node.func, frozenset({"select"})):
            names = [name for name in names if name != "order"] or ["select"]  # A query's `order` sorts it; a shop's makes one.
        module = reader.import_of(root) if isinstance(root, ast.Name) else None
        kept = not isinstance(self.cell.parents.get(node), ast.Expr)
        if module and kept and _MAKES_A_CLIENT.fullmatch(names[0]):
            names = names[1:] or ["client"]  # `db = supabase.create_client(url, key)`
        verdicts = {_name_verdict(name) for name in names if name not in _NEUTRAL_METHODS}
        if module and _name_verdict(last_part := module.rpartition(".")[2]) == "write" and not (
            _MAKES_A_CLIENT.fullmatch(last_part)
        ):
            verdicts.add("write")  # `paho.mqtt.publish.single(...)`: the module says what its functions do.
        if not verdicts:
            return
        if _comes_from(library, _SERVICE_LIBRARIES):
            if "Consumer" in library:
                return
            if _SERVICE_WRITES.fullmatch(names[-1]) and not _comes_from(library, _SAVES_HERE):
                verdicts.add("write")
            # A method no word places counts too, on a client the code made and gave something.
            unplaced = "read" not in verdicts and isinstance(node.func, ast.Attribute) and (node.args or node.keywords) and not (
                kept and names[-1][:1].isupper())  # `pc.Index("docs")` gives the part of the service later calls act on.
            made = isinstance(root, ast.Name) and reader.import_of(root) is None
            seen = self.guarded and not _comes_from(library, _OWN_TRANSPORT)
            runs = "read" not in verdicts and any(re.match(r"run(_|$)", name) for name in names)
            changes = made and names[-1] in _CHANGES_ITSELF and not node.args
            if "write" in verdicts or runs or changes or unplaced and made and not seen:
                yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))
            return
        if self.unknown_call_sends(node, names[-1], verdicts):
            yield self.made(node, route="library", action=names[-1], target=library, parts=values.parts(node))

    @functools.cached_property
    def own_methods(self) -> frozenset[str]:
        """The methods of the conversation's own classes, whose bodies are read themselves."""
        return frozenset(
            method.name for cell in self.reader.cells for held in ast.walk(cell.tree) if isinstance(held, ast.ClassDef)
            for method in held.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        )

    def talks_to_another_docker(self) -> bool:
        """Whether the conversation's code gives the Docker library a server's address that isn't this computer's."""
        given = [k.value for cell in self.reader.cells for call in cell.calls for k in call.keywords
                 if k.arg == "base_url" and self.values.library(call.func).startswith("docker")]
        return any((text := self.values.text(value)) is None or not (
            text.startswith(("unix:", "npipe:")) or names_this_computer(text)) for value in given)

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
        if name in self.own_methods and not self.values.library(node.func):
            return False
        if isinstance(node.func, ast.Attribute) and self.values.is_plain_data(node.func.value):
            return False  # `settings.update(...)` changes a dict here.
        if any(k.arg in ("columns", "axis", "inplace") for k in node.keywords) or name == "rename" and any(
            isinstance(a, ast.Dict) for a in node.args
        ):
            return False  # `rows.rename(columns={"a": "b"})`: a table's own method.
        client = isinstance(node.func, ast.Attribute) and self.values.holds_credential(node.func.value)
        if isinstance(node.func, ast.Attribute) and (
            name in _CHANGES_ITSELF and not node.args or name not in _CHANGES_DATA_TOO and _name_verdict(name) == "write"
        ) and self.values.signed_in(node.func.value):
            return True  # `entry.publish()`, `space.entries().create(...)`: what they act on came from a client that signs in.
        handed = (*node.args, *(k.value for k in node.keywords))
        if self.values.library(node.func) and _HANDS_OVER.match(name) and any(
            (text := self.values.text(v)) and _REMOTE_ADDRESS.match(text) and not names_this_computer(text) for v in handed
        ):
            return True  # `push_to_gateway("metrics.example.com:9091", ...)`
        given = any(self.values.holds_credential(v) for v in handed)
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
        if (_reading.get() or _Reading()).alone:
            return
        for module in self.files.imported_by(node, ""):
            if any(f.at_top for f in self.files.read(module.path)):
                yield self.made(node, route="script", action="import", target=module.path)

    def may_be_the_projects(self, method: ast.Attribute) -> bool:
        """Whether a method may be one of a project class: `k.push` for a `k` that isn't
        an installed library's, or data the code writes out."""
        library = self.values.library(method)
        if library and not self.files.imported_by(ast.Import([ast.alias(library.partition(".")[0])]), ""):
            return False
        if library.removesuffix(f".{method.attr}").rpartition(".")[2][:1].isupper():
            return True  # `kit.Kit`: made by the project's own class.
        return not self.values.is_plain_data(method.value) and not any(hasattr(t, method.attr) for t in (dict, list, str, set))

    def file_function(
        self, node: ast.Call, named: ast.expr, loaded: Sequence[tuple[Loaded, bool]],
    ) -> Iterator[OutsideSend]:
        """A project file's own function that sends, which `node` calls or hands on as `pool.map(push, rows)` does."""
        if not loaded or isinstance(named, ast.Name) and self.reader.pad_callables(node=named):
            return
        function = self.values.one(named) if isinstance(named, ast.Name) else named
        last = wc._last_name(function if isinstance(function, (ast.Attribute, ast.Name)) else named)
        came_from = self.reader.dotted(named).split(".")
        # `from lib.notify import mail_out as send` calls `mail_out`.
        last = came_from[-1] if isinstance(named, ast.Name) and len(came_from) > 1 else last
        on_an_object = isinstance(function, ast.Attribute) and self.may_be_the_projects(function)
        for file, by_path in loaded:
            stem = posixpath.basename(file.path).removesuffix(".py")
            package = posixpath.basename(posixpath.dirname(file.path))
            named_so = by_path or stem in came_from or stem == "__init__" and package in came_from
            if file.text is None or not (named_so or on_an_object):
                continue
            if self.files.call_sends(file.path, file.text, last, on_an_object=not named_so, to_read=asks_to_read(node)):
                yield self.made(node, route="script", action=last, target=file.path, parts=self.values.parts(node))
                return
