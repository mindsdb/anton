"""Stops what a scratchpad cell sends outside this computer without its card.

The host reads a cell's code before it runs and asks about each send it finds
(`write_check`, scope "outside"). This guard is the second net, inside the
pad's own process: it sees each request, email and connection as it leaves,
and refuses one that isn't known to only read (`known_reads`) unless the
cell's card was allowed. It only refuses. It never asks and never runs a cell
again, since a cell run twice could send its first message twice.

It also keeps the saved connections' credentials (`DS_*`) from the programs a
cell starts, but for the ones the host names (`CellGuard`).

What it doesn't see: a library that opens its connection in C (pycurl, gRPC,
libpq), and what a program the cell starts sends with a login of its own.

The host sends a `CellGuard` with each cell, and the boot calls `begin_cell`.
A cell sent without one runs with no guard.
"""

from __future__ import annotations

import contextlib
import gzip
import http.client
import importlib.abc
import importlib.util
import io
import json
import os
import smtplib
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from types import ModuleType
from typing import Any, NoReturn
from urllib.parse import parse_qsl, urlsplit

from anton.core.backends.wire import CELL_FILENAME
from anton.core.utils.known_reads import BodyFields, aws_operation_reads, is_this_computer, request_only_reads
from anton.core.utils.sender_programs import json_fields

_CREDENTIAL_PREFIX = "DS_"


@dataclass(frozen=True)
class CellGuard:
    """What one cell may do, as the host's check and its card decided:
    whether its card was allowed, and which saved connections' variables the
    programs it starts may read."""

    allowed: bool = False
    credentials: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps({"allowed": self.allowed, "credentials": list(self.credentials)})

    @classmethod
    def from_json(cls, text: str) -> CellGuard:
        """The guard `to_json` wrote. Text it didn't write allows nothing."""
        try:
            given = json.loads(text)
            names = given.get("credentials", [])
            return cls(allowed=given.get("allowed") is True, credentials=tuple(n for n in names if isinstance(n, str)))
        except (ValueError, AttributeError, TypeError):
            return cls()


class SendRefused(BaseException):
    """A send the guard stopped. Not an `Exception`, so neither a library's
    retry nor a cell's own `except Exception` hides it."""


@dataclass
class _State:
    on: bool = False
    installed: bool = False
    withheld: frozenset[str] = frozenset()
    #: What was refused since the cell began (`cell_notes`).
    refused: tuple[str, ...] = ()
    #: Whether a program was started without some of the saved credentials.
    started_without: bool = False


_state = _State()
#: Set while a request that was judged is under way, so its own connection isn't judged again.
_judged: ContextVar[bool] = ContextVar("send_guard_judged", default=False)

#: Clients whose writes the host's check reads from the cell's own code (the
#: SQL text, or the method's name), and which send reads and writes alike in
#: a form this guard can't tell apart. `smtplib` is judged by its own patch.
_JUDGED_BY_THE_CHECK = (
    "anton", "psycopg", "psycopg2", "pg8000", "asyncpg", "pymysql", "aiomysql", "MySQLdb", "mysql", "pymssql", "pytds",
    "oracledb", "snowflake.connector", "databricks.sql", "clickhouse_connect", "clickhouse_driver", "trino", "prestodb",
    "redshift_connector", "vertica_python", "pymongo", "motor", "redis", "cassandra", "elasticsearch", "opensearchpy",
    "google.cloud.bigquery", "impala", "hdbcli", "ldap3", "imaplib", "poplib", "ftplib", "paramiko", "kafka", "pika",
    "smtplib",
)
_BOOT_FILE = "scratchpad_boot.py"
_BODY_LIMIT = 5_000_000

_ADVICE = (
    "Nothing went out with this send, but what the step did before it has happened. To send it, write the request in "
    "the step's own code, in a step with no mocked requests, with its method and address written out, as in "
    "requests.post(\"https://...\", json=...), so the user's card can show it. Don't send it another way, and don't "
    "repeat what already went out."
)


def _refuse(what: str) -> NoReturn:
    _state.refused = (*_state.refused, what)
    raise SendRefused(f"Not sent: {what}. The check that reads a step before it runs didn't see this send, so the "
                      f"user wasn't asked about it. {_ADVICE}")


def _is_judged_by_the_check() -> bool:
    """Whether the send comes from a client the host's check reads, or from
    one of the pad's own helpers: some frame between it and the cell's own
    code is that client's."""
    frame = sys._getframe(2)
    while frame is not None and frame.f_code.co_filename != CELL_FILENAME:
        module = str(frame.f_globals.get("__name__") or "")
        if any(module == name or module.startswith(f"{name}.") for name in _JUDGED_BY_THE_CHECK):
            if module != __name__:
                return True
        elif os.path.basename(frame.f_code.co_filename) == _BOOT_FILE:
            return True
        frame = frame.f_back
    return False


@contextlib.contextmanager
def _under_way() -> Iterator[None]:
    token = _judged.set(True)
    try:
        yield
    finally:
        _judged.reset(token)


# ── Requests ──────────────────────────────────────────────────────────────

def _body_text(body: object) -> str | None:
    """A request's body as text, unpacked; None when it isn't whole here, as a stream isn't."""
    if isinstance(body, Mapping):
        body = json.dumps(body, default=str)
    if isinstance(body, str):
        body = body.encode("utf-8", errors="replace")
    if not isinstance(body, (bytes, bytearray)) or len(body) > _BODY_LIMIT:
        return None
    raw = bytes(body)
    if raw[:2] == b"\x1f\x8b":
        with contextlib.suppress(OSError, EOFError):
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as unpacked:
                raw = unpacked.read(_BODY_LIMIT)
    return raw.decode("utf-8", errors="replace")


def _header(headers: object, wanted: str) -> str | None:
    items = headers.items() if hasattr(headers, "items") else headers if isinstance(headers, (list, tuple)) else ()
    for item in items:
        if isinstance(item, tuple) and len(item) == 2:
            name, value = (p.decode("latin-1") if isinstance(p, bytes) else str(p) for p in item)
            if name.lower() == wanted:
                return value
    return None


def _model_hosts() -> set[str]:
    addresses = (os.environ.get(name, "") for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"))
    return {host for address in addresses if (host := urlsplit(address).hostname)}


def _judge_request(method: object, url: str, *, body: object = None, headers: object = None) -> None:
    """Refuse a request that isn't known to only read, where the guard is on."""
    if not _state.on or _judged.get():
        return
    name = method.decode("latin-1") if isinstance(method, bytes) else str(method)
    host = urlsplit(url).hostname or ""
    text = _body_text(body)
    # A JSON object's fields, or a form's.
    fields: BodyFields | None = None if text is None else json_fields(text) or dict(parse_qsl(text)) or None
    if request_only_reads(name, url, body=fields, text=text, operation=_header(headers, "x-amz-target"),
                          model_provider=host in _model_hosts()):
        return
    if _is_judged_by_the_check():
        return
    # Without its query, which can hold a token.
    _refuse(f"{name.upper()} {url.partition('?')[0]}")


def _guard_http_client() -> None:
    connection = http.client.HTTPConnection
    request, putrequest, connect = connection.request, connection.putrequest, connection.connect

    def address(self: http.client.HTTPConnection, url: str) -> str:
        if "://" in url:
            return url
        scheme = "https" if isinstance(self, http.client.HTTPSConnection) else "http"
        return f"{scheme}://{getattr(self, '_tunnel_host', None) or self.host}{url}"

    def guarded_request(self, method, url, body=None, headers={}, **kwargs):  # noqa: B006 - http.client's own signature
        _judge_request(method, address(self, url), body=body, headers=headers)
        with _under_way():
            return request(self, method, url, body, headers, **kwargs)

    def guarded_putrequest(self, method, url, *args, **kwargs):
        _judge_request(method, address(self, url))
        # Its connection opens later, when the headers end.
        self._anton_send_judged = True
        return putrequest(self, method, url, *args, **kwargs)

    def guarded_connect(self):
        with _under_way() if getattr(self, "_anton_send_judged", False) else contextlib.nullcontext():
            return connect(self)

    connection.request, connection.putrequest, connection.connect = guarded_request, guarded_putrequest, guarded_connect


def _guard_urllib3(module: ModuleType) -> None:
    pool = module.HTTPConnectionPool
    urlopen = pool.urlopen

    def guarded(self, method, url, body=None, headers=None, *args, **kwargs):
        address = url if "://" in url else f"{self.scheme}://{self.host}{url}"
        _judge_request(method, address, body=body, headers=headers)
        with _under_way():
            return urlopen(self, method, url, body, headers, *args, **kwargs)

    pool.urlopen = guarded


def _guard_httpcore(module: ModuleType) -> None:
    handle, handle_async = module.ConnectionPool.handle_request, module.AsyncConnectionPool.handle_async_request

    def judge(request: Any) -> None:
        url = request.url
        address = f"{url.scheme.decode()}://{url.host.decode()}{url.target.decode()}"
        # A body sent in pieces is left alone, since reading it here would use it up.
        held = (getattr(request.stream, name, None) for name in ("_stream", "_content"))
        body = next((b for b in held if isinstance(b, bytes)), None)
        _judge_request(request.method, address, body=body, headers=request.headers)

    def guarded(self, request):
        judge(request)
        with _under_way():
            return handle(self, request)

    async def guarded_async(self, request):
        judge(request)
        with _under_way():
            return await handle_async(self, request)

    module.ConnectionPool.handle_request = guarded
    module.AsyncConnectionPool.handle_async_request = guarded_async


def _guard_aiohttp(module: ModuleType) -> None:
    session = module.ClientSession
    request = session._request

    async def guarded(self, method, str_or_url, **kwargs):
        url = str(self._build_url(str_or_url)) if hasattr(self, "_build_url") else str(str_or_url)
        body = kwargs.get("json") if kwargs.get("json") is not None else kwargs.get("data")
        _judge_request(method, url, body=body, headers=kwargs.get("headers"))
        with _under_way():
            return await request(self, method, str_or_url, **kwargs)

    session._request = guarded


def _guard_botocore(module: ModuleType) -> None:
    client = module.BaseClient
    call = client._make_api_call

    def guarded(self, operation_name, api_params):
        # The operation's name says more than its request, whose method is often POST for a read.
        with _under_way() if aws_operation_reads(operation_name) else contextlib.nullcontext():
            return call(self, operation_name, api_params)

    client._make_api_call = guarded


def _guard_windows_loop(module: ModuleType) -> None:
    """asyncio on Windows connects through the system's own call, past `socket.connect`."""
    proactor = module.IocpProactor
    connect = proactor.connect

    def guarded(self, conn, address):
        _judge_connection(conn, address)
        return connect(self, conn, address)

    proactor.connect = guarded


#: Libraries a cell may import after the guard starts, each guarded as it loads.
_GUARDED_LIBRARIES: dict[str, Callable[[ModuleType], None]] = {
    "asyncio.windows_events": _guard_windows_loop,
    "urllib3.connectionpool": _guard_urllib3,
    "httpcore": _guard_httpcore,
    "httpcore2": _guard_httpcore,
    "aiohttp.client": _guard_aiohttp,
    "botocore.client": _guard_botocore,
}


class _GuardOnImport(importlib.abc.MetaPathFinder):
    """Guards a library in `_GUARDED_LIBRARIES` right after its module runs."""

    def __init__(self) -> None:
        self._finding: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        guard = _GUARDED_LIBRARIES.get(fullname)
        if guard is None or fullname in self._finding:
            return None
        self._finding.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._finding.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module: ModuleType) -> None:
            run(module)
            guard(module)

        spec.loader.exec_module = exec_module
        return spec


# ── Email and connections ─────────────────────────────────────────────────

def _guard_mail() -> None:
    mail = smtplib.SMTP.mail

    def guarded(self, *args, **kwargs):
        # The first command of every message, whichever method sends it.
        if _state.on and not is_this_computer(str(getattr(self, "_host", ""))):
            _refuse(f"an email through {getattr(self, '_host', 'a mail server')}")
        return mail(self, *args, **kwargs)

    smtplib.SMTP.mail = guarded


def _judge_connection(sock: socket.socket, address: object) -> None:
    if not _state.on or _judged.get() or sock.family not in (socket.AF_INET, socket.AF_INET6):
        return
    if sock.type != socket.SOCK_STREAM or not isinstance(address, tuple) or is_this_computer(str(address[0])):
        return
    if not _is_judged_by_the_check():
        _refuse(f"a connection to {address[0]} port {address[1]}")


def _guard_connections() -> None:
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def guarded(self, address):
        _judge_connection(self, address)
        return connect(self, address)

    def guarded_ex(self, address):
        _judge_connection(self, address)
        return connect_ex(self, address)

    socket.socket.connect, socket.socket.connect_ex = guarded, guarded_ex


# ── Programs ──────────────────────────────────────────────────────────────

_POPEN_ENV_INDEX = 10


def _without_withheld(env: Mapping[Any, Any]) -> dict[Any, Any]:
    _state.started_without = True
    return {name: value for name, value in env.items() if os.fsdecode(name) not in _state.withheld}


def _guard_programs() -> None:
    init = subprocess.Popen.__init__

    def guarded(self, *args, **kwargs):
        if _state.withheld:
            positional = len(args) > _POPEN_ENV_INDEX
            env = args[_POPEN_ENV_INDEX] if positional else kwargs.get("env")
            kept = _without_withheld(os.environ if env is None else env)
            if positional:
                args = (*args[:_POPEN_ENV_INDEX], kept, *args[_POPEN_ENV_INDEX + 1:])
            else:
                kwargs["env"] = kept
        init(self, *args, **kwargs)

    subprocess.Popen.__init__ = guarded
    for name in ("posix_spawn", "posix_spawnp"):
        if hasattr(os, name):
            setattr(os, name, _guarded_spawn(getattr(os, name)))


def _guarded_spawn(spawn: Callable[..., int]) -> Callable[..., int]:
    def guarded(path, argv, env, **kwargs):
        return spawn(path, argv, _without_withheld(env) if _state.withheld and env is not None else env, **kwargs)

    return guarded


def _hand_credentials(allowed: Callable[[str], bool]) -> frozenset[str]:
    """Give the programs a cell starts the saved connections' variables
    `allowed` names, and return the others. A program started any other way
    than `subprocess` reads the process's own environment, which `os.environ`
    keeps a copy of: the cell's own Python still reads every one there."""
    names = [name for name in os.environ if name.startswith(_CREDENTIAL_PREFIX)]
    for name in names:
        if allowed(name):
            os.putenv(name, os.environ[name])
        else:
            os.unsetenv(name)
    return frozenset(name for name in names if not allowed(name))


# ── A cell ────────────────────────────────────────────────────────────────

def _install() -> None:
    if _state.installed:
        return
    _state.installed = True
    _guard_http_client()
    _guard_mail()
    _guard_connections()
    _guard_programs()
    for name, guard in _GUARDED_LIBRARIES.items():
        module = sys.modules.get(name)
        if module is not None:
            guard(module)
    sys.meta_path.insert(0, _GuardOnImport())


def begin_cell(guard: CellGuard | None) -> None:
    """Set the guard for the cell about to run; None turns it off."""
    if guard is None and not _state.installed:
        return
    _install()
    _state.on = guard is not None and not guard.allowed
    _state.refused = ()
    _state.started_without = False
    _state.withheld = _hand_credentials(
        lambda name: guard is None or guard.allowed or name in guard.credentials
    )


def refusal_in(error: BaseException) -> SendRefused | None:
    """The refusal `error` is or holds, as a task group's error does."""
    if isinstance(error, SendRefused):
        return error
    inner = getattr(error, "exceptions", ())
    return next((found for e in inner if (found := refusal_in(e)) is not None), None)


def cell_notes(output: str) -> str:
    """What the agent needs to know after a cell whose `output`, its error
    included, doesn't say it: a send refused in a thread whose error nobody
    read, and a program that asked for a credential it wasn't given."""
    notes = []
    unsaid = [what for what in dict.fromkeys(_state.refused) if f"Not sent: {what}" not in output]
    if unsaid:
        named = "; ".join(unsaid)
        notes.append(f"Not sent: {named}. The user wasn't asked about it, since the check didn't see it. {_ADVICE}")
    # The step's own Python still reads each one, so a `KeyError` for it is a program's too.
    missing = sorted(name for name in _state.withheld
                     if name in output and (_state.started_without or f"KeyError: {name!r}" in output))
    if missing:
        notes.append(
            f"A program this step started wasn't given {', '.join(missing)}: a saved connection's credential reaches a "
            "program only when the check can read that it only reads, or the user allows the step. Name the variable "
            "in the command itself, or make the call in the step's own Python."
        )
    return "\n".join(notes)
